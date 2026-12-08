"""Public HTTPS tunnel management for cloudflared and ngrok."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path

import httpx

_CLOUDFLARE_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_NGROK_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.ngrok(?:-free)?\.(?:app|io|dev)")


def parse_tunnel_url(line: str, provider: str) -> str | None:
    """Extract the public HTTPS tunnel URL from a cloudflared or ngrok log line."""
    text = line.strip()
    if not text:
        return None

    if provider == "cloudflared":
        match = _CLOUDFLARE_URL_RE.search(text)
        return match.group(0) if match else None

    if provider == "ngrok":
        if text.startswith("{"):
            try:
                payload = json.loads(text)
                url = str(payload.get("url", ""))
                if url.startswith("https://"):
                    return url
            except json.JSONDecodeError:
                pass
        match = _NGROK_URL_RE.search(text)
        return match.group(0) if match else None

    return None


def _ensure_cloudflared_binary() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    bin_dir = Path.home() / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ("cloudflared.exe" if Path("C:/Windows").exists() else "cloudflared")
    if target.exists():
        return str(target)

    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        if target.suffix == ".exe"
        else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    )
    part = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with part.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    part.replace(target)
    if target.suffix != ".exe":
        target.chmod(0o755)
    return str(target)


class TunnelManager:
    """Thread-safe lifecycle wrapper for starting, draining, and stopping a public HTTPS tunnel."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._drain_thread: threading.Thread | None = None
        self._public_url: str | None = None
        self._recent_logs: deque[str] = deque(maxlen=40)

    @property
    def public_url(self) -> str | None:
        return self._public_url

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start_sync(
        self,
        port: int,
        provider: str = "cloudflared",
        ngrok_token: str = "",
        timeout_sec: float = 30.0,
        _override_cmd: list[str] | None = None,
    ) -> str | None:
        """Start tunnel synchronously (safe inside Colab/Jupyter active event loops) and drain stdout."""
        if provider == "none":
            self._public_url = f"http://127.0.0.1:{port}"
            return self._public_url

        if _override_cmd is not None:
            cmd = _override_cmd
            proc_env = os.environ.copy()
        elif provider == "cloudflared":
            binary = _ensure_cloudflared_binary()
            cmd = [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
            proc_env = os.environ.copy()
        elif provider == "ngrok":
            binary = shutil.which("ngrok")
            if not binary:
                raise RuntimeError("ngrok CLI not found in PATH.")
            proc_env = os.environ.copy()
            if ngrok_token:
                proc_env["NGROK_AUTHTOKEN"] = ngrok_token
                res = subprocess.run(
                    [binary, "config", "add-authtoken", ngrok_token],
                    capture_output=True,
                    check=False,
                    env=proc_env,
                )
                if res.returncode != 0:
                    raise RuntimeError("Failed to configure ngrok authtoken (non-zero exit).")
            cmd = [binary, "http", str(port), "--log=stdout", "--log-format=json"]
        else:
            raise ValueError(f"Unsupported tunnel provider: {provider}")

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=proc_env,
        )

        url_queue: queue.Queue[str] = queue.Queue(maxsize=1)

        def _drain() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for raw in self._proc.stdout:
                    line = raw.decode("utf-8", errors="replace")
                    self._recent_logs.append(line)
                    if url_queue.empty():
                        found = parse_tunnel_url(line, provider)
                        if found:
                            try:
                                url_queue.put_nowait(found)
                            except queue.Full:
                                pass
            except Exception:
                pass

        self._drain_thread = threading.Thread(target=_drain, daemon=True, name=f"tunnel-{provider}")
        self._drain_thread.start()

        try:
            url = url_queue.get(timeout=timeout_sec)
            self._public_url = url
            return url
        except queue.Empty as exc:
            self.stop_sync()
            raise TimeoutError(f"Timed out waiting for {provider} public URL after {timeout_sec}s.") from exc

    def stop_sync(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except Exception:
                pass
        self._proc = None

    async def start(
        self,
        port: int,
        provider: str = "cloudflared",
        ngrok_token: str = "",
        timeout_sec: float = 30.0,
    ) -> str | None:
        return await asyncio.to_thread(self.start_sync, port, provider, ngrok_token, timeout_sec)

    async def stop(self) -> None:
        await asyncio.to_thread(self.stop_sync)
