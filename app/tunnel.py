"""Public HTTPS tunnel management for cloudflared and ngrok."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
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
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with target.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    if target.suffix != ".exe":
        target.chmod(0o755)
    return str(target)


class TunnelManager:
    """Lifecycle wrapper for starting and stopping a public HTTPS tunnel."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._public_url: str | None = None

    @property
    def public_url(self) -> str | None:
        return self._public_url

    async def start(
        self,
        port: int,
        provider: str = "cloudflared",
        ngrok_token: str = "",
        timeout_sec: float = 30.0,
    ) -> str | None:
        if provider == "none":
            self._public_url = f"http://127.0.0.1:{port}"
            return self._public_url

        if provider == "cloudflared":
            binary = _ensure_cloudflared_binary()
            cmd = [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
        elif provider == "ngrok":
            binary = shutil.which("ngrok")
            if not binary:
                raise RuntimeError("ngrok CLI not found in PATH.")
            if ngrok_token:
                subprocess.run([binary, "config", "add-authtoken", ngrok_token], check=True, capture_output=True)
            cmd = [binary, "http", str(port), "--log=stdout", "--log-format=json"]
        else:
            raise ValueError(f"Unsupported tunnel provider: {provider}")

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        deadline = asyncio.get_running_loop().time() + timeout_sec
        assert self._proc.stdout is not None
        while asyncio.get_running_loop().time() < deadline:
            remaining = max(0.1, deadline - asyncio.get_running_loop().time())
            try:
                raw_line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=remaining)
            except TimeoutError:
                break
            if not raw_line:
                break
            decoded = raw_line.decode("utf-8", errors="replace")
            url = parse_tunnel_url(decoded, provider)
            if url:
                self._public_url = url
                return url

        await self.stop()
        raise TimeoutError(f"Timed out waiting for {provider} public URL after {timeout_sec}s.")

    async def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None
