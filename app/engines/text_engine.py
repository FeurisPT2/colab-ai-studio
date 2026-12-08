"""llama-server subprocess manager and OpenAI/Unsloth SSE proxy."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from app.config import RuntimeConfig
from app.engines.base import BaseEngine


def _derive_model_id(cfg: RuntimeConfig) -> str:
    source = cfg.model_source.strip().rstrip("/").split("?")[0]
    tail = source.split("/")[-1]
    if tail.lower().endswith((".gguf", ".safetensors", ".bin")):
        tail = re.sub(r"\.(gguf|safetensors|bin)$", "", tail, flags=re.IGNORECASE)
    return tail or "local-model"


def _pick_by_cuda_version(pool: list[dict[str, Any]], cuda_major_minor: str) -> dict[str, Any]:
    exact = [a for a in pool if f"cuda-{cuda_major_minor}" in a.get("name", "").lower() or cuda_major_minor in a.get("name", "")]
    if exact:
        return exact[0]
    major = cuda_major_minor.split(".", 1)[0]
    same_major = [a for a in pool if f"cuda-{major}." in a.get("name", "").lower()]
    if same_major:
        return same_major[0]
    return pool[0]


def match_cuda_release_asset(
    assets: list[dict[str, Any]],
    cuda_major_minor: str = "12.4",
) -> str | None:
    """Pick the best Linux Ubuntu CUDA archive asset from ggml-org/llama.cpp releases."""
    archives = [
        a
        for a in assets
        if a.get("name", "").lower().endswith((".tar.gz", ".zip"))
        and "ubuntu" in a.get("name", "").lower()
        and "x64" in a.get("name", "").lower()
    ]
    if not archives:
        return None

    linux_cuda = [
        a
        for a in archives
        if "cuda" in a.get("name", "").lower()
        and not a.get("name", "").lower().startswith("cudart-")
    ]
    candidates = linux_cuda if linux_cuda else [
        a for a in archives if not a.get("name", "").lower().startswith("cudart-")
    ] or archives

    llama_pref = [a for a in candidates if a.get("name", "").lower().startswith("llama-")]
    pool = llama_pref or candidates
    return _pick_by_cuda_version(pool, cuda_major_minor).get("browser_download_url")


def match_cudart_release_asset(
    assets: list[dict[str, Any]],
    cuda_major_minor: str = "12.4",
) -> str | None:
    """Pick companion cudart-llama Ubuntu CUDA archive matching the chosen CUDA major version."""
    pool = [
        a
        for a in assets
        if a.get("name", "").lower().endswith((".tar.gz", ".zip"))
        and a.get("name", "").lower().startswith("cudart-")
        and "ubuntu" in a.get("name", "").lower()
        and "cuda" in a.get("name", "").lower()
        and "x64" in a.get("name", "").lower()
    ]
    if not pool:
        return None
    return _pick_by_cuda_version(pool, cuda_major_minor).get("browser_download_url")


def build_llama_server_cmd(
    binary_path: str,
    cfg: RuntimeConfig,
    port: int = 8081,
) -> list[str]:
    """Construct the llama-server CLI invocation matching Unsloth & WebUI requirements."""
    model_path = cfg.resolved_model_path or cfg.model_source
    alias = _derive_model_id(cfg)
    cmd = [
        binary_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        model_path,
        "--ctx-size",
        str(cfg.ctx_size),
        "--n-gpu-layers",
        str(cfg.n_gpu_layers),
        "--jinja",
        "--reasoning-format",
        cfg.reasoning_format or "auto",
        "--alias",
        alias,
        "--metrics",
    ]
    if cfg.flash_attn:
        cmd.extend(["--flash-attn", "on"])
    if cfg.kv_cache_type:
        cmd.extend(["--cache-type-k", cfg.kv_cache_type, "--cache-type-v", cfg.kv_cache_type])
    if cfg.resolved_mmproj_path:
        cmd.extend(["--mmproj", cfg.resolved_mmproj_path])
    for lora in cfg.loras:
        lora_path = cfg.resolved_lora_paths.get(lora.name, lora.source)
        cmd.extend(["--lora-scaled", lora_path, str(lora.weight)])
    if cfg.enable_embeddings:
        cmd.append("--embeddings")
    return cmd


def normalize_chat_payload(payload: dict[str, Any], active_model_id: str) -> dict[str, Any]:
    """Ensure OpenAI/Unsloth requests targeting `default` or mismatched aliases hit the loaded model."""
    updated = dict(payload)
    requested = str(updated.get("model", "") or "").strip()
    if not requested or requested == "default" or requested != active_model_id:
        updated["model"] = active_model_id
    return updated


def _detect_cuda_version() -> str:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.version.cuda:
            parts = str(torch.version.cuda).split(".")
            return f"{parts[0]}.{parts[1]}"
    except Exception:
        pass
    return "12.4"


def _download_and_extract(asset_url: str, install_dir: Path) -> None:
    archive_path = install_dir / Path(asset_url).name
    part_path = archive_path.with_suffix(archive_path.suffix + ".part")
    with httpx.stream("GET", asset_url, follow_redirects=True, timeout=180.0) as dl:
        dl.raise_for_status()
        with part_path.open("wb") as fh:
            for chunk in dl.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
    part_path.replace(archive_path)

    if archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(install_dir, filter="data")
    elif archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(install_dir)


def ensure_llama_server_binary() -> str:
    """Locate or atomically download prebuilt llama-server binary into ~/.local/bin/llama-cpp."""
    override = os.environ.get("LLAMA_SERVER_BIN", "").strip()
    if override and Path(override).exists():
        return override

    existing = shutil.which("llama-server")
    if existing:
        return existing

    install_dir = Path.home() / ".local" / "bin" / "llama-cpp"
    install_dir.mkdir(parents=True, exist_ok=True)
    cached = list(install_dir.rglob("llama-server"))
    if cached:
        cached[0].chmod(0o755)
        return str(cached[0])

    cuda_ver = _detect_cuda_version()
    resp = httpx.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "cloud-ai-studio"},
        timeout=30.0,
    )
    resp.raise_for_status()
    releases = resp.json()

    asset_url: str | None = None
    cudart_url: str | None = None
    for rel in releases if isinstance(releases, list) else [releases]:
        assets = rel.get("assets", [])
        candidate = match_cuda_release_asset(assets, cuda_major_minor=cuda_ver)
        if candidate:
            asset_url = candidate
            cudart_url = match_cudart_release_asset(assets, cuda_major_minor=cuda_ver)
            break

    if not asset_url:
        raise RuntimeError("Could not locate a compatible Linux CUDA llama-server release asset.")

    if cudart_url:
        _download_and_extract(cudart_url, install_dir)
    _download_and_extract(asset_url, install_dir)

    found = list(install_dir.rglob("llama-server"))
    if not found:
        raise FileNotFoundError("Extracted llama.cpp release archive did not contain llama-server.")
    found[0].chmod(0o755)
    return str(found[0])


def openai_error_envelope(message: str, err_type: str = "backend_error", code: str = "llama_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "code": code}}


class TextEngine(BaseEngine):
    """Supervises `llama-server` and proxies OpenAI-compatible HTTP/SSE requests."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        port: int = 8081,
        binary_path: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        startup_timeout_sec: float = 180.0,
    ) -> None:
        self.cfg = cfg
        self.port = port
        self.binary_path = binary_path
        self.startup_timeout_sec = startup_timeout_sec
        self.model_id = _derive_model_id(cfg)
        self.base_url = f"http://127.0.0.1:{port}"
        self._proc: asyncio.subprocess.Process | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._recent_logs: deque[str] = deque(maxlen=60)
        self._ready: bool = transport is not None
        self._last_tokens_per_sec: float = 0.0
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            transport=transport,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        )

    async def _drain_stdout(self) -> None:
        if self._proc is None or self._proc.stdout is None:
            return
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                self._recent_logs.append(line.decode("utf-8", errors="replace"))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def start(self) -> None:
        if self._ready and self._proc is None:
            return
        binary = self.binary_path or ensure_llama_server_binary()
        cmd = build_llama_server_cmd(binary, self.cfg, port=self.port)

        env = os.environ.copy()
        bin_parent = str(Path(binary).resolve().parent)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_parent}:{existing_ld}" if existing_ld else bin_parent

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        self._drain_task = asyncio.create_task(self._drain_stdout())

        deadline = asyncio.get_running_loop().time() + self.startup_timeout_sec
        while asyncio.get_running_loop().time() < deadline:
            if self._proc.returncode is not None:
                await asyncio.sleep(0.05)
                tail = "".join(self._recent_logs)[-1000:]
                raise RuntimeError(f"llama-server exited early ({self._proc.returncode}): {tail}")
            try:
                resp = await self._client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    self._ready = True
                    return
            except Exception:
                pass
            await asyncio.sleep(0.25)
        raise TimeoutError("Timed out waiting for llama-server /health to become ready.")

    async def stop(self) -> None:
        self._ready = False
        await self._client.aclose()
        if self._drain_task is not None:
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass
            self._drain_task = None
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None

    async def health(self) -> dict[str, Any]:
        return {"ready": self._ready, "detail": f"llama-server ({self.model_id})"}

    async def stats(self) -> dict[str, Any]:
        return {
            "mode": "text",
            "model_id": self.model_id,
            "tokens_per_sec": self._last_tokens_per_sec,
            "vision_enabled": bool(self.cfg.resolved_mmproj_path),
            "embeddings_enabled": self.cfg.enable_embeddings,
        }

    def list_models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "cloud-ai-studio",
                }
            ],
        }

    async def proxy_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        body = normalize_chat_payload(payload, self.model_id) if payload is not None else None
        try:
            resp = await self._client.request(method, path, json=body)
            try:
                data = resp.json()
            except ValueError:
                return resp.status_code, openai_error_envelope(
                    resp.text[:500] or f"Non-JSON response ({resp.status_code})",
                    code=f"http_{resp.status_code}",
                )
            if resp.status_code >= 400 and "error" not in data:
                data = openai_error_envelope(str(data), code=f"http_{resp.status_code}")
            return resp.status_code, data
        except httpx.HTTPError as exc:
            return 502, openai_error_envelope(f"Text backend unreachable: {exc}", err_type="api_connection_error")

    async def stream_post(self, path: str, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        body = normalize_chat_payload(payload, self.model_id)
        body["stream"] = True
        started = time.perf_counter()
        chunk_count = 0
        try:
            async with self._client.stream("POST", path, json=body) as resp:
                if resp.status_code >= 400:
                    err_raw = await resp.aread()
                    msg = err_raw.decode("utf-8", errors="replace")
                    yield f"data: {json.dumps(openai_error_envelope(msg))}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                    return

                async for line in resp.aiter_lines():
                    if not line:
                        yield b"\n"
                        continue
                    if line.startswith("data:"):
                        chunk_count += 1
                    yield (line + "\n").encode("utf-8")
        except httpx.HTTPError as exc:
            yield f"data: {json.dumps(openai_error_envelope(f'Text backend stream error: {exc}', err_type='api_connection_error'))}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"
        finally:
            elapsed = max(0.01, time.perf_counter() - started)
            if chunk_count > 1:
                self._last_tokens_per_sec = round(chunk_count / elapsed, 1)

    async def stream_chat_completions(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        async for chunk in self.stream_post("/v1/chat/completions", payload):
            yield chunk
