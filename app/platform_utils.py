"""Platform detection, GPU/RAM probing, secret loading, and model asset preparation."""

from __future__ import annotations

import ctypes
import fnmatch
import hashlib
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from app.config import RuntimeConfig

PlatformName = Literal["colab", "kaggle", "lightning", "runpod", "local"]
SECRET_KEYS = ("HF_TOKEN", "CIVITAI_API_KEY", "NGROK_AUTHTOKEN")
DEFAULT_HF_IGNORE_PATTERNS = [
    "*.ckpt",
    "*.onnx",
    "*.onnx_data",
    "*.msgpack",
    "*.h5",
    "*.pb",
]


class GpuInfo(BaseModel):
    """Hardware summary used for memory policy and WebUI telemetry."""

    name: str
    vram_total_mb: int
    vram_used_mb: int
    compute_cap: tuple[int, int] | None = None
    system_ram_mb: int = 0


def detect_platform(env: Mapping[str, str] | None = None) -> PlatformName:
    """Identify the cloud notebook runtime or fallback to local."""
    source = env if env is not None else os.environ
    if source.get("COLAB_RELEASE_TAG") or source.get("COLAB_GPU") or "google.colab" in sys.modules:
        return "colab"
    if source.get("KAGGLE_KERNEL_RUN_TYPE") or source.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if source.get("LIGHTNING_CLOUD_URL") or source.get("LIGHTNING_CLOUDSPACE_HOST"):
        return "lightning"
    if source.get("RUNPOD_POD_ID"):
        return "runpod"
    return "local"


def load_secrets(platform: str, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Read supported API tokens from environment or platform secret stores without logging."""
    source = env if env is not None else os.environ
    found: dict[str, str] = {}
    for key in SECRET_KEYS:
        val = source.get(key, "").strip()
        if val:
            found[key] = val

    if platform == "colab" and env is None:
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            for key in SECRET_KEYS:
                if key in found:
                    continue
                try:
                    val = str(userdata.get(key) or "").strip()
                except Exception:
                    val = ""
                if val:
                    found[key] = val
        except Exception:
            pass

    if platform == "kaggle" and env is None:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            client = UserSecretsClient()
            for key in SECRET_KEYS:
                if key in found:
                    continue
                try:
                    val = str(client.get_secret(key) or "").strip()
                except Exception:
                    val = ""
                if val:
                    found[key] = val
        except Exception:
            pass

    return found


def _probe_system_ram_mb() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb // 1024
        except Exception:
            pass

    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        try:
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass
    return 0


def probe_gpu() -> GpuInfo:
    """Query active CUDA GPU and system RAM; degrade cleanly when no GPU is present."""
    ram_mb = _probe_system_ram_mb()

    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_mb = int((total_b - free_b) // (1024 * 1024))
            total_mb = int(total_b // (1024 * 1024))
            cap = torch.cuda.get_device_capability(0)
            name = torch.cuda.get_device_name(0)
            return GpuInfo(
                name=name,
                vram_total_mb=total_mb,
                vram_used_mb=used_mb,
                compute_cap=(int(cap[0]), int(cap[1])),
                system_ram_mb=ram_mb,
            )
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 4:
            major, minor = parts[3].split(".")
            return GpuInfo(
                name=parts[0],
                vram_total_mb=int(float(parts[1])),
                vram_used_mb=int(float(parts[2])),
                compute_cap=(int(major), int(minor)),
                system_ram_mb=ram_mb,
            )
    except Exception:
        pass

    return GpuInfo(
        name="CPU / No CUDA GPU",
        vram_total_mb=0,
        vram_used_mb=0,
        compute_cap=None,
        system_ram_mb=ram_mb,
    )


def resolve_cache_dir(
    platform: str,
    use_gdrive_cache: bool,
    drive_root: Path | None = None,
) -> Path:
    """Select persistent Drive cache on Colab when enabled, otherwise local cache."""
    if platform == "colab" and use_gdrive_cache:
        root = drive_root if drive_root is not None else Path("/content/drive/MyDrive")
        if root.exists():
            target = root / "CloudAIStudioCache"
            target.mkdir(parents=True, exist_ok=True)
            return target

    base = Path(os.environ.get("CLOUD_AI_CACHE_DIR", Path.home() / ".cache" / "cloud-ai-studio"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def build_download_spec(
    source: str,
    filename_hint: str = "",
    secrets: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Classify an asset source into direct URL, local path, HF file, or HF repo."""
    src = source.strip()
    sec = secrets or {}

    if src.startswith("http://") or src.startswith("https://"):
        headers: dict[str, str] = {}
        if "civitai.com" in src and sec.get("CIVITAI_API_KEY"):
            headers["Authorization"] = f"Bearer {sec['CIVITAI_API_KEY']}"
        elif "huggingface.co" in src and sec.get("HF_TOKEN"):
            headers["Authorization"] = f"Bearer {sec['HF_TOKEN']}"
        return {"kind": "url", "url": src, "filename": filename_hint, "headers": headers}

    if Path(src).exists():
        return {"kind": "local", "path": str(Path(src).resolve()), "headers": {}}

    repo_id = src
    filename = filename_hint.strip()
    if ":" in src and not src.startswith("/"):
        repo_id, filename = src.split(":", 1)
        repo_id = repo_id.strip()
        filename = filename.strip()

    headers = {}
    if sec.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {sec['HF_TOKEN']}"

    if filename:
        return {
            "kind": "hf_file",
            "repo_id": repo_id,
            "filename": filename,
            "headers": headers,
        }

    return {"kind": "hf_repo", "repo_id": repo_id, "headers": headers}


def sanitize_download_filename(
    url: str,
    content_disposition: str = "",
    default_name: str = "asset.bin",
) -> str:
    """Derive a safe local filename from Content-Disposition or URL with hash disambiguation."""
    match = re.search(r'filename="?([^";]+)"?', content_disposition or "")
    if match:
        safe_name = Path(match.group(1).strip().replace("\\", "/")).name
        if safe_name and safe_name not in (".", ".."):
            return safe_name

    url_path = Path(url.split("?")[0].rstrip("/")).name
    base_name = url_path if url_path else default_name
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    stem = Path(base_name).stem or "asset"
    suffix = Path(base_name).suffix
    return f"{stem}_{url_hash}{suffix}"


def _download_url(url: str, dest_dir: Path, headers: Mapping[str, str], default_name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, headers=dict(headers), follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        disposition = resp.headers.get("content-disposition", "")
        filename = sanitize_download_filename(url, disposition, default_name)
        target = dest_dir / filename
        if target.exists() and target.stat().st_size > 0:
            return target
        tmp_target = target.with_suffix(target.suffix + ".part")
        with tmp_target.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
        tmp_target.replace(target)
        return target


def _resolve_hf_file(repo_id: str, pattern: str, cache_dir: Path, token: str | None) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    if any(ch in pattern for ch in "*?[]"):
        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=repo_id)
        pat_low = pattern.lower()
        matches = [
            f
            for f in files
            if fnmatch.fnmatch(f.lower(), pat_low) or fnmatch.fnmatch(Path(f).name.lower(), pat_low)
        ]
        if not matches:
            raise FileNotFoundError(f"No file matching '{pattern}' found in HF repo '{repo_id}'.")
        exact_filename = sorted(matches)[0]
    else:
        exact_filename = pattern

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=exact_filename,
        cache_dir=str(cache_dir / "hf"),
        token=token,
    )
    return Path(downloaded)


def _resolve_single_asset(
    source: str,
    filename_hint: str,
    cache_dir: Path,
    secrets: Mapping[str, str],
    fallback_name: str,
) -> str:
    spec = build_download_spec(source, filename_hint=filename_hint, secrets=secrets)
    kind = spec["kind"]
    token = secrets.get("HF_TOKEN") or None

    if kind == "local":
        return str(spec["path"])
    if kind == "url":
        return str(_download_url(spec["url"], cache_dir / "downloads", spec["headers"], fallback_name))
    if kind == "hf_file":
        return str(_resolve_hf_file(spec["repo_id"], spec["filename"], cache_dir, token))

    # hf_repo: in text mode without filename, try auto-picking a Q4_K_M / single gguf if present;
    # in image mode, keep repo ID (snapshot_download warms cache for diffusers).
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=spec["repo_id"],
        cache_dir=str(cache_dir / "hf"),
        token=token,
        ignore_patterns=DEFAULT_HF_IGNORE_PATTERNS,
    )
    return str(local_dir)


def prepare_assets(
    cfg: RuntimeConfig,
    cache_dir: Path,
    secrets: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Download/resolve base model, optional mmproj, and all configured LoRAs into cache."""
    sec = dict(secrets or {})
    token = sec.get("HF_TOKEN") or None

    # For diffusers HF repos in image mode, keep repo_id or snapshot path cleanly.
    spec = build_download_spec(cfg.model_source, filename_hint=cfg.model_file, secrets=sec)
    if cfg.mode == "text" and spec["kind"] == "hf_repo" and not cfg.model_file:
        from huggingface_hub import HfApi

        files = [f for f in HfApi(token=token).list_repo_files(spec["repo_id"]) if f.lower().endswith(".gguf")]
        if files:
            preferred = [f for f in files if "q4_k_m" in f.lower()]
            chosen = preferred[0] if preferred else sorted(files)[0]
            resolved_model = str(_resolve_hf_file(spec["repo_id"], chosen, cache_dir, token))
        else:
            resolved_model = _resolve_single_asset(cfg.model_source, cfg.model_file, cache_dir, sec, "model.bin")
    else:
        resolved_model = _resolve_single_asset(
            cfg.model_source, cfg.model_file, cache_dir, sec, "model.safetensors"
        )

    resolved_mmproj = ""
    if cfg.mmproj_source.strip():
        resolved_mmproj = _resolve_single_asset(
            cfg.mmproj_source, "", cache_dir, sec, "mmproj.gguf"
        )

    resolved_loras: dict[str, str] = {}
    for idx, lora in enumerate(cfg.loras):
        resolved_loras[lora.name] = _resolve_single_asset(
            lora.source, "", cache_dir, sec, f"lora_{idx}.safetensors"
        )

    return cfg.model_copy(
        update={
            "resolved_model_path": resolved_model,
            "resolved_mmproj_path": resolved_mmproj,
            "resolved_lora_paths": resolved_loras,
        }
    )
