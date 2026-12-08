"""Runtime configuration models, LoRA parsing, and secret redaction."""

from __future__ import annotations

import re
import secrets
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LoraSpec(BaseModel):
    """Single LoRA adapter specification parsed from notebook config."""

    source: str
    weight: float = 1.0
    name: str = ""

    def model_post_init(self, __context: object) -> None:
        if not self.name:
            self.name = _derive_lora_name(self.source)


class RuntimeConfig(BaseModel):
    """Configuration for a single Cloud AI Studio runtime session."""

    mode: Literal["text", "image"]
    model_source: str
    model_file: str = ""
    model_family: Literal["auto", "sd15", "sdxl", "flux"] = "auto"
    mmproj_source: str = ""
    loras: list[LoraSpec] = Field(default_factory=list)

    # Text LLM settings
    ctx_size: int = 8192
    n_gpu_layers: int = -1
    flash_attn: bool = True
    kv_cache_type: str = "q8_0"
    enable_embeddings: bool = False
    reasoning_format: str = "auto"

    # Image generation settings
    quantization: Literal["auto", "none", "nf4"] = "auto"
    cpu_offload: Literal["auto", "always", "never"] = "auto"
    flux_components_repo: str = "black-forest-labs/FLUX.1-schnell"

    # Gateway & tunnel settings
    tunnel_provider: Literal["cloudflared", "ngrok", "none"] = "cloudflared"
    api_key: str = ""
    use_gdrive_cache: bool = True

    # Resolved local artifact paths (populated during Cell 3)
    resolved_model_path: str = ""
    resolved_mmproj_path: str = ""
    resolved_lora_paths: dict[str, str] = Field(default_factory=dict)


def _derive_lora_name(source: str) -> str:
    cleaned = source.strip().rstrip("/").split("?")[0]
    tail = cleaned.split("/")[-1].split(":")[-1]
    stem = re.sub(r"\.(safetensors|gguf|bin|pt)$", "", tail, flags=re.IGNORECASE)
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")
    return sanitized or "lora"


def parse_lora_specs(raw: str) -> list[LoraSpec]:
    """Parse comma-separated `source@weight` strings into LoraSpec objects."""
    if not raw or not raw.strip():
        return []

    specs: list[LoraSpec] = []
    seen_names: set[str] = set()
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue

        source = item
        weight = 1.0
        # Split on '@' only if not part of URL userinfo (check trailing segment)
        if "@" in item:
            candidate_src, candidate_weight = item.rsplit("@", 1)
            if "://" not in candidate_weight and "/" not in candidate_weight:
                try:
                    weight = float(candidate_weight)
                except ValueError as exc:
                    raise ValueError(f"Invalid LoRA weight in '{item}': {candidate_weight}") from exc
                source = candidate_src.strip()

        if not source:
            raise ValueError(f"Empty LoRA source in '{item}'")

        base_name = _derive_lora_name(source)
        name = base_name
        suffix = 2
        while name in seen_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        seen_names.add(name)

        specs.append(LoraSpec(source=source, weight=weight, name=name))
    return specs


def generate_api_key() -> str:
    """Generate a high-entropy Bearer API key prefixed with `sk-colab-`."""
    return f"sk-colab-{secrets.token_urlsafe(24)}"


def redact_secret(value: str) -> str:
    """Return a masked representation keeping prefix/last 4 chars without exposing the secret."""
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    if value.startswith("sk-colab-") and len(value) > 15:
        return f"sk-colab-****{value[-4:]}"
    if len(value) <= 15:
        return f"****{value[-4:]}"
    return f"{value[:4]}****{value[-4:]}"


def save_runtime_config(cfg: RuntimeConfig, path: Path) -> None:
    """Persist RuntimeConfig to JSON with sensitive credentials stripped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = cfg.model_copy(update={"api_key": ""})
    path.write_text(sanitized.model_dump_json(indent=2), encoding="utf-8")


def load_runtime_config(path: Path) -> RuntimeConfig:
    """Load RuntimeConfig from disk."""
    return RuntimeConfig.model_validate_json(path.read_text(encoding="utf-8"))
