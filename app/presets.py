"""Verified catalog of built-in Text Gen, Roleplay, and Image Generation presets."""

from __future__ import annotations

from typing import TypedDict


class ModelPreset(TypedDict):
    mode: str
    model_source: str
    model_file: str
    model_family: str


CUSTOM_PRESET_LABEL = "Custom (Tự nhập bên dưới)"

MODEL_PRESETS: dict[str, ModelPreset] = {
    # --- Text Gen (General, Coding, Reasoning, Vietnamese) ---
    "[Text] Qwen3 14B (Unsloth Q4_K_M - Đa năng & Thinking)": {
        "mode": "text",
        "model_source": "unsloth/Qwen3-14B-GGUF",
        "model_file": "Qwen3-14B-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Text] Qwen3 8B (Unsloth Q4_K_M - Nhanh, dư VRAM)": {
        "mode": "text",
        "model_source": "unsloth/Qwen3-8B-GGUF",
        "model_file": "Qwen3-8B-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Text] Gemma 3 12B IT (Unsloth Q4_K_M - Tiếng Việt tốt)": {
        "mode": "text",
        "model_source": "unsloth/gemma-3-12b-it-GGUF",
        "model_file": "gemma-3-12b-it-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Text] DeepSeek-R1 Distill Qwen 14B (Reasoning)": {
        "mode": "text",
        "model_source": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "model_file": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Text] Qwen2.5 Coder 14B (Chuyên lập trình)": {
        "mode": "text",
        "model_source": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        "model_file": "qwen2.5-coder-14b-instruct-q4_k_m.gguf",
        "model_family": "auto",
    },
    "[Text] Llama 3.1 8B Instruct (Nhẹ & ổn định)": {
        "mode": "text",
        "model_source": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "model_file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "model_family": "auto",
    },
    # --- Roleplay / Creative Writing ---
    "[Roleplay] MN-12B Mag-Mell R1 (Roleplay đa thể loại)": {
        "mode": "text",
        "model_source": "bartowski/MN-12B-Mag-Mell-R1-GGUF",
        "model_file": "MN-12B-Mag-Mell-R1-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Roleplay] NemoMix Unleashed 12B (Sáng tạo & tự nhiên)": {
        "mode": "text",
        "model_source": "bartowski/NemoMix-Unleashed-12B-GGUF",
        "model_file": "NemoMix-Unleashed-12B-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Roleplay] Rocinante 12B v1.1 (Viết truyện & RP sâu)": {
        "mode": "text",
        "model_source": "bartowski/Rocinante-12B-v1.1-GGUF",
        "model_file": "Rocinante-12B-v1.1-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Roleplay] Wayfarer 12B (Phiêu lưu / Dungeon RP)": {
        "mode": "text",
        "model_source": "bartowski/Wayfarer-12B-GGUF",
        "model_file": "Wayfarer-12B-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Roleplay] Llama 3 8B Stheno v3.2 (RP nhẹ & cực nhanh)": {
        "mode": "text",
        "model_source": "bartowski/L3-8B-Stheno-v3.2-GGUF",
        "model_file": "L3-8B-Stheno-v3.2-Q4_K_M.gguf",
        "model_family": "auto",
    },
    # --- Image Generation (Flux, SDXL, SD1.5) ---
    "[Image] FLUX.1 Schnell (Siêu nhanh 4 bước, cần HF_TOKEN)": {
        "mode": "image",
        "model_source": "black-forest-labs/FLUX.1-schnell",
        "model_file": "",
        "model_family": "flux",
    },
    "[Image] FLUX.1 Dev (Chất lượng cao NF4, cần HF_TOKEN)": {
        "mode": "image",
        "model_source": "black-forest-labs/FLUX.1-dev",
        "model_file": "",
        "model_family": "flux",
    },
    "[Image] RealVisXL V5.0 (Ảnh chân thực Photorealistic SDXL)": {
        "mode": "image",
        "model_source": "SG161222/RealVisXL_V5.0",
        "model_file": "",
        "model_family": "sdxl",
    },
    "[Image] Animagine XL 4.0 (Anime sắc nét SDXL)": {
        "mode": "image",
        "model_source": "cagliostrolab/animagine-xl-4.0",
        "model_file": "",
        "model_family": "sdxl",
    },
    "[Image] SDXL Base 1.0 (Chuẩn tương thích đa số LoRA SDXL)": {
        "mode": "image",
        "model_source": "stabilityai/stable-diffusion-xl-base-1.0",
        "model_file": "",
        "model_family": "sdxl",
    },
    "[Image] SDXL Turbo (Tạo ảnh 1-4 bước cực nhanh)": {
        "mode": "image",
        "model_source": "stabilityai/sdxl-turbo",
        "model_file": "",
        "model_family": "sdxl",
    },
    "[Image] DreamShaper 8 (Nghệ thuật / Fantasy nhanh SD1.5)": {
        "mode": "image",
        "model_source": "Lykon/dreamshaper-8",
        "model_file": "",
        "model_family": "sd15",
    },
    "[Image] Stable Diffusion v1.5 (Chuẩn kinh điển SD1.5)": {
        "mode": "image",
        "model_source": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "model_file": "",
        "model_family": "sd15",
    },
}


def resolve_preset(preset_name: str, fallback: dict[str, str]) -> dict[str, str]:
    """Return preset fields when selected, or fallback custom values."""
    preset = MODEL_PRESETS.get(preset_name)
    if preset is not None:
        return dict(preset)
    return dict(fallback)
