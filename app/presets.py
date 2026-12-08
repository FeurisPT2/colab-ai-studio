"""Verified catalog of built-in models organized into 4 types: TEXT, INSTRUCT, VISION, IMAGE."""

from __future__ import annotations

from typing import TypedDict


class ModelPreset(TypedDict):
    mode: str
    model_source: str
    model_file: str
    model_family: str
    mmproj_source: str


MODEL_TYPES = ("TEXT", "INSTRUCT", "VISION", "IMAGE")
CUSTOM_PRESET_LABEL = "Custom (Tự nhập bên dưới)"
NO_MOD_LABEL = "None (Dùng MODEL_PRESET bên trên)"

PRESETS_BY_TYPE: dict[str, dict[str, ModelPreset]] = {
    "TEXT": {
        "[Text] Qwen3 14B (Unsloth Q4_K_M - Đa năng & Thinking)": {
            "mode": "text",
            "model_source": "unsloth/Qwen3-14B-GGUF",
            "model_file": "Qwen3-14B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] Qwen3 8B (Unsloth Q4_K_M - Nhanh, dư VRAM)": {
            "mode": "text",
            "model_source": "unsloth/Qwen3-8B-GGUF",
            "model_file": "Qwen3-8B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] Gemma 4 26B-A4B IT (Unsloth UD-Q4_K_M - MoE đa năng)": {
            "mode": "text",
            "model_source": "unsloth/gemma-4-26B-A4B-it-GGUF",
            "model_file": "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] Gemma 3 12B IT (Unsloth Q4_K_M - Tiếng Việt tốt)": {
            "mode": "text",
            "model_source": "unsloth/gemma-3-12b-it-GGUF",
            "model_file": "gemma-3-12b-it-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] DeepSeek-R1 Distill Qwen 14B (Reasoning)": {
            "mode": "text",
            "model_source": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
            "model_file": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] Qwen2.5 Coder 14B (Chuyên lập trình)": {
            "mode": "text",
            "model_source": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
            "model_file": "qwen2.5-coder-14b-instruct-q4_k_m.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Text] Llama 3.1 8B Instruct (Nhẹ & ổn định)": {
            "mode": "text",
            "model_source": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "model_file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] Inkling-2-Mini Uncensored (AD-IQ4_XS - Nhanh, vừa T4)": {
            "mode": "text",
            "model_source": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
            "model_file": "Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] Inkling-2-Mini (Q4_K_M - Đa năng)": {
            "mode": "text",
            "model_source": "AtomicChat/Inkling-2-Mini-GGUF",
            "model_file": "Inkling-2-Mini-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] LFM2.5-24B-A2B Uncensored MoE (AD-IQ4_XS - MoE gọn)": {
            "mode": "text",
            "model_source": "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF",
            "model_file": "LFM2.5-24B-A2B-Uncensored-AD-IQ4_XS.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] Qwen4-35B-A3B Uncensored MoE (AD-Q4_K_M - L4/A100)": {
            "mode": "text",
            "model_source": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            "model_file": "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] LFM3-1.7B Uncensored (Siêu nhẹ & nhanh)": {
            "mode": "text",
            "model_source": "AtomicChat/LFM3-1.7B-Uncensored-GGUF",
            "model_file": "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[AtomicChat] Ternary-Bonsai-2.5-27B Uncensored (PTQ1_0 - 1-bit)": {
            "mode": "text",
            "model_source": "AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF",
            "model_file": "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
    },
    "INSTRUCT": {
        "[HauhauCS] Gemma 4 E4B Uncensored Aggressive (Q4_K_M - Nhẹ, vừa T4)": {
            "mode": "text",
            "model_source": "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive",
            "model_file": "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[LatitudeGames] Harbinger 24B Instruct (IQ4_XS - RP/Dungeon 24B)": {
            "mode": "text",
            "model_source": "LatitudeGames/Harbinger-24B-GGUF",
            "model_file": "Harbinger-24B-IQ4_XS.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[LatitudeGames] Muse 12B Instruct (Q4_K_M - Sáng tạo, mượt trên T4)": {
            "mode": "text",
            "model_source": "LatitudeGames/Muse-12B-GGUF",
            "model_file": "Muse-12B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Roleplay] MN-12B Mag-Mell R1 (Roleplay đa thể loại)": {
            "mode": "text",
            "model_source": "bartowski/MN-12B-Mag-Mell-R1-GGUF",
            "model_file": "MN-12B-Mag-Mell-R1-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Roleplay] NemoMix Unleashed 12B (Sáng tạo & tự nhiên)": {
            "mode": "text",
            "model_source": "bartowski/NemoMix-Unleashed-12B-GGUF",
            "model_file": "NemoMix-Unleashed-12B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Roleplay] Rocinante 12B v1.1 (Viết truyện & RP sâu)": {
            "mode": "text",
            "model_source": "bartowski/Rocinante-12B-v1.1-GGUF",
            "model_file": "Rocinante-12B-v1.1-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Roleplay] Wayfarer 12B (Phiêu lưu / Dungeon RP)": {
            "mode": "text",
            "model_source": "bartowski/Wayfarer-12B-GGUF",
            "model_file": "Wayfarer-12B-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Roleplay] Llama 3 8B Stheno v3.2 (RP nhẹ & cực nhanh)": {
            "mode": "text",
            "model_source": "bartowski/L3-8B-Stheno-v3.2-GGUF",
            "model_file": "L3-8B-Stheno-v3.2-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] LLaMA2-13B Tiefighter (KoboldAI Q4_K_M - RP/Story)": {
            "mode": "text",
            "model_source": "KoboldAI/LLaMA2-13B-Tiefighter-GGUF",
            "model_file": "LLaMA2-13B-Tiefighter.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] LLaMA2-13B Psyfighter2 (KoboldAI Q4_K_M - Sáng tạo)": {
            "mode": "text",
            "model_source": "KoboldAI/LLaMA2-13B-Psyfighter2-GGUF",
            "model_file": "LLaMA2-13B-Psyfighter2.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] Mistral-7B Holodeck v1 (KoboldAI Q4_K_M - Nhẹ, nhanh)": {
            "mode": "text",
            "model_source": "KoboldAI/Mistral-7B-Holodeck-1-GGUF",
            "model_file": "mistral7b-holodeck-v1.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] Mistral-7B Erebus v3 (KoboldAI Q4_K_M - Uncensored RP)": {
            "mode": "text",
            "model_source": "KoboldAI/Mistral-7B-Erebus-v3-GGUF",
            "model_file": "mistral7b-erebus-v3.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] LLaMA2-13B Erebus v3 (KoboldAI Q4_K_M - Uncensored Story)": {
            "mode": "text",
            "model_source": "KoboldAI/LLaMA2-13B-Erebus-v3-GGUF",
            "model_file": "llama2-13b-erebus-v3.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] MythoMax L2 13B (Q4_K_M - Kinh điển KoboldCpp)": {
            "mode": "text",
            "model_source": "TheBloke/MythoMax-L2-13B-GGUF",
            "model_file": "mythomax-l2-13b.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] Fimbulvetr 11B v2 (Q4_K_M - Roleplay mượt)": {
            "mode": "text",
            "model_source": "mradermacher/Fimbulvetr-11B-v2-GGUF",
            "model_file": "Fimbulvetr-11B-v2.Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
        "[Kobold] Kunoichi DPO v2 7B (Q4_K_M - RP 7B tốc độ cao)": {
            "mode": "text",
            "model_source": "Lewdiculous/Kunoichi-DPO-v2-7B-GGUF-Imatrix",
            "model_file": "Kunoichi-DPO-v2-7B-Q4_K_M-imatrix.gguf",
            "model_family": "auto",
            "mmproj_source": "",
        },
    },
    "VISION": {
        "[Vision] Qwen3-VL 8B Instruct (Unsloth Q4_K_M + mmproj F16 - Vừa T4)": {
            "mode": "text",
            "model_source": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
            "model_file": "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "unsloth/Qwen3-VL-8B-Instruct-GGUF:mmproj-F16.gguf",
        },
        "[Vision] Qwen2.5-VL 7B Instruct (Unsloth Q4_K_M + mmproj F16 - OCR & ảnh)": {
            "mode": "text",
            "model_source": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
            "model_file": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF:mmproj-F16.gguf",
        },
        "[Vision] Gemma 3 12B IT Vision (Unsloth Q4_K_M + mmproj F16 - Tiếng Việt & Ảnh)": {
            "mode": "text",
            "model_source": "unsloth/gemma-3-12b-it-GGUF",
            "model_file": "gemma-3-12b-it-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "unsloth/gemma-3-12b-it-GGUF:mmproj-F16.gguf",
        },
        "[Vision] Gemma 3 4B IT Vision (Unsloth Q4_K_M + mmproj F16 - Siêu nhẹ)": {
            "mode": "text",
            "model_source": "unsloth/gemma-3-4b-it-GGUF",
            "model_file": "gemma-3-4b-it-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "unsloth/gemma-3-4b-it-GGUF:mmproj-F16.gguf",
        },
        "[Vision] Gemma 4 26B-A4B IT Vision (Unsloth UD-IQ4_XS + mmproj F16 - MoE Vision)": {
            "mode": "text",
            "model_source": "unsloth/gemma-4-26B-A4B-it-GGUF",
            "model_file": "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
            "model_family": "auto",
            "mmproj_source": "unsloth/gemma-4-26B-A4B-it-GGUF:mmproj-F16.gguf",
        },
        "[Vision] MiniCPM-V 2.6 (Q4_K_M + mmproj F16 - Đọc tài liệu & ảnh)": {
            "mode": "text",
            "model_source": "openbmb/MiniCPM-V-2_6-gguf",
            "model_file": "ggml-model-Q4_K_M.gguf",
            "model_family": "auto",
            "mmproj_source": "openbmb/MiniCPM-V-2_6-gguf:mmproj-model-f16.gguf",
        },
        "[AtomicChat] MiniCPM-V-4.7-35B-A3B Uncensored (VLM MoE + mmproj F16)": {
            "mode": "text",
            "model_source": "AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF",
            "model_file": "MiniCPM-V-4.7-35B-A3B-Uncensored-AD-Q4_K-IQ4_XS.gguf",
            "model_family": "auto",
            "mmproj_source": "AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF:mmproj-MiniCPM-V-4.7-35B-A3B-Uncensored-F16.gguf",
        },
    },
    "IMAGE": {
        "[Image] RealVisXL V5.0 (Ảnh chân thực Photorealistic SDXL)": {
            "mode": "image",
            "model_source": "SG161222/RealVisXL_V5.0",
            "model_file": "",
            "model_family": "sdxl",
            "mmproj_source": "",
        },
        "[Image] Animagine XL 4.0 (Anime sắc nét SDXL)": {
            "mode": "image",
            "model_source": "cagliostrolab/animagine-xl-4.0",
            "model_file": "",
            "model_family": "sdxl",
            "mmproj_source": "",
        },
        "[Image] SDXL Base 1.0 (Chuẩn tương thích đa số LoRA SDXL)": {
            "mode": "image",
            "model_source": "stabilityai/stable-diffusion-xl-base-1.0",
            "model_file": "",
            "model_family": "sdxl",
            "mmproj_source": "",
        },
        "[Image] SDXL Turbo (Tạo ảnh 1-4 bước cực nhanh)": {
            "mode": "image",
            "model_source": "stabilityai/sdxl-turbo",
            "model_file": "",
            "model_family": "sdxl",
            "mmproj_source": "",
        },
        "[Image] FLUX.1 Schnell (Siêu nhanh 4 bước, cần HF_TOKEN)": {
            "mode": "image",
            "model_source": "black-forest-labs/FLUX.1-schnell",
            "model_file": "",
            "model_family": "flux",
            "mmproj_source": "",
        },
        "[Image] FLUX.1 Dev (Chất lượng cao NF4, cần HF_TOKEN)": {
            "mode": "image",
            "model_source": "black-forest-labs/FLUX.1-dev",
            "model_file": "",
            "model_family": "flux",
            "mmproj_source": "",
        },
        "[Image] DreamShaper 8 (Nghệ thuật / Fantasy nhanh SD1.5)": {
            "mode": "image",
            "model_source": "Lykon/dreamshaper-8",
            "model_file": "",
            "model_family": "sd15",
            "mmproj_source": "",
        },
        "[Image] Stable Diffusion v1.5 (Chuẩn kinh điển SD1.5)": {
            "mode": "image",
            "model_source": "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "model_file": "",
            "model_family": "sd15",
            "mmproj_source": "",
        },
    },
}

# Backwards-compatible flattened views used by earlier callers/tests
MODEL_PRESETS: dict[str, ModelPreset] = {}
MODEL_MODS: dict[str, ModelPreset] = {}
for _t in MODEL_TYPES:
    for _k, _v in PRESETS_BY_TYPE[_t].items():
        if _k.startswith(("[AtomicChat]", "[Kobold]", "[HauhauCS]")):
            MODEL_MODS[_k] = _v
        else:
            MODEL_PRESETS[_k] = _v


def list_models_for_type(model_type: str) -> list[str]:
    """Return all preset labels belonging to one of TEXT/INSTRUCT/VISION/IMAGE."""
    return list(PRESETS_BY_TYPE.get(model_type.upper(), {}).keys())


def resolve_model_selection(
    model_type: str,
    model_name: str,
    fallback: dict[str, str],
) -> dict[str, str]:
    """Resolve preset entry for the selected type, or fallback custom values."""
    catalog = PRESETS_BY_TYPE.get(model_type.upper(), {})
    preset = catalog.get(model_name)
    if preset is not None:
        return dict(preset)
    return dict(fallback)


def resolve_preset(
    preset_name: str,
    fallback: dict[str, str],
    mod_name: str = "",
) -> dict[str, str]:
    """Backwards-compatible preset resolver across flattened catalogs."""
    mod = MODEL_MODS.get(mod_name)
    if mod is not None:
        return dict(mod)
    preset = MODEL_PRESETS.get(preset_name)
    if preset is not None:
        return dict(preset)
    return dict(fallback)
