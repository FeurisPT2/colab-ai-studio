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
    "[Text] Gemma 4 26B-A4B IT (Unsloth UD-Q4_K_M - MoE đa năng)": {
        "mode": "text",
        "model_source": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "model_file": "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        "model_family": "auto",
    },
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
    "[Roleplay] Harbinger 24B Instruct (LatitudeGames IQ4_XS - RP/Dungeon 24B)": {
        "mode": "text",
        "model_source": "LatitudeGames/Harbinger-24B-GGUF",
        "model_file": "Harbinger-24B-IQ4_XS.gguf",
        "model_family": "auto",
    },
    "[Roleplay] Muse 12B Instruct (LatitudeGames Q4_K_M - Sáng tạo, mượt trên T4)": {
        "mode": "text",
        "model_source": "LatitudeGames/Muse-12B-GGUF",
        "model_file": "Muse-12B-Q4_K_M.gguf",
        "model_family": "auto",
    },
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


def resolve_preset(
    preset_name: str,
    fallback: dict[str, str],
    mod_name: str = "",
) -> dict[str, str]:
    """Return MODEL_MOD if chosen, else MODEL_PRESET, else fallback custom values."""
    mod = MODEL_MODS.get(mod_name)
    if mod is not None:
        return dict(mod)
    preset = MODEL_PRESETS.get(preset_name)
    if preset is not None:
        return dict(preset)
    return dict(fallback)


NO_MOD_LABEL = "None (Dùng MODEL_PRESET bên trên)"

MODEL_MODS: dict[str, ModelPreset] = {
    # --- HauhauCS / Uncensored Gemma 4 ---
    "[HauhauCS] Gemma 4 E4B Uncensored Aggressive (Q4_K_M - Nhẹ, vừa T4)": {
        "mode": "text",
        "model_source": "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive",
        "model_file": "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        "model_family": "auto",
    },
    # --- AtomicChat (Uncensored, AD dynamic quant, MoE, VLM) ---
    "[AtomicChat] Inkling-2-Mini Uncensored (AD-IQ4_XS - Nhanh, vừa T4)": {
        "mode": "text",
        "model_source": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        "model_file": "Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] Inkling-2-Mini (Q4_K_M - Đa năng)": {
        "mode": "text",
        "model_source": "AtomicChat/Inkling-2-Mini-GGUF",
        "model_file": "Inkling-2-Mini-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] LFM2.5-24B-A2B Uncensored MoE (AD-IQ4_XS - MoE gọn)": {
        "mode": "text",
        "model_source": "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF",
        "model_file": "LFM2.5-24B-A2B-Uncensored-AD-IQ4_XS.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] Qwen4-35B-A3B Uncensored MoE (AD-Q4_K_M - L4/A100)": {
        "mode": "text",
        "model_source": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "model_file": "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] MiniCPM-V-4.7-35B-A3B Uncensored (VLM MoE)": {
        "mode": "text",
        "model_source": "AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF",
        "model_file": "MiniCPM-V-4.7-35B-A3B-Uncensored-AD-Q4_K-IQ4_XS.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] LFM3-1.7B Uncensored (Siêu nhẹ & nhanh)": {
        "mode": "text",
        "model_source": "AtomicChat/LFM3-1.7B-Uncensored-GGUF",
        "model_file": "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[AtomicChat] Ternary-Bonsai-2.5-27B Uncensored (PTQ1_0 - 1-bit)": {
        "mode": "text",
        "model_source": "AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF",
        "model_file": "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf",
        "model_family": "auto",
    },
    # --- Kobold / KoboldAI (Roleplay, Fiction, Uncensored) ---
    "[Kobold] LLaMA2-13B Tiefighter (KoboldAI Q4_K_M - RP/Story)": {
        "mode": "text",
        "model_source": "KoboldAI/LLaMA2-13B-Tiefighter-GGUF",
        "model_file": "LLaMA2-13B-Tiefighter.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] LLaMA2-13B Psyfighter2 (KoboldAI Q4_K_M - Sáng tạo)": {
        "mode": "text",
        "model_source": "KoboldAI/LLaMA2-13B-Psyfighter2-GGUF",
        "model_file": "LLaMA2-13B-Psyfighter2.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] Mistral-7B Holodeck v1 (KoboldAI Q4_K_M - Nhẹ, nhanh)": {
        "mode": "text",
        "model_source": "KoboldAI/Mistral-7B-Holodeck-1-GGUF",
        "model_file": "mistral7b-holodeck-v1.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] Mistral-7B Erebus v3 (KoboldAI Q4_K_M - Uncensored RP)": {
        "mode": "text",
        "model_source": "KoboldAI/Mistral-7B-Erebus-v3-GGUF",
        "model_file": "mistral7b-erebus-v3.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] LLaMA2-13B Erebus v3 (KoboldAI Q4_K_M - Uncensored Story)": {
        "mode": "text",
        "model_source": "KoboldAI/LLaMA2-13B-Erebus-v3-GGUF",
        "model_file": "llama2-13b-erebus-v3.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] MythoMax L2 13B (Q4_K_M - Kinh điển KoboldCpp)": {
        "mode": "text",
        "model_source": "TheBloke/MythoMax-L2-13B-GGUF",
        "model_file": "mythomax-l2-13b.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] Fimbulvetr 11B v2 (Q4_K_M - Roleplay mượt)": {
        "mode": "text",
        "model_source": "mradermacher/Fimbulvetr-11B-v2-GGUF",
        "model_file": "Fimbulvetr-11B-v2.Q4_K_M.gguf",
        "model_family": "auto",
    },
    "[Kobold] Kunoichi DPO v2 7B (Q4_K_M - RP 7B tốc độ cao)": {
        "mode": "text",
        "model_source": "Lewdiculous/Kunoichi-DPO-v2-7B-GGUF-Imatrix",
        "model_file": "Kunoichi-DPO-v2-7B-Q4_K_M-imatrix.gguf",
        "model_family": "auto",
    },
}
