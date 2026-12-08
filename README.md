# Colab AI Studio (`colab-ai-studio`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeurisPT2/colab-ai-studio/blob/main/launcher.ipynb)

Notebook triển khai AI cá nhân trên Google Colab (T4/L4/A100), Kaggle, Lightning.ai, RunPod hoặc Linux CUDA local với **WebUI Darkroom Instrument** và **FastAPI Gateway chuẩn OpenAI**.

## Tính năng chính
- **Chế độ đơn tối ưu VRAM (`MODE="text"` hoặc `"image"`):** Chỉ cài thư viện và nạp đúng 1 loại model mỗi phiên.
- **Chế độ Text LLM (gắn thẳng Unsloth Studio):**
  - Chạy `llama-server` (`llama.cpp` CUDA) hỗ trợ mọi model GGUF, GGUF LoRA (`--lora-scaled`), VLM `mmproj`, KV cache `q8_0`, `--jinja --reasoning-format auto`.
  - Mở đầy đủ `/v1/models`, `/v1/chat/completions` (SSE streaming giữ nguyên `usage`), `/v1/responses`, `/v1/completions`, `/v1/embeddings` kèm CORS + Private Network Access.
- **Chế độ Tạo ảnh (SD 1.5 / SDXL / Flux NF4 + Multi-LoRA):**
  - Tự động lượng tử hóa 4-bit NF4 cho Flux Transformer + T5-XXL và CPU offload để vừa VRAM 15GB / RAM 12.7GB trên Colab Free T4.
  - Chia sẻ weights cho **Txt2Img**, **Img2Img**, **Inpaint** (vẽ mask trực tiếp trên canvas).
  - Chỉnh trọng số từng LoRA ngay trên WebUI; hỗ trợ hàng đợi GPU, hủy giữa chừng, nhúng metadata PNG, và OpenAI `/v1/images/generations` (kèm link `/media/...` ký HMAC-SHA256).

## Danh sách Preset & Model MOD chọn sẵn trong Notebook
- **Model MOD (`MODEL_MOD` — ghi đè `MODEL_PRESET` khi chọn):**
  - **HauhauCS:** `Gemma 4 E4B Uncensored Aggressive` (`HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive`)
  - **AtomicChat (7):** `Inkling-2-Mini Uncensored`, `Inkling-2-Mini`, `LFM2.5-24B-A2B Uncensored MoE`, `Qwen4-35B-A3B Uncensored MoE`, `MiniCPM-V-4.7-35B-A3B Uncensored`, `LFM3-1.7B Uncensored`, `Ternary-Bonsai-2.5-27B Uncensored`
  - **Kobold / KoboldAI (8):** `LLaMA2-13B Tiefighter`, `LLaMA2-13B Psyfighter2`, `Mistral-7B Holodeck v1`, `Mistral-7B Erebus v3`, `LLaMA2-13B Erebus v3`, `MythoMax L2 13B`, `Fimbulvetr 11B v2`, `Kunoichi DPO v2 7B`
- **Text Gen (`MODEL_PRESET` — GGUF Q4_K_M):** `Gemma 4 26B-A4B IT`, `Qwen3 14B`, `Qwen3 8B`, `Gemma 3 12B IT`, `DeepSeek-R1 Distill Qwen 14B`, `Qwen2.5 Coder 14B`, `Llama 3.1 8B Instruct`
- **Roleplay (`MODEL_PRESET` — GGUF):** `Harbinger 24B Instruct` (`IQ4_XS`), `Muse 12B Instruct` (`Q4_K_M`), `MN-12B Mag-Mell R1`, `NemoMix Unleashed 12B`, `Rocinante 12B v1.1`, `Wayfarer 12B`, `Llama 3 8B Stheno v3.2`
- **Tạo ảnh (`MODEL_PRESET` — Flux / SDXL / SD1.5):** `FLUX.1 Schnell`, `FLUX.1 Dev` (NF4), `RealVisXL V5.0`, `Animagine XL 4.0`, `SDXL Base 1.0`, `SDXL Turbo`, `DreamShaper 8`, `Stable Diffusion v1.5`
- **Custom:** Chọn `Custom (Tự nhập bên dưới)` ở `MODEL_PRESET` và `None` ở `MODEL_MOD` để tự nhập bất kỳ repo HF hoặc link `.gguf` / `.safetensors` / Civitai nào.
- **OpenAI API & OpenAPI Docs:** Cell 4 xuất sẵn cả `Base URL (/v1)` cho Unsloth/OpenAI client lẫn trang tài liệu tương tác `OpenAPI Swagger Docs (/docs)`.

## Cách sử dụng trên Google Colab / Cloud GPU
1. Đưa repo này lên GitHub (hoặc mở trực tiếp trong workspace).
2. Mở [launcher.ipynb](launcher.ipynb), điền thông số ở **Cell 1** (`MODE`, `MODEL_SOURCE`, `LORAS`, `REPO_URL` nếu clone từ GitHub).
3. Nếu cần tải model gated (Llama, Flux.1-dev) hoặc Civitai, lưu `HF_TOKEN` / `CIVITAI_API_KEY` vào **Colab Secrets** (hoặc biến môi trường) — không dán trực tiếp vào code.
4. Chạy lần lượt 4 cell; Cell 4 sẽ in ra:
   - **WebUI URL** (có `#key=...` để tự mở khóa trình duyệt mà không gửi key qua log HTTP).
   - **Unsloth Base URL (`/v1`)** và **API Key** để dán vào *Unsloth → Settings → Connections*.

## Chạy kiểm thử trên máy local (không cần GPU)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-common.txt
.venv/Scripts/pytest.exe -v
```
