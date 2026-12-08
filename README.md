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

## Chọn nhanh theo 4 nhóm Model (`TEXT` / `INSTRUCT` / `VISION` / `IMAGE`)
Ở **Cell 1** của [launcher.ipynb](launcher.ipynb), bạn chọn `MODEL_TYPE` (hoặc dùng ngay widget chọn 2 bước **Loại Model → Danh sách Model** hiện ra khi chạy Cell 1):
- **`TEXT` (13 model):** Qwen3 14B/8B, Gemma 4 26B-A4B IT, Gemma 3 12B IT, DeepSeek-R1 14B, Qwen2.5 Coder 14B, Llama 3.1 8B, và bộ **AtomicChat** (`Inkling-2-Mini`, `LFM2.5-24B`, `Qwen4-35B`, `LFM3-1.7B`, `Ternary-Bonsai`).
- **`INSTRUCT` (16 model Roleplay / Uncensored):** **HauhauCS** (`Gemma-4-E4B-Uncensored-Aggressive`), **LatitudeGames** (`Harbinger-24B`, `Muse-12B`), **KoboldAI** (`Tiefighter`, `Psyfighter2`, `Holodeck`, `Erebus`), `MythoMax-13B`, `Fimbulvetr-11B`, `Kunoichi-7B`, `MN-12B Mag-Mell R1`, `NemoMix-12B`, `Rocinante-12B`, `Wayfarer-12B`, `Stheno-8B`.
- **`VISION` (7 model VLM kèm sẵn `mmproj` F16):** `Qwen3-VL 8B`, `Qwen2.5-VL 7B`, `Gemma 3 12B Vision`, `Gemma 3 4B Vision`, `Gemma 4 26B-A4B Vision`, `MiniCPM-V 2.6`, `[AtomicChat] MiniCPM-V-4.7-35B-A3B`.
- **`IMAGE` (8 model):** `RealVisXL V5.0`, `Animagine XL 4.0`, `SDXL Base 1.0`, `SDXL Turbo`, `FLUX.1 Schnell`, `FLUX.1 Dev` (tự nén NF4), `DreamShaper 8`, `Stable Diffusion v1.5`.
- **Custom:** Chọn `Custom (Tự nhập bên dưới)` để điền bất kỳ repo HF hoặc link `.gguf` / `.safetensors` / Civitai nào.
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
