# Tài liệu Thiết kế: Cloud AI Studio Notebook & Gateway (`NOTebok`)

**Ngày tạo:** 2026-12-08  
**Phiên bản:** 1.0 (Chờ duyệt trước khi lập kế hoạch triển khai)  
**Đối tượng sử dụng:** Cá nhân (tự vận hành, dễ tùy biến API và WebUI)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Dự án xây dựng một bộ **notebook khởi chạy + FastAPI gateway + WebUI tự viết** chạy trên Google Colab (gói miễn phí T4 15GB VRAM hoặc trả phí L4/A100) và các nền tảng notebook/GPU cloud tương tự (Kaggle, Lightning.ai, RunPod, hoặc Linux CUDA local).

Lý do tự xây thay vì dùng các notebook có sẵn (như KoboldCpp Colab):
- Giao diện WebUI mặc định của KoboldCpp cũ và khó tùy biến theo gu sử dụng cá nhân.
- Cần chủ động kiểm soát hoàn toàn lớp API theo chuẩn **OpenAI-compatible** để gắn mượt vào **Unsloth Studio (`Settings → Connections`)** qua `Base URL` + `API Key`.
- Chỉ kích hoạt **1 chế độ duy nhất mỗi phiên** (**Text LLM** *hoặc* **Tạo ảnh**), cấu hình model và LoRA **1 lần ở cell notebook** rồi bấm chạy — tránh cài thừa thư viện và tránh xung đột VRAM trên GPU 15GB.

---

## 2. Mục tiêu, Ngoài phạm vi & Phản mục tiêu

### Mục tiêu (Goals)
1. **Đa nền tảng & khởi chạy nhanh:** Cấu trúc `launcher.ipynb` mỏng + thư mục code Python/Web `app/`. Tự nhận diện môi trường (`colab`, `kaggle`, `lightning`, `runpod`, `local`), chỉ cài gói theo đúng chế độ đã chọn (`text` không cài `diffusers/torch`; `image` không tải/build `llama.cpp`).
2. **Chế độ Text LLM đầy đủ tính năng:**
   - Lõi `llama-server` (`llama.cpp` CUDA) hỗ trợ mọi model **GGUF** (từ Hugging Face hoặc direct URL), **GGUF LoRA adapter** kèm trọng số, tùy chọn **VLM (`mmproj`)** cho model đa phương thức, Flash Attention và lượng tử hóa KV cache (`q8_0`).
   - API chuẩn OpenAI hoàn chỉnh phía sau FastAPI Gateway: `/v1/models`, `/v1/chat/completions` (SSE streaming chuẩn với `stream_options.include_usage`, tool calling, reasoning/thinking pass-through, vision `image_url`), `/v1/completions`, `/v1/embeddings` (khi bật).
   - Xác thực Bearer `API_KEY` + cấu hình CORS đầy đủ để gắn trực tiếp vào Unsloth Studio.
3. **Chế độ Tạo ảnh đầy đủ tính năng:**
   - Lõi `diffusers` hỗ trợ đa dòng model: **SD 1.5**, **SDXL** (Base / Turbo / Lightning / single-file `.safetensors`), và **Flux** (`FLUX.1-dev` / `FLUX.1-schnell` tự động nén 4-bit NF4 + CPU offload để vừa VRAM 15GB T4).
   - Hỗ trợ đầy đủ 3 luồng: **Txt2Img**, **Img2Img**, và **Inpainting** (vẽ mask trực tiếp trên canvas).
   - Hỗ trợ **nhiều LoRA cùng lúc** từ Hugging Face, Civitai hoặc URL/path trực tiếp, cho phép chỉnh trọng số từng LoRA trực tiếp trên WebUI khi sinh ảnh.
   - Đầy đủ tham số (sampler/scheduler, steps, CFG scale, resolution, seed, batch count, strength, mask blur/feather), nhúng metadata PNG (prompt, negative prompt, seed, model, LoRA), hàng đợi GPU bất đồng bộ (1 job/lần + hủy giữa chừng), mở cả chuẩn OpenAI `/v1/images/generations` lẫn endpoint studio `/api/image/*`.
4. **WebUI "Darkroom Instrument" hiện đại, dễ sửa:**
   - Static HTML/CSS/JS thuần được phục vụ thẳng bởi FastAPI (không cần bước build Node/npm trong Colab).
   - Tuân thủ tiêu chuẩn thẩm mỹ của `frontend-design` và `design-taste-frontend` (bản thiết kế studio tối giản giàu độ chính xác kỹ thuật: icon SVG nét mảnh đồng nhất, mép căn đều, micro-interaction tĩnh tại khi hover/press, nhãn tiếng Việt rõ hành động kiểu động từ + đối tượng, kiểm thử hiển thị trên trình duyệt headless ở `1440×900` và `390×844` — giữ bố cục workbench toàn màn hình thay vì biến thành landing page tiếp thị) và đạt **0 lỗi trên `impeccable detect`**.
5. **Tiện ích vận hành & bảo mật:**
   - Tùy chọn cache model/LoRA vào Google Drive trên Colab để tránh tải lại nhiều GB khi reset runtime.
   - Đọc `HF_TOKEN` và `CIVITAI_API_KEY` từ Secrets của nền tảng (Colab `userdata`, Kaggle Secrets, biến môi trường) — tuyệt đối không in token ra stdout, log hoặc trả về API/UI.
   - Hỗ trợ **Cloudflare Quick Tunnel (`cloudflared`)** mặc định (không cần tài khoản, hỗ trợ SSE streaming không bị buffer), **Ngrok** dự phòng, hoặc chế độ **local/proxy** (khi dùng Lightning/RunPod/máy cá nhân).

### Ngoài phạm vi (Non-Goals)
- Chạy đồng thời cả LLM Text và Image Generation trong VRAM cùng lúc.
- Đổi base model động trực tiếp trên WebUI (base model và danh sách LoRA được chọn 1 lần ở cell cấu hình notebook).
- Hệ thống đa người dùng, phân quyền phức tạp, hoặc cơ sở dữ liệu lưu lịch sử vĩnh viễn phía server.
- Fine-tuning / huấn luyện model (LoRA/QLoRA training) ngay bên trong notebook này.
- Trình dựng đồ thị node kiểu ComfyUI.

### Phản mục tiêu (Anti-Goals)
- Unsloth Studio kết nối thất bại do sai định dạng `/v1/models`, mất `usage` cuối luồng SSE, bị nghẽn buffering hoặc lỗi CORS/Authorization.
- Tràn VRAM (OOM) trên Colab T4 15GB khi chạy GGUF Q4 chuẩn hoặc SDXL / Flux NF4 + LoRA.
- Khởi động chậm do cài thư viện không dùng tới.
- Giao diện chật chội, lòe loẹt hoặc khó đọc trên màn hình laptop lẫn điện thoại.
- Lộ API Key, `HF_TOKEN` hay `CIVITAI_API_KEY` trong log notebook, URL query string hoặc response HTTP.

---

## 3. Ràng buộc kỹ thuật (Constraints)

- **Phần cứng mặc định:** Google Colab Free T4 (15GB VRAM, ~12.7GB system RAM), ổ đĩa tạm thời (~70–100GB trống). Code phải đặt guard tránh tràn RAM hệ thống (ví dụ `low_cpu_mem_usage=True`, giải phóng tensor tạm) và vừa 15GB VRAM.
- **Tương thích đa nền tảng notebook:** Các nền tảng ngoài Colab (Kaggle, Lightning, RunPod, JupyterLab) không hiểu widget `#@param` của Colab, nên Cell 1 phải là **mã Python hợp lệ** dùng cú pháp comment `#@param` chuẩn Colab — chạy bình thường trên mọi nền tảng.
- **Một URL HTTPS công khai duy nhất:** Cổng tunnel trỏ vào FastAPI Gateway để phục vụ đồng thời WebUI (`/`), API OpenAI (`/v1/*`) và API nội bộ (`/api/*`), tránh tách 2 tunnel gây lỗi mixed-content hoặc lệch URL.
- **Không phụ thuộc Node build trên cloud runtime:** Mọi tài nguyên frontend nằm sẵn trong `app/web/` và chạy trực tiếp trên trình duyệt hiện đại.
- **Kiểm thử không cần GPU:** Toàn bộ test unit và tích hợp FastAPI (`pytest`) phải chạy được trên máy phát triển bình thường (Windows/Linux không GPU) thông qua lớp engine trừu tượng và mock engine.

---

## 4. Các hướng tiếp cận đã cân nhắc (Approaches)

| Hướng | Mô tả | Đánh đổi | Trạng thái |
|---|---|---|---|
| **Hướng 1: FastAPI Gateway thống nhất + WebUI tự viết (`Darkroom Instrument`) + Notebook mỏng** | 1 server FastAPI bọc `llama-server` (Text) hoặc `diffusers` (Ảnh), phục vụ 1 SPA HTML/CSS/JS thuần qua 1 tunnel duy nhất. | Chủ động 100% thẩm mỹ WebUI và chuẩn OpenAI API cho Unsloth; dễ bảo trì vì code nằm trong `.py`/`.html`/`.js`; cần test kỹ SSE streaming và queue ảnh. | **Đã chọn** |
| **Hướng 2: FastAPI API + Gradio WebUI** | Dùng cùng lõi backend nhưng dựng UI bằng Gradio gắn vào FastAPI (`gr.mount_gradio_app`). | Dựng nhanh bằng Python nhưng giao diện mang dáng Gradio cứng, khó đạt độ tinh chỉnh của Darkroom Instrument. | Đã loại |
| **Hướng 3: Điều phối sẵn `llama-server` UI + `ComfyUI`** | Mở UI gốc của `llama.cpp` cho Text và ComfyUI cho Ảnh. | 2 giao diện hoàn toàn tách biệt, ComfyUI nặng và phức tạp với nhu cầu tạo ảnh nhanh theo form, thiếu `/v1/images/generations` đồng nhất. | Đã loại |

---

## 5. Kiến trúc chi tiết & Thiết kế đã chốt

### 5.1. Cấu trúc thư mục dự án
```text
NOTebok/
├── launcher.ipynb                # Notebook mỏng đa nền tảng (4 cells)
├── requirements-common.txt       # fastapi, uvicorn, httpx, pydantic, huggingface_hub, pillow...
├── requirements-text.txt         # (nếu cần gói phụ trợ nhẹ cho text/tunnel)
├── requirements-image.txt        # diffusers, transformers, accelerate, peft, bitsandbytes, safetensors...
├── app/
│   ├── __init__.py
│   ├── main.py                   # FastAPI app, lifespan, auth middleware, CORS, routing, static UI
│   ├── config.py                 # RuntimeConfig (Pydantic), đọc env/JSON config, quản lý secret an toàn
│   ├── platform_utils.py         # Nhận diện Colab/Kaggle/Lightning/RunPod/Local, Drive cache, tải HF/URL/Civitai
│   ├── tunnel.py                 # Quản lý tiến trình cloudflared / ngrok, parse public HTTPS URL
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── base.py               # Interface chung (health, stats, shutdown)
│   │   ├── text_engine.py        # Quản lý tiến trình llama-server CUDA + proxy SSE OpenAI-compatible
│   │   └── image_engine.py       # Diffusers engine (SD1.5/SDXL/Flux NF4, Txt2Img/Img2Img/Inpaint, Multi-LoRA, Job Queue)
│   └── web/
│       ├── index.html            # SPA Darkroom Instrument (chỉ render đúng giao diện của MODE hiện tại)
│       ├── styles.css            # Token màu, typography, bố cục responsive (1440px → 390px)
│       └── app.js                # Client state, auth hash unlock, SSE chat/markdown, Inpaint Canvas, LoRA sliders
└── tests/
    ├── test_config_and_auth.py
    ├── test_text_gateway.py
    ├── test_image_gateway.py
    └── test_webui_smoke.py
```

---

### 5.2. Luồng vận hành trên Notebook (`launcher.ipynb`)

Notebook chỉ gồm **4 cell cố định**, mỗi cell làm đúng 1 nhiệm vụ:

1. **Cell 1 — Cấu hình phiên chạy (chỉ chỉnh 1 lần):**
   - `MODE`: `"text"` hoặc `"image"`
   - `MODEL_SOURCE`: Repo ID trên Hugging Face (vd: `Qwen/Qwen2.5-14B-Instruct-GGUF` hoặc `black-forest-labs/FLUX.1-dev`) hoặc URL trực tiếp tới `.gguf` / `.safetensors` / Civitai model download URL.
   - `MODEL_FILE`: Tên file cụ thể (bắt buộc nếu là repo GGUF có nhiều bản quant, ví dụ `*Q4_K_M.gguf`; để trống nếu là diffusers repo hoặc direct URL).
   - `MODEL_FAMILY`: `"auto"` | `"sd15"` | `"sdxl"` | `"flux"` (dành cho `MODE="image"`, `"auto"` tự suy đoán từ config/tên file/kích thước).
   - `MMPROJ_SOURCE`: Nguồn file `mmproj` (tùy chọn cho VLM ở `MODE="text"`).
   - `LORAS`: Chuỗi danh sách ngăn cách bằng dấu phẩy dạng `source@weight` hoặc `repo_id:filename@weight` (hỗ trợ nhiều LoRA, mặc định trọng số `1.0` hoặc `0.8`).
   - Tham số Text: `CTX_SIZE` (mặc định `8192`), `N_GPU_LAYERS` (`-1` tự động offload tối đa), `FLASH_ATTN` (`True`), `KV_CACHE_TYPE` (`"q8_0"`), `ENABLE_EMBEDDINGS` (`False`).
   - Tham số Ảnh: `QUANTIZATION` (`"auto"` — tự bật NF4 4-bit cho Flux trên GPU <= 20GB VRAM; `"none"` / `"nf4"`), `CPU_OFFLOAD` (`"auto"`).
   - Hạ tầng: `TUNNEL_PROVIDER` (`"cloudflared"` | `"ngrok"` | `"none"`), `API_KEY` (để trống = tự sinh ngẫu nhiên `sk-colab-...`), `USE_GDRIVE_CACHE` (`True`/`False` trên Colab), `REPO_URL` (link Git repo của bạn để clone/pull trên Colab, hoặc bỏ qua nếu chạy trực tiếp trong workspace local).

2. **Cell 2 — Chuẩn bị môi trường & cài đặt theo chế độ:**
   - Chạy `platform_utils` nhận diện nền tảng. Nếu chạy trên Colab/Kaggle và chưa có thư mục `app/`, tự `git clone` (hoặc `git pull`) từ `REPO_URL`.
   - Nếu `USE_GDRIVE_CACHE=True` trên Colab: mount Google Drive vào `/content/drive` và trỏ thư mục cache về `/content/drive/MyDrive/CloudAIStudioCache`.
   - Cài đặt có chọn lọc:
     - Luôn cài `requirements-common.txt`.
     - Nếu `MODE == "text"`: cài `requirements-text.txt` và tải sẵn binary `llama-server` bản CUDA phù hợp (fallback sang `llama-cpp-python`/build từ source chỉ khi không có prebuilt khớp kiến trúc GPU — **Quyết định đề xuất của người thiết kế** để khởi động dưới 1–2 phút thay vì chờ compile C++ 15 phút trên Colab).
     - Nếu `MODE == "image"`: cài `requirements-image.txt`.

3. **Cell 3 — Nạp Secret & Tải Model / LoRA vào Cache:**
   - Tự động đọc `HF_TOKEN`, `CIVITAI_API_KEY`, `NGROK_AUTHTOKEN` từ `google.colab.userdata` (nếu trên Colab), `kaggle_secrets` (nếu trên Kaggle), hoặc `os.environ` — không ghi token ra file config JSON trên đĩa và không `print()` ra cell output.
   - Tải trước `MODEL_SOURCE`, `MMPROJ_SOURCE` (nếu có) và toàn bộ `LORAS` về thư mục cache với thanh tiến trình; ghi metadata đường dẫn local đã giải quyết vào `/tmp/cloud_ai_runtime.json` (không chứa secret).

4. **Cell 4 — Khởi động Server & Xuất Link Kết Nối:**
   - Bật `uvicorn app.main:app --host 127.0.0.1 --port 8000` ở tiến trình nền, chờ `/health` báo sẵn sàng (model đã nạp xong vào VRAM).
   - Khởi chạy tunnel (`cloudflared tunnel --url http://127.0.0.1:8000` hoặc `ngrok`) và lấy Public HTTPS URL.
   - In ra 3 thông tin sạch sẽ:
     - **WebUI URL (tự mở khóa):** `https://<domain>.trycloudflare.com/#key=<API_KEY>` (dùng URL fragment `#key=...` để trình duyệt mở khóa tự động trên client mà **không gửi key trong HTTP URL/log tunnel**).
     - **Unsloth Base URL:** `https://<domain>.trycloudflare.com/v1`
     - **API Key:** `<API_KEY>` (kèm hướng dẫn dán 2 dòng vào *Unsloth → Settings → Connections*).

---

### 5.3. Thiết kế API Gateway & Bảo mật (`app/main.py`)

#### Cơ chế xác thực & CORS
- **CORS:** Cho phép `allow_origins=["*"]`, `allow_credentials=False` (vì xác thực qua header `Authorization: Bearer`, không dùng cookie — tránh xung đột CORS với wildcard origin), `allow_methods=["GET", "POST", "DELETE", "OPTIONS"]`, `allow_headers=["Authorization", "Content-Type", "X-Requested-With"]`, kèm middleware tự phản hồi `Access-Control-Allow-Private-Network: true` khi nhận header `Access-Control-Request-Private-Network: true` (hỗ trợ trình duyệt local kết nối tới tunnel/local port). *(Quyết định đề xuất của người thiết kế)*
- **Bảo vệ toàn bộ `/v1/*` và `/api/*`:** Yêu cầu header `Authorization: Bearer <API_KEY>` (so sánh constant-time bằng `secrets.compare_digest`). Riêng `/`, `/assets/*` (tài nguyên SPA), `/health` (chỉ trả `{status, mode, model_ready}` tối thiểu) và đường dẫn ảnh ký HMAC `/media/*` (cho `response_format: "url"` bên dưới) không yêu cầu Bearer header. *(Quyết định đề xuất của người thiết kế)*
- **Cách WebUI tự mở khóa an toàn:**
  1. Khi người dùng mở link `https://<domain>/#key=<API_KEY>` từ Cell 4, JS phía client đọc `window.location.hash`, lưu key vào `localStorage` của origin đó và xóa ngay `#key=...` khỏi thanh địa chỉ bằng `history.replaceState`.
  2. Nếu người dùng mở thẳng `https://<domain>/` không có hash và chưa lưu key, WebUI hiển thị hộp thoại nhập `API_KEY` gọn gàng trước khi gọi `/api/bootstrap`.
  3. Toàn bộ API từ WebUI đều gắn `Authorization: Bearer <API_KEY>`.

#### Bảng Endpoint chính

| Method & Path | Chế độ | Mô tả |
|---|---|---|
| `GET /` & `/assets/*` | Chung | Phục vụ WebUI Darkroom Instrument |
| `GET /health` | Chung | Trả `{status, mode, model_ready}` tối thiểu (cho probe khởi động) |
| `GET /api/bootstrap` | Chung (Auth) | Trả cấu hình runtime công khai (mode, tên model, danh sách LoRA đang nạp, tính năng hỗ trợ như `vision`, `inpaint`, `img2img`), thông tin GPU/VRAM và mẫu kết nối Unsloth |
| `GET /api/system/stats` | Chung (Auth) | Trả VRAM đã dùng / tổng (MB), tên GPU, tốc độ sinh gần nhất (`tok/s` hoặc `s/image`) |
| `GET /v1/models` & `GET /v1/models/{model_id}` | Chung (Auth) | Trả danh sách / chi tiết model theo đúng schema OpenAI `{"object": "list", "data": [...]}` (nút **Load Models** của Unsloth gọi `/v1/models` đầu tiên) |
| `POST /v1/chat/completions` | Text (Auth) | Proxy thẳng tới `llama-server` với `httpx.AsyncClient`; hỗ trợ SSE streaming (`X-Accel-Buffering: no`, giữ nguyên chunk `usage` cuối luồng), tool calling, `reasoning_content` / `<think>` pass-through, multimodal `image_url` |
| `POST /v1/responses` | Text (Auth) | Proxy thẳng tới endpoint `/v1/responses` của `llama-server` (tương thích Responses API của OpenAI / agent client đời mới) *(Quyết định đề xuất)* |
| `POST /v1/completions` | Text (Auth) | Tương thích OpenAI legacy completions |
| `POST /v1/embeddings` | Text (Auth) | Mở khi `ENABLE_EMBEDDINGS=True` |
| `POST /v1/images/generations` | Image (Auth) | Chuẩn OpenAI Images API (`prompt`, `n`, `size`, `response_format: "url" \| "b64_json"`). Khi `response_format="url"` (mặc định chuẩn OpenAI), trả về URL có chữ ký HMAC-SHA256 kèm hạn dùng (`/media/{job_id}/{idx}.png?exp=...&sig=...`, lấy scheme/host từ `X-Forwarded-Proto` và `Host` của tunnel) để client OpenAI tải được qua `GET` mà không mở lộ thư viện ảnh *(Quyết định đề xuất)* |
| `GET /media/{job_id}/{idx}.png` | Image (Signed) | Phục vụ ảnh đã ký HMAC-SHA256 hợp lệ và còn hạn (`403` nếu sai chữ ký hoặc hết hạn) |
| `POST /api/image/jobs` | Image (Auth) | Tạo job sinh ảnh đầy đủ (`task: txt2img \| img2img \| inpaint`, `prompt`, `negative_prompt`, `loras: [{name, scale}]`, `sampler`, `steps`, `cfg_scale`, `width`, `height`, `seed`, `batch_size`, `init_image_b64`, `mask_image_b64`, `strength`) → trả `job_id` |
| `GET /api/image/jobs/{job_id}` | Image (Auth) | Lấy tiến độ từng bước (`step / total_steps`), trạng thái (`queued \| running \| done \| cancelled \| error`), kết quả ảnh + metadata + seed |
| `POST /api/image/jobs/{job_id}/cancel` | Image (Auth) | Hủy job đang chạy ở bước denoising kế tiếp |
| `GET /api/image/gallery` & `DELETE /api/image/gallery/{id}` | Image (Auth) | Liệt kê / xóa ảnh đã sinh trong phiên (lưu tạm trong phiên, giới hạn tối đa theo dung lượng) |

---

### 5.4. Chi tiết Engine

#### A. Text Engine (`app/engines/text_engine.py`)
- Quản lý tiến trình con `llama-server` trên cổng nội bộ `127.0.0.1:8081`:
  - Truyền `--model`, `--ctx-size`, `--n-gpu-layers`, `--jinja`, `--reasoning-format auto` (tự động tách khối suy luận vào `reasoning_content` chuẩn cho Unsloth Studio, đồng thời WebUI đọc cả `reasoning_content` lẫn fallback thẻ `<think>...</think>` nếu model trả inline — **Quyết định đề xuất**), `--flash-attn` (nếu bật), `--cache-type-k`/`--cache-type-v` (mặc định `q8_0` để tiết kiệm VRAM cho context dài), `--lora` / `--lora-scaled` (nếu có GGUF LoRA), `--mmproj` (nếu có VLM), `--embeddings` (nếu bật), `--alias` theo tên model sạch để hiện đẹp trong Unsloth.
  - Theo dõi log tiến trình và poll `http://127.0.0.1:8081/health` tới khi sẵn sàng; dọn dẹp tiến trình (`SIGTERM` → `SIGKILL`) khi server FastAPI tắt.
- **Chuẩn hóa phản hồi cho Unsloth:**
  - Nếu client gửi `model: "default"` hoặc bất kỳ tên nào khi server chỉ phục vụ 1 model, gateway tự ánh xạ về model đang chạy (hoặc alias khai báo ở `/v1/models`) để tránh lỗi `404 model not found` từ các client OpenAI như Unsloth.
  - Streaming SSE truyền từng dòng `data: ...` ngay lập tức không đệm, gắn header `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`.
  - Chuyển đổi lỗi backend sang đúng JSON OpenAI error envelope `{"error": {"message": ..., "type": ..., "code": ...}}`.

#### B. Image Engine (`app/engines/image_engine.py`)
- **Nhận diện & nạp đa dòng model (`sd15`, `sdxl`, `flux`):**
  - Hỗ trợ cả **Hugging Face Diffusers repo** lẫn **file `.safetensors` đơn lẻ** (`from_single_file`).
  - **Hỗ trợ checkpoint Flux `.safetensors` đơn lẻ (Civitai/URL):** Do file `.safetensors` đơn lẻ của Flux thường chỉ chứa transformer và thiếu CLIP-L / T5-XXL / VAE, hệ thống cho phép khai báo tùy chọn `FLUX_COMPONENTS_REPO` (mặc định fallback sang repo công khai không gated `black-forest-labs/FLUX.1-schnell` hoặc bộ encoder tương ứng khi nạp single-file transformer, hoặc báo lỗi hướng dẫn rõ nếu thiếu quyền tải repo gated). *(Quyết định đề xuất)*
  - **Tối ưu VRAM & System RAM bắt buộc cho Colab Free (T4 15GB VRAM / ~12.7GB System RAM, kiến trúc `sm_75`):**
    - SD 1.5 / SDXL: nạp `torch.float16` (SDXL ưu tiên VAE `madebyollin/sdxl-vae-fp16-fix` hoặc ép `vae.to(float32)` nếu cần tránh NaN ảnh đen), bật `enable_vae_slicing()` và `enable_attention_slicing()` / SDPA; bật `enable_model_cpu_offload()` khi VRAM < 16GB hoặc khi user bật.
    - **Flux (`FLUX.1-dev` / `FLUX.1-schnell`)**: trên GPU <= 20GB VRAM hoặc máy <= 16GB RAM, `QUANTIZATION="auto"` tự động lượng tử hóa **4-bit NF4 (`bitsandbytes` `BitsAndBytesConfig`) cho cả `FluxTransformer2DModel` lẫn `T5EncoderModel`** (với `low_cpu_mem_usage=True`, compute dtype `torch.float16` trên `sm_75` và `torch.bfloat16` trên `sm_80+`, kết hợp `enable_model_cpu_offload()` / `enable_sequential_cpu_offload()` khi cần) để tránh tràn 12.7GB system RAM lúc nạp T5-XXL (~9.5GB nếu không nén). *(Quyết định đề xuất)*
- **Chia sẻ pipeline `Txt2Img` / `Img2Img` / `Inpaint` không nhân đôi VRAM:**
  - Chỉ giữ 1 bộ weights duy nhất trong bộ nhớ, chuyển đổi linh hoạt qua `AutoPipelineForImage2Image.from_pipe(base_pipe)` và `AutoPipelineForInpainting.from_pipe(base_pipe)`.
- **Đa LoRA & trọng số động:**
  - Nạp toàn bộ danh sách `LORAS` lúc khởi động bằng `pipe.load_lora_weights(..., adapter_name=...)`.
  - Trước mỗi lần sinh ảnh, gọi `pipe.set_adapters(active_names, adapter_weights=scales)` (hoặc `disable_lora()` nếu tất cả scale = 0) — cho phép chỉnh thanh trượt trọng số từng LoRA ngay trên WebUI mà không phải tải lại model.
  - **Quyết định đề xuất (Builder/Designer call):** Với Flux NF4 bị lượng tử hóa 4-bit, ưu tiên `peft` `set_adapters()` trực tiếp (không `fuse_lora()` vĩnh viễn) để giữ thanh trượt chỉnh trọng số động; nếu phiên bản `diffusers`/`peft` hoặc adapter cụ thể không tương thích với NF4 runtime switching trên T4, hệ thống ghi cảnh báo rõ lên WebUI và fallback sang nạp/áp 1 LoRA đang bật tại một thời điểm hoặc thông báo cố định trọng số lúc nạp.
- **Hàng đợi GPU đơn & Hủy giữa chừng:**
  - Dùng `asyncio.Lock` + `ThreadPoolExecutor(max_workers=1)` để đảm bảo tại một thời điểm chỉ có 1 job dùng GPU (tránh OOM khi bấm liên tiếp hoặc gọi `/v1/images/generations` song song với WebUI).
  - Dùng `callback_on_step_end` để cập nhật tiến độ `%` và kiểm tra cờ `cancel_event`; nếu bị hủy, đặt `pipe._interrupt = True` (hoặc raise `CancelledError` tùy phiên bản pipeline), gọi `torch.cuda.empty_cache()` và giải phóng lock sạch sẽ.
- **Metadata & Lưu trữ phiên:**
  - Lưu ảnh sinh ra dưới dạng PNG kèm `PngInfo` (prompt, negative_prompt, model, loras, sampler, steps, cfg, seed) vào thư mục tạm `/tmp/studio_gallery` (giới hạn mặc định **50 ảnh gần nhất/phiên** — **Quyết định đề xuất của người thiết kế**, tự xóa ảnh cũ nhất để tránh đầy đĩa Colab).

---

### 5.5. Giao diện WebUI — "Darkroom Instrument" (`app/web/`)

Thiết kế theo hướng đã duyệt trong Visual Companion:
- **Hệ màu (Palette):**
  - Nền chính: `#12161E` · Panel phụ & Inspector: `#191F2B` · Surface nổi/Input: `#222A3A` · Viền mảnh: `#2D374B`
  - Nhấn chính (Optical Cyan): `#38BDF8` · Thanh VRAM/Cảnh báo: `#F59E0B` · Lỗi/Dừng: `#FB7185` · Trạng thái sẵn sàng: `#22C55E`
  - Chữ chính: `#EEF2F7` · Chữ phụ: `#8D9BB0`
- **Typography:**
  - Tiêu đề & tên model: `Bricolage Grotesque`
  - Nội dung UI & chat: `Be Vietnam Pro` (độ rộng dòng đọc tối đa `72ch`)
  - Thông số kỹ thuật, seed, URL API, mã nguồn: `JetBrains Mono`
- **Bố cục 3 vùng đồng nhất cho cả 2 chế độ:**
  1. **Thanh icon trái mảnh (52px)** dùng SVG sắc nét (ẩn thành bottom/top tab gọn trên mobile `< 960px`): chuyển nhanh giữa vùng làm việc chính, tab thông số/kết nối Unsloth, và lịch sử/thư viện ảnh.
  2. **Vùng làm việc trung tâm rộng rãi:**
     - *Khi `MODE="text"`*: Header hiển thị tên model + tag LoRA đang bật; luồng chat Markdown sạch (highlight code, nút copy từng block code, khối `<think>...</think>` thu gọn được), thanh soạn thảo dưới cùng (hỗ trợ đính kèm ảnh khi model có `mmproj`, nút Dừng đang stream, Tạo lại / Chỉnh sửa tin nhắn).
     - *Khi `MODE="image"`*: Khung xem ảnh phòng tối trung tâm (zoom/xem full, nút tải PNG gốc, nút "Dùng lại Seed & thông số"), thanh tiến trình bước denoising + nút Dừng giữa chừng, dải thumbnail thư viện ảnh bên dưới, và dock nhập `Prompt` + `Negative Prompt` + nút `Tạo ảnh` ở đáy.
  3. **Bảng Inspector bên phải (320px, thu gọn được):**
     - Luôn có đồng hồ **VRAM trực tiếp** (cập nhật mỗi 3 giây hoặc sau mỗi lượt sinh).
     - *Khi `MODE="text"`*: System prompt, thanh trượt Temperature / Top-P / Top-K / Repeat Penalty / Max Tokens, danh sách GGUF LoRA đang nạp, và khối **Kết nối Unsloth** (hiển thị sẵn `Base URL` + `API Key` che bớt + nút **Sao chép cho Unsloth** + nút **Kiểm tra API** gọi thử `/v1/models`).
     - *Khi `MODE="image"`*: Bộ chuyển **Txt2Img / Img2Img / Inpaint** (Img2Img có vùng kéo thả ảnh gốc + thanh `Denoising Strength`; Inpaint có **trình vẽ mask trực tiếp trên HTML5 Canvas** với nét cọ, tẩy và xóa mask), danh sách **LoRA đang nạp kèm thanh kéo trọng số trực tiếp**, thanh trượt Steps / CFG Scale / Kích thước (chọn nhanh tỷ lệ 1:1, 16:9, 9:16, 4:3 hoặc nhập tự do) / Sampler / Seed / Số lượng ảnh (Batch).

---

## 6. Phần để cho người triển khai quyết định (Left to the Builder)

- Cách dò phiên bản CUDA hiện hành trên hệ thống (`nvidia-smi` / `torch.version.cuda`) và tải đúng asset `llama-server` từ GitHub Releases của `ggml-org/llama.cpp` (kèm cơ chế fallback rõ ràng nếu GitHub rate-limit hoặc không có bản khớp).
- Chi tiết cài đặt hàm tách/pass-through dòng SSE và chính sách timeout/retry của `httpx.AsyncClient` khi `llama-server` bận hoặc xử lý prompt dài.
- Danh sách chính xác các `Scheduler` ánh xạ từ tên thân thiện trên WebUI (`DPM++ 2M Karras`, `Euler a`, `Euler`, `DDIM`, `UniPC`, `FlowMatchEuler` cho Flux) sang class tương ứng trong `diffusers`.
- Chi tiết giả lập (`MockTextEngine`, `MockImageEngine`) trong `tests/` để toàn bộ suite `pytest` chạy nhanh dưới 10 giây trên CPU không GPU.
- Kịch bản kiểm thử hiển thị giao diện (`tests/test_webui_smoke.py` hoặc script kiểm tra Playwright/headless Chrome + `impeccable detect`) xác minh không tràn ngang, spacing cân đối ở `1440×900` và `390×844` ở cả 2 chế độ.
