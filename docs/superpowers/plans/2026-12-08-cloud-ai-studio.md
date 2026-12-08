# Cloud AI Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a portable Cloud AI Studio notebook (`launcher.ipynb`), FastAPI OpenAI-compatible gateway (`app/`), and Darkroom Instrument WebUI (`app/web/`) supporting mutually exclusive Text LLM (GGUF + LoRA, guaranteed Unsloth Studio compatibility) and Image Generation (SD 1.5 / SDXL / Flux NF4 + Multi-LoRA + Txt2Img/Img2Img/Inpaint) on Google Colab Free T4 and peer cloud GPU platforms.

**Architecture:** A thin 4-cell Jupyter notebook configures the run once, installs only the dependencies needed for the chosen `MODE` (`"text"` or `"image"`), caches models/LoRAs, and starts a single `uvicorn` FastAPI gateway behind `cloudflared` (or `ngrok`). The gateway wraps `llama-server` (Text) or a shared `diffusers` pipeline with an async single-GPU job queue (Image), exposing `/v1/*` for Unsloth/OpenAI clients, `/api/*` for the zero-build Darkroom Instrument SPA, and HMAC-signed `/media/*` routes for image URL responses.

**Tech Stack:** Python 3.12 (`uv` + `.venv`), FastAPI, Pydantic v2, `httpx`, `uvicorn`, Pillow, `llama-server` (CUDA), `diffusers` + `transformers` + `accelerate` + `peft` + `bitsandbytes`, vanilla HTML/CSS/JS, `pytest`.

**Spec:** [docs/superpowers/specs/2026-12-08-cloud-ai-studio-design.md](../specs/2026-12-08-cloud-ai-studio-design.md)

## Global Constraints

- Mutually exclusive `MODE` (`"text"` or `"image"`), configured once in Cell 1; mode-scoped dependency installation (`text` never installs `diffusers/torch`; `image` never installs/builds `llama.cpp`).
- Colab Free T4 floor: 15 GB VRAM / ~12.7 GB system RAM (`sm_75`), zero Node/npm build step on cloud runtime, all `pytest` tests runnable locally without GPU via mock engines.
- Strict secret hygiene: `HF_TOKEN`, `CIVITAI_API_KEY`, `NGROK_AUTHTOKEN`, and `API_KEY` are never written to runtime JSON (`/tmp/cloud_ai_runtime.json`) or leaked in stdout, logs, `/health`, `/api/bootstrap`, or error payloads.
- FastAPI conventions: use `Annotated[..., Depends(...)]`, no `...` Ellipsis on Pydantic models or parameters.
- Darkroom Instrument design tokens (`#12161E`, `#191F2B`, `#222A3A`, `#2D374B`, `#38BDF8`, `#F59E0B`, `#FB7185`, `#22C55E`, `#EEF2F7`, `#8D9BB0`), fonts (`Bricolage Grotesque`, `Be Vietnam Pro`, `JetBrains Mono`), crisp inline SVG icons, Vietnamese verb+object copy, `impeccable detect` = 0 issues.
- Git setup: workspace is not yet a git repository; Task 1 initializes `git` on branch `feat/cloud-ai-studio` and `.gitignore`s `.venv/`, `.superpowers/`, `__pycache__/`, `.pytest_cache/`.

## Review Focus

- Unsloth Studio connecting with `model: "default"` (or mismatched model ID) + SSE streaming (`stream: true`, `stream_options: {"include_usage": true}`) → remapped to active model alias, `X-Accel-Buffering: no`, final usage chunk & `data: [DONE]` preserved intact.
- `POST /v1/images/generations` with `response_format: "url"` behind Cloudflare tunnel (`X-Forwarded-Proto: https`, `Host: demo.trycloudflare.com`) → returns `https://demo.trycloudflare.com/media/...` HMAC-SHA256 signed URL fetchable without Bearer header; tampered or expired signature returns `403`.
- Secret non-leakage: saving runtime config JSON and inspecting `/health`, `/api/bootstrap`, and error responses must never expose `HF_TOKEN`, `CIVITAI_API_KEY`, `NGROK_AUTHTOKEN`, or raw unmasked secrets.
- Single-GPU image job queue concurrency & cancellation: concurrent requests serialize cleanly on the GPU lock; cancelling a running job transitions status to `"cancelled"` and frees the lock for subsequent jobs.
- WebUI `#key=<API_KEY>` URL hash auto-unlock + `impeccable detect` gate: client parses fragment key, stores in `localStorage`, strips fragment via `history.replaceState`, and `app/web/index.html` passes `impeccable detect` with 0 issues.

---

## File Structure

- `requirements-common.txt`, `requirements-text.txt`, `requirements-image.txt` — Mode-scoped dependency lists.
- `.gitignore` — Excludes `.venv/`, `.superpowers/`, `__pycache__/`, `.pytest_cache/`, temporary outputs.
- `app/config.py` — `LoraSpec`, `RuntimeConfig`, `parse_lora_specs`, `redact_secret`, `save_runtime_config`, `load_runtime_config`.
- `app/platform_utils.py` — `detect_platform`, `probe_gpu`, `load_secrets`, `resolve_cache_dir`, `build_download_spec`, `prepare_assets`.
- `app/tunnel.py` — `parse_tunnel_url`, `TunnelManager` (`cloudflared`, `ngrok`, `none`).
- `app/engines/base.py` — `BaseEngine` abstract base class (`start`, `stop`, `health`, `stats`).
- `app/engines/text_engine.py` — `match_cuda_release_asset`, `build_llama_server_cmd`, `normalize_chat_payload`, `TextEngine`.
- `app/engines/image_engine.py` — `detect_model_family`, `resolve_flux_quant_policy`, `sign_media_url`, `verify_media_signature`, `ImageJob`, `ImageEngine`.
- `app/main.py` — `create_app` FastAPI factory with auth, CORS + PNA middleware, OpenAI `/v1/*` routes, `/api/*` studio routes, `/media/*`, static SPA mount.
- `app/web/index.html`, `app/web/styles.css`, `app/web/app.js` — Darkroom Instrument SPA for both Text and Image modes.
- `scripts/build_notebook.py`, `launcher.ipynb`, `README.md` — Thin 4-cell portable launcher generator, final notebook, and setup guide.
- `tests/` — `test_config_and_auth.py`, `test_platform_and_tunnel.py`, `test_text_engine.py`, `test_image_engine.py`, `test_gateway_api.py`, `test_webui_smoke.py`, `test_notebook.py`.

---

### Task 1: Workspace Setup, Git Init & `app/config.py`

**Files:**
- Create: `.gitignore`, `requirements-common.txt`, `requirements-text.txt`, `requirements-image.txt`
- Create: `app/__init__.py`, `app/config.py`
- Test: `tests/test_config_and_auth.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `LoraSpec(BaseModel)`: `source: str`, `weight: float = 1.0`, `name: str`
  - `RuntimeConfig(BaseModel)`: `mode: Literal["text", "image"]`, `model_source: str`, `model_file: str = ""`, `model_family: Literal["auto", "sd15", "sdxl", "flux"] = "auto"`, `mmproj_source: str = ""`, `loras: list[LoraSpec] = []`, `ctx_size: int = 8192`, `n_gpu_layers: int = -1`, `flash_attn: bool = True`, `kv_cache_type: str = "q8_0"`, `enable_embeddings: bool = False`, `reasoning_format: str = "auto"`, `quantization: Literal["auto", "none", "nf4"] = "auto"`, `cpu_offload: Literal["auto", "always", "never"] = "auto"`, `flux_components_repo: str = "black-forest-labs/FLUX.1-schnell"`, `tunnel_provider: Literal["cloudflared", "ngrok", "none"] = "cloudflared"`, `api_key: str = ""`, `use_gdrive_cache: bool = True`, `resolved_model_path: str = ""`, `resolved_mmproj_path: str = ""`, `resolved_lora_paths: dict[str, str] = {}`
  - `parse_lora_specs(raw: str) -> list[LoraSpec]`
  - `generate_api_key() -> str` (returns `"sk-colab-" + ...`)
  - `redact_secret(value: str) -> str`
  - `save_runtime_config(cfg: RuntimeConfig, path: Path) -> None`
  - `load_runtime_config(path: Path) -> RuntimeConfig`

- [ ] **Step 1: Initialize git branch `feat/cloud-ai-studio`, `.venv`, and requirements files**

Create `.gitignore`, `requirements-common.txt` (`fastapi>=0.115`, `uvicorn[standard]>=0.30`, `httpx>=0.27`, `pydantic>=2.7`, `huggingface_hub>=0.24`, `pillow>=10.3`, `python-multipart>=0.0.9`, `pytest>=8.2`, `pytest-asyncio>=0.23`), `requirements-text.txt`, `requirements-image.txt` (`torch`, `diffusers>=0.30`, `transformers>=4.44`, `accelerate>=0.33`, `peft>=0.12`, `bitsandbytes>=0.43`, `safetensors>=0.4`, `sentencepiece`, `protobuf`). Run:
```powershell
git init -b feat/cloud-ai-studio
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-common.txt
```
Expected: `.venv/Scripts/pytest.exe --version` exits 0 and `git status` shows branch `feat/cloud-ai-studio`.

- [ ] **Step 2: Write failing tests in `tests/test_config_and_auth.py`**

```python
from pathlib import Path
import json
import pytest
from app.config import (
    LoraSpec,
    RuntimeConfig,
    generate_api_key,
    load_runtime_config,
    parse_lora_specs,
    redact_secret,
    save_runtime_config,
)


def test_parse_lora_specs_multiple_with_weights():
    specs = parse_lora_specs("user/repo:style.safetensors@0.75, https://example.com/detail.safetensors, simple/lora@0.4")
    assert len(specs) == 3
    assert specs[0].source == "user/repo:style.safetensors"
    assert specs[0].weight == pytest.approx(0.75)
    assert specs[1].weight == pytest.approx(1.0)
    assert specs[2].weight == pytest.approx(0.4)


def test_parse_lora_specs_rejects_invalid_weight():
    with pytest.raises(ValueError):
        parse_lora_specs("user/repo@notanumber")


def test_save_and_load_runtime_config_strips_secrets(tmp_path: Path):
    cfg = RuntimeConfig(
        mode="text",
        model_source="Qwen/Qwen2.5-14B-Instruct-GGUF",
        model_file="*Q4_K_M.gguf",
        api_key="sk-colab-supersecret123456",
    )
    out = tmp_path / "runtime.json"
    save_runtime_config(cfg, out)
    raw_text = out.read_text(encoding="utf-8")
    assert "sk-colab-supersecret123456" not in raw_text
    loaded = load_runtime_config(out)
    assert loaded.mode == "text"
    assert loaded.api_key == ""


def test_generate_and_redact_api_key():
    key = generate_api_key()
    assert key.startswith("sk-colab-")
    assert len(key) >= 24
    assert redact_secret(key).endswith(key[-4:])
    assert "sk-colab-" in redact_secret(key)
    assert key not in redact_secret(key)
```

- [ ] **Step 3: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_config_and_auth.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app'`.

- [ ] **Step 4: Implement `app/__init__.py` and `app/config.py`**

Implement `LoraSpec`, `RuntimeConfig` (with `ensure_api_key()` helper or validator keeping explicit `api_key` in memory while `save_runtime_config` writes `cfg.model_copy(update={"api_key": ""}).model_dump_json(indent=2)` so no secret hits disk), `parse_lora_specs`, `generate_api_key`, `redact_secret`, `save_runtime_config`, `load_runtime_config`.

- [ ] **Step 5: Run tests to verify pass**

Run: `.venv/Scripts/pytest.exe tests/test_config_and_auth.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```powershell
git add .gitignore requirements-common.txt requirements-text.txt requirements-image.txt app/__init__.py app/config.py tests/test_config_and_auth.py
git commit -m "chore: initialize project, requirements, and runtime config"
```

---

### Task 2: Platform Utilities & Tunnel Manager

**Files:**
- Create: `app/platform_utils.py`, `app/tunnel.py`
- Test: `tests/test_platform_and_tunnel.py`

**Interfaces:**
- Consumes: `RuntimeConfig`, `LoraSpec` from `app.config`
- Produces:
  - `GpuInfo(BaseModel)`: `name: str`, `vram_total_mb: int`, `vram_used_mb: int`, `compute_cap: tuple[int, int] | None`, `system_ram_mb: int`
  - `detect_platform(env: Mapping[str, str] | None = None) -> Literal["colab", "kaggle", "lightning", "runpod", "local"]`
  - `load_secrets(platform: str, env: Mapping[str, str] | None = None) -> dict[str, str]` (reads `HF_TOKEN`, `CIVITAI_API_KEY`, `NGROK_AUTHTOKEN` from Colab `google.colab.userdata` / Kaggle `UserSecretsClient` / `env` safely, never logging values)
  - `probe_gpu() -> GpuInfo`
  - `resolve_cache_dir(platform: str, use_gdrive_cache: bool, drive_root: Path | None = None) -> Path`
  - `build_download_spec(source: str, filename_hint: str = "", secrets: Mapping[str, str] | None = None) -> dict[str, Any]`
  - `prepare_assets(cfg: RuntimeConfig, cache_dir: Path, secrets: Mapping[str, str] | None = None) -> RuntimeConfig`
  - `parse_tunnel_url(line: str, provider: str) -> str | None`
  - `TunnelManager`: async `start(port: int, provider: str, ngrok_token: str = "") -> str | None`, `stop() -> None`, property `public_url: str | None`

- [ ] **Step 1: Write failing tests in `tests/test_platform_and_tunnel.py`**

```python
from pathlib import Path
from app.platform_utils import (
    build_download_spec,
    detect_platform,
    load_secrets,
    resolve_cache_dir,
)
from app.tunnel import parse_tunnel_url


def test_detect_platform_variants():
    assert detect_platform({"COLAB_RELEASE_TAG": "release-1"}) == "colab"
    assert detect_platform({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}) == "kaggle"
    assert detect_platform({"LIGHTNING_CLOUD_URL": "https://lightning.ai"}) == "lightning"
    assert detect_platform({"RUNPOD_POD_ID": "abc123"}) == "runpod"
    assert detect_platform({}) == "local"


def test_resolve_cache_dir_colab_drive(tmp_path: Path):
    drive = tmp_path / "MyDrive"
    drive.mkdir()
    cache = resolve_cache_dir("colab", use_gdrive_cache=True, drive_root=drive)
    assert cache == drive / "CloudAIStudioCache"


def test_build_download_spec_hf_and_civitai():
    hf = build_download_spec("Qwen/Qwen2.5-14B-Instruct-GGUF", "*Q4_K_M.gguf", {"HF_TOKEN": "hf_abc"})
    assert hf["kind"] == "hf_file"
    assert hf["headers"]["Authorization"] == "Bearer hf_abc"

    civ = build_download_spec("https://civitai.com/api/download/models/12345", "", {"CIVITAI_API_KEY": "civ_xyz"})
    assert civ["kind"] == "url"
    assert civ["headers"]["Authorization"] == "Bearer civ_xyz"


def test_load_secrets_ignores_missing_and_never_raises():
    secrets = load_secrets("local", env={"HF_TOKEN": "hf_test", "UNRELATED": "1"})
    assert secrets == {"HF_TOKEN": "hf_test"}


def test_parse_tunnel_url_cloudflared_and_ngrok():
    line = "2026-12-08 INF |  https://gentle-rain-42.trycloudflare.com  |"
    assert parse_tunnel_url(line, "cloudflared") == "https://gentle-rain-42.trycloudflare.com"
    ngrok_line = '{"url":"https://abcd-1234.ngrok-free.app","addr":"http://localhost:8000"}'
    assert parse_tunnel_url(ngrok_line, "ngrok") == "https://abcd-1234.ngrok-free.app"
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_platform_and_tunnel.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.platform_utils'`.

- [ ] **Step 3: Implement `app/platform_utils.py` and `app/tunnel.py`**

Implement platform detection, `probe_gpu()` (reads `torch.cuda` if available, else `nvidia-smi`, else CPU fallback with `psutil` or OS memory check so it works everywhere cleanly), `load_secrets()` (wrapping Colab/Kaggle optional imports in `try/except`), `build_download_spec()` (distinguishing `hf_file` vs `hf_repo` vs `url`), `prepare_assets()` (downloads with `huggingface_hub` or `httpx` streaming to `cache_dir`), and `TunnelManager` (spawning `cloudflared tunnel --url http://127.0.0.1:{port}` or `ngrok`, reading stdout/stderr lines until URL appears, cleaning up on `stop()`).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/Scripts/pytest.exe tests/test_platform_and_tunnel.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add app/platform_utils.py app/tunnel.py tests/test_platform_and_tunnel.py
git commit -m "feat: add platform utilities, secret loaders, and tunnel manager"
```

---

### Task 3: Base Engine & Text LLM Engine (`llama-server` + SSE Proxy)

**Files:**
- Create: `app/engines/__init__.py`, `app/engines/base.py`, `app/engines/text_engine.py`
- Test: `tests/test_text_engine.py`

**Interfaces:**
- Consumes: `RuntimeConfig` from `app.config`; `GpuInfo`, `probe_gpu` from `app.platform_utils`
- Produces:
  - `BaseEngine(ABC)`: async `start()`, async `stop()`, async `health() -> dict[str, Any]`, async `stats() -> dict[str, Any]`
  - `match_cuda_release_asset(assets: list[dict[str, Any]], cuda_major_minor: str = "12.4") -> str | None`
  - `build_llama_server_cmd(binary_path: str, cfg: RuntimeConfig, port: int = 8081) -> list[str]`
  - `normalize_chat_payload(payload: dict[str, Any], active_model_id: str) -> dict[str, Any]`
  - `TextEngine(BaseEngine)`: manages `llama-server` subprocess + `httpx.AsyncClient` to `http://127.0.0.1:8081`, exposing `model_id`, `list_models() -> dict`, `proxy_json(method, path, payload) -> tuple[int, dict]`, `stream_chat_completions(payload) -> AsyncIterator[bytes]`.

- [ ] **Step 1: Write failing tests in `tests/test_text_engine.py`**

```python
import json
import httpx
import pytest
from app.config import LoraSpec, RuntimeConfig
from app.engines.text_engine import (
    TextEngine,
    build_llama_server_cmd,
    match_cuda_release_asset,
    normalize_chat_payload,
)


def test_build_llama_server_cmd_includes_unsloth_flags():
    cfg = RuntimeConfig(
        mode="text",
        model_source="Qwen/Qwen2.5-14B-Instruct-GGUF",
        resolved_model_path="/cache/qwen.gguf",
        resolved_mmproj_path="/cache/mmproj.gguf",
        loras=[LoraSpec(source="a/b", name="adapter", weight=0.65)],
        resolved_lora_paths={"adapter": "/cache/adapter.gguf"},
        ctx_size=8192,
        n_gpu_layers=-1,
        flash_attn=True,
        kv_cache_type="q8_0",
        enable_embeddings=True,
    )
    cmd = build_llama_server_cmd("/bin/llama-server", cfg, port=8081)
    assert "--jinja" in cmd
    assert "--reasoning-format" in cmd and "auto" in cmd
    assert "--flash-attn" in cmd
    assert "--mmproj" in cmd and "/cache/mmproj.gguf" in cmd
    assert "--lora-scaled" in cmd
    assert "--embeddings" in cmd
    assert "--alias" in cmd


def test_normalize_chat_payload_remaps_default_model():
    out = normalize_chat_payload(
        {"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        active_model_id="Qwen2.5-14B-Instruct",
    )
    assert out["model"] == "Qwen2.5-14B-Instruct"


def test_match_cuda_release_asset_prefers_linux_cuda_ubuntu():
    assets = [
        {"name": "llama-b4500-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://x/win.zip"},
        {"name": "llama-b4500-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://x/vk.tar.gz"},
        {"name": "llama-b4500-bin-ubuntu-cuda-12.4-x64.tar.gz", "browser_download_url": "https://x/cuda.tar.gz"},
    ]
    assert match_cuda_release_asset(assets, "12.4") == "https://x/cuda.tar.gz"


@pytest.mark.asyncio
async def test_text_engine_streams_sse_with_usage_preserved():
    sse_bytes = (
        b'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            assert body["model"] == "Qwen2.5-14B"
            return httpx.Response(200, content=sse_bytes, headers={"content-type": "text/event-stream"})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B")
    engine = TextEngine(cfg, transport=transport)
    chunks = [c async for c in engine.stream_chat_completions({"model": "default", "messages": [], "stream": True})]
    joined = b"".join(chunks)
    assert b'"usage"' in joined
    assert b"data: [DONE]" in joined
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_text_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.engines'`.

- [ ] **Step 3: Implement `app/engines/__init__.py`, `app/engines/base.py`, and `app/engines/text_engine.py`**

Implement `BaseEngine`, `match_cuda_release_asset`, `build_llama_server_cmd` (adds `--lora-scaled <path> <weight>` when weights present, `--cache-type-k`/`--cache-type-v`, `--reasoning-format auto`, `--jinja`), `normalize_chat_payload`, and `TextEngine` (with optional `httpx.AsyncBaseTransport` injection for clean unit testing, SSE line pass-through preserving `usage` and `[DONE]`, and OpenAI error envelope wrapping on backend failures/timeouts).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/Scripts/pytest.exe tests/test_text_engine.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add app/engines/__init__.py app/engines/base.py app/engines/text_engine.py tests/test_text_engine.py
git commit -m "feat: add base engine and llama-server text engine with SSE proxy"
```

---

### Task 4: Image Generation Engine (SD1.5/SDXL/Flux NF4, Multi-LoRA, Queue, Signed Media)

**Files:**
- Create: `app/engines/image_engine.py`
- Test: `tests/test_image_engine.py`

**Interfaces:**
- Consumes: `RuntimeConfig`, `LoraSpec` from `app.config`; `BaseEngine` from `app.engines.base`; `GpuInfo` from `app.platform_utils`
- Produces:
  - `detect_model_family(model_source: str, configured_family: str = "auto") -> Literal["sd15", "sdxl", "flux"]`
  - `resolve_flux_quant_policy(gpu: GpuInfo, quantization: str = "auto", cpu_offload: str = "auto") -> dict[str, Any]`
  - `sign_media_url(base_url: str, job_id: str, index: int, secret: str, expires_in: int = 3600) -> str`
  - `verify_media_signature(job_id: str, index: int, exp: int, sig: str, secret: str, now: int | None = None) -> bool`
  - `ImageJobRequest(BaseModel)` & `ImageJobStatus(BaseModel)`
  - `ImageEngine(BaseEngine)`: `submit_job(req: ImageJobRequest) -> ImageJobStatus`, `get_job(job_id: str) -> ImageJobStatus | None`, `cancel_job(job_id: str) -> bool`, `list_gallery() -> list[dict]`, `delete_gallery_item(item_id: str) -> bool`, `get_media_path(job_id: str, index: int) -> Path | None`, `supported_tasks: list[str]`, `active_loras: list[dict]`.

- [ ] **Step 1: Write failing tests in `tests/test_image_engine.py`**

```python
import asyncio
from io import BytesIO
from pathlib import Path
from PIL import Image
import pytest
from app.config import LoraSpec, RuntimeConfig
from app.engines.image_engine import (
    ImageEngine,
    ImageJobRequest,
    detect_model_family,
    resolve_flux_quant_policy,
    sign_media_url,
    verify_media_signature,
)
from app.platform_utils import GpuInfo


def test_detect_model_family_and_flux_t4_policy():
    assert detect_model_family("black-forest-labs/FLUX.1-dev", "auto") == "flux"
    assert detect_model_family("stabilityai/stable-diffusion-xl-base-1.0", "auto") == "sdxl"
    assert detect_model_family("runwayml/stable-diffusion-v1-5", "auto") == "sd15"

    t4 = GpuInfo(name="Tesla T4", vram_total_mb=15360, vram_used_mb=0, compute_cap=(7, 5), system_ram_mb=13000)
    pol = resolve_flux_quant_policy(t4, quantization="auto", cpu_offload="auto")
    assert pol["quantize_transformer_nf4"] is True
    assert pol["quantize_t5_nf4"] is True
    assert pol["compute_dtype"] == "float16"
    assert pol["cpu_offload"] is True


def test_signed_media_url_roundtrip_and_tamper():
    url = sign_media_url("https://demo.trycloudflare.com", "job123", 0, secret="sk-colab-abc", expires_in=600)
    assert url.startswith("https://demo.trycloudflare.com/media/job123/0.png?")
    query = dict(part.split("=") for part in url.split("?")[1].split("&"))
    assert verify_media_signature("job123", 0, int(query["exp"]), query["sig"], "sk-colab-abc") is True
    assert verify_media_signature("job123", 0, int(query["exp"]), "bad", "sk-colab-abc") is False
    assert verify_media_signature("job123", 0, 1000, query["sig"], "sk-colab-abc", now=2000) is False


@pytest.mark.asyncio
async def test_image_engine_queue_cancellation_and_gallery_cap(tmp_path: Path):
    def fake_runner(req: ImageJobRequest, progress_cb, cancel_event) -> list[Image.Image]:
        for step in range(1, req.steps + 1):
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            progress_cb(step, req.steps)
        return [Image.new("RGB", (64, 64), color=(12, 34, 56)) for _ in range(req.batch_size)]

    cfg = RuntimeConfig(
        mode="image",
        model_source="stabilityai/sdxl",
        loras=[LoraSpec(source="a/b", name="detail", weight=0.7)],
    )
    engine = ImageEngine(cfg, gallery_dir=tmp_path, max_gallery_items=2, runner=fake_runner)
    await engine.start()

    j1 = await engine.submit_job(ImageJobRequest(prompt="test 1", steps=2, batch_size=1))
    j2 = await engine.submit_job(ImageJobRequest(prompt="test 2", steps=2, batch_size=2))
    await asyncio.sleep(0.15)
    assert engine.get_job(j1.job_id).status == "done"
    assert engine.get_job(j2.job_id).status == "done"
    # Max gallery cap = 2 keeps only newest 2 images
    assert len(engine.list_gallery()) == 2
    img_path = engine.get_media_path(j2.job_id, 0)
    assert img_path is not None and img_path.exists()
    with Image.open(img_path) as im:
        assert "test 2" in im.info.get("parameters", "")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_image_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.engines.image_engine'`.

- [ ] **Step 3: Implement `app/engines/image_engine.py`**

Implement model family detection, T4/12.7GB RAM Flux quantization policy (quantizing both transformer + T5-XXL to 4-bit NF4 with `float16` on `sm_75`, fallback `FLUX_COMPONENTS_REPO` for single-file Flux `.safetensors`, shared `from_pipe` for `txt2img`/`img2img`/`inpaint`, dynamic `set_adapters` with NF4 fallback handling), async single-GPU `asyncio.Lock` + `ThreadPoolExecutor(max_workers=1)`, mid-generation `cancel_event` + test coverage for cancellation, PNG `PngInfo` metadata embedding, 50-item gallery cap, and HMAC-SHA256 media URL signing/verification. Also add a cancellation test verifying `cancel_job` transitions an in-flight job to `"cancelled"` and frees the GPU lock for the next job.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/Scripts/pytest.exe tests/test_image_engine.py -v`
Expected: All tests in `test_image_engine.py` pass.

- [ ] **Step 5: Commit**

```powershell
git add app/engines/image_engine.py tests/test_image_engine.py
git commit -m "feat: add diffusers image engine with Flux NF4 policy, multi-LoRA, and signed gallery"
```

---

### Task 5: FastAPI Gateway (`app/main.py`) & Contract Tests

**Files:**
- Create: `app/main.py`
- Test: `tests/test_gateway_api.py`

**Interfaces:**
- Consumes: `RuntimeConfig`, `redact_secret` from `app.config`; `probe_gpu` from `app.platform_utils`; `TextEngine` from `app.engines.text_engine`; `ImageEngine`, `ImageJobRequest`, `sign_media_url`, `verify_media_signature` from `app.engines.image_engine`
- Produces:
  - `create_app(cfg: RuntimeConfig, engine: BaseEngine | None = None, public_url: str | None = None) -> FastAPI`

- [ ] **Step 1: Write failing tests in `tests/test_gateway_api.py`**

Cover all Review Focus API contracts using `fastapi.testclient.TestClient` (with injected `TextEngine` mock transport and `ImageEngine` fake runner):
1. `/health` returns `{status, mode, model_ready}` without auth and leaks zero secrets.
2. `/v1/*` and `/api/*` reject missing/wrong Bearer token with `401` (`compare_digest`).
3. `/api/bootstrap` masks `api_key`, exposes `unsloth_base_url` and never contains `HF_TOKEN`/`CIVITAI_API_KEY`.
4. `GET /v1/models` and `GET /v1/models/{id}` return OpenAI model list schema.
5. `POST /v1/chat/completions` (`model="default"`, `stream=True`) streams SSE with `X-Accel-Buffering: no`, `usage` chunk, and `[DONE]`.
6. `POST /v1/responses` proxies successfully in text mode and returns `400` in image mode.
7. `POST /v1/images/generations` with `response_format="url"` behind `X-Forwarded-Proto: https` & `Host: demo.trycloudflare.com` returns valid signed `https://demo.trycloudflare.com/media/...` URL fetchable via unauthenticated `GET` (`200` PNG), while tampered signature returns `403`.
8. CORS + Private Network Access preflight (`OPTIONS /v1/models` with `Origin: http://localhost:3000` and `Access-Control-Request-Private-Network: true`) returns `Access-Control-Allow-Private-Network: true` and `Access-Control-Allow-Credentials` is NOT `"true"` with wildcard origin.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_gateway_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`.

- [ ] **Step 3: Implement `app/main.py`**

Use `Annotated[..., Depends(...)]` for auth verification and engine access; register CORS + PNA middleware; implement all routes from Spec Section 5.3; mount `app/web` at `/` cleanly so `/v1/*`, `/api/*`, `/media/*`, and `/health` take precedence over static files.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/Scripts/pytest.exe tests/test_gateway_api.py -v`
Expected: All 8+ gateway tests pass.

- [ ] **Step 5: Commit**

```powershell
git add app/main.py tests/test_gateway_api.py
git commit -m "feat: add unified FastAPI gateway with OpenAI, Unsloth, and studio routes"
```

---

### Task 6: Darkroom Instrument WebUI (`app/web/`)

**Files:**
- Create: `app/web/index.html`, `app/web/styles.css`, `app/web/app.js`
- Test: `tests/test_webui_smoke.py`

**Interfaces:**
- Consumes: `/api/bootstrap`, `/api/system/stats`, `/v1/models`, `/v1/chat/completions`, `/api/image/jobs`, `/api/image/jobs/{id}`, `/api/image/jobs/{id}/cancel`, `/api/image/gallery`
- Produces: Zero-build SPA auto-unlocking via `#key=<API_KEY>` URL hash, switching cleanly between Text LLM workbench and Image Studio based on `bootstrap.mode`.

- [ ] **Step 1: Write failing tests in `tests/test_webui_smoke.py`**

Verify:
1. `GET /` serves `index.html` containing Darkroom Instrument fonts (`Bricolage Grotesque`, `Be Vietnam Pro`, `JetBrains Mono`) and unlock modal / root containers.
2. `app/web/app.js` parses `window.location.hash` `#key=`, stores in `localStorage`, strips hash via `history.replaceState`, supports both `delta.reasoning_content` and `<think>...</think>`, and implements Inpaint canvas mask drawing + LoRA sliders.
3. `impeccable detect app/web/index.html` exits 0 with zero anti-pattern findings.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_webui_smoke.py -v`
Expected: FAIL because `app/web/` does not exist yet.

- [ ] **Step 3: Implement `app/web/index.html`, `app/web/styles.css`, and `app/web/app.js`**

Build the Darkroom Instrument SPA strictly honoring all palette tokens, typography, equal edges, `<= 72ch` chat measure, crisp inline SVGs (52px left icon rail, mobile nav below `960px`), Text Mode (streaming Markdown/code copy, collapsible thinking blocks, VLM image attachment when `vision` enabled, sampling sliders, VRAM meter, Unsloth 1-click copy & API self-test), and Image Mode (darkroom canvas, zoom/download/reuse-seed, live step progress + cancel, `Txt2Img`/`Img2Img`/`Inpaint` HTML5 Canvas mask brush/eraser/clear, live multi-LoRA weight sliders, sampler/steps/CFG/resolution/seed/batch, thumbnail filmstrip).

- [ ] **Step 4: Run `impeccable detect`, headless browser viewport check, and pytest**

Run:
```powershell
& 'C:\Users\epicg\.gemini\config\skills\impeccable\scripts\impeccable.cmd' detect 'c:\Users\epicg\Downloads\NOTebok\app\web\index.html'
.venv/Scripts/pytest.exe tests/test_webui_smoke.py -v
```
Expected: `impeccable detect` exits 0 with 0 issues; headless viewport check at `1440x900` and `390x844` shows zero horizontal overflow; `pytest` passes.

- [ ] **Step 5: Commit**

```powershell
git add app/web/index.html app/web/styles.css app/web/app.js tests/test_webui_smoke.py
git commit -m "feat: add Darkroom Instrument WebUI for Text and Image studio modes"
```

---

### Task 7: Portable Launcher Notebook (`launcher.ipynb`), README & Full Verification

**Files:**
- Create: `scripts/build_notebook.py`, `launcher.ipynb`, `README.md`
- Test: `tests/test_notebook.py`

**Interfaces:**
- Consumes: `RuntimeConfig`, `parse_lora_specs`, `generate_api_key`, `save_runtime_config` (`app.config`); `detect_platform`, `load_secrets`, `resolve_cache_dir`, `prepare_assets` (`app.platform_utils`); `TunnelManager` (`app.tunnel`)
- Produces: Valid nbformat v4 `launcher.ipynb` with 4 cleanly separated code cells + markdown headers (`#@param` Colab-compatible valid Python).

- [ ] **Step 1: Write failing tests in `tests/test_notebook.py`**

Verify `launcher.ipynb`:
1. Is valid JSON nbformat v4 with >= 4 code cells.
2. Every code cell parses cleanly with `ast.parse(...)` (valid Python across Colab, Kaggle, Lightning, RunPod, local).
3. Cell 1 defines `MODE`, `MODEL_SOURCE`, `MODEL_FILE`, `MODEL_FAMILY`, `MMPROJ_SOURCE`, `LORAS`, `QUANTIZATION`, `TUNNEL_PROVIDER`, `API_KEY`, `USE_GDRIVE_CACHE`, `REPO_URL`.
4. No hardcoded tokens/keys anywhere in `launcher.ipynb`, and Cell 4 prints `#key=` URL hash for WebUI + `/v1` Base URL for Unsloth.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/Scripts/pytest.exe tests/test_notebook.py -v`
Expected: FAIL because `launcher.ipynb` does not exist yet.

- [ ] **Step 3: Implement `scripts/build_notebook.py`, generate `launcher.ipynb`, and write `README.md`**

Use `scripts/build_notebook.py` (clean nbformat 4 JSON builder with deterministic cell IDs and markdown explanations) to generate `launcher.ipynb`. Document Colab/Kaggle/Lightning/RunPod usage and Unsloth Studio connection steps in `README.md`.

- [ ] **Step 4: Run full `pytest` suite & clean verification**

Run: `.venv/Scripts/pytest.exe -v`
Expected: All tests across all 7 test files pass with 0 failures and 0 skipped assertions.

- [ ] **Step 5: Commit**

```powershell
git add scripts/build_notebook.py launcher.ipynb README.md tests/test_notebook.py
git commit -m "feat: add portable 4-cell launcher notebook and documentation"
```
