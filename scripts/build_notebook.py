"""Generate the portable 4-cell launcher.ipynb notebook."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.presets import CUSTOM_PRESET_LABEL, MODEL_MODS, MODEL_PRESETS, NO_MOD_LABEL


def _lines(text: str) -> list[str]:
    stripped = text.strip("\n") + "\n"
    return [line + "\n" for line in stripped.splitlines()]


def _build_cell_1() -> str:
    options = [CUSTOM_PRESET_LABEL, *MODEL_PRESETS.keys()]
    mod_options = [NO_MOD_LABEL, *MODEL_MODS.keys()]
    default_preset = next(iter(MODEL_PRESETS.keys()))
    options_json = json.dumps(options, ensure_ascii=False)
    mod_options_json = json.dumps(mod_options, ensure_ascii=False)
    catalog_json = json.dumps(MODEL_PRESETS, indent=2, ensure_ascii=False)
    mod_catalog_json = json.dumps(MODEL_MODS, indent=2, ensure_ascii=False)

    return f'''# @title 1. Cấu hình phiên chạy (chọn nhanh Preset, Model MOD hoặc Custom)
MODEL_PRESET = {json.dumps(default_preset, ensure_ascii=False)}  # @param {options_json}
MODEL_MOD = {json.dumps(NO_MOD_LABEL, ensure_ascii=False)}  # @param {mod_options_json}

# --- Chỉ dùng 4 dòng dưới khi MODEL_MOD="{NO_MOD_LABEL}" và MODEL_PRESET="{CUSTOM_PRESET_LABEL}" ---
MODE = "text"  # @param ["text", "image"]
MODEL_SOURCE = "Qwen/Qwen2.5-14B-Instruct-GGUF"  # @param {{type:"string"}}
MODEL_FILE = "*Q4_K_M.gguf"  # @param {{type:"string"}}
MODEL_FAMILY = "auto"  # @param ["auto", "sd15", "sdxl", "flux"]

# --- Tùy chọn VLM & LoRA (dùng chung cho cả Preset, Model MOD lẫn Custom) ---
MMPROJ_SOURCE = ""  # @param {{type:"string"}}
LORAS = ""  # @param {{type:"string"}}

# --- Tham số Text LLM ---
CTX_SIZE = 8192  # @param {{type:"integer"}}
N_GPU_LAYERS = -1  # @param {{type:"integer"}}
FLASH_ATTN = True  # @param {{type:"boolean"}}
KV_CACHE_TYPE = "q8_0"  # @param ["f16", "q8_0", "q4_0"]
ENABLE_EMBEDDINGS = False  # @param {{type:"boolean"}}

# --- Tham số Tạo ảnh ---
QUANTIZATION = "auto"  # @param ["auto", "none", "nf4"]
CPU_OFFLOAD = "auto"  # @param ["auto", "always", "never"]
FLUX_COMPONENTS_REPO = "black-forest-labs/FLUX.1-schnell"  # @param {{type:"string"}}

# --- Hạ tầng & Kết nối ---
TUNNEL_PROVIDER = "cloudflared"  # @param ["cloudflared", "ngrok", "none"]
API_KEY = ""  # @param {{type:"string"}}
USE_GDRIVE_CACHE = True  # @param {{type:"boolean"}}
REPO_URL = "https://github.com/FeurisPT2/colab-ai-studio.git"  # @param {{type:"string"}}

PRESET_CATALOG = {catalog_json}

MODEL_MOD_CATALOG = {mod_catalog_json}

if MODEL_MOD in MODEL_MOD_CATALOG:
    _selected = MODEL_MOD_CATALOG[MODEL_MOD]
    MODE = _selected["mode"]
    MODEL_SOURCE = _selected["model_source"]
    MODEL_FILE = _selected["model_file"]
    MODEL_FAMILY = _selected["model_family"]
    _active_label = MODEL_MOD
elif MODEL_PRESET in PRESET_CATALOG:
    _selected = PRESET_CATALOG[MODEL_PRESET]
    MODE = _selected["mode"]
    MODEL_SOURCE = _selected["model_source"]
    MODEL_FILE = _selected["model_file"]
    MODEL_FAMILY = _selected["model_family"]
    _active_label = MODEL_PRESET
else:
    _active_label = CUSTOM_PRESET_LABEL

print(f"Đang chọn: {{_active_label}}")
print(f"Đã chốt: MODE={{MODE}} | MODEL={{MODEL_SOURCE}} | FILE={{MODEL_FILE or '(repo)'}} | FAMILY={{MODEL_FAMILY}}")
'''

CELL_2 = '''# @title 2. Chuẩn bị môi trường & cài đặt theo chế độ
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))

if not Path("app/main.py").exists():
    if not REPO_URL.strip():
        raise RuntimeError("Không tìm thấy thư mục app/ và REPO_URL đang để trống.")
    if Path("colab-ai-studio").exists():
        os.chdir("colab-ai-studio")
        subprocess.run(["git", "pull"], check=True)
    else:
        subprocess.run(["git", "clone", REPO_URL.strip(), "colab-ai-studio"], check=True)
        os.chdir("colab-ai-studio")

if IN_COLAB and USE_GDRIVE_CACHE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-common.txt"], check=True)
if MODE == "text":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-text.txt"], check=True)
elif MODE == "image":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-image.txt"], check=True)
else:
    raise ValueError(f"MODE không hợp lệ: {MODE}")

print("Hoàn tất cài đặt thư viện cho chế độ:", MODE)
'''

CELL_3 = '''# @title 3. Nạp Secret & tải Model / LoRA vào cache
import os
from pathlib import Path

from app.config import RuntimeConfig, generate_api_key, parse_lora_specs, save_runtime_config
from app.platform_utils import detect_platform, load_secrets, prepare_assets, resolve_cache_dir

PLATFORM = detect_platform()
SECRETS = load_secrets(PLATFORM)
CACHE_DIR = resolve_cache_dir(PLATFORM, USE_GDRIVE_CACHE)
SESSION_API_KEY = API_KEY.strip() or generate_api_key()

cfg = RuntimeConfig(
    mode=MODE,
    model_source=MODEL_SOURCE.strip(),
    model_file=MODEL_FILE.strip(),
    model_family=MODEL_FAMILY,
    mmproj_source=MMPROJ_SOURCE.strip(),
    loras=parse_lora_specs(LORAS),
    ctx_size=CTX_SIZE,
    n_gpu_layers=N_GPU_LAYERS,
    flash_attn=FLASH_ATTN,
    kv_cache_type=KV_CACHE_TYPE,
    enable_embeddings=ENABLE_EMBEDDINGS,
    quantization=QUANTIZATION,
    cpu_offload=CPU_OFFLOAD,
    flux_components_repo=FLUX_COMPONENTS_REPO.strip(),
    tunnel_provider=TUNNEL_PROVIDER,
    api_key="",
    use_gdrive_cache=USE_GDRIVE_CACHE,
)

cfg = prepare_assets(cfg, CACHE_DIR, secrets=SECRETS)
RUNTIME_JSON = Path("/tmp/cloud_ai_runtime.json") if Path("/tmp").exists() else Path("runtime.json")
save_runtime_config(cfg, RUNTIME_JSON)

os.environ["HF_HOME"] = str(CACHE_DIR / "hf")
if SECRETS.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = SECRETS["HF_TOKEN"]
os.environ["CLOUD_AI_RUNTIME_JSON"] = str(RUNTIME_JSON)
os.environ["CLOUD_AI_API_KEY"] = SESSION_API_KEY

print("Nền tảng:", PLATFORM, "| Cache:", CACHE_DIR)
print("Model đã sẵn sàng tại:", cfg.resolved_model_path)
if cfg.resolved_lora_paths:
    print("Đã nạp", len(cfg.resolved_lora_paths), "LoRA.")
'''

CELL_4 = '''# @title 4. Khởi động FastAPI Gateway & xuất link kết nối
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from app.tunnel import TunnelManager

PORT = 8000
LOG_FILE = Path("studio_server.log")

# Dừng tiến trình server/tunnel cũ nếu chạy lại Cell 4 trong cùng phiên
prev_tunnel = globals().get("tunnel")
if prev_tunnel is not None:
    try:
        prev_tunnel.stop_sync()
    except Exception:
        pass

prev_proc = globals().get("SERVER_PROC")
if prev_proc is not None and prev_proc.poll() is None:
    prev_proc.terminate()
    try:
        prev_proc.wait(timeout=5)
    except Exception:
        prev_proc.kill()

with LOG_FILE.open("wb") as log_fh:
    SERVER_PROC = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

ready = False
for _ in range(360):
    if SERVER_PROC.poll() is not None:
        raise RuntimeError("Server dừng sớm:\\n" + LOG_FILE.read_text(encoding="utf-8", errors="replace")[-1500:])
    try:
        r = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
        if r.status_code == 200 and r.json().get("model_ready"):
            ready = True
            break
    except Exception:
        pass
    time.sleep(1.0)

if not ready:
    raise TimeoutError("Hết thời gian chờ nạp model. Kiểm tra studio_server.log.")

tunnel = TunnelManager()
public_url = tunnel.start_sync(PORT, provider=TUNNEL_PROVIDER, ngrok_token=SECRETS.get("NGROK_AUTHTOKEN", ""))

print("=" * 60)
print(f"WebUI URL (tự mở khóa):  {public_url}/#key={SESSION_API_KEY}")
if MODE == "text":
    print(f"OpenAI / Unsloth URL:    {public_url}/v1")
else:
    print(f"OpenAI Images API URL:   {public_url}/v1")
print(f"OpenAPI Swagger Docs:    {public_url}/docs")
print(f"API Key:                 {SESSION_API_KEY}")
print("=" * 60)
print("Hướng dẫn Unsloth: Settings -> Connections -> Add Connection (llama.cpp / OpenAI)")
'''


def build_notebook(out_path: Path) -> None:
    cells = [
        {
            "cell_type": "markdown",
            "id": "header-md",
            "metadata": {},
            "source": _lines(
                "# Cloud AI Studio Launcher\n\n"
                "Notebook triển khai AI đa nền tảng (Google Colab, Kaggle, Lightning.ai, RunPod): "
                "chọn **Text LLM** (chuẩn OpenAI/Unsloth) hoặc **Tạo ảnh** (SD 1.5 / SDXL / Flux NF4 + Multi-LoRA)."
            ),
        },
        {
            "cell_type": "code",
            "id": "cell-config",
            "execution_count": None,
            "metadata": {"cellView": "form"},
            "outputs": [],
            "source": _lines(_build_cell_1()),
        },
        {
            "cell_type": "code",
            "id": "cell-setup",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(CELL_2),
        },
        {
            "cell_type": "code",
            "id": "cell-assets",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(CELL_3),
        },
        {
            "cell_type": "code",
            "id": "cell-launch",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lines(CELL_4),
        },
    ]

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": cells,
    }
    out_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_notebook(Path("launcher.ipynb"))
    print("Generated launcher.ipynb")
