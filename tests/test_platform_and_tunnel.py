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
    hf = build_download_spec(
        "Qwen/Qwen2.5-14B-Instruct-GGUF", "*Q4_K_M.gguf", {"HF_TOKEN": "hf_abc"}
    )
    assert hf["kind"] == "hf_file"
    assert hf["headers"]["Authorization"] == "Bearer hf_abc"

    civ = build_download_spec(
        "https://civitai.com/api/download/models/12345",
        "",
        {"CIVITAI_API_KEY": "civ_xyz"},
    )
    assert civ["kind"] == "url"
    assert civ["headers"]["Authorization"] == "Bearer civ_xyz"


def test_load_secrets_ignores_missing_and_never_raises():
    secrets = load_secrets("local", env={"HF_TOKEN": "hf_test", "UNRELATED": "1"})
    assert secrets == {"HF_TOKEN": "hf_test"}


def test_parse_tunnel_url_cloudflared_and_ngrok():
    line = "2026-12-08 INF |  https://gentle-rain-42.trycloudflare.com  |"
    assert (
        parse_tunnel_url(line, "cloudflared")
        == "https://gentle-rain-42.trycloudflare.com"
    )
    ngrok_line = '{"url":"https://abcd-1234.ngrok-free.app","addr":"http://localhost:8000"}'
    assert parse_tunnel_url(ngrok_line, "ngrok") == "https://abcd-1234.ngrok-free.app"
