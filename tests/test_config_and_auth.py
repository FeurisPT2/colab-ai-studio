from pathlib import Path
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
    specs = parse_lora_specs(
        "user/repo:style.safetensors@0.75, https://example.com/detail.safetensors, simple/lora@0.4"
    )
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


def test_redact_secret_short_custom_key():
    assert redact_secret("12345678") == "********"
    assert redact_secret("123456789") == "****6789"
    assert redact_secret("customkey-12345") == "****2345"
