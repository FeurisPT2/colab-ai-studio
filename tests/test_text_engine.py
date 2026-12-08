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
    chunks = [
        c
        async for c in engine.stream_chat_completions(
            {"model": "default", "messages": [], "stream": True}
        )
    ]
    joined = b"".join(chunks)
    assert b'"usage"' in joined
    assert b"data: [DONE]" in joined
