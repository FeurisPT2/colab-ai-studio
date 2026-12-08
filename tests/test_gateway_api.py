import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app.config import RuntimeConfig
from app.engines.image_engine import ImageEngine, ImageJobRequest
from app.engines.text_engine import TextEngine
from app.main import create_app


def _make_text_client() -> TestClient:
    sse_bytes = (
        b'data: {"choices":[{"delta":{"content":"Xin chao"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            if body.get("stream"):
                return httpx.Response(200, content=sse_bytes, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"id": "chat-1", "model": body["model"], "choices": []})
        if request.url.path == "/v1/responses":
            return httpx.Response(200, json={"id": "resp-1", "output": []})
        return httpx.Response(404, json={"error": "not found"})

    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B", api_key="sk-colab-secret1234")
    engine = TextEngine(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=engine, public_url="https://demo.trycloudflare.com")
    return TestClient(app)


def _make_image_client(tmp_path: Path) -> TestClient:
    def runner(req: ImageJobRequest, progress_cb, cancel_event):
        progress_cb(req.steps, req.steps)
        return [Image.new("RGB", (req.width, req.height), color=(10, 20, 30)) for _ in range(req.batch_size)]

    cfg = RuntimeConfig(mode="image", model_source="stabilityai/sdxl", api_key="sk-colab-imgsecret")
    engine = ImageEngine(cfg, gallery_dir=tmp_path, runner=runner)
    app = create_app(cfg, engine=engine, public_url="https://demo.trycloudflare.com")
    return TestClient(app)


def test_health_and_auth_enforcement():
    with _make_text_client() as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok", "mode": "text", "model_ready": True}
        assert "sk-colab-secret1234" not in h.text

        unauth = client.get("/v1/models")
        assert unauth.status_code == 401

        wrong = client.get("/api/bootstrap", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401


def test_bootstrap_masks_api_key_and_exposes_unsloth_url():
    with _make_text_client() as client:
        resp = client.get("/api/bootstrap", headers={"Authorization": "Bearer sk-colab-secret1234"})
        assert resp.status_code == 200
        data = resp.json()
        assert "sk-colab-secret1234" not in json.dumps(data)
        assert data["api_key_masked"].endswith("1234")
        assert data["unsloth_base_url"] == "https://demo.trycloudflare.com/v1"


def test_v1_models_chat_streaming_and_responses():
    headers = {"Authorization": "Bearer sk-colab-secret1234"}
    with _make_text_client() as client:
        models = client.get("/v1/models", headers=headers)
        assert models.status_code == 200
        assert models.json()["object"] == "list"
        model_id = models.json()["data"][0]["id"]
        assert client.get(f"/v1/models/{model_id}", headers=headers).status_code == 200

        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as sresp:
            assert sresp.status_code == 200
            assert sresp.headers.get("x-accel-buffering") == "no"
            raw = b"".join(sresp.iter_bytes())
            assert b'"usage"' in raw
            assert b"data: [DONE]" in raw

        r = client.post("/v1/responses", headers=headers, json={"model": "default", "input": "hello"})
        assert r.status_code == 200


def test_cors_and_private_network_preflight():
    with _make_text_client() as client:
        res = client.options(
            "/v1/models",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-private-network") == "true"
        assert res.headers.get("access-control-allow-credentials") != "true"


def test_openai_image_generations_signed_url_and_tamper(tmp_path: Path):
    headers = {
        "Authorization": "Bearer sk-colab-imgsecret",
        "X-Forwarded-Proto": "https",
        "Host": "demo.trycloudflare.com",
    }
    with _make_image_client(tmp_path) as client:
        assert client.post("/v1/responses", headers=headers, json={"input": "x"}).status_code == 400
        gen = client.post(
            "/v1/images/generations",
            headers=headers,
            json={"prompt": "a red lantern", "n": 1, "size": "512x512", "response_format": "url"},
        )
        assert gen.status_code == 200
        signed_url = gen.json()["data"][0]["url"]
        assert signed_url.startswith("https://demo.trycloudflare.com/media/")

        path_and_query = signed_url.split("demo.trycloudflare.com", 1)[1]
        img_resp = client.get(path_and_query)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")

        tampered = path_and_query.rsplit("sig=", 1)[0] + "sig=deadbeef"
        assert client.get(tampered).status_code == 403


def test_v1_completions_streaming_and_openai_sdk_cors_headers():
    sse_bytes = b'data: {"choices":[{"text":"ok"}]}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/completions":
            return httpx.Response(200, content=sse_bytes, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={})

    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B", api_key="sk-colab-secret1234")
    eng = TextEngine(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=eng)
    headers = {"Authorization": "Bearer sk-colab-secret1234"}
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/completions",
            headers=headers,
            json={"prompt": "hi", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-accel-buffering") == "no"
            assert b"data: [DONE]" in b"".join(resp.iter_bytes())

        preflight = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type, x-stainless-os",
            },
        )
        assert preflight.status_code == 200
