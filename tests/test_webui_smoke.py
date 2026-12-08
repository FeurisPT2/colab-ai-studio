import httpx
from fastapi.testclient import TestClient

from app.config import RuntimeConfig
from app.engines.text_engine import TextEngine
from app.main import create_app


def test_webui_root_and_assets_served():
    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B", api_key="sk-colab-webtest")
    engine = TextEngine(cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    app = create_app(cfg, engine=engine)
    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        html = html_resp.text
        assert "Bricolage+Grotesque" in html
        assert "Be+Vietnam+Pro" in html
        assert "JetBrains+Mono" in html
        assert "auth-modal" in html

        css_resp = client.get("/styles.css")
        assert css_resp.status_code == 200
        assert "#12161E" in css_resp.text
        assert "Bricolage Grotesque" in css_resp.text

        js_resp = client.get("/app.js")
        assert js_resp.status_code == 200
        assert "history.replaceState" in js_resp.text
        assert "reasoning_content" in js_resp.text
        assert "<think>" in js_resp.text or "think" in js_resp.text
        assert "maskCanvas" in js_resp.text


def test_webui_handles_errors_lora_warning_and_blob_cache():
    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B", api_key="sk-colab-webtest")
    engine = TextEngine(cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    app = create_app(cfg, engine=engine)
    with TestClient(app) as client:
        js = client.get("/app.js").text
        assert "lora-warning-banner" in js
        assert "galleryBlobUrls" in js
        assert "if (!resp.ok)" in js or "if (!jr.ok)" in js
        assert "DELETE" in js
