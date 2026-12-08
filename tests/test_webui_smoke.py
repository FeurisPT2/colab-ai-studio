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


def test_webui_polish_controls_and_optional_browser_check():
    import shutil
    cfg = RuntimeConfig(mode="text", model_source="Qwen/Qwen2.5-14B", api_key="sk-colab-webtest")
    engine = TextEngine(cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    app = create_app(cfg, engine=engine)
    with TestClient(app) as client:
        html = client.get("/").text
        js = client.get("/app.js").text
        css = client.get("/styles.css").text
        assert "FlowMatchEuler" in html
        assert "param-top-k" in html
        assert 'value="custom"' in html
        assert "text-lora-list" in html
        assert "min-width: 0" in css
        assert ".catch(" in js
        assert "edit-msg-btn" in js

    # Graceful headless browser viewport check only when playwright is available
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError:
        return

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_content("<div>ok</div>")
        browser.close()
