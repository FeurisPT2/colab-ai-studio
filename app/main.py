"""Unified FastAPI gateway for Unsloth/OpenAI APIs, Image Studio APIs, and Darkroom WebUI."""

import asyncio
import base64
import inspect
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import RuntimeConfig, generate_api_key, load_runtime_config, redact_secret
from app.engines.base import BaseEngine
from app.engines.image_engine import (
    ImageEngine,
    ImageJobRequest,
    sign_media_url,
    verify_media_signature,
)
from app.engines.text_engine import TextEngine
from app.platform_utils import probe_gpu

WEB_DIR = Path(__file__).resolve().parent / "web"


class OpenAIImageGenRequest(BaseModel):
    """Subset of OpenAI `/v1/images/generations` request payload."""

    prompt: str
    model: str = "default"
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "url"
    negative_prompt: str = ""
    steps: int = 24
    cfg_scale: float = 7.0
    seed: int = -1


def require_bearer_auth(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """Validate `Authorization: Bearer <API_KEY>` in constant time."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization[7:].strip()
    expected = request.app.state.api_key
    if not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


def get_text_engine(request: Request) -> TextEngine:
    cfg: RuntimeConfig = request.app.state.cfg
    eng: BaseEngine = request.app.state.engine
    if cfg.mode != "text" or not isinstance(eng, TextEngine):
        raise HTTPException(status_code=400, detail="Gateway is running in image mode.")
    return eng


def get_image_engine(request: Request) -> ImageEngine:
    cfg: RuntimeConfig = request.app.state.cfg
    eng: BaseEngine = request.app.state.engine
    if cfg.mode != "image" or not isinstance(eng, ImageEngine):
        raise HTTPException(status_code=400, detail="Gateway is running in text mode.")
    return eng


AuthDep = Annotated[str, Depends(require_bearer_auth)]
TextEngineDep = Annotated[TextEngine, Depends(get_text_engine)]
ImageEngineDep = Annotated[ImageEngine, Depends(get_image_engine)]


def _resolve_public_base_url(request: Request, configured_public_url: str | None) -> str:
    forwarded_host = request.headers.get("host", "").strip()
    forwarded_proto = request.headers.get("x-forwarded-proto", "").strip()
    if forwarded_host and forwarded_proto:
        return f"{forwarded_proto}://{forwarded_host}"
    if configured_public_url:
        return configured_public_url.rstrip("/")
    return str(request.base_url).rstrip("/")


def _parse_size(size: str) -> tuple[int, int]:
    try:
        w_str, h_str = size.lower().split("x", 1)
        w, h = int(w_str), int(h_str)
        if 64 <= w <= 4096 and 64 <= h <= 4096:
            return w, h
    except Exception:
        pass
    return 1024, 1024


def create_app(
    cfg: RuntimeConfig,
    engine: BaseEngine | None = None,
    public_url: str | None = None,
) -> FastAPI:
    """Build the FastAPI gateway with configured mode engine and Bearer auth."""
    api_key = cfg.api_key or os.environ.get("CLOUD_AI_API_KEY", "").strip() or generate_api_key()
    resolved_engine: BaseEngine = (
        engine if engine is not None else (TextEngine(cfg) if cfg.mode == "text" else ImageEngine(cfg))
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        await app_instance.state.engine.start()
        try:
            yield
        finally:
            await app_instance.state.engine.stop()

    app = FastAPI(title="Cloud AI Studio Gateway", version="1.0.0", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.engine = resolved_engine
    app.state.api_key = api_key
    app.state.public_url = public_url

    cors_kwargs: dict[str, Any] = {
        "allow_origins": ["*"],
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "DELETE", "OPTIONS"],
        "allow_headers": ["*"],
    }
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def private_network_access_middleware(request: Request, call_next):
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        eng: BaseEngine = request.app.state.engine
        cur_cfg: RuntimeConfig = request.app.state.cfg
        h = await eng.health()
        return {"status": "ok", "mode": cur_cfg.mode, "model_ready": bool(h.get("ready", False))}

    @app.get("/api/bootstrap")
    async def bootstrap(request: Request, _auth: AuthDep) -> dict[str, Any]:
        cur_cfg: RuntimeConfig = request.app.state.cfg
        eng: BaseEngine = request.app.state.engine
        cur_key: str = request.app.state.api_key
        base = _resolve_public_base_url(request, request.app.state.public_url)
        gpu = await asyncio.to_thread(probe_gpu)
        eng_stats = await eng.stats()
        return {
            "mode": cur_cfg.mode,
            "model_id": eng_stats.get("model_id", cur_cfg.model_source),
            "model_family": eng_stats.get("model_family", cur_cfg.model_family),
            "loras": [{"name": l.name, "weight": l.weight, "source": l.source} for l in cur_cfg.loras],
            "features": {
                "vision": bool(cur_cfg.resolved_mmproj_path),
                "embeddings": cur_cfg.enable_embeddings,
                "tasks": ["txt2img", "img2img", "inpaint"] if cur_cfg.mode == "image" else ["chat", "completions"],
            },
            "gpu": gpu.model_dump(),
            "stats": eng_stats,
            "unsloth_base_url": f"{base}/v1",
            "api_key_masked": redact_secret(cur_key),
        }

    @app.get("/api/system/stats")
    async def system_stats(request: Request, _auth: AuthDep) -> dict[str, Any]:
        gpu = await asyncio.to_thread(probe_gpu)
        eng_stats = await request.app.state.engine.stats()
        return {"gpu": gpu.model_dump(), "engine": eng_stats}

    @app.get("/v1/models")
    async def list_models(request: Request, _auth: AuthDep) -> dict[str, Any]:
        eng = request.app.state.engine
        if isinstance(eng, (TextEngine, ImageEngine)):
            return eng.list_models()
        return {"object": "list", "data": []}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str, request: Request, _auth: AuthDep) -> dict[str, Any]:
        eng = request.app.state.engine
        models = eng.list_models() if isinstance(eng, (TextEngine, ImageEngine)) else {"data": []}
        for item in models.get("data", []):
            if item["id"] == model_id or model_id == "default":
                return item
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, text_eng: TextEngineDep, _auth: AuthDep):
        payload = await request.json()
        if payload.get("stream"):
            return StreamingResponse(
                text_eng.stream_chat_completions(payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        code, body = await text_eng.proxy_json("POST", "/v1/chat/completions", payload)
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/responses")
    async def responses_api(request: Request, text_eng: TextEngineDep, _auth: AuthDep):
        payload = await request.json()
        if payload.get("stream"):
            return StreamingResponse(
                text_eng.stream_post("/v1/responses", payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        code, body = await text_eng.proxy_json("POST", "/v1/responses", payload)
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/completions")
    async def completions(request: Request, text_eng: TextEngineDep, _auth: AuthDep):
        payload = await request.json()
        if payload.get("stream"):
            return StreamingResponse(
                text_eng.stream_post("/v1/completions", payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        code, body = await text_eng.proxy_json("POST", "/v1/completions", payload)
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request, text_eng: TextEngineDep, _auth: AuthDep):
        if not request.app.state.cfg.enable_embeddings:
            raise HTTPException(status_code=400, detail="Embeddings are disabled in runtime config.")
        payload = await request.json()
        code, body = await text_eng.proxy_json("POST", "/v1/embeddings", payload)
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/images/generations")
    async def openai_image_generations(
        req: OpenAIImageGenRequest,
        request: Request,
        img_eng: ImageEngineDep,
        _auth: AuthDep,
    ) -> dict[str, Any]:
        width, height = _parse_size(req.size)
        job_req = ImageJobRequest(
            task="txt2img",
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            width=width,
            height=height,
            seed=req.seed,
            batch_size=max(1, min(4, req.n)),
        )
        job = await img_eng.submit_job(job_req)
        while True:
            current = img_eng.get_job(job.job_id)
            if current is None:
                raise HTTPException(status_code=500, detail="Image job disappeared.")
            if current.status == "done":
                break
            if current.status in ("error", "cancelled"):
                raise HTTPException(status_code=500, detail=current.error or "Image generation cancelled.")
            await asyncio.sleep(0.05)

        base = _resolve_public_base_url(request, request.app.state.public_url)
        data_items: list[dict[str, Any]] = []
        for item in current.images:
            if req.response_format == "b64_json":
                path = img_eng.get_media_path(item.job_id, item.index)
                b64 = base64.b64encode(path.read_bytes()).decode("ascii") if path else ""
                data_items.append({"b64_json": b64, "revised_prompt": req.prompt})
            else:
                signed = sign_media_url(base, item.job_id, item.index, request.app.state.api_key)
                data_items.append({"url": signed, "revised_prompt": req.prompt})

        return {"created": int(time.time()), "data": data_items}

    @app.get("/media/{job_id}/{index}.png")
    async def get_signed_media(
        job_id: str,
        index: int,
        exp: Annotated[int, Query()],
        sig: Annotated[str, Query()],
        request: Request,
        img_eng: ImageEngineDep,
    ):
        if not verify_media_signature(job_id, index, exp, sig, request.app.state.api_key):
            raise HTTPException(status_code=403, detail="Invalid or expired media signature.")
        path = img_eng.get_media_path(job_id, index)
        if path is None:
            raise HTTPException(status_code=404, detail="Media item not found.")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/image/jobs")
    async def submit_image_job(req: ImageJobRequest, img_eng: ImageEngineDep, _auth: AuthDep):
        return (await img_eng.submit_job(req)).model_dump()

    @app.get("/api/image/jobs/{job_id}")
    async def get_image_job(job_id: str, img_eng: ImageEngineDep, _auth: AuthDep):
        job = img_eng.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.model_dump()

    @app.post("/api/image/jobs/{job_id}/cancel")
    async def cancel_image_job(job_id: str, img_eng: ImageEngineDep, _auth: AuthDep):
        cancelled = await img_eng.cancel_job(job_id)
        return {"cancelled": cancelled}

    @app.get("/api/image/gallery")
    async def list_image_gallery(img_eng: ImageEngineDep, _auth: AuthDep):
        return {"items": img_eng.list_gallery()}

    @app.get("/api/image/gallery/{item_id}/file")
    async def get_gallery_file(item_id: str, img_eng: ImageEngineDep, _auth: AuthDep):
        if "_" not in item_id:
            raise HTTPException(status_code=404, detail="Invalid gallery item ID.")
        job_id, idx_str = item_id.rsplit("_", 1)
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Invalid gallery item index.") from exc
        path = img_eng.get_media_path(job_id, idx)
        if path is None:
            raise HTTPException(status_code=404, detail="Gallery file not found.")
        return FileResponse(path, media_type="image/png")

    @app.delete("/api/image/gallery/{item_id}")
    async def delete_gallery_item(item_id: str, img_eng: ImageEngineDep, _auth: AuthDep):
        deleted = img_eng.delete_gallery_item(item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Gallery item not found.")
        return {"deleted": True}

    if WEB_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="web-assets")

    @app.get("/styles.css")
    async def serve_css():
        return FileResponse(WEB_DIR / "styles.css", media_type="text/css")

    @app.get("/app.js")
    async def serve_js():
        return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")

    @app.get("/")
    async def serve_index():
        index_file = WEB_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Cloud AI Studio</h1><p>WebUI assets not built yet.</p>")
        return FileResponse(index_file, media_type="text/html")

    return app


def _create_app_from_env() -> FastAPI | None:
    cfg_path = os.environ.get("CLOUD_AI_RUNTIME_JSON", "").strip()
    if not cfg_path:
        return None
    p = Path(cfg_path)
    if not p.exists():
        return None
    cfg = load_runtime_config(p)
    cfg = cfg.model_copy(update={"api_key": os.environ.get("CLOUD_AI_API_KEY", "").strip()})
    public_url = os.environ.get("CLOUD_AI_PUBLIC_URL", "").strip() or None
    return create_app(cfg, public_url=public_url)


app = _create_app_from_env()
