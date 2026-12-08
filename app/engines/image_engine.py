"""Diffusers image engine supporting SD1.5, SDXL, Flux NF4, multi-LoRA, and async GPU queue."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import io
import json
import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from PIL import Image, PngImagePlugin
from pydantic import BaseModel, Field, model_validator

from app.config import RuntimeConfig
from app.engines.base import BaseEngine
from app.platform_utils import GpuInfo, probe_gpu

ModelFamily = Literal["sd15", "sdxl", "flux"]
ImageTask = Literal["txt2img", "img2img", "inpaint"]


class LoraWeightInput(BaseModel):
    """Per-request LoRA weight override."""

    name: str
    scale: float = 1.0


class ImageJobRequest(BaseModel):
    """Studio image generation request supporting txt2img, img2img, and inpaint."""

    task: ImageTask = "txt2img"
    prompt: str
    negative_prompt: str = ""
    loras: list[LoraWeightInput] = Field(default_factory=list)
    sampler: str = "DPM++ 2M Karras"
    steps: int = 24
    cfg_scale: float = 7.0
    width: int = 1024
    height: int = 1024
    seed: int = -1
    batch_size: int = 1
    init_image_b64: str = ""
    mask_image_b64: str = ""
    strength: float = 0.75

    @model_validator(mode="after")
    def _validate_task_inputs(self) -> ImageJobRequest:
        if self.task in ("img2img", "inpaint") and not self.init_image_b64.strip():
            raise ValueError(f"init_image_b64 is required for task '{self.task}'.")
        if self.task == "inpaint" and not self.mask_image_b64.strip():
            raise ValueError("mask_image_b64 is required for task 'inpaint'.")
        return self


class ImageJobResultItem(BaseModel):
    """Metadata for a single generated image."""

    id: str
    job_id: str
    index: int
    seed: int
    width: int
    height: int
    created_at: int
    prompt: str
    negative_prompt: str = ""
    parameters: str = ""


class ImageJobStatus(BaseModel):
    """Live state of a queued, running, or completed image job."""

    job_id: str
    status: Literal["queued", "running", "done", "cancelled", "error"]
    step: int = 0
    total_steps: int = 0
    progress: float = 0.0
    error: str = ""
    elapsed_sec: float = 0.0
    images: list[ImageJobResultItem] = Field(default_factory=list)


def detect_model_family(model_source: str, configured_family: str = "auto") -> ModelFamily:
    """Resolve model family from explicit config, local model_index.json, or naming heuristics."""
    if configured_family in ("sd15", "sdxl", "flux"):
        return configured_family  # type: ignore[return-value]

    candidate = Path(model_source)
    if candidate.is_dir():
        idx = candidate / "model_index.json"
        if idx.exists():
            try:
                cls_name = str(json.loads(idx.read_text(encoding="utf-8")).get("_class_name", "")).lower()
                if "flux" in cls_name:
                    return "flux"
                if "xl" in cls_name:
                    return "sdxl"
                if "stablediffusion" in cls_name:
                    return "sd15"
            except Exception:
                pass

    lower = model_source.lower()
    if "flux" in lower:
        return "flux"
    if any(k in lower for k in ("sdxl", "xl-", "-xl", "pony", "illustrious", "noobai")):
        return "sdxl"
    return "sd15"


def resolve_flux_quant_policy(
    gpu: GpuInfo,
    quantization: str = "auto",
    cpu_offload: str = "auto",
) -> dict[str, Any]:
    """Determine NF4 quantization and offload strategy for Flux on T4/12.7GB RAM hosts."""
    low_resource = (
        gpu.vram_total_mb == 0
        or gpu.vram_total_mb <= 20480
        or (0 < gpu.system_ram_mb <= 16384)
    )
    use_nf4 = quantization == "nf4" or (quantization == "auto" and low_resource)
    sm_75_or_older = gpu.compute_cap is None or gpu.compute_cap < (8, 0)
    compute_dtype = "float16" if sm_75_or_older else "bfloat16"

    if cpu_offload == "always":
        offload = True
    elif cpu_offload == "never":
        offload = False
    else:
        offload = low_resource

    return {
        "quantize_transformer_nf4": use_nf4,
        "quantize_t5_nf4": use_nf4,
        "compute_dtype": compute_dtype,
        "cpu_offload": offload,
    }


def sign_media_url(
    base_url: str,
    job_id: str,
    index: int,
    secret: str,
    expires_in: int = 3600,
) -> str:
    """Create a short-lived HMAC-SHA256 signed URL for unauthenticated OpenAI image GET."""
    exp = int(time.time()) + expires_in
    msg = f"{job_id}:{index}:{exp}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    clean_base = base_url.rstrip("/")
    return f"{clean_base}/media/{job_id}/{index}.png?exp={exp}&sig={sig}"


def verify_media_signature(
    job_id: str,
    index: int,
    exp: int,
    sig: str,
    secret: str,
    now: int | None = None,
) -> bool:
    """Verify HMAC-SHA256 signature and expiration timestamp for `/media/...`."""
    current = int(time.time()) if now is None else now
    if exp < current:
        return False
    expected = hmac.new(
        secret.encode("utf-8"),
        f"{job_id}:{index}:{exp}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, sig)


def _decode_b64_image(data: str) -> Image.Image:
    raw = data.split(",", 1)[-1] if "," in data else data
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


def _build_scheduler(pipe: Any, sampler: str, family: ModelFamily) -> Any:
    if family == "flux" or sampler == "FlowMatchEuler":
        return pipe.scheduler
    import diffusers  # type: ignore[import-not-found]

    cfg = pipe.scheduler.config
    if sampler == "Euler a":
        return diffusers.EulerAncestralDiscreteScheduler.from_config(cfg)
    if sampler == "Euler":
        return diffusers.EulerDiscreteScheduler.from_config(cfg)
    if sampler == "DDIM":
        return diffusers.DDIMScheduler.from_config(cfg)
    if sampler == "UniPC":
        return diffusers.UniPCMultistepScheduler.from_config(cfg)
    if sampler == "DPM++ 2M Karras":
        return diffusers.DPMSolverMultistepScheduler.from_config(cfg, use_karras_sigmas=True)
    return diffusers.DPMSolverMultistepScheduler.from_config(cfg)


def filter_pipeline_kwargs(pipe: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter pipeline call arguments against pipe.__call__ signature (e.g., SD1.5 img2img lacks width/height)."""
    try:
        sig = inspect.signature(pipe.__call__)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        return dict(kwargs)


class ImageEngine(BaseEngine):
    """Diffusers backend with shared pipelines, multi-LoRA sliders, and single-GPU queue."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        gallery_dir: Path | None = None,
        max_gallery_items: int = 50,
        runner: Callable[[ImageJobRequest, Callable[[int, int], None], threading.Event], list[Image.Image]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.model_id = Path(cfg.model_source.rstrip("/")).name or cfg.model_source
        self.family: ModelFamily = detect_model_family(
            cfg.resolved_model_path or cfg.model_source, cfg.model_family
        )
        self.gallery_dir = gallery_dir or Path("/tmp/studio_gallery")
        self.max_gallery_items = max_gallery_items
        self._runner = runner
        self._ready = runner is not None
        self._gpu_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-img")
        self._jobs: dict[str, ImageJobStatus] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._gallery_order: deque[str] = deque()
        self._gallery_items: dict[str, ImageJobResultItem] = {}
        self._media_paths: dict[tuple[str, int], Path] = {}
        self._last_gen_sec: float = 0.0
        self._lora_runtime_warning: str = ""
        self._base_pipe: Any = None
        self._img2img_pipe: Any = None
        self._inpaint_pipe: Any = None
        self._loaded_loras: list[dict[str, Any]] = [
            {"name": l.name, "weight": l.weight, "source": l.source} for l in cfg.loras
        ]

    @property
    def active_loras(self) -> list[dict[str, Any]]:
        return list(self._loaded_loras)

    @property
    def supported_tasks(self) -> list[str]:
        return ["txt2img", "img2img", "inpaint"]

    async def start(self) -> None:
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        if self._runner is not None:
            self._ready = True
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._load_diffusers_pipeline)
        self._ready = True

    async def stop(self) -> None:
        self._ready = False
        for ev in self._cancel_events.values():
            ev.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._base_pipe = None
        self._img2img_pipe = None
        self._inpaint_pipe = None
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    async def health(self) -> dict[str, Any]:
        return {"ready": self._ready, "detail": f"diffusers ({self.family}: {self.model_id})"}

    async def stats(self) -> dict[str, Any]:
        return {
            "mode": "image",
            "model_id": self.model_id,
            "model_family": self.family,
            "last_gen_sec": self._last_gen_sec,
            "lora_warning": self._lora_runtime_warning,
            "gallery_count": len(self._gallery_order),
        }

    def list_models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "cloud-ai-studio",
                }
            ],
        }

    def _load_diffusers_pipeline(self) -> None:
        import diffusers  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        source = self.cfg.resolved_model_path or self.cfg.model_source
        is_single_file = source.lower().endswith(".safetensors") and Path(source).is_file()
        gpu = probe_gpu()
        hf_token = os.environ.get("HF_TOKEN", "").strip() or None
        hf_cache_dir = os.environ.get("HF_HOME", "").strip() or None

        if self.family == "flux":
            pol = resolve_flux_quant_policy(gpu, self.cfg.quantization, self.cfg.cpu_offload)
            dtype = torch.float16 if pol["compute_dtype"] == "float16" else torch.bfloat16
            components_repo = self.cfg.flux_components_repo

            if pol["quantize_transformer_nf4"]:
                from transformers import BitsAndBytesConfig as TfBnBConfig, T5EncoderModel  # type: ignore[import-not-found]

                nf4_diff = diffusers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                )
                nf4_tf = TfBnBConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                )
                if is_single_file:
                    transformer = diffusers.FluxTransformer2DModel.from_single_file(
                        source,
                        config=components_repo,
                        subfolder="transformer",
                        quantization_config=nf4_diff,
                        torch_dtype=dtype,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                    text_encoder_2 = T5EncoderModel.from_pretrained(
                        components_repo,
                        subfolder="text_encoder_2",
                        quantization_config=nf4_tf,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                    pipe = diffusers.FluxPipeline.from_pretrained(
                        components_repo,
                        transformer=transformer,
                        text_encoder_2=text_encoder_2,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                else:
                    transformer = diffusers.FluxTransformer2DModel.from_pretrained(
                        source,
                        subfolder="transformer",
                        quantization_config=nf4_diff,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                    text_encoder_2 = T5EncoderModel.from_pretrained(
                        source,
                        subfolder="text_encoder_2",
                        quantization_config=nf4_tf,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                    pipe = diffusers.FluxPipeline.from_pretrained(
                        source,
                        transformer=transformer,
                        text_encoder_2=text_encoder_2,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
            else:
                pipe = (
                    diffusers.FluxPipeline.from_single_file(
                        source,
                        config=components_repo,
                        torch_dtype=dtype,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                    if is_single_file
                    else diffusers.FluxPipeline.from_pretrained(
                        source,
                        torch_dtype=dtype,
                        token=hf_token,
                        cache_dir=hf_cache_dir,
                    )
                )

            if pol["cpu_offload"]:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        else:
            dtype = torch.float16
            if self.family == "sdxl":
                cls = diffusers.StableDiffusionXLPipeline
            else:
                cls = diffusers.StableDiffusionPipeline

            if is_single_file:
                pipe = cls.from_single_file(
                    source,
                    torch_dtype=dtype,
                    use_safetensors=True,
                    token=hf_token,
                    cache_dir=hf_cache_dir,
                )
            else:
                pipe = cls.from_pretrained(
                    source,
                    torch_dtype=dtype,
                    token=hf_token,
                    cache_dir=hf_cache_dir,
                )

            pipe.enable_vae_slicing()
            pipe.enable_attention_slicing()
            if self.family == "sdxl" and gpu.vram_total_mb <= 16384:
                pipe.vae.to(dtype=torch.float32)

            if self.cfg.cpu_offload == "always" or (
                self.cfg.cpu_offload == "auto" and gpu.vram_total_mb <= 16384
            ):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")

        # Load configured LoRA adapters
        lora_warnings: list[str] = []
        for lora in self.cfg.loras:
            path = self.cfg.resolved_lora_paths.get(lora.name, lora.source)
            try:
                pipe.load_lora_weights(path, adapter_name=lora.name)
            except Exception as exc:
                lora_warnings.append(f"LoRA '{lora.name}' load warning: {exc}")
        if lora_warnings:
            self._lora_runtime_warning = "; ".join(lora_warnings)

        self._base_pipe = pipe
        self._img2img_pipe = diffusers.AutoPipelineForImage2Image.from_pipe(pipe)
        self._inpaint_pipe = diffusers.AutoPipelineForInpainting.from_pipe(pipe)

    def _run_diffusers_job(
        self,
        req: ImageJobRequest,
        progress_cb: Callable[[int, int], None],
        cancel_event: threading.Event,
    ) -> list[Image.Image]:
        if self._runner is not None:
            return self._runner(req, progress_cb, cancel_event)

        import torch  # type: ignore[import-not-found]

        if req.task == "img2img":
            pipe = self._img2img_pipe
        elif req.task == "inpaint":
            pipe = self._inpaint_pipe
        else:
            pipe = self._base_pipe

        pipe.scheduler = _build_scheduler(pipe, req.sampler, self.family)

        # Apply active LoRA weights dynamically
        if self._loaded_loras:
            weight_map = {item.name: item.scale for item in req.loras}
            active_names: list[str] = []
            active_weights: list[float] = []
            for lora in self._loaded_loras:
                scale = weight_map.get(lora["name"], lora["weight"])
                if scale > 0:
                    active_names.append(lora["name"])
                    active_weights.append(float(scale))
            try:
                if active_names:
                    if hasattr(pipe, "enable_lora"):
                        pipe.enable_lora()
                    pipe.set_adapters(active_names, adapter_weights=active_weights)
                elif hasattr(pipe, "disable_lora"):
                    pipe.disable_lora()
            except Exception as exc:
                self._lora_runtime_warning = f"Dynamic LoRA fallback active: {exc}"

        seed = req.seed if req.seed >= 0 else secrets.randbelow(2**31 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def on_step(p: Any, step: int, _timestep: int, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if cancel_event.is_set():
                p._interrupt = True
                raise asyncio.CancelledError("Generation cancelled by user")
            progress_cb(step + 1, req.steps)
            return callback_kwargs

        kwargs: dict[str, Any] = {
            "prompt": req.prompt,
            "num_inference_steps": req.steps,
            "guidance_scale": req.cfg_scale,
            "width": req.width,
            "height": req.height,
            "num_images_per_prompt": req.batch_size,
            "generator": generator,
            "callback_on_step_end": on_step,
        }
        if self.family != "flux" and req.negative_prompt:
            kwargs["negative_prompt"] = req.negative_prompt

        if req.task in ("img2img", "inpaint") and req.init_image_b64:
            kwargs["image"] = _decode_b64_image(req.init_image_b64).resize((req.width, req.height))
            kwargs["strength"] = req.strength
        if req.task == "inpaint" and req.mask_image_b64:
            kwargs["mask_image"] = _decode_b64_image(req.mask_image_b64).convert("L").resize(
                (req.width, req.height)
            )

        filtered_kwargs = filter_pipeline_kwargs(pipe, kwargs)
        with torch.inference_mode():
            result = pipe(**filtered_kwargs)
        return list(result.images)

    def _save_gallery_images(
        self,
        job_id: str,
        req: ImageJobRequest,
        seed: int,
        images: list[Image.Image],
    ) -> list[ImageJobResultItem]:
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        items: list[ImageJobResultItem] = []
        param_text = (
            f"{req.prompt}\nNegative prompt: {req.negative_prompt}\n"
            f"Steps: {req.steps}, Sampler: {req.sampler}, CFG scale: {req.cfg_scale}, "
            f"Seed: {seed}, Size: {req.width}x{req.height}, Model: {self.model_id}"
        )
        now_ts = int(time.time())
        for idx, img in enumerate(images):
            item_id = f"{job_id}_{idx}"
            out_path = self.gallery_dir / f"{item_id}.png"
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text("parameters", param_text)
            img.save(out_path, format="PNG", pnginfo=pnginfo)

            item = ImageJobResultItem(
                id=item_id,
                job_id=job_id,
                index=idx,
                seed=seed,
                width=img.width,
                height=img.height,
                created_at=now_ts,
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                parameters=param_text,
            )
            items.append(item)
            self._gallery_order.append(item_id)
            self._gallery_items[item_id] = item
            self._media_paths[(job_id, idx)] = out_path

            while len(self._gallery_order) > self.max_gallery_items:
                evicted_id = self._gallery_order.popleft()
                evicted = self._gallery_items.pop(evicted_id, None)
                if evicted is not None:
                    old_path = self._media_paths.pop((evicted.job_id, evicted.index), None)
                    if old_path and old_path.exists():
                        old_path.unlink(missing_ok=True)

        return items

    async def _execute_job(self, job_id: str, req: ImageJobRequest) -> None:
        job = self._jobs[job_id]
        cancel_ev = self._cancel_events[job_id]
        async with self._gpu_lock:
            if cancel_ev.is_set():
                job.status = "cancelled"
                return
            job.status = "running"
            started = time.perf_counter()
            seed = req.seed if req.seed >= 0 else secrets.randbelow(2**31 - 1)
            resolved_req = req.model_copy(update={"seed": seed})

            def progress_cb(step: int, total: int) -> None:
                job.step = step
                job.total_steps = total
                job.progress = round(step / max(1, total), 3)

            try:
                loop = asyncio.get_running_loop()
                imgs = await loop.run_in_executor(
                    self._executor,
                    self._run_diffusers_job,
                    resolved_req,
                    progress_cb,
                    cancel_ev,
                )
                if cancel_ev.is_set():
                    job.status = "cancelled"
                    return
                job.images = self._save_gallery_images(job_id, resolved_req, seed, imgs)
                job.elapsed_sec = round(time.perf_counter() - started, 2)
                self._last_gen_sec = job.elapsed_sec
                job.progress = 1.0
                job.step = resolved_req.steps
                job.status = "done"
            except asyncio.CancelledError:
                job.status = "cancelled"
            except Exception as exc:
                job.status = "error"
                job.error = str(exc)
            finally:
                if self._runner is None:
                    try:
                        import torch  # type: ignore[import-not-found]

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

    async def submit_job(self, req: ImageJobRequest) -> ImageJobStatus:
        job_id = secrets.token_hex(6)
        status = ImageJobStatus(
            job_id=job_id,
            status="queued",
            step=0,
            total_steps=req.steps,
            progress=0.0,
        )
        self._jobs[job_id] = status
        self._cancel_events[job_id] = threading.Event()
        task = asyncio.create_task(self._execute_job(job_id, req))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return status

    def get_job(self, job_id: str) -> ImageJobStatus | None:
        return self._jobs.get(job_id)

    async def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        ev = self._cancel_events.get(job_id)
        if job is None or ev is None:
            return False
        if job.status in ("done", "error", "cancelled"):
            return False
        ev.set()
        if job.status == "queued":
            job.status = "cancelled"
        return True

    def list_gallery(self) -> list[dict[str, Any]]:
        return [self._gallery_items[iid].model_dump() for iid in reversed(self._gallery_order) if iid in self._gallery_items]

    def delete_gallery_item(self, item_id: str) -> bool:
        item = self._gallery_items.pop(item_id, None)
        if item is None:
            return False
        try:
            self._gallery_order.remove(item_id)
        except ValueError:
            pass
        path = self._media_paths.pop((item.job_id, item.index), None)
        if path and path.exists():
            path.unlink(missing_ok=True)
        return True

    def get_media_path(self, job_id: str, index: int) -> Path | None:
        path = self._media_paths.get((job_id, index))
        if path and path.exists():
            return path
        return None
