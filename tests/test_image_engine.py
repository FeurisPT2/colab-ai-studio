import asyncio
import threading
import time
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

    t4 = GpuInfo(
        name="Tesla T4",
        vram_total_mb=15360,
        vram_used_mb=0,
        compute_cap=(7, 5),
        system_ram_mb=13000,
    )
    pol = resolve_flux_quant_policy(t4, quantization="auto", cpu_offload="auto")
    assert pol["quantize_transformer_nf4"] is True
    assert pol["quantize_t5_nf4"] is True
    assert pol["compute_dtype"] == "float16"
    assert pol["cpu_offload"] is True


def test_signed_media_url_roundtrip_and_tamper():
    url = sign_media_url(
        "https://demo.trycloudflare.com",
        "job123",
        0,
        secret="sk-colab-abc",
        expires_in=600,
    )
    assert url.startswith("https://demo.trycloudflare.com/media/job123/0.png?")
    query = dict(part.split("=") for part in url.split("?")[1].split("&"))
    assert verify_media_signature("job123", 0, int(query["exp"]), query["sig"], "sk-colab-abc") is True
    assert verify_media_signature("job123", 0, int(query["exp"]), "bad", "sk-colab-abc") is False
    assert verify_media_signature("job123", 0, 1000, query["sig"], "sk-colab-abc", now=2000) is False


@pytest.mark.asyncio
async def test_image_engine_queue_and_gallery_cap(tmp_path: Path):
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
    assert len(engine.list_gallery()) == 2
    img_path = engine.get_media_path(j2.job_id, 0)
    assert img_path is not None and img_path.exists()
    with Image.open(img_path) as im:
        assert "test 2" in im.info.get("parameters", "")
    await engine.stop()


@pytest.mark.asyncio
async def test_image_engine_cancel_frees_gpu_lock_for_next_job(tmp_path: Path):
    entered = threading.Event()

    def slow_runner(req: ImageJobRequest, progress_cb, cancel_event) -> list[Image.Image]:
        if req.prompt == "hang":
            entered.set()
            for step in range(1, 20):
                if cancel_event.is_set():
                    raise asyncio.CancelledError()
                progress_cb(step, 20)
                time.sleep(0.02)
        return [Image.new("RGB", (64, 64), color=(99, 88, 77))]

    cfg = RuntimeConfig(mode="image", model_source="runwayml/stable-diffusion-v1-5")
    engine = ImageEngine(cfg, gallery_dir=tmp_path, runner=slow_runner)
    await engine.start()

    j1 = await engine.submit_job(ImageJobRequest(prompt="hang", steps=20))
    j2 = await engine.submit_job(ImageJobRequest(prompt="after-cancel", steps=2))
    deadline = time.monotonic() + 2.0
    while not entered.is_set():
        assert time.monotonic() < deadline, "Timed out waiting for slow_runner to start"
        await asyncio.sleep(0.01)
    assert await engine.cancel_job(j1.job_id) is True

    await asyncio.sleep(0.2)
    assert engine.get_job(j1.job_id).status == "cancelled"
    assert engine.get_job(j2.job_id).status == "done"
    await engine.stop()


def test_image_job_request_requires_init_and_mask_for_img2img_inpaint():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ImageJobRequest(task="img2img", prompt="edit this")

    with pytest.raises(ValidationError):
        ImageJobRequest(task="inpaint", prompt="fill mask", init_image_b64="abc")

    ok = ImageJobRequest(task="inpaint", prompt="fill mask", init_image_b64="abc", mask_image_b64="def")
    assert ok.task == "inpaint"


def test_filter_pipeline_kwargs_omits_width_height_when_unsupported():
    from app.engines.image_engine import filter_pipeline_kwargs

    class FakeSD15Img2Img:
        def __call__(self, prompt, image, strength=0.75, num_inference_steps=50):
            return None

    filtered = filter_pipeline_kwargs(
        FakeSD15Img2Img(),
        {"prompt": "hi", "image": "img", "width": 512, "height": 512, "strength": 0.6},
    )
    assert "width" not in filtered
    assert "height" not in filtered
    assert filtered["strength"] == 0.6


def test_image_engine_accumulates_multiple_lora_warnings(monkeypatch):
    import sys
    import types

    class FakePipe:
        def enable_vae_slicing(self): pass
        def enable_attention_slicing(self): pass
        def enable_model_cpu_offload(self): pass
        def to(self, *a, **k): return self
        def load_lora_weights(self, path, adapter_name=None):
            raise RuntimeError(f"bad lora {adapter_name}")

    class FakeCls:
        @classmethod
        def from_pretrained(cls, *a, **k): return FakePipe()

    class FakeAuto:
        @classmethod
        def from_pipe(cls, pipe): return pipe

    fake_diff = types.SimpleNamespace(
        StableDiffusionPipeline=FakeCls,
        AutoPipelineForImage2Image=FakeAuto,
        AutoPipelineForInpainting=FakeAuto,
    )
    fake_torch = types.SimpleNamespace(float16="fp16", float32="fp32")
    monkeypatch.setitem(sys.modules, "diffusers", fake_diff)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cfg = RuntimeConfig(
        mode="image",
        model_source="runwayml/stable-diffusion-v1-5",
        loras=[
            LoraSpec(source="a/one", name="one", weight=0.5),
            LoraSpec(source="a/two", name="two", weight=0.8),
        ],
    )
    eng = ImageEngine(cfg)
    eng._load_diffusers_pipeline()
    assert "one" in eng._lora_runtime_warning
    assert "two" in eng._lora_runtime_warning
