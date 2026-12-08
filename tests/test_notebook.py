import ast
import json
from pathlib import Path


def test_launcher_notebook_structure_and_syntax():
    nb_path = Path("launcher.ipynb")
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4

    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"launcher_cell_{idx}.py")

    cell1 = "".join(code_cells[0]["source"])
    for required_var in (
        "MODE",
        "MODEL_SOURCE",
        "MODEL_FILE",
        "MODEL_FAMILY",
        "MMPROJ_SOURCE",
        "LORAS",
        "QUANTIZATION",
        "TUNNEL_PROVIDER",
        "API_KEY",
        "USE_GDRIVE_CACHE",
        "REPO_URL",
    ):
        assert required_var in cell1

    full_text = nb_path.read_text(encoding="utf-8")
    assert "hf_" not in full_text
    assert "#key=" in "".join(code_cells[3]["source"])
    assert "/v1" in "".join(code_cells[3]["source"])


def test_launcher_notebook_colab_loop_and_hf_env():
    nb_path = Path("launcher.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    cell3 = "".join(code_cells[2]["source"])
    cell4 = "".join(code_cells[3]["source"])
    assert "HF_HOME" in cell3
    assert "HF_TOKEN" in cell3
    assert "asyncio.run" not in cell4
    assert "start_sync" in cell4


def test_launcher_notebook_cell4_idempotent_cleanup():
    nb_path = Path("launcher.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    cell4 = "".join(code_cells[3]["source"])
    assert 'globals().get("SERVER_PROC")' in cell4
    assert 'globals().get("tunnel")' in cell4


def test_model_presets_catalog_and_notebook_dropdown():
    from app.presets import CUSTOM_PRESET_LABEL, MODEL_PRESETS, resolve_preset

    assert any(k.startswith("[Text]") for k in MODEL_PRESETS)
    assert any(k.startswith("[Roleplay]") for k in MODEL_PRESETS)
    assert any(k.startswith("[Image]") for k in MODEL_PRESETS)
    assert len(MODEL_PRESETS) >= 18

    custom_out = resolve_preset(
        CUSTOM_PRESET_LABEL,
        {"mode": "text", "model_source": "my/repo", "model_file": "a.gguf", "model_family": "auto"},
    )
    assert custom_out["model_source"] == "my/repo"

    nb_path = Path("launcher.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cell1 = "".join(data["cells"][1]["source"])
    assert "MODEL_PRESET" in cell1
    assert "PRESET_CATALOG" in cell1
    assert "[Roleplay]" in cell1
    assert "[Image]" in cell1
    assert "[Text]" in cell1

    # Simulate executing Cell 1 with a Roleplay preset and with an Image preset
    ns_rp = {}
    exec(cell1 + '\nMODEL_PRESET = "[Roleplay] MN-12B Mag-Mell R1 (Roleplay đa thể loại)"\nif MODEL_PRESET in PRESET_CATALOG:\n    _p = PRESET_CATALOG[MODEL_PRESET]\n    MODE, MODEL_SOURCE, MODEL_FILE, MODEL_FAMILY = _p["mode"], _p["model_source"], _p["model_file"], _p["model_family"]\n', ns_rp)
    assert ns_rp["MODE"] == "text"
    assert ns_rp["MODEL_SOURCE"] == "bartowski/MN-12B-Mag-Mell-R1-GGUF"

    ns_img = {}
    exec(cell1 + '\nMODEL_PRESET = "[Image] Animagine XL 4.0 (Anime sắc nét SDXL)"\nif MODEL_PRESET in PRESET_CATALOG:\n    _p = PRESET_CATALOG[MODEL_PRESET]\n    MODE, MODEL_SOURCE, MODEL_FILE, MODEL_FAMILY = _p["mode"], _p["model_source"], _p["model_file"], _p["model_family"]\n', ns_img)
    assert ns_img["MODE"] == "image"
    assert ns_img["MODEL_FAMILY"] == "sdxl"


def test_model_mod_atomicchat_and_kobold_override():
    from app.presets import MODEL_MODS, NO_MOD_LABEL, resolve_preset

    assert any(k.startswith("[AtomicChat]") for k in MODEL_MODS)
    assert any(k.startswith("[Kobold]") for k in MODEL_MODS)

    ac_key = "[AtomicChat] Inkling-2-Mini Uncensored (AD-IQ4_XS - Nhanh, vừa T4)"
    kb_key = "[Kobold] LLaMA2-13B Tiefighter (KoboldAI Q4_K_M - RP/Story)"
    assert ac_key in MODEL_MODS
    assert kb_key in MODEL_MODS

    resolved_ac = resolve_preset(
        "[Text] Qwen3 14B (Unsloth Q4_K_M - Đa năng & Thinking)",
        {"mode": "text", "model_source": "x", "model_file": "y", "model_family": "auto"},
        mod_name=ac_key,
    )
    assert resolved_ac["model_source"] == "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"

    nb_path = Path("launcher.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cell1 = "".join(data["cells"][1]["source"])
    cell4 = "".join(data["cells"][4]["source"])
    assert "MODEL_MOD" in cell1
    assert "MODEL_MOD_CATALOG" in cell1
    assert NO_MOD_LABEL in cell1
    assert "/docs" in cell4

    ns = {}
    exec(
        cell1
        + f'\nMODEL_MOD = {json.dumps(kb_key, ensure_ascii=False)}\n'
        + 'if MODEL_MOD in MODEL_MOD_CATALOG:\n'
        + '    _m = MODEL_MOD_CATALOG[MODEL_MOD]\n'
        + '    MODE, MODEL_SOURCE, MODEL_FILE, MODEL_FAMILY = _m["mode"], _m["model_source"], _m["model_file"], _m["model_family"]\n',
        ns,
    )
    assert ns["MODE"] == "text"
    assert ns["MODEL_SOURCE"] == "KoboldAI/LLaMA2-13B-Tiefighter-GGUF"


def test_gemma4_presets_present_in_catalog_and_notebook():
    from app.presets import MODEL_MODS, MODEL_PRESETS

    assert any(v["model_source"] == "unsloth/gemma-4-26B-A4B-it-GGUF" for v in MODEL_PRESETS.values())
    assert any(
        v["model_source"] == "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"
        for v in MODEL_MODS.values()
    )

    nb_text = Path("launcher.ipynb").read_text(encoding="utf-8")
    assert "unsloth/gemma-4-26B-A4B-it-GGUF" in nb_text
    assert "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive" in nb_text


def test_harbinger_and_muse_presets_present():
    from app.presets import MODEL_PRESETS

    assert any(v["model_source"] == "LatitudeGames/Harbinger-24B-GGUF" for v in MODEL_PRESETS.values())
    assert any(v["model_source"] == "LatitudeGames/Muse-12B-GGUF" for v in MODEL_PRESETS.values())
    nb_text = Path("launcher.ipynb").read_text(encoding="utf-8")
    assert "LatitudeGames/Harbinger-24B-GGUF" in nb_text
    assert "LatitudeGames/Muse-12B-GGUF" in nb_text


def test_four_model_types_and_vision_mmproj_resolution():
    from app.presets import MODEL_TYPES, PRESETS_BY_TYPE, list_models_for_type, resolve_model_selection

    assert tuple(MODEL_TYPES) == ("TEXT", "INSTRUCT", "VISION", "IMAGE")
    for t in MODEL_TYPES:
        assert len(PRESETS_BY_TYPE[t]) >= 7
        assert len(list_models_for_type(t)) == len(PRESETS_BY_TYPE[t])

    for name, p in PRESETS_BY_TYPE["VISION"].items():
        assert p["mode"] == "text", name
        assert p["mmproj_source"], f"Missing mmproj_source on {name}"

    for name, p in PRESETS_BY_TYPE["IMAGE"].items():
        assert p["mode"] == "image", name

    nb_path = Path("launcher.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cell1 = "".join(data["cells"][1]["source"])
    assert "MODEL_TYPE" in cell1
    assert "PRESETS_BY_TYPE" in cell1
    assert "TEXT_MODEL" in cell1
    assert "INSTRUCT_MODEL" in cell1
    assert "VISION_MODEL" in cell1
    assert "IMAGE_MODEL" in cell1

    ns_vis = {}
    exec(
        cell1.replace('MODEL_TYPE = "TEXT"', 'MODEL_TYPE = "VISION"', 1),
        ns_vis,
    )
    assert ns_vis["MODE"] == "text"
    assert "mmproj" in ns_vis["MMPROJ_SOURCE"].lower()

    ns_img = {}
    exec(
        cell1.replace('MODEL_TYPE = "TEXT"', 'MODEL_TYPE = "IMAGE"', 1),
        ns_img,
    )
    assert ns_img["MODE"] == "image"
