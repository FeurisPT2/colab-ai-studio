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
