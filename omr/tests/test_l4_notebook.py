"""Lightweight checks for the plug-and-play L4 Colab notebook.

Runs without GPU, network, ultralytics or heavy deps: validates notebook JSON,
compiles every embedded Python cell/script, and asserts the exact Drive layout,
L4 defaults, data source hooks and 21-class scanner compatibility.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import check_l4_notebook as checker

OMR_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = OMR_DIR / "colab_drum_omr_l4.ipynb"
SYNTH_PATH = OMR_DIR / "drum_omr_synth.py"
MANIFEST_PATH = OMR_DIR / "public_drum_pages" / "manifest.json"

EXPECTED_CLASSES = [
    "percussion_clef",
    "barline",
    "repeat_barline",
    "time_sig_digit",
    "notehead_normal_filled",
    "notehead_normal_open",
    "notehead_x",
    "notehead_circle_x",
    "notehead_diamond",
    "notehead_triangle",
    "stem",
    "beam",
    "flag",
    "dot",
    "rest_quarter",
    "rest_eighth",
    "rest_other",
    "tuplet_number",
    "accent",
    "dynamic",
    "text",
]


def _notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_text(nb: dict) -> str:
    return "\n".join(
        checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code"
    )


def _markdown_text(nb: dict) -> str:
    return "\n".join(
        checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "markdown"
    )


def test_notebook_is_valid_nbformat_and_has_no_outputs():
    nb = _notebook()
    assert nb["nbformat"] == 4
    assert nb.get("nbformat_minor") == 5
    assert nb["cells"], "notebook has no cells"
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"code", "markdown"}
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None


def test_all_embedded_python_cells_and_scripts_compile():
    nb = _notebook()
    # Raises SyntaxError on failure.
    compiled = checker.compile_notebook(nb)
    labels = {label for label, _ in compiled}
    assert "writefile:/content/drum_omr_synth.py" in labels
    assert "writefile:/content/drum_omr_prepare.py" in labels
    assert "writefile:/content/l4_data_utils.py" in labels
    assert "writefile:/content/rhythmform_subset.py" in labels
    assert "writefile:/content/public_pages.py" in labels
    assert len(compiled) >= 15


def test_dry_run_checker_passes():
    info = checker.run_checks(NOTEBOOK_PATH)
    assert info["ok"], info["errors"]

    # Embedded script definitions must be valid standalone Python too.
    source = checker.extract_embedded_sources(_notebook())["/content/l4_data_utils.py"]
    ast.parse(source)
    utils = ast.parse(source)
    funcs = {n.name for n in utils.body if isinstance(n, ast.FunctionDef)}
    for required in (
        "contact_sheet",
        "find_teacher",
        "pseudo_label_source",
        "finalize_dataset",
        "write_data_yaml",
    ):
        assert required in funcs


def test_exact_existing_drive_paths_and_names():
    nb = _notebook()
    code = _code_text(nb)
    markdown = _markdown_text(nb)

    for needle in (
        'BASE = Path("/content/drive/MyDrive/drum_omr")',
        'DATA_DIR = BASE / "dataset"',
        'RUN_ROOT = BASE / "runs"',
        'DATA_DIR / "data.yaml"',
        "/content/drum_omr_synth.py",
        "/content/drum_omr_prepare.py",
        'NAME = "drum_yolo11m_l4"',
        'MODEL = "yolo11m.pt"',
        "IMGSZ = 1024",
        "BATCH = 16",
        "EPOCHS = 80",
        "PATIENCE = 20",
        "WORKERS = 4",
        "AMP = True",
        "CACHE = False",
        "SEED = 42",
        'if USE_DRIVE:\n    from google.colab import drive\n    drive.mount("/content/drive")',
        "FAST_RUN = False",
        "OOM_FALLBACK = False",
        "OOM_FALLBACK_IMGSZ = 960",
        "OOM_FALLBACK_BATCH = 8",
    ):
        assert needle in code, f"missing {needle!r}"
    assert "dataset_l4" not in code
    assert "dataset_l4" not in markdown
    assert "MyDrive/drum_omr" in markdown
    assert "BASE/dataset" in markdown or "`BASE/dataset`" in markdown
    assert "BASE/runs/drum_yolo11m_l4" in markdown


def test_l4_data_defaults_and_sources():
    nb = _notebook()
    code = _code_text(nb)

    for needle in (
        "N_SYNTH_TRAIN = 6000",
        "N_SYNTH_VAL = 800",
        "N_DS2_TRAIN = 1400",
        "N_DS2_VAL = 314",
        "RHYTHMFORM_N = 2000",
        "TEACHER_PATH = None",
        "PSEUDO_CONF = 0.65",
        "PSEUDO_IMGSZ = 1024",
        "BASE / \"models\"",
        'REAL_LABELS_DIR = BASE / "real_labels"',
        "PUBLIC_MANIFEST_URL = None",
        'PUBLIC_MANIFEST_PATH = Path("/content/public_pages_manifest.json")',
        'MANIFEST_PATH_DEFAULT = "/content/public_pages_manifest.json"',
        "PUBLIC_MANIFEST_GZIP_B64",
        "gzip.decompress(base64.b64decode(PUBLIC_MANIFEST_GZIP_B64))",
        "PUBLIC_MANIFEST_PATH.write_bytes(_manifest_bytes)",
        "fetch_manifest(PUBLIC_MANIFEST_URL or PUBLIC_MANIFEST_PATH",
        "download_rhythmform_subset",
        "make_rhythmform_sample",
        "contact_sheet",
        "pseudo_label_source",
        "merge_real_labels",
        "fetch_manifest",
        "download_public_pages",
        "finalize_dataset",
        "write_data_yaml",
        "dataset_report.json",
        '"ultralytics>=8.3,<9"',
        "pymupdf",
        "huggingface_hub",
        "requests",
        "onnxruntime",
        "onnxslim",
        "datasets>=2.19,<6",
    ):
        assert needle in code, f"missing {needle!r}"

    # Teacher pseudo-labelling must guard "no teacher" and log/skip, not raise.
    assert "No teacher detector found" in code
    assert "skipping" in code.lower()
    # External failures must be caught gracefully.
    assert "except Exception as exc" in code
    assert "Public drum pages step failed (continuing)" in code
    assert "DeepScoresV2 download/convert failed; continuing" in code
    assert "RhythmForm download failed (continuing)" in code
    # Pseudo-labels go to train split only, never val.
    assert 'split="train"' in code
    assert 'split="val"' not in code


def test_training_validation_export_and_checkpoint_cells():
    nb = _notebook()
    code = _code_text(nb)
    for needle in (
        "model.train(",
        "patience=PATIENCE",
        "workers=WORKERS",
        "amp=AMP",
        "cache=CACHE",
        "deterministic=True",
        "save_period=5",
        "degrees=0.0",
        "translate=0.04",
        "scale=0.04",
        "fliplr=0.0",
        "flipud=0.0",
        "mosaic=0.0",
        "mixup=0.0",
        "copy_paste=0.0",
        "hsv_v=0.15",
        "model.train(resume=True)",
        "weights\" / \"last.pt\"",
        "metrics.box.map50",
        "metrics.box.maps",
        'model.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=17)',
        'with_suffix(".onnx")',
        "yolo11s.pt",
        "yolo11m.pt",
        "M parameters",
        "files.upload()",
        "out of memory",
    ):
        assert needle in code, f"missing {needle!r}"
    assert "metrics.box.map" in code
    assert "per-class mAP" in _markdown_text(nb)


def test_markdown_contains_required_operational_guidance():
    md = _markdown_text(_notebook()).lower()
    for needle in (
        "drive context",
        "runtime estimate",
        "l4 memory guidance",
        "pseudo-labels are not ground truth",
        "resume after",
        "teacher detector",
        "real_labels",
        "licenses",
        "cc by 4.0",
        "public_drum_pages",
        "rhythmform",
        "oom",
        "batch=8",
        "960",
        "no secrets",
    ):
        assert needle in md, f"markdown missing guidance about {needle!r}"


def test_embedded_synth_classes_match_scanner_21_classes_exactly():
    nb = _notebook()
    nb_classes = checker._extract_class_list_from_source(
        checker.extract_embedded_sources(nb)["/content/drum_omr_synth.py"]
    )
    repo_classes = checker._extract_class_list_from_source(
        SYNTH_PATH.read_text(encoding="utf-8")
    )
    assert nb_classes == EXPECTED_CLASSES
    assert repo_classes == EXPECTED_CLASSES
    assert len(nb_classes) == 21
    assert nb_classes == repo_classes

    embedded_prepare = checker.extract_embedded_sources(nb)["/content/drum_omr_prepare.py"]
    assert "DEEPSCORES_TO_DRUM" in embedded_prepare
    assert "from drum_omr_synth import CLASS_TO_ID, write_yolo_label" in embedded_prepare
    # Notebook must verify class order before building/writing data.
    code = _code_text(nb)
    assert "verify_class_order(CLASSES)" in code
    assert "assert len(CLASSES) == 21" in code


def test_no_obvious_secrets_in_notebook():
    nb = _notebook()
    text = _code_text(nb) + "\n" + _markdown_text(nb)
    for token in ("api_key", "API_KEY", "HF_TOKEN", "OPENAI", "BEGIN PRIVATE KEY"):
        assert token not in text

def test_embedded_manifest_decodes_to_141_entries_and_matches_repo_payload():
    nb = _notebook()
    manifest, raw = checker.extract_embedded_manifest(nb)
    repo_raw = MANIFEST_PATH.read_bytes()
    repo_manifest = json.loads(repo_raw.decode("utf-8"))
    assert isinstance(manifest, list)
    assert len(manifest) == 141
    assert manifest == repo_manifest
    assert raw == repo_raw
    code = _code_text(nb)
    assert "PUBLIC_MANIFEST_GZIP_B64 = (" in code
    assert "_manifest_bytes = gzip.decompress(base64.b64decode(PUBLIC_MANIFEST_GZIP_B64))" in code
    assert "PUBLIC_MANIFEST_PATH = Path(\"/content/public_pages_manifest.json\")" in code
    assert "PUBLIC_MANIFEST_PATH.write_bytes(_manifest_bytes)" in code


def test_notebook_no_longer_depends_on_raw_github_or_private_repo_fetch():
    nb = _notebook()
    text = _code_text(nb) + "\n" + _markdown_text(nb)
    assert "raw.githubusercontent.com" not in text
    assert "HarelKC" not in text
    helper = checker.extract_embedded_sources(nb)["/content/public_pages.py"]
    assert 'MANIFEST_PATH_DEFAULT = "/content/public_pages_manifest.json"' in helper
    assert "source=None" in helper
    assert "local manifest" in helper
    assert "PUBLIC_MANIFEST_URL or PUBLIC_MANIFEST_PATH" in _code_text(nb)

