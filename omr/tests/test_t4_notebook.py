"""Lightweight checks for the plug-and-play T4 Colab notebook.

Runs without GPU, network, ultralytics or heavy deps: validates notebook JSON,
compiles every embedded Python cell/script, and asserts the exact Drive layout,
T4 16 GB defaults, data source hooks, embedded manifest and 21-class scanner
compatibility.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import check_l4_notebook as checker

OMR_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = OMR_DIR / "colab_drum_omr_t4.ipynb"
L4_NOTEBOOK_PATH = OMR_DIR / "colab_drum_omr_l4.ipynb"
SYNTH_PATH = OMR_DIR / "drum_omr_synth.py"
PREPARE_PATH = OMR_DIR / "drum_omr_prepare.py"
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


def test_t4_notebook_is_valid_nbformat_and_has_no_outputs():
    nb = _notebook()
    assert nb["nbformat"] == 4
    assert nb.get("nbformat_minor") == 5
    assert len(nb["cells"]) == 35
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "code") == 18
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "markdown") == 17
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"code", "markdown"}
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None


def test_all_embedded_python_cells_and_scripts_compile():
    nb = _notebook()
    compiled = checker.compile_notebook(nb)
    labels = {label for label, _ in compiled}
    assert "writefile:/content/drum_omr_synth.py" in labels
    assert "writefile:/content/drum_omr_prepare.py" in labels
    assert "writefile:/content/l4_data_utils.py" in labels
    assert "writefile:/content/rhythmform_subset.py" in labels
    assert "writefile:/content/public_pages.py" in labels
    assert len(compiled) >= 15


def test_dry_run_checker_passes_for_t4_and_l4():
    t4_info = checker.run_checks(NOTEBOOK_PATH)
    assert t4_info["ok"], t4_info["errors"]
    assert t4_info["profile"] == "t4"
    assert t4_info["embedded_manifest_entries"] == 141
    l4_info = checker.run_checks(L4_NOTEBOOK_PATH)
    assert l4_info["ok"], l4_info["errors"]
    assert l4_info["profile"] == "l4"


def test_checker_cli_defaults_to_both_notebooks(capsys):
    assert checker.main([]) == 0
    out = capsys.readouterr().out
    assert "colab_drum_omr_l4.ipynb" in out
    assert "colab_drum_omr_t4.ipynb" in out

    assert checker.main(["--notebook", "t4"]) == 0
    out = capsys.readouterr().out
    assert "colab_drum_omr_t4.ipynb" in out
    assert "colab_drum_omr_l4.ipynb" not in out

    assert checker.main(["--notebook", str(NOTEBOOK_PATH)]) == 0
    out = capsys.readouterr().out
    assert "colab_drum_omr_t4.ipynb" in out


def test_exact_existing_drive_paths_and_t4_defaults():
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
        "USE_DRIVE = True",
        "FAST_RUN = False",
        'NAME = "drum_yolo11s_t4"',
        'MODEL = "yolo11s.pt"',
        "IMGSZ = 1024",
        "BATCH = 8",
        "EPOCHS = 80",
        "PATIENCE = 20",
        "WORKERS = 2",
        "AMP = True",
        "CACHE = False",
        "SEED = 42",
        'if USE_DRIVE:\n    from google.colab import drive\n    drive.mount("/content/drive")',
        "OOM_FALLBACK = False",
        "OOM_FALLBACK_IMGSZ = 960",
        "OOM_FALLBACK_BATCH = 4",
        'NAME = "drum_yolo11s_t4_fast"',
    ):
        assert needle in code, f"missing {needle!r}"
    assert "dataset_l4" not in code
    assert "dataset_l4" not in markdown
    assert "drum_yolo11m_l4" not in code
    assert "drum_yolo11m_l4" not in markdown
    assert "L4 24 GB defaults" not in code
    assert "L4 24 GB defaults" not in markdown
    assert "MyDrive/drum_omr" in markdown
    assert "BASE/dataset" in markdown or "`BASE/dataset`" in markdown
    assert "BASE/runs/drum_yolo11s_t4" in markdown
    assert "BASE/runs/drum_yolo11s_t4_val" in markdown


def test_t4_data_defaults_and_sources_unchanged():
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
        'BASE / "models"',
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

    assert "No teacher detector found" in code
    assert "skipping" in code.lower()
    assert "except Exception as exc" in code
    assert "Public drum pages step failed (continuing)" in code
    assert "DeepScoresV2 download/convert failed; continuing" in code
    assert "RhythmForm download failed (continuing)" in code
    assert 'split="train"' in code
    assert 'split="val"' not in code


def test_training_validation_export_and_oom_messages():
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
        'weights" / "last.pt"',
        "metrics.box.map50",
        "metrics.box.maps",
        'model.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=17)',
        'with_suffix(".onnx")',
        "yolo11s.pt",
        "yolo11m.pt",
        "M parameters",
        "files.upload()",
        "out of memory",
        "OOM_FALLBACK = True",
        "(imgsz=960, batch=4)",
    ):
        assert needle in code, f"missing {needle!r}"
    assert "metrics.box.map" in code
    assert "per-class mAP" in _markdown_text(nb)


def test_markdown_contains_t4_vs_l4_operational_guidance():
    md = _markdown_text(_notebook()).lower()
    for needle in (
        "drive context",
        "runtime estimate",
        "t4 16 gb memory guidance",
        "t4 16 gb vs l4 24 gb",
        "yolo11s",
        "yolo11m",
        "batch=8",
        "batch=16",
        "960",
        "pseudo-labels are not ground truth",
        "resume after",
        "teacher detector",
        "real_labels",
        "licenses",
        "cc by 4.0",
        "public_drum_pages",
        "rhythmform",
        "150k",
        "oom",
        "no secrets",
    ):
        assert needle in md, f"markdown missing guidance about {needle!r}"


def test_embedded_synth_classes_match_scanner_21_classes_exactly():
    nb = _notebook()
    embedded = checker.extract_embedded_sources(nb)
    nb_classes = checker._extract_class_list_from_source(
        embedded["/content/drum_omr_synth.py"]
    )
    repo_classes = checker._extract_class_list_from_source(
        SYNTH_PATH.read_text(encoding="utf-8")
    )
    assert nb_classes == EXPECTED_CLASSES
    assert repo_classes == EXPECTED_CLASSES
    assert len(nb_classes) == 21
    assert nb_classes == repo_classes
    assert embedded["/content/drum_omr_synth.py"].strip() == SYNTH_PATH.read_text(
        encoding="utf-8"
    ).strip()
    assert embedded["/content/drum_omr_prepare.py"].strip() == PREPARE_PATH.read_text(
        encoding="utf-8"
    ).strip()

    embedded_prepare = embedded["/content/drum_omr_prepare.py"]
    assert "DEEPSCORES_TO_DRUM" in embedded_prepare
    assert "from drum_omr_synth import CLASS_TO_ID, write_yolo_label" in embedded_prepare
    code = _code_text(nb)
    assert "verify_class_order(CLASSES)" in code
    assert "assert len(CLASSES) == 21" in code


def test_embedded_helpers_match_l4_notebook():
    t4_embedded = checker.extract_embedded_sources(_notebook())
    l4_embedded = checker.extract_embedded_sources(json.loads(
        L4_NOTEBOOK_PATH.read_text(encoding="utf-8")
    ))
    for script in (
        "/content/l4_data_utils.py",
        "/content/rhythmform_subset.py",
        "/content/public_pages.py",
    ):
        assert t4_embedded[script] == l4_embedded[script], script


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
    assert 'PUBLIC_MANIFEST_PATH = Path("/content/public_pages_manifest.json")' in code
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


def test_no_obvious_secrets_in_notebook():
    nb = _notebook()
    text = _code_text(nb) + "\n" + _markdown_text(nb)
    for token in ("api_key", "API_KEY", "HF_TOKEN", "OPENAI", "BEGIN PRIVATE KEY"):
        assert token not in text
