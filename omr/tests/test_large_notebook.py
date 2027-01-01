"""Lightweight checks for the L4 large-model notebook (YOLO11l + full RhythmForm cache)."""

from __future__ import annotations

import json
from pathlib import Path

import check_l4_notebook as checker

OMR_DIR = Path(__file__).resolve().parents[1]
LARGE_PATH = OMR_DIR / "colab_drum_omr_large_l4.ipynb"
MANIFEST_PATH = OMR_DIR / "public_drum_pages" / "manifest.json"


def _notebook() -> dict:
    return json.loads(LARGE_PATH.read_text(encoding="utf-8"))


def _code_text(nb: dict) -> str:
    return "\n".join(checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code")


def _markdown_text(nb: dict) -> str:
    return "\n".join(
        checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "markdown"
    )


def test_large_notebook_valid_nbformat_metadata_and_compiles():
    nb = _notebook()
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    assert len(nb["cells"]) == 35
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None
    compiled = checker.compile_notebook(nb)
    assert len(compiled) >= 18
    labels = {label for label, _ in compiled}
    assert "writefile:/content/rhythmform_subset.py" in labels
    assert "writefile:/content/drum_omr_synth.py" in labels


def test_large_checker_passes_for_large_profile():
    info = checker.run_checks(LARGE_PATH, profile="large")
    assert info["ok"], info["errors"]
    assert info["profile"] == "large"
    assert info["embedded_manifest_entries"] == 141
    assert checker.main(["--notebook", "large"]) == 0


def test_large_shared_drive_and_larger_model_defaults():
    nb = _notebook()
    code = _code_text(nb)
    for needle in (
        'BASE = Path("/content/drive/MyDrive/drum_omr")',
        'DATA_DIR = BASE / "dataset"',
        'RUN_ROOT = BASE / "runs"',
        'DATA_DIR / "data.yaml"',
        "/content/drum_omr_synth.py",
        "/content/drum_omr_prepare.py",
        'MODEL = "yolo11l.pt"',
        'NAME = "drum_yolo11l_l4_full"',
        'NAME = "drum_yolo11l_l4_full_fast"',
        "IMGSZ = 1024",
        "BATCH = 8",
        "EPOCHS = 100",
        "PATIENCE = 25",
        "WORKERS = 4",
        "AMP = True",
        "CACHE = False",
        "SEED = 42",
        "OOM_FALLBACK_BATCH = 4",
        "OOM_FALLBACK_IMGSZ = 960",
        "IMGSZ, BATCH = 960, 4",
        "N_SYNTH_TRAIN = 8000",
        "N_SYNTH_VAL = 800",
        "N_DS2_TRAIN = 1400",
        "N_DS2_VAL = 314",
        "RHYTHMFORM_CACHE_FULL = True",
        "RHYTHMFORM_FULL_N = 150001",
        "RHYTHMFORM_N = RHYTHMFORM_FULL_N if RHYTHMFORM_CACHE_FULL else 8000",
        "RHYTHMFORM_PSEUDO_N = 8000",
        "rf_info.get(\"image_paths\", [])[:RHYTHMFORM_PSEUDO_N]",
        "max_pages: int | None = None",
        "PUBLIC_MANIFEST_GZIP_B64",
        '"yolo11l.pt"',
    ):
        assert needle in code, f"missing {needle!r}"
    for stale in (
        'NAME = "drum_yolo11m_l4"',
        'NAME = "drum_yolo11s_t4"',
        "EPOCHS = 80",
        "PATIENCE = 20",
        "RHYTHMFORM_N = 2000",
    ):
        assert stale not in code, f"large notebook contains stale default {stale!r}"
    md = _markdown_text(nb)
    assert "5 TB" in md and "150k" in md and "YOLO11l" in md
    assert "current detector can" in md.lower() or "teacher" in md.lower()


def test_large_manifest_and_classes_match_repo():
    nb = _notebook()
    manifest, raw = checker.extract_embedded_manifest(nb)
    assert len(manifest) == 141
    assert raw == MANIFEST_PATH.read_bytes()
    classes = checker._extract_class_list_from_source(
        checker.extract_embedded_sources(nb)["/content/drum_omr_synth.py"]
    )
    assert classes == checker.EXPECTED_CLASSES


def test_large_notebook_standalone_no_private_github_dependency():
    nb = _notebook()
    text = _code_text(nb) + "\n" + _markdown_text(nb)
    assert "raw.githubusercontent.com" not in text
    assert "HarelKC" not in text
    assert "dataset_large" not in text
