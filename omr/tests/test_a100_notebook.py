"""Lightweight checks for the final A100 40 GB Colab notebook (YOLO11l)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import types
from pathlib import Path

import check_l4_notebook as checker

OMR_DIR = Path(__file__).resolve().parents[1]
A100_PATH = OMR_DIR / "colab_drum_omr_a100_final.ipynb"
L4_PATH = OMR_DIR / "colab_drum_omr_large_l4.ipynb"
MANIFEST_PATH = OMR_DIR / "public_drum_pages" / "manifest.json"
SYNTH_PATH = OMR_DIR / "drum_omr_synth.py"
PREPARE_PATH = OMR_DIR / "drum_omr_prepare.py"


def _notebook() -> dict:
    return json.loads(A100_PATH.read_text(encoding="utf-8"))


def _code_text(nb: dict) -> str:
    return "\n".join(
        checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code"
    )


def _markdown_text(nb: dict) -> str:
    return "\n".join(
        checker.cell_source(c) for c in nb["cells"] if c["cell_type"] == "markdown"
    )


def test_a100_notebook_valid_nbformat_metadata_and_compiles():
    nb = _notebook()
    assert nb["nbformat"] == 4
    assert nb.get("nbformat_minor") == 5
    assert nb["metadata"]["colab"]["gpuType"] == "A100"
    assert nb["metadata"]["accelerator"] == "GPU"
    assert len(nb["cells"]) == 35
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "code") == 18
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "markdown") == 17
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None
    compiled = checker.compile_notebook(nb)
    labels = {label for label, _ in compiled}
    assert len(compiled) >= 18
    for target in (
        "/content/drum_omr_synth.py",
        "/content/drum_omr_prepare.py",
        "/content/l4_data_utils.py",
        "/content/rhythmform_subset.py",
        "/content/public_pages.py",
    ):
        assert f"writefile:{target}" in labels


def test_a100_profile_detected_and_checker_passes():
    assert checker.detect_profile(A100_PATH) == "a100"
    info = checker.run_checks(A100_PATH)
    assert info["ok"], info["errors"]
    assert info["profile"] == "a100"
    assert info["embedded_manifest_entries"] == 141
    assert checker.main(["--notebook", "a100"]) == 0
    assert checker.main(["--notebook", str(A100_PATH)]) == 0


def test_a100_shared_drive_and_final_defaults():
    nb = _notebook()
    code = _code_text(nb)
    for needle in (
        'BASE = Path("/content/drive/MyDrive/drum_omr")',
        'DATA_DIR = BASE / "dataset"',
        'RUN_ROOT = BASE / "runs"',
        'DATA_DIR / "data.yaml"',
        'MODEL = "yolo11l.pt"',
        'NAME = "drum_yolo11l_a100_final"',
        'NAME = "drum_yolo11l_a100_final_fast"',
        "IMGSZ = 1024",
        "BATCH = 16",
        "EPOCHS = 100",
        "PATIENCE = 25",
        "WORKERS = 4",
        "AMP = True",
        "CACHE = False",
        "SEED = 42",
        "PSEUDO_BATCH = 8",
        "AUTO_RESUME = True",
        "UPLOAD_PREVIEW = False",
        "OOM_FALLBACK_IMGSZ = 960",
        "OOM_FALLBACK_BATCH = 8",
        "IMGSZ, BATCH = 960, 4",
        "GPU_PROFILE = (",
        'if GPU_PROFILE == "L4":',
        "PSEUDO_BATCH = 4",
        "OOM_FALLBACK_BATCH = 4",
        "Detected GPU:",
        "N_SYNTH_TRAIN = 8000",
        "N_SYNTH_VAL = 800",
        "N_DS2_TRAIN = 1400",
        "N_DS2_VAL = 314",
        "RHYTHMFORM_CACHE_FULL = False",
        "RHYTHMFORM_FULL_N = 150001",
        "RHYTHMFORM_N = RHYTHMFORM_FULL_N if RHYTHMFORM_CACHE_FULL else 8000",
        "RHYTHMFORM_PSEUDO_N = 8000",
        "model.train(resume=True)",
        "auto-resuming",
        "Teacher detector ready:",
        "UPLOAD_PREVIEW=False",
    ):
        assert needle in code, f"missing {needle!r}"

    # Defaults must not silently revert to older L4/T4 profiles or eager full cache.
    # (BATCH=8 / PSEUDO_BATCH=4 / OOM_FALLBACK_BATCH=4 are allowed only in the L4 auto-detect branch.)
    for stale in (
        'NAME = "drum_yolo11l_l4_full"',
        'NAME = "drum_yolo11l_l4_full_fast"',
        'NAME = "drum_yolo11m_l4"',
        'NAME = "drum_yolo11s_t4"',
        "EPOCHS = 80",
        "PATIENCE = 20",
        "RHYTHMFORM_N = 2000",
        "RHYTHMFORM_CACHE_FULL = True",
        'MODEL = "yolo11m.pt"\n',
    ):
        assert stale not in code, f"a100 notebook contains stale default {stale!r}"


def test_a100_guidance_is_credit_safe_and_free_of_stale_l4_wording():
    nb = _notebook()
    code = _code_text(nb)
    markdown = _markdown_text(nb)
    text = code + "\n" + markdown
    for needle in (
        "First time on A100",
        "A100 40 GB",
        "5 TB",
        "150k",
        "8,000-page",
        "YOLO11l",
        "2-4 hours",
        "AUTO_RESUME",
        "UPLOAD_PREVIEW",
        "PSEUDO_LABEL_ENABLED",
        "last.pt",
        "NOT ground truth",
        "L4",
        "auto-detects",
        "GPU_PROFILE",
        "PSEUDO_BATCH",
    ):
        assert needle.lower() in text.lower(), f"missing guidance token {needle!r}"
    assert "First time on L4" not in text
    assert "full L4 run" not in text
    assert "larger L4 defaults" not in text
    assert "default `2000`" not in text


def _exec_settings_cell(gpu_name: str, *, fast: bool = False, oom: bool = False) -> dict:
    """Execute the notebook settings cell with a stub torch CUDA device and temp paths."""
    nb = _notebook()
    src = checker.cell_source(nb["cells"][4])
    src = src.replace("USE_DRIVE = True", "USE_DRIVE = False", 1)
    if fast:
        src = src.replace("FAST_RUN = False", "FAST_RUN = True", 1)
    if oom:
        src = src.replace("OOM_FALLBACK = False", "OOM_FALLBACK = True", 1)

    stub = types.ModuleType("torch")
    stub.cuda = types.SimpleNamespace(
        is_available=lambda: bool(gpu_name),
        get_device_name=lambda idx=0: gpu_name,
    )
    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = stub
    try:
        with tempfile.TemporaryDirectory() as td:
            src = src.replace(
                'BASE = Path("/content/drum_omr")',
                f"BASE = Path({td!r})",
                1,
            )
            src = src.replace(
                'PUBLIC_MANIFEST_PATH = Path("/content/public_pages_manifest.json")',
                f"PUBLIC_MANIFEST_PATH = Path({td + '/manifest.json'!r})",
                1,
            )
            namespace: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "a100_settings_cell", "exec"), namespace)
            return namespace
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch


def test_a100_settings_auto_adapt_to_l4_or_a100_gpu():
    l4 = _exec_settings_cell("NVIDIA L4")
    assert l4["GPU_PROFILE"] == "L4"
    assert l4["BATCH"] == 8
    assert l4["PSEUDO_BATCH"] == 4
    assert l4["OOM_FALLBACK_BATCH"] == 4
    assert l4["IMGSZ"] == 1024
    assert l4["NAME"] == "drum_yolo11l_a100_final"
    assert l4["EPOCHS"] == 100

    l4_oom = _exec_settings_cell("NVIDIA L4", oom=True)
    assert l4_oom["GPU_PROFILE"] == "L4"
    assert l4_oom["IMGSZ"] == 960
    assert l4_oom["BATCH"] == 4
    assert l4_oom["PSEUDO_BATCH"] == 4

    l4_fast = _exec_settings_cell("NVIDIA L4", fast=True)
    assert l4_fast["GPU_PROFILE"] == "L4"
    assert l4_fast["IMGSZ"] == 960
    assert l4_fast["BATCH"] == 4
    assert l4_fast["EPOCHS"] == 8
    assert l4_fast["NAME"] == "drum_yolo11l_a100_final_fast"

    a100 = _exec_settings_cell("NVIDIA A100-SXM4-40GB")
    assert a100["GPU_PROFILE"] == "A100"
    assert a100["BATCH"] == 16
    assert a100["PSEUDO_BATCH"] == 8
    assert a100["OOM_FALLBACK_BATCH"] == 8
    assert a100["IMGSZ"] == 1024
    assert a100["NAME"] == "drum_yolo11l_a100_final"

    a100_oom = _exec_settings_cell("NVIDIA A100-SXM4-40GB", oom=True)
    assert a100_oom["GPU_PROFILE"] == "A100"
    assert a100_oom["IMGSZ"] == 960
    assert a100_oom["BATCH"] == 8


def test_a100_manifest_classes_and_helpers_match_repo():
    nb = _notebook()
    manifest, raw = checker.extract_embedded_manifest(nb)
    assert len(manifest) == 141
    assert raw == MANIFEST_PATH.read_bytes()
    embedded = checker.extract_embedded_sources(nb)
    classes = checker._extract_class_list_from_source(
        embedded["/content/drum_omr_synth.py"]
    )
    assert classes == checker.EXPECTED_CLASSES
    assert embedded["/content/drum_omr_synth.py"].strip() == SYNTH_PATH.read_text(
        encoding="utf-8"
    ).strip()
    assert embedded["/content/drum_omr_prepare.py"].strip() == PREPARE_PATH.read_text(
        encoding="utf-8"
    ).strip()
    l4_embedded = checker.extract_embedded_sources(
        json.loads(L4_PATH.read_text(encoding="utf-8"))
    )
    for script in (
        "/content/l4_data_utils.py",
        "/content/rhythmform_subset.py",
        "/content/public_pages.py",
    ):
        assert embedded[script] == l4_embedded[script], script


def test_a100_run_all_upload_preview_is_gated_and_teacher_preflight_present():
    nb = _notebook()
    upload_cells = [
        checker.cell_source(c)
        for c in nb["cells"]
        if c["cell_type"] == "code"
        and "uploaded = files.upload()" in checker.cell_source(c)
    ]
    assert len(upload_cells) == 1
    upload_src = upload_cells[0]
    assert "if files is None:" in upload_src
    assert "elif not UPLOAD_PREVIEW:" in upload_src
    assert "else:\n    uploaded = files.upload()" in upload_src
    assert upload_src.index("elif not UPLOAD_PREVIEW:") < upload_src.index(
        "files.upload()"
    )
    # The settings comment may mention files.upload(); only the gated cell calls it.
    all_code = _code_text(nb)
    assert all_code.count("uploaded = files.upload()") == 1
    code = _code_text(nb)
    assert "No existing teacher detector found yet" in code
    assert "MODELS_DIR / 'best.onnx'" in code
    assert "find_teacher(BASE, RUN_ROOT, explicit=TEACHER_PATH)" in code


def test_a100_training_cell_auto_resumes_only_before_fresh_start():
    nb = _notebook()
    train_cells = [
        checker.cell_source(c)
        for c in nb["cells"]
        if c["cell_type"] == "code" and "model.train(resume=True)" in checker.cell_source(c)
        and "data_yaml_path" in checker.cell_source(c)
    ]
    assert len(train_cells) == 1
    src = train_cells[0]
    assert 'last_path = RUN_ROOT / NAME / "weights" / "last.pt"' in src
    assert "if AUTO_RESUME and last_path.is_file():" in src
    assert "YOLO(str(last_path))" in src
    assert "else:\n        model = YOLO(MODEL)" in src
    assert "save_period=5" in src
    assert "AUTO_RESUME=False" in src
    # Separate resume cell stays explicit for manual recovery.
    assert "Resuming from:" in _code_text(nb)


def test_a100_notebook_standalone_no_private_github_or_secrets():
    nb = _notebook()
    code = _code_text(nb)
    markdown = _markdown_text(nb)
    text = code + "\n" + markdown
    assert "raw.githubusercontent.com" not in text
    assert "HarelKC" not in text
    assert "dataset_large" not in text
    for token in ("api_key", "API_KEY", "HF_TOKEN", "OPENAI", "BEGIN PRIVATE KEY"):
        assert token not in text
    for pat in (
        r"hf_[A-Za-z0-9]{20,}",
        r"sk-[A-Za-z0-9]{20,}",
        r"AIza[0-9A-Za-z_-]{30,}",
    ):
        assert not re.search(pat, text)
