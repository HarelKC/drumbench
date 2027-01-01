#!/usr/bin/env python3
"""Dry-run validator for the plug-and-play L4/T4 Colab notebooks.

Validates ``omr/colab_drum_omr_l4.ipynb``, ``omr/colab_drum_omr_t4.ipynb``,
``omr/colab_drum_omr_large_l4.ipynb`` and/or
``omr/colab_drum_omr_a100_final.ipynb``.  Checks nbformat-4 JSON, no stored outputs,
compiles every embedded Python cell/``%%writefile`` script with ``compile()``,
verifies the exact 21-class compatibility against ``omr/drum_omr_synth.py``,
checks the embedded public-pages manifest, and enforces the profile defaults
(L4 24 GB vs T4 16 GB).  Requires only the standard library (no training,
downloads, GPU or third-party imports).

Usage:
    python3 omr/check_l4_notebook.py                  # validate all notebooks
    python3 omr/check_l4_notebook.py --notebook t4
    python3 omr/check_l4_notebook.py --notebook large
    python3 omr/check_l4_notebook.py --notebook a100
    python3 omr/check_l4_notebook.py --notebook omr/colab_drum_omr_t4.ipynb
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import json
import re
import sys
from pathlib import Path

OMR_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATHS = {
    "l4": OMR_DIR / "colab_drum_omr_l4.ipynb",
    "t4": OMR_DIR / "colab_drum_omr_t4.ipynb",
    "large": OMR_DIR / "colab_drum_omr_large_l4.ipynb",
    "a100": OMR_DIR / "colab_drum_omr_a100_final.ipynb",
}
NOTEBOOK_PATH = NOTEBOOK_PATHS["l4"]
T4_NOTEBOOK_PATH = NOTEBOOK_PATHS["t4"]
LARGE_NOTEBOOK_PATH = NOTEBOOK_PATHS["large"]
A100_NOTEBOOK_PATH = NOTEBOOK_PATHS["a100"]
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

COMMON_REQUIRED_IN_CODE = [
    'BASE = Path("/content/drive/MyDrive/drum_omr")',
    'DATA_DIR = BASE / "dataset"',
    'RUN_ROOT = BASE / "runs"',
    "/content/drum_omr_synth.py",
    "/content/drum_omr_prepare.py",
    "IMGSZ = 1024",
    "AMP = True",
    "CACHE = False",
    "SEED = 42",
    "N_DS2_TRAIN = 1400",
    "N_DS2_VAL = 314",
    "PSEUDO_CONF = 0.65",
    "FAST_RUN = False",
    "OOM_FALLBACK_IMGSZ = 960",
    "PUBLIC_MANIFEST_URL = None",
    'PUBLIC_MANIFEST_PATH = Path("/content/public_pages_manifest.json")',
    "PUBLIC_MANIFEST_GZIP_B64",
    "gzip.decompress(base64.b64decode(PUBLIC_MANIFEST_GZIP_B64))",
    "PUBLIC_MANIFEST_PATH.write_bytes(_manifest_bytes)",
    'MANIFEST_PATH_DEFAULT = "/content/public_pages_manifest.json"',
    "fetch_manifest(PUBLIC_MANIFEST_URL or PUBLIC_MANIFEST_PATH, manifest_dest, timeout=30.0)",
    "from ultralytics import YOLO",
    "model.train(resume=True)",
    "fliplr=0.0",
    "mosaic=0.0",
    "mixup=0.0",
    "degrees=0.0",
    "hsv_v=0.15",
    "opset=17",
]

PROFILE_REQUIRED_IN_CODE = {
    "l4": [
        'NAME = "drum_yolo11m_l4"',
        'MODEL = "yolo11m.pt"',
        "BATCH = 16",
        "WORKERS = 4",
        "OOM_FALLBACK_BATCH = 8",
        "EPOCHS = 80",
        "PATIENCE = 20",
        "N_SYNTH_TRAIN = 6000",
        "N_SYNTH_VAL = 800",
        "RHYTHMFORM_N = 2000",
    ],
    "t4": [
        'NAME = "drum_yolo11s_t4"',
        'MODEL = "yolo11s.pt"',
        "BATCH = 8",
        "WORKERS = 2",
        "OOM_FALLBACK_BATCH = 4",
        "EPOCHS = 80",
        "PATIENCE = 20",
        "N_SYNTH_TRAIN = 6000",
        "N_SYNTH_VAL = 800",
        "RHYTHMFORM_N = 2000",
    ],
    "large": [
        'NAME = "drum_yolo11l_l4_full"',
        'NAME = "drum_yolo11l_l4_full_fast"',
        'MODEL = "yolo11l.pt"',
        "BATCH = 8",
        "WORKERS = 4",
        "OOM_FALLBACK_BATCH = 4",
        "EPOCHS = 100",
        "PATIENCE = 25",
        "N_SYNTH_TRAIN = 8000",
        "N_SYNTH_VAL = 800",
        "RHYTHMFORM_CACHE_FULL = True",
        "RHYTHMFORM_FULL_N = 150001",
        "RHYTHMFORM_PSEUDO_N = 8000",
        "RHYTHMFORM_N = RHYTHMFORM_FULL_N if RHYTHMFORM_CACHE_FULL else 8000",
        "IMGSZ, BATCH = 960, 4",
    ],
    "a100": [
        'NAME = "drum_yolo11l_a100_final"',
        'NAME = "drum_yolo11l_a100_final_fast"',
        'MODEL = "yolo11l.pt"',
        "BATCH = 16",
        "WORKERS = 4",
        "OOM_FALLBACK_BATCH = 8",
        "EPOCHS = 100",
        "PATIENCE = 25",
        "N_SYNTH_TRAIN = 8000",
        "N_SYNTH_VAL = 800",
        "RHYTHMFORM_CACHE_FULL = False",
        "RHYTHMFORM_FULL_N = 150001",
        "RHYTHMFORM_PSEUDO_N = 8000",
        "RHYTHMFORM_N = RHYTHMFORM_FULL_N if RHYTHMFORM_CACHE_FULL else 8000",
        "IMGSZ, BATCH = 960, 4",
        "AUTO_RESUME = True",
        "UPLOAD_PREVIEW = False",
        "GPU_PROFILE = (",
        'if GPU_PROFILE == "L4":',
        "PSEUDO_BATCH = 4",
        "OOM_FALLBACK_BATCH = 4",
        "Detected GPU:",
    ],
}

PROFILE_GPU = {"l4": "L4", "t4": "T4", "large": "L4", "a100": "A100"}

PROFILE_GUIDANCE_TOKENS = {
    "l4": ("pseudo-label", "CC BY 4.0", "resume", "real_labels", "L4", "OOM"),
    "t4": (
        "pseudo-label",
        "CC BY 4.0",
        "resume",
        "real_labels",
        "T4",
        "16 GB",
        "L4",
        "24 GB",
        "yolo11s",
        "yolo11m",
        "batch=8",
        "960",
        "OOM",
    ),
    "large": (
        "pseudo-label",
        "CC BY 4.0",
        "resume",
        "real_labels",
        "L4",
        "24 GB",
        "OOM",
        "yolo11l",
        "yolo11m",
        "150k",
        "5 TB",
        "rhythmform_cache_full",
        "batch=8",
        "960",
    ),
    "a100": (
        "pseudo-label",
        "CC BY 4.0",
        "resume",
        "real_labels",
        "A100",
        "40 GB",
        "OOM",
        "yolo11l",
        "yolo11m",
        "150k",
        "5 TB",
        "rhythmform_cache_full",
        "batch=16",
        "960",
        "auto_resume",
        "upload_preview",
        "2-4",
        "l4",
        "auto-detects",
        "batch=8",
        "pseudo_batch = 4",
        "gpu_profile",
    ),
}

PROFILE_RUN_NAMES = {
    "l4": "drum_yolo11m_l4",
    "t4": "drum_yolo11s_t4",
    "large": "drum_yolo11l_l4_full",
    "a100": "drum_yolo11l_a100_final",
}

PROFILE_FORBIDDEN_TEXT = {
    "l4": (),
    "t4": (
        "drum_yolo11m_l4",
        "L4 24 GB defaults",
        "L4 / 24 GB plug-and-play",
    ),
    "large": (
        'NAME = "drum_yolo11m_l4"',
        'NAME = "drum_yolo11s_t4"',
    ),
    "a100": (
        'NAME = "drum_yolo11l_l4_full"',
        'NAME = "drum_yolo11l_l4_full_fast"',
        'NAME = "drum_yolo11m_l4"',
        'NAME = "drum_yolo11s_t4"',
        "First time on L4",
        "full L4 run",
        "default `2000`",
        "change `BATCH = 8` for L4",
    ),
}


def load_notebook(path: Path = NOTEBOOK_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def detect_profile(notebook_path: Path) -> str:
    name = Path(notebook_path).name.lower()
    if "a100" in name:
        return "a100"
    if "large" in name:
        return "large"
    if "t4" in name:
        return "t4"
    return "l4"


def compile_python_source(source: str, label: str) -> None:
    """Compile a notebook cell body, stripping Colab shell/pip magic lines."""
    lines = source.splitlines()
    cleaned: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            # Keep line numbers by replacing magic with a pass at same indent.
            indent = line[: len(line) - len(stripped)]
            cleaned.append(indent + "pass")
        else:
            cleaned.append(line)
    code = "\n".join(cleaned) + "\n"
    compile(code, label, "exec")


def compile_notebook(nb: dict) -> list[tuple[str, str]]:
    """Compile every code cell. Returns [(label, compiled_source)]."""
    compiled: list[tuple[str, str]] = []
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = cell_source(cell)
        if src.startswith("%%writefile"):
            first, _, body = src.partition("\n")
            match = re.search(r"%%writefile\s+(\S+)", first)
            target = match.group(1) if match else f"cell_{idx}"
            label = f"writefile:{target}"
            compile(body, label, "exec")
            compiled.append((label, body))
        else:
            label = f"cell_{idx}"
            compile_python_source(src, label)
            compiled.append((label, src))
    return compiled


def _extract_class_list_from_source(source: str) -> list[str]:
    tree = ast.parse(source)
    for node in tree.body:
        target_names = []
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names = [node.target.id]
            value = node.value
        elif isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        else:
            continue
        if "CLASSES" in target_names and value is not None:
            parsed = ast.literal_eval(value)
            return list(parsed)
    raise ValueError("CLASSES assignment not found")


def extract_embedded_manifest(nb: dict) -> tuple[dict | list, bytes]:
    """Decode the gzip+base64 manifest constant embedded in the notebook."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell_source(cell)
        if src.startswith("%%writefile"):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if any(
                isinstance(t, ast.Name) and t.id == "PUBLIC_MANIFEST_GZIP_B64"
                for t in node.targets
            ):
                encoded = ast.literal_eval(node.value)
                raw = gzip.decompress(base64.b64decode(encoded))
                return json.loads(raw.decode("utf-8")), raw
    raise ValueError("PUBLIC_MANIFEST_GZIP_B64 assignment not found")


def extract_embedded_sources(nb: dict) -> dict[str, str]:
    embedded: dict[str, str] = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell_source(cell)
        if src.startswith("%%writefile"):
            first, _, body = src.partition("\n")
            match = re.search(r"%%writefile\s+(\S+)", first)
            if match:
                embedded[match.group(1)] = body
    return embedded


def run_checks(notebook_path: Path = NOTEBOOK_PATH, profile: str | None = None) -> dict:
    notebook_path = Path(notebook_path)
    if profile is None:
        profile = detect_profile(notebook_path)
    if profile not in NOTEBOOK_PATHS:
        raise ValueError(f"unknown notebook profile: {profile!r}")
    errors: list[str] = []
    nb = load_notebook(notebook_path)
    if nb.get("nbformat") != 4:
        errors.append(f"expected nbformat 4, got {nb.get('nbformat')!r}")
    cells = nb.get("cells", [])
    if not isinstance(cells, list) or not cells:
        errors.append("notebook has no cells")
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                errors.append(f"code cell {idx} has stored outputs")
            if cell.get("execution_count") is not None:
                errors.append(f"code cell {idx} has execution_count")
    expected_gpu = PROFILE_GPU[profile]
    gpu_type = str(nb.get("metadata", {}).get("colab", {}).get("gpuType", ""))
    if expected_gpu not in gpu_type.upper():
        errors.append(
            f"expected Colab metadata gpuType {expected_gpu!r}, got {gpu_type!r}"
        )
    try:
        compiled = compile_notebook(nb)
    except SyntaxError as exc:
        errors.append(f"embedded Python syntax error: {exc}")
        compiled = []

    embedded = extract_embedded_sources(nb)
    synth_body = embedded.get("/content/drum_omr_synth.py")
    if synth_body is None:
        errors.append("missing %%writefile /content/drum_omr_synth.py cell")
    else:
        try:
            embedded_classes = _extract_class_list_from_source(synth_body)
            if embedded_classes != EXPECTED_CLASSES:
                errors.append(
                    f"embedded CLASSES mismatch: {embedded_classes!r}"
                )
            repo_classes = _extract_class_list_from_source(
                SYNTH_PATH.read_text(encoding="utf-8")
            )
            if embedded_classes != repo_classes:
                errors.append(
                    "embedded CLASSES != omr/drum_omr_synth.py CLASSES"
                )
        except Exception as exc:
            errors.append(f"could not parse embedded CLASSES: {exc}")
    if "/content/drum_omr_prepare.py" not in embedded:
        errors.append("missing %%writefile /content/drum_omr_prepare.py cell")
    if SYNTH_PATH.is_file() and synth_body is not None:
        repo_synth = SYNTH_PATH.read_text(encoding="utf-8")
        if synth_body.strip() != repo_synth.strip():
            errors.append("embedded drum_omr_synth.py differs from repo copy")
    prepare_body = embedded.get("/content/drum_omr_prepare.py")
    if PREPARE_PATH.is_file() and prepare_body is not None:
        if prepare_body.strip() != PREPARE_PATH.read_text(encoding="utf-8").strip():
            errors.append("embedded drum_omr_prepare.py differs from repo copy")

    all_code = "\n".join(cell_source(c) for c in cells if c.get("cell_type") == "code")
    all_md = "\n".join(cell_source(c) for c in cells if c.get("cell_type") == "markdown")
    all_text = all_code + "\n" + all_md

    embedded_manifest_entries = None
    try:
        embedded_manifest, embedded_manifest_raw = extract_embedded_manifest(nb)
        if not isinstance(embedded_manifest, list):
            errors.append("embedded public manifest is not a list of entries")
        else:
            embedded_manifest_entries = len(embedded_manifest)
            if len(embedded_manifest) != 141:
                errors.append(
                    f"embedded public manifest expected 141 entries, got {len(embedded_manifest)}"
                )
        if MANIFEST_PATH.is_file():
            repo_raw = MANIFEST_PATH.read_bytes()
            repo_manifest = json.loads(repo_raw.decode("utf-8"))
            if embedded_manifest != repo_manifest:
                errors.append("embedded public manifest payload differs from omr/public_drum_pages/manifest.json")
            if embedded_manifest_raw != repo_raw:
                errors.append("embedded public manifest raw bytes differ from omr/public_drum_pages/manifest.json")
    except Exception as exc:
        errors.append(f"could not decode embedded public manifest: {exc}")

    required_in_code = list(COMMON_REQUIRED_IN_CODE)
    required_in_code.extend(PROFILE_REQUIRED_IN_CODE[profile])
    for needle in required_in_code:
        if needle not in all_code:
            errors.append(f"required code string missing: {needle!r}")
    if "dataset_l4" in all_code or "dataset_l4" in all_md:
        errors.append("notebook must use shared DATA_DIR=BASE/'dataset', not dataset_l4")
    expected_run_name = PROFILE_RUN_NAMES[profile]
    if expected_run_name not in all_code:
        errors.append(f"run NAME {expected_run_name} missing")
    for needle in PROFILE_FORBIDDEN_TEXT[profile]:
        if needle in all_code or needle in all_md:
            errors.append(f"stale/mismatched profile text found in {profile} notebook: {needle!r}")
    hay = all_text.lower()
    for needle in PROFILE_GUIDANCE_TOKENS[profile]:
        if needle.lower() not in hay:
            errors.append(f"expected guidance token missing: {needle!r}")
    # The notebook must be standalone: no private repo / raw GitHub manifest dependency.
    if "raw.githubusercontent.com" in all_code or "raw.githubusercontent.com" in all_md:
        errors.append("notebook must not depend on raw.githubusercontent.com")
    if "HarelKC" in all_code or "HarelKC" in all_md:
        errors.append("notebook must not reference private HarelKC repo URLs")
    # Simple secret scan (no keys in notebook).
    secret_patterns = [r"hf_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}", r"AIza[0-9A-Za-z_-]{30,}"]
    for pat in secret_patterns:
        if re.search(pat, all_code + all_md):
            errors.append(f"possible secret matching {pat}")

    return {
        "ok": not errors,
        "errors": errors,
        "notebook": str(notebook_path),
        "profile": profile,
        "cells": len(cells),
        "code_cells": sum(1 for c in cells if c.get("cell_type") == "code"),
        "markdown_cells": sum(1 for c in cells if c.get("cell_type") == "markdown"),
        "compiled_units": len(compiled),
        "embedded_scripts": sorted(embedded),
        "embedded_manifest_entries": embedded_manifest_entries,
    }


def resolve_notebook(spec: str) -> Path:
    key = spec.lower()
    if key in NOTEBOOK_PATHS:
        return NOTEBOOK_PATHS[key]
    candidate = Path(spec)
    if candidate.is_file():
        return candidate
    in_omr = OMR_DIR / spec
    if in_omr.is_file():
        return in_omr
    raise FileNotFoundError(f"notebook not found: {spec!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook",
        action="append",
        nargs="+",
        default=None,
        help="Notebook path or profile name (l4/t4/large/a100); repeatable. Default: validate all.",
    )
    args = parser.parse_args(argv)
    specs: list[str] = []
    if args.notebook:
        for group in args.notebook:
            specs.extend(group)
    else:
        specs = ["l4", "t4", "large", "a100"]

    overall_ok = True
    for spec in specs:
        try:
            notebook_path = resolve_notebook(spec)
        except FileNotFoundError as exc:
            print("FAILED:", exc)
            overall_ok = False
            continue
        info = run_checks(notebook_path)
        if info["ok"]:
            print(
                f"OK [{info['profile'].upper()}]: {notebook_path.name} | cells={info['cells']} "
                f"(code={info['code_cells']}, md={info['markdown_cells']}) | "
                f"compiled Python units={info['compiled_units']}"
            )
            print("embedded scripts:", ", ".join(info["embedded_scripts"]))
            print("embedded public manifest entries:", info["embedded_manifest_entries"])
            print("21-class compatibility: OK")
        else:
            overall_ok = False
            print(f"FAILED [{info['profile'].upper()}]:", notebook_path)
            for err in info["errors"]:
                print(" -", err)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
