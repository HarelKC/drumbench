"""Shared pytest configuration for the OMR test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OMR_DIR = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(OMR_DIR) not in sys.path:
    sys.path.insert(0, str(OMR_DIR))

MODEL_PATH = OMR_DIR / "models" / "best.onnx"
ROSANNA_PDF = OMR_DIR / "samples" / "rosanna.pdf"


@pytest.fixture(scope="session")
def model_path() -> Path:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing at {MODEL_PATH}")
    return MODEL_PATH


@pytest.fixture(scope="session")
def rosanna_pdf() -> Path:
    if not ROSANNA_PDF.is_file():
        pytest.skip(f"Sample PDF missing at {ROSANNA_PDF}")
    return ROSANNA_PDF
