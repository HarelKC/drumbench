"""Tests for multi-page batch scanning, page selection and the HTML review."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from omr import layout as layout_mod
from omr import review, scan_page
from omr.assemble import assemble_page
from omr.drum_omr_synth import render_strip


def _make_multipage_pdf(path: Path, *, num_pages: int = 3) -> Path:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    try:
        for index in range(num_pages):
            image, _ = render_strip(index + 1)
            png = io.BytesIO()
            image.save(png, format="PNG")
            scale = 72.0 / 150.0
            page = doc.new_page(
                width=max(72.0, image.width * scale),
                height=max(72.0, image.height * scale),
            )
            page.insert_image(page.rect, stream=png.getvalue())
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_parse_pages_option_forms_and_errors():
    assert scan_page.parse_pages_option(None, 4) == [1]
    assert scan_page.parse_pages_option(None, 4, default_page=3) == [3]
    assert scan_page.parse_pages_option("all", 4) == [1, 2, 3, 4]
    assert scan_page.parse_pages_option("ALL", 2) == [1, 2]
    assert scan_page.parse_pages_option("1-4", 4) == [1, 2, 3, 4]
    assert scan_page.parse_pages_option("1,3,5", 5) == [1, 3, 5]
    assert scan_page.parse_pages_option("1-2, 4 ; 2", 5) == [1, 2, 4]
    # Explicit out-of-range pages are preserved for per-page error reporting.
    assert scan_page.parse_pages_option("1,99", 2) == [1, 99]
    assert scan_page.parse_pages_option("", 4) == [1]
    with pytest.raises(ValueError):
        scan_page.parse_pages_option("0", 4)
    with pytest.raises(ValueError):
        scan_page.parse_pages_option("3-1", 4)
    with pytest.raises(ValueError):
        scan_page.parse_pages_option("one", 4)


def test_cli_html_flags_parser():
    parser = scan_page.build_arg_parser()
    default_args = parser.parse_args(["in.pdf", "--out", "out"])
    assert default_args.write_html is True
    assert default_args.pages is None
    no_html_args = parser.parse_args(
        ["in.pdf", "--out", "out", "--no-html"]
    )
    assert no_html_args.write_html is False
    explicit_html = parser.parse_args(
        ["in.pdf", "--out", "out", "--no-html", "--html"]
    )
    assert explicit_html.write_html is True


def test_multipage_pdf_batch_all_pages_output_naming(model_path, tmp_path):
    pdf_path = _make_multipage_pdf(tmp_path / "multipage.pdf", num_pages=3)
    assert layout_mod.page_count(pdf_path) == 3
    out_dir = tmp_path / "batch_out"
    summary = scan_page.run_scan_batch(
        [pdf_path],
        model_path=model_path,
        out_dir=out_dir,
        pages="all",
        name="Batch Test",
        time_sig=(4, 4),
        conf=0.25,
        progress=False,
    )
    assert summary["multi_mode"] is True
    assert summary["planned_pages"] == 3
    assert summary["succeeded"] == 3
    assert summary["failed"] == 0
    assert summary["elapsed_seconds"] >= 0.0
    assert summary["input_page_counts"][str(pdf_path)] == 3
    assert summary["batch_summary_path"]
    batch_json = Path(summary["batch_summary_path"])
    assert batch_json.is_file()
    payload = json.loads(batch_json.read_text(encoding="utf-8"))
    assert payload["planned_pages"] == 3
    assert payload["succeeded"] == 3
    assert [item["page"] for item in payload["items"]] == [1, 2, 3]
    assert not (out_dir / "chart.json").exists()

    for page_number, item in enumerate(summary["items"], start=1):
        assert item["ok"] is True
        assert item["page"] == page_number
        expected_dir = out_dir / f"batch-test-p{page_number}"
        assert Path(item["out_dir"]) == expected_dir
        assert expected_dir.is_dir()
        assert Path(item["musicxml_path"]).is_file()
        assert Path(item["musicxml_path"]).parent == expected_dir
        assert Path(item["chart_json_path"]).is_file()
        assert Path(item["detections_json_path"]).is_file()
        assert Path(item["score_json_path"]).is_file()
        assert Path(item["debug_path"]).is_file()
        review_path = Path(item["review_html_path"])
        assert review_path.is_file()
        assert review_path.parent == expected_dir
        assert review_path.name == "batch-test-review.html"
        html_text = review_path.read_text(encoding="utf-8")
        assert "data:image/jpeg;base64," in html_text
        assert "data:image/png;base64," in html_text
        assert 'id="measures"' in html_text
        assert "http://" not in html_text and "https://" not in html_text


def test_multipage_page_range_and_failure_handling(model_path, tmp_path):
    pdf_path = _make_multipage_pdf(tmp_path / "ranges.pdf", num_pages=3)
    out_dir = tmp_path / "range_out"
    summary = scan_page.run_scan_batch(
        [pdf_path],
        model_path=model_path,
        out_dir=out_dir,
        pages="1,3,9",
        name="Range Test",
        time_sig=(4, 4),
        conf=0.25,
    )
    assert summary["planned_pages"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert [item["page"] for item in summary["items"]] == [1, 3, 9]
    assert (out_dir / "range-test-p1" / "chart.json").is_file()
    assert (out_dir / "range-test-p3" / "chart.json").is_file()
    assert not (out_dir / "range-test-p9").exists()
    failed = summary["items"][2]
    assert failed["ok"] is False
    assert "out of range" in failed["error"]
    payload = json.loads(
        Path(summary["batch_summary_path"]).read_text(encoding="utf-8")
    )
    assert payload["failed"] == 1
    assert payload["warnings"] and "out of range" in payload["warnings"][0]

    # CLI reports the per-page failure, still finishes other pages and prints
    # input page count / timing / per-page summary lines.
    cli_out = tmp_path / "cli_batch_out"
    rc = scan_page.main(
        [
            str(pdf_path),
            "--model",
            str(model_path),
            "--out",
            str(cli_out),
            "--pages",
            "2,9",
            "--name",
            "CLI Batch",
            "--time-sig",
            "4/4",
            "--conf",
            "0.25",
        ]
    )
    assert rc == 0
    assert (cli_out / "cli-batch-p2" / "chart.json").is_file()
    assert (cli_out / "batch_summary.json").is_file()


def test_batch_cli_multiple_inputs_and_reporting(model_path, tmp_path, capsys):
    image, _ = render_strip(1)
    image_path = tmp_path / "page_a.png"
    image.save(image_path)
    missing = tmp_path / "missing.pdf"
    out_dir = tmp_path / "out"
    rc = scan_page.main(
        [
            str(image_path),
            str(missing),
            "--model",
            str(model_path),
            "--out",
            str(out_dir),
            "--name",
            "Multi Input",
            "--pages",
            "all",
            "--time-sig",
            "4/4",
            "--conf",
            "0.25",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "OMR batch scan complete" in captured.out
    assert "2 file(s)" in captured.out
    assert "page_a.png" in captured.out and "page(s)" in captured.out
    assert "missing.pdf" in captured.out and "unknown page count" in captured.out
    assert "2 planned, 1 OK, 1 failed" in captured.out
    assert "total time:" in captured.out
    assert "FAILED" in captured.out
    # Multi-input runs write per-page subdirectories and a batch summary.
    assert (out_dir / "page-a-p1" / "chart.json").is_file()
    assert list((out_dir / "page-a-p1").glob("*-review.html"))
    assert (out_dir / "batch_summary.json").is_file()
    payload = json.loads(
        (out_dir / "batch_summary.json").read_text(encoding="utf-8")
    )
    assert payload["succeeded"] == 1
    assert payload["failed"] == 1
    assert payload["input_page_counts"][str(image_path)] == 1
    assert "error" in payload["input_page_counts"][str(missing)]


def test_review_html_self_contained_without_model(tmp_path):
    image, _ = render_strip(1)
    page = layout_mod.analyze_layout(np.asarray(image))
    # Build an assembly without the ONNX model (empty detections + a
    # multi-rest override so the review has expansion rows to display).
    result = assemble_page(
        page,
        [],
        name="Review Test",
        time_sig=(4, 4),
        auto_pickup=False,
        detect_multi_rests=False,
        multi_rest_counts={0: 2},
    )
    time_sig = {
        "mode": "explicit",
        "time_sig": "4/4",
        "numerator": 4,
        "denominator": 4,
        "confidence": 1.0,
        "uncertain": False,
        "source": "cli",
        "candidates": [],
    }
    musicxml_path = tmp_path / "review-test.musicxml"
    musicxml_path.write_text("<score-partwise/>", encoding="utf-8")
    report_path = tmp_path / "review-test-review.html"
    written = review.write_review_report(
        report_path,
        layout=page,
        detections=[],
        assembly=result,
        rhythm_summary=result.rhythm_summary,
        time_signature=time_sig,
        musicxml_validation={"valid": True, "errors": []},
        title="Review Test",
        input_path="synthetic.png",
        page=1,
        musicxml_path=musicxml_path,
        debug_path=None,
    )
    assert written == report_path
    html_text = report_path.read_text(encoding="utf-8")

    # Valid-ish standalone structure.
    assert html_text.startswith("<!DOCTYPE html>")
    assert html_text.count("<html") == 1
    assert "</html>" in html_text
    assert "<body>" in html_text and "</body>" in html_text
    assert "<style>" in html_text and "<script>" in html_text

    # Required review sections.
    for section in (
        'id="time-signature"',
        'id="multi-rests"',
        'id="warnings"',
        'id="measures"',
        'id="events"',
        'id="outputs"',
    ):
        assert section in html_text
    assert "Time signature" in html_text
    assert "4/4" in html_text
    assert "Multi-rest" in html_text
    assert "Pickup" in html_text
    assert "Per-measure events, voices, rests and triplets" in html_text
    assert "full-bar rest" in html_text
    assert "review-test.musicxml" in html_text
    assert "Original page" in html_text and "Detection overlay" in html_text

    # Embedded base64 images, no external assets or network references.
    assert "data:image/jpeg;base64," in html_text
    matches = re.findall(
        r'data:image/jpeg;base64,([A-Za-z0-9+/=]+)', html_text
    )
    assert matches
    decoded = base64.b64decode(matches[0])
    assert decoded[:2] == b"\xff\xd8"  # JPEG SOI marker
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<script src" not in html_text
    assert "<link" not in html_text
    assert "url(" not in html_text
