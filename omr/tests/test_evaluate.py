"""Deterministic unit and optional model tests for omr.evaluate."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from omr import evaluate
from omr.drum_omr_synth import CLASSES
from omr.evaluate import (
    BenchmarkMetrics,
    box_iou,
    build_parser,
    build_report,
    compute_strip_metrics,
    evaluate_detection,
    evaluate_pipeline,
    format_per_class_table,
    main,
    match_boxes,
    parse_seed_spec,
    render_benchmark_strip,
    render_markdown_report,
    summarize_pipeline,
    write_reports,
)
from omr.infer import Detection

OMR_DIR = Path(__file__).resolve().parents[1]


def _resolve_model_path() -> Path | None:
    env = os.environ.get("OMR_MODEL_PATH", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(OMR_DIR / "models" / "best.onnx")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


MODEL_PATH = _resolve_model_path()

A = "notehead_normal_filled"
X = "notehead_x"
B = "barline"


def _det(cls: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(CLASSES.index(cls), cls, conf, x1, y1, x2, y2)


def _sample_gt():
    return [
        (A, 0.0, 0.0, 10.0, 10.0),
        (A, 20.0, 0.0, 30.0, 10.0),
        (A, 40.0, 0.0, 50.0, 10.0),
        (X, 60.0, 0.0, 70.0, 10.0),
        (B, 80.0, 0.0, 82.0, 10.0),
    ]


def _sample_preds():
    return [
        _det(A, 0.95, 0, 0, 10, 10),
        _det(A, 0.90, 21, 0, 31, 10),  # IoU 90/110 with middle A GT
        _det(X, 0.85, 40, 0, 50, 10),  # wrong class, matches third A spatially
        _det(X, 0.80, 60, 0, 70, 10),
        _det(X, 0.70, 100, 0, 110, 10),  # extra false positive
        _det(B, 0.60, 80, 0, 82, 10),
    ]


def _sample_summary():
    metrics = BenchmarkMetrics()
    metrics.update(compute_strip_metrics(_sample_gt(), _sample_preds(), 0.3))
    return metrics.summary()


def test_box_iou_known_values_and_zero_area():
    box = (0.0, 0.0, 10.0, 10.0)
    assert box_iou(box, box) == pytest.approx(1.0)
    assert box_iou(box, (20.0, 20.0, 30.0, 30.0)) == 0.0
    # Half width overlap: intersection 50, union 150.
    assert box_iou(box, (5.0, 0.0, 15.0, 10.0)) == pytest.approx(50.0 / 150.0)
    # Corner overlap: intersection 25, union 175.
    assert box_iou(box, (5.0, 5.0, 15.0, 15.0)) == pytest.approx(25.0 / 175.0)
    assert box_iou((0.0, 0.0, 0.0, 10.0), box) == 0.0
    assert box_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)


def test_match_boxes_one_to_one_threshold_and_score_tiebreak():
    gt = [(0.0, 0.0, 10.0, 10.0), (8.0, 0.0, 18.0, 10.0)]
    pred = [(0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)]
    matches = match_boxes(gt, pred, 0.3)
    assert [(gi, pi) for gi, pi, _iou in matches] == [(0, 0), (1, 1)]
    assert matches[0][2] == pytest.approx(1.0)
    # Second pair overlap 80 / union 120.
    assert matches[1][2] == pytest.approx(80.0 / 120.0)
    # Higher threshold drops the second pair.
    assert [(gi, pi) for gi, pi, _ in match_boxes(gt, pred, 0.8)] == [(0, 0)]
    # Two duplicate predictions compete for one GT box: higher score wins.
    duplicate = match_boxes(
        [(0.0, 0.0, 10.0, 10.0)],
        [(0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)],
        0.3,
        pred_scores=[0.2, 0.9],
    )
    assert len(duplicate) == 1
    assert duplicate[0][1] == 1
    with pytest.raises(ValueError):
        match_boxes(gt, pred, 0.3, pred_scores=[0.9])


def test_compute_strip_metrics_per_class_micro_confusion_and_count_errors():
    strip = compute_strip_metrics(_sample_gt(), _sample_preds(), 0.3)
    assert strip["gt"] == 5
    assert strip["pred"] == 6
    assert (strip["tp"], strip["fp"], strip["fn"]) == (4, 2, 1)

    per_class = strip["per_class"]
    assert per_class[A] == {"gt": 3, "pred": 2, "tp": 2, "fp": 0, "fn": 1}
    assert per_class[X] == {"gt": 1, "pred": 3, "tp": 1, "fp": 2, "fn": 0}
    assert per_class[B] == {"gt": 1, "pred": 1, "tp": 1, "fp": 0, "fn": 0}
    assert per_class["accent"] == {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}

    assert strip["spatial_matched"] == 5
    assert strip["mismatched_pairs"] == [
        {"gt_class": A, "pred_class": X, "count": 1}
    ]
    assert strip["confusion"][A][A] == 2
    assert strip["confusion"][A][X] == 1
    assert strip["confusion"][B][B] == 1

    metrics = BenchmarkMetrics()
    metrics.update(strip)
    summary = metrics.summary()
    assert summary["strips"] == 1

    micro = summary["micro"]
    assert (micro["gt"], micro["pred"], micro["tp"], micro["fp"], micro["fn"]) == (
        5,
        6,
        4,
        2,
        1,
    )
    assert micro["precision"] == pytest.approx(4.0 / 6.0, abs=1e-6)
    assert micro["recall"] == pytest.approx(4.0 / 5.0, abs=1e-6)
    assert micro["f1"] == pytest.approx(8.0 / 11.0, abs=1e-6)

    noteheads = summary["noteheads"]
    assert (noteheads["gt"], noteheads["pred"], noteheads["tp"]) == (4, 5, 3)
    assert noteheads["precision"] == pytest.approx(3.0 / 5.0, abs=1e-6)
    assert noteheads["recall"] == pytest.approx(3.0 / 4.0, abs=1e-6)
    assert noteheads["f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)

    assert summary["per_class"][A]["count_error"] == -1
    assert summary["per_class"][A]["abs_count_error"] == 1
    assert summary["per_class"][X]["count_error"] == 2
    count_errors = summary["class_count_errors"]
    assert count_errors["total_signed"] == 1
    assert count_errors["total_abs"] == 3
    assert count_errors["per_class"][A] == {
        "gt": 3,
        "pred": 2,
        "signed": -1,
        "abs": 1,
    }
    assert summary["class_confusion_mismatches"] == [
        {"gt_class": A, "pred_class": X, "count": 1}
    ]
    assert summary["spatial"]["matched"] == 5
    assert summary["spatial"]["precision"] == pytest.approx(5.0 / 6.0, abs=1e-6)
    assert summary["spatial"]["recall"] == pytest.approx(1.0)


def test_iou_threshold_is_configurable_and_accumulation_sums_strips():
    # Middle A pair has IoU 90/110 ~= 0.818, so it fails at 0.85.
    strict = compute_strip_metrics(_sample_gt(), _sample_preds(), 0.85)
    assert strict["per_class"][A]["tp"] == 1
    assert strict["per_class"][A]["fp"] == 1
    assert strict["per_class"][A]["fn"] == 2
    assert strict["spatial_matched"] == 4
    assert strict["tp"] + strict["fp"] + strict["fn"] > 0

    metrics = BenchmarkMetrics()
    strip = compute_strip_metrics(_sample_gt(), _sample_preds(), 0.3)
    metrics.update(strip)
    metrics.update(strict)
    summary = metrics.summary()
    assert summary["strips"] == 2
    assert summary["micro"]["gt"] == 10
    assert summary["micro"]["pred"] == 12
    assert summary["micro"]["tp"] == 7
    assert summary["micro"]["fp"] == 5
    assert summary["micro"]["fn"] == 3


def test_parse_seed_spec_ranges_lists_dedup_and_errors():
    assert parse_seed_spec("5000-5003") == [5000, 5001, 5002, 5003]
    assert parse_seed_spec("1-2,4, 6-7") == [1, 2, 4, 6, 7]
    assert parse_seed_spec("7") == [7]
    assert parse_seed_spec("5,5,4-5") == [5, 4]
    assert parse_seed_spec(" 0 - 2 ") == [0, 1, 2]
    for bad in ("", "   ", "abc", "5-3", "-1", "1-", "1--2", "1,foo"):
        with pytest.raises(ValueError):
            parse_seed_spec(bad)


def test_render_benchmark_strip_augment_is_deterministic_and_transform_is_consistent():
    img_a, labels_a = render_benchmark_strip(5000, augment=False)
    img_a2, labels_a2 = render_benchmark_strip(5000, augment=False)
    assert labels_a == labels_a2
    assert np.array_equal(np.asarray(img_a), np.asarray(img_a2))

    aug1, labels1 = render_benchmark_strip(5000, augment=True)
    aug2, labels2 = render_benchmark_strip(5000, augment=True)
    assert labels1 == labels2
    assert labels1
    assert aug1.size == img_a.size
    assert np.array_equal(np.asarray(aug1), np.asarray(aug2))
    width, height = aug1.size
    for name, x1, y1, x2, y2 in labels1:
        assert name in CLASSES
        assert 0.0 <= x1 < x2 <= float(width)
        assert 0.0 <= y1 < y2 <= float(height)


def test_report_json_markdown_output_format_and_cli_parsing(tmp_path):
    metrics = BenchmarkMetrics()
    metrics.update(compute_strip_metrics(_sample_gt(), _sample_preds(), 0.3))
    detection = {
        "strips": [
            {
                "seed": 5000,
                "image_size": [900, 337],
                "gt": 5,
                "pred": 6,
                "tp": 4,
                "fp": 2,
                "fn": 1,
                "spatial_matched": 5,
                "mismatched_pairs": [
                    {"gt_class": A, "pred_class": X, "count": 1}
                ],
            }
        ],
        "summary": metrics.summary(),
    }
    pipeline_result = {
        "seed": 1,
        "ok": True,
        "checks": {
            "systems": True,
            "layout_bars": True,
            "parsed_bars": True,
            "events": True,
            "musicxml_valid": True,
        },
        "systems": 1,
        "layout_bars": 2,
        "parsed_bars": 2,
        "model_detections": 58,
        "accepted_detections": 58,
        "accepted_notehead_detections": 28,
        "events": 21,
        "musicxml_valid": True,
        "musicxml_errors": [],
    }
    pipeline = {
        "seeds": [1],
        "results": [pipeline_result],
        "summary": summarize_pipeline([pipeline_result]),
    }
    report = build_report(
        model_path=Path("dummy") / "best.onnx",
        seeds=[5000],
        detection=detection,
        pipeline=pipeline,
        augment=True,
        iou_threshold=0.3,
        conf=0.25,
        nms_iou=0.45,
        max_det=1500,
        pipeline_seeds=[1],
    )
    assert report["schema"] == evaluate.SCHEMA_VERSION
    assert report["config"]["seed_count"] == 1
    assert report["config"]["augment"] is True
    assert report["pipeline"]["skipped"] is False

    json_path = tmp_path / "nested" / "report.json"
    md_path = tmp_path / "nested" / "report.md"
    write_reports(report, json_path=json_path, markdown_path=md_path)

    json_text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in json_text and "Infinity" not in json_text
    loaded = json.loads(json_text)
    assert loaded == report
    assert loaded["detection"]["summary"]["micro"]["tp"] == 4
    assert loaded["detection"]["summary"]["noteheads"]["recall"] == pytest.approx(
        0.75
    )

    markdown = md_path.read_text(encoding="utf-8")
    assert "# Synthetic OMR Benchmark Report" in markdown
    assert "## Detection benchmark" in markdown
    assert "### Per-class metrics" in markdown
    assert "| Micro overall |" in markdown
    assert "| Noteheads (micro) |" in markdown
    assert "`notehead_normal_filled`" in markdown
    assert "| GT class | Predicted class | Matched boxes |" in markdown
    assert "## Event / pipeline smoke" in markdown
    assert "| 1 | True | 1 | 2 | 2 | 58 | 28 | 21 | True |" in markdown

    table = format_per_class_table(loaded["detection"]["summary"])
    assert "Class" in table and "MICRO overall" in table
    assert "MICRO noteheads" in table
    assert "notehead_normal_filled" in table

    skipped_report = build_report(
        model_path="dummy.onnx",
        seeds=[5000],
        detection=detection,
        pipeline=None,
        pipeline_seeds=[],
    )
    skipped_md = render_markdown_report(skipped_report)
    assert "Pipeline smoke evaluation was skipped." in skipped_md

    args = build_parser().parse_args(
        [
            "--model",
            "model.onnx",
            "--seeds",
            "5000-5003",
            "--augment",
            "--iou",
            "0.3",
            "--out",
            "report.json",
            "--markdown",
            "report.md",
        ]
    )
    assert args.model == "model.onnx"
    assert parse_seed_spec(args.seeds) == [5000, 5001, 5002, 5003]
    assert args.augment is True
    assert args.iou == pytest.approx(0.3)
    assert args.out == "report.json"
    assert args.markdown == "report.md"

    assert main(
        ["--model", str(tmp_path / "missing.onnx"), "--seeds", "5000", "--quiet"]
    ) == 2


def test_evaluate_detection_with_fake_detector_is_deterministic():
    class EmptyDetector:
        def detect(self, image, *, conf=0.25, iou=0.45, max_det=1500):
            return []

    first = evaluate_detection(
        EmptyDetector(), [5000], augment=False, iou_threshold=0.3
    )
    second = evaluate_detection(
        EmptyDetector(), [5000], augment=False, iou_threshold=0.3
    )
    assert first == second
    summary = first["summary"]
    assert summary["strips"] == 1
    assert summary["micro"]["gt"] > 0
    assert summary["micro"]["pred"] == 0
    assert summary["micro"]["tp"] == 0
    assert summary["micro"]["fp"] == 0
    assert summary["micro"]["fn"] == summary["micro"]["gt"]
    assert summary["micro"]["precision"] == 0.0
    assert summary["micro"]["recall"] == 0.0
    assert summary["noteheads"]["gt"] > 0


@pytest.mark.skipif(MODEL_PATH is None, reason="ONNX model not available")
def test_model_detection_benchmark_smoke():
    from omr.infer import Detector

    detector = Detector(MODEL_PATH)
    section = evaluate_detection(
        detector,
        [5000],
        augment=False,
        iou_threshold=0.3,
        conf=0.25,
        nms_iou=0.45,
    )
    assert section["summary"]["strips"] == 1
    assert len(section["strips"]) == 1
    assert section["strips"][0]["seed"] == 5000
    micro = section["summary"]["micro"]
    assert micro["gt"] > 0 and micro["pred"] > 0 and micro["tp"] > 0
    assert 0.0 <= micro["precision"] <= 1.0
    assert 0.0 <= micro["recall"] <= 1.0
    assert 0.0 <= micro["f1"] <= 1.0
    noteheads = section["summary"]["noteheads"]
    assert noteheads["gt"] > 0 and noteheads["pred"] > 0
    report = build_report(
        model_path=MODEL_PATH,
        seeds=[5000],
        detection=section,
        pipeline=None,
        iou_threshold=0.3,
        pipeline_seeds=[],
    )
    markdown = render_markdown_report(report)
    assert "| Micro overall |" in markdown


@pytest.mark.skipif(MODEL_PATH is None, reason="ONNX model not available")
def test_model_pipeline_smoke():
    from omr.infer import Detector

    detector = Detector(MODEL_PATH)
    section = evaluate_pipeline(detector, [1])
    assert section["summary"]["strips"] == 1
    assert section["summary"]["all_passed"] is True
    result = section["results"][0]
    assert result["seed"] == 1
    assert result["ok"] is True
    assert result["systems"] >= 1
    assert result["layout_bars"] >= 1
    assert result["parsed_bars"] >= 1
    assert result["model_detections"] > 0
    assert result["accepted_detections"] > 0
    assert result["events"] > 0
    assert result["musicxml_valid"] is True
    assert result["musicxml_errors"] == []
    assert all(result["checks"].values())
