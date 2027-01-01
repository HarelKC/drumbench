"""Deterministic synthetic benchmark harness for the drum-OMR pipeline.

Two complementary evaluations are provided:

* **Detection benchmark** — renders reserved synthetic strips with
  :func:`omr.drum_omr_synth.render_strip`, optionally applies deterministic
  scan distortions (geometry, blur, illumination, noise) with
  :func:`omr.drum_omr_synth.augment_and_save`, runs the ONNX detector and
  matches predictions to ground-truth boxes per class at a configurable IoU
  threshold.  It reports per-class precision/recall/F1, micro and notehead
  aggregates, class confusion and box-count errors.
* **Event/pipeline smoke evaluation** — runs layout analysis, tiled model
  detection and the assembler on a small deterministic subset of synthetic
  strips, then validates systems, bars, events and emitted MusicXML.

The report is a pure JSON-serialisable mapping and the Markdown/table
renderers are deterministic (no timestamps), so repeated runs on the same
model and seeds produce identical text reports.

Example::

    python -m omr.evaluate --model omr/models/best.onnx --seeds 5000-5049 \
        --augment --iou 0.3 --out report.json --markdown report.md
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .assemble import assemble_page, render_musicxml
from .drum_omr_synth import CLASSES, augment_and_save, render_strip
from .infer import Detection, Detector
from .layout import analyze_layout, detect_layout_tiles
from .notation import validate_musicxml

SCHEMA_VERSION = "omr-synthetic-benchmark-v1"
DEFAULT_MODEL = "omr/models/best.onnx"
DEFAULT_SEEDS = "5000-5049"
DEFAULT_PIPELINE_SEEDS = "1-4"
DEFAULT_IOU = 0.3
DEFAULT_CONF = 0.25
DEFAULT_NMS_IOU = 0.45
DEFAULT_MAX_DET = 1500


# ---------------------------------------------------------------------------
# Geometry / matching
# ---------------------------------------------------------------------------
def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""

    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_boxes(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    iou_threshold: float = DEFAULT_IOU,
    pred_scores: Sequence[float] | None = None,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one box matching by descending IoU.

    Returns ``(gt_index, pred_index, iou)`` triples sorted by indices.  Only
    pairs with ``iou >= iou_threshold`` and positive overlap are eligible.
    Confidence (``pred_scores``) breaks exact IoU ties; lower indices break
    any remaining ties, so the result is deterministic.
    """

    threshold = float(iou_threshold)
    if pred_scores is not None and len(pred_scores) != len(pred_boxes):
        raise ValueError("pred_scores must match pred_boxes length")
    candidates: list[tuple[float, float, int, int, float]] = []
    for gi, gt_box in enumerate(gt_boxes):
        for pi, pred_box in enumerate(pred_boxes):
            iou = box_iou(gt_box, pred_box)
            if iou <= 0.0 or iou < threshold:
                continue
            score = float(pred_scores[pi]) if pred_scores is not None else 0.0
            candidates.append((-iou, -score, gi, pi, iou))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for _neg_iou, _neg_score, gi, pi, iou in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        matches.append((gi, pi, iou))
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = float(tp) / float(tp + fp) if (tp + fp) else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _metric_row(gt: int, pred: int, tp: int, fp: int, fn: int) -> dict[str, Any]:
    metrics = _prf(tp, fp, fn)
    return {
        "gt": int(gt),
        "pred": int(pred),
        **metrics,
        "count_error": int(pred - gt),
        "abs_count_error": abs(int(pred - gt)),
    }


def _prediction_items(
    predictions: Iterable[Any],
) -> list[tuple[str, tuple[float, float, float, float], float]]:
    items: list[tuple[str, tuple[float, float, float, float], float]] = []
    for pred in predictions:
        if hasattr(pred, "class_name"):
            name = str(pred.class_name)
            box = (
                float(pred.x1),
                float(pred.y1),
                float(pred.x2),
                float(pred.y2),
            )
            conf = float(getattr(pred, "confidence", 0.0))
        else:
            seq = tuple(pred)
            if len(seq) != 5:
                raise ValueError(
                    "prediction tuples must be (class_name, x1, y1, x2, y2)"
                )
            name = str(seq[0])
            box = (float(seq[1]), float(seq[2]), float(seq[3]), float(seq[4]))
            conf = 0.0
        items.append((name, box, conf))
    return items


def _ground_truth_items(
    labels: Iterable[Sequence[Any]],
) -> list[tuple[str, tuple[float, float, float, float]]]:
    items: list[tuple[str, tuple[float, float, float, float]]] = []
    for label in labels:
        seq = tuple(label)
        if len(seq) != 5:
            raise ValueError(
                "ground-truth labels must be (class_name, x1, y1, x2, y2)"
            )
        items.append(
            (
                str(seq[0]),
                (float(seq[1]), float(seq[2]), float(seq[3]), float(seq[4])),
            )
        )
    return items


def compute_strip_metrics(
    gt_labels: Iterable[Sequence[Any]],
    predictions: Iterable[Any],
    iou_threshold: float = DEFAULT_IOU,
    *,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute per-class detection metrics for one synthetic strip.

    ``gt_labels`` are ``(class_name, x1, y1, x2, y2)`` tuples and
    ``predictions`` are :class:`omr.infer.Detection` objects or matching
    5-tuples.  Per-class matching is one-to-one among boxes of the same class
    at ``iou_threshold``.  Class-agnostic spatial matching is run separately
    for the confusion matrix and spatial recall/precision.
    """

    threshold = float(iou_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    gt_items = _ground_truth_items(gt_labels)
    pred_items = _prediction_items(predictions)

    ordered_classes: list[str] = list(class_names if class_names is not None else CLASSES)
    for name in [item[0] for item in gt_items] + [item[0] for item in pred_items]:
        if name not in ordered_classes:
            ordered_classes.append(name)

    per_class: dict[str, dict[str, int]] = {}
    for cls in ordered_classes:
        gt_boxes = [box for name, box in gt_items if name == cls]
        pred_subset = [
            (box, conf) for name, box, conf in pred_items if name == cls
        ]
        matches = match_boxes(
            gt_boxes,
            [box for box, _conf in pred_subset],
            threshold,
            pred_scores=[conf for _box, conf in pred_subset],
        )
        tp = len(matches)
        fp = len(pred_subset) - tp
        fn = len(gt_boxes) - tp
        per_class[cls] = {
            "gt": len(gt_boxes),
            "pred": len(pred_subset),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    spatial_matches = match_boxes(
        [box for _name, box in gt_items],
        [box for _name, box, _conf in pred_items],
        threshold,
        pred_scores=[conf for _name, _box, conf in pred_items],
    )
    confusion: dict[str, dict[str, int]] = {}
    for gi, pi, _iou in spatial_matches:
        gt_name = gt_items[gi][0]
        pred_name = pred_items[pi][0]
        row = confusion.setdefault(gt_name, {})
        row[pred_name] = int(row.get(pred_name, 0)) + 1

    mismatched = [
        {"gt_class": gt_cls, "pred_class": pred_cls, "count": int(count)}
        for gt_cls, row in sorted(confusion.items())
        for pred_cls, count in sorted(row.items())
        if gt_cls != pred_cls
    ]

    total_tp = sum(row["tp"] for row in per_class.values())
    total_fp = sum(row["fp"] for row in per_class.values())
    total_fn = sum(row["fn"] for row in per_class.values())
    return {
        "gt": len(gt_items),
        "pred": len(pred_items),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "per_class": per_class,
        "confusion": confusion,
        "mismatched_pairs": mismatched,
        "spatial_matched": len(spatial_matches),
    }


@dataclass
class BenchmarkMetrics:
    """Accumulates strip metrics across a deterministic seed set."""

    class_names: list[str] = field(default_factory=lambda: list(CLASSES))
    strips: int = 0
    gt: int = 0
    pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    spatial_matched: int = 0
    per_class: dict[str, dict[str, int]] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.per_class:
            for name in self.class_names:
                self.per_class[name] = {
                    "gt": 0,
                    "pred": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                }

    def _ensure_class(self, name: str) -> None:
        if name not in self.per_class:
            self.class_names.append(name)
            self.per_class[name] = {
                "gt": 0,
                "pred": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
            }

    def update(self, strip_metrics: Mapping[str, Any]) -> None:
        self.strips += 1
        self.gt += int(strip_metrics["gt"])
        self.pred += int(strip_metrics["pred"])
        self.tp += int(strip_metrics["tp"])
        self.fp += int(strip_metrics["fp"])
        self.fn += int(strip_metrics["fn"])
        self.spatial_matched += int(strip_metrics.get("spatial_matched", 0))
        for name, row in strip_metrics["per_class"].items():
            self._ensure_class(name)
            target = self.per_class[name]
            for key in ("gt", "pred", "tp", "fp", "fn"):
                target[key] += int(row[key])
        for gt_name, row in strip_metrics.get("confusion", {}).items():
            self._ensure_class(gt_name)
            target = self.confusion.setdefault(gt_name, {})
            for pred_name, count in row.items():
                self._ensure_class(pred_name)
                target[pred_name] = int(target.get(pred_name, 0)) + int(count)

    def summary(self) -> dict[str, Any]:
        per_class_summary: dict[str, dict[str, Any]] = {}
        for name in self.class_names:
            row = self.per_class[name]
            per_class_summary[name] = _metric_row(
                row["gt"],
                row["pred"],
                row["tp"],
                row["fp"],
                row["fn"],
            )

        micro = {
            "gt": self.gt,
            "pred": self.pred,
            **_prf(self.tp, self.fp, self.fn),
        }
        notehead_classes = [
            name for name in self.class_names if name.startswith("notehead_")
        ]
        nh_gt = sum(self.per_class[name]["gt"] for name in notehead_classes)
        nh_pred = sum(self.per_class[name]["pred"] for name in notehead_classes)
        nh_tp = sum(self.per_class[name]["tp"] for name in notehead_classes)
        nh_fp = sum(self.per_class[name]["fp"] for name in notehead_classes)
        nh_fn = sum(self.per_class[name]["fn"] for name in notehead_classes)
        noteheads = {
            "gt": int(nh_gt),
            "pred": int(nh_pred),
            **_prf(nh_tp, nh_fp, nh_fn),
            "classes": notehead_classes,
            "per_class": {
                name: per_class_summary[name] for name in notehead_classes
            },
        }

        nonzero_confusion = {
            gt_cls: {
                pred_cls: int(count)
                for pred_cls, count in sorted(row.items())
                if int(count) > 0
            }
            for gt_cls, row in sorted(self.confusion.items())
            if any(int(count) > 0 for count in row.values())
        }
        mismatched = [
            {"gt_class": gt_cls, "pred_class": pred_cls, "count": int(count)}
            for gt_cls, row in sorted(nonzero_confusion.items())
            for pred_cls, count in sorted(row.items())
            if gt_cls != pred_cls
        ]

        count_error_per_class: dict[str, dict[str, int]] = {}
        for name in self.class_names:
            row = self.per_class[name]
            count_error_per_class[name] = {
                "gt": int(row["gt"]),
                "pred": int(row["pred"]),
                "signed": int(row["pred"] - row["gt"]),
                "abs": abs(int(row["pred"] - row["gt"])),
            }
        total_abs_count_error = sum(
            row["abs"] for row in count_error_per_class.values()
        )
        total_signed_count_error = int(self.pred - self.gt)

        spatial = {
            "matched": int(self.spatial_matched),
            "precision": round(
                self.spatial_matched / self.pred, 6
            )
            if self.pred
            else 0.0,
            "recall": round(
                self.spatial_matched / self.gt, 6
            )
            if self.gt
            else 0.0,
        }

        return {
            "strips": int(self.strips),
            "micro": micro,
            "noteheads": noteheads,
            "per_class": per_class_summary,
            "class_confusion": nonzero_confusion,
            "class_confusion_mismatches": mismatched,
            "class_count_errors": {
                "total_signed": total_signed_count_error,
                "total_abs": int(total_abs_count_error),
                "per_class": count_error_per_class,
            },
            "spatial": spatial,
        }


# ---------------------------------------------------------------------------
# Deterministic strip rendering and evaluation
# ---------------------------------------------------------------------------
def parse_seed_spec(spec: str) -> list[int]:
    """Parse ``5000-5049`` / ``1,3,5-6`` into an ordered unique seed list."""

    text = str(spec).strip()
    if not text:
        raise ValueError("seed specification must not be empty")
    text = re.sub(r"\s*-\s*", "-", text)
    seeds: list[int] = []
    seen: set[int] = set()
    for token in re.split(r"[,\s]+", text):
        if not token:
            continue
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if end < start:
                raise ValueError(
                    f"invalid seed range {token!r}: end must be >= start"
                )
            values: Iterable[int] = range(start, end + 1)
        elif re.fullmatch(r"\d+", token):
            values = (int(token),)
        else:
            raise ValueError(
                f"invalid seed token {token!r}: expected non-negative integer "
                "or START-END range"
            )
        for value in values:
            if value not in seen:
                seen.add(value)
                seeds.append(int(value))
    if not seeds:
        raise ValueError("seed specification selected no seeds")
    return seeds


def render_benchmark_strip(
    seed: int,
    *,
    augment: bool = False,
) -> tuple[Any, list[tuple[str, float, float, float, float]]]:
    """Render one deterministic benchmark strip with optional scan effects.

    Augmentation is seeded exclusively from *seed*, so the same seed always
    yields the same transformed image and transformed ground-truth boxes.
    """

    image, labels = render_strip(int(seed))
    if augment:
        rng = random.Random((int(seed) * 1_000_003) ^ 0x5EED)
        image, labels = augment_and_save(image, labels, rng)
    return image, labels


def _emit(progress: bool | Callable[[str], None], message: str) -> None:
    if progress:
        if callable(progress):
            progress(message)
        else:
            print(message, file=sys.stderr)


def _coerce_detector(model_or_detector: Any) -> Any:
    if isinstance(model_or_detector, (str, Path)):
        return Detector(model_or_detector)
    return model_or_detector


def _validate_threshold(value: float, name: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    return number


def evaluate_detection(
    model_or_detector: Any,
    seeds: Sequence[int],
    *,
    augment: bool = False,
    iou_threshold: float = DEFAULT_IOU,
    conf: float = DEFAULT_CONF,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_det: int = DEFAULT_MAX_DET,
    progress: bool | Callable[[str], None] = False,
) -> dict[str, Any]:
    """Run the detection benchmark over *seeds* and return the report section."""

    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("at least one seed is required")
    threshold = _validate_threshold(iou_threshold, "iou_threshold")
    conf = _validate_threshold(conf, "conf")
    nms_iou = _validate_threshold(nms_iou, "nms_iou")
    if int(max_det) < 0:
        raise ValueError("max_det must be non-negative")
    detector = _coerce_detector(model_or_detector)
    metrics = BenchmarkMetrics()
    strip_results: list[dict[str, Any]] = []
    total = len(seed_list)
    for index, seed in enumerate(seed_list, start=1):
        image, labels = render_benchmark_strip(seed, augment=augment)
        detections = detector.detect(
            image, conf=conf, iou=nms_iou, max_det=int(max_det)
        )
        strip = compute_strip_metrics(
            labels, detections, threshold, class_names=CLASSES
        )
        metrics.update(strip)
        strip_result = {
            "seed": int(seed),
            "image_size": [int(image.width), int(image.height)],
            "gt": int(strip["gt"]),
            "pred": int(strip["pred"]),
            "tp": int(strip["tp"]),
            "fp": int(strip["fp"]),
            "fn": int(strip["fn"]),
            "spatial_matched": int(strip["spatial_matched"]),
            "mismatched_pairs": list(strip["mismatched_pairs"]),
        }
        strip_results.append(strip_result)
        _emit(
            progress,
            f"[detect] {index}/{total} seed={seed} "
            f"gt={strip['gt']} pred={strip['pred']} "
            f"tp={strip['tp']} fp={strip['fp']} fn={strip['fn']}",
        )
    return {"strips": strip_results, "summary": metrics.summary()}


def evaluate_pipeline(
    model_or_detector: Any,
    seeds: Sequence[int],
    *,
    conf: float = DEFAULT_CONF,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_det: int = DEFAULT_MAX_DET,
    grid_per_beat: int = 12,
    progress: bool | Callable[[str], None] = False,
) -> dict[str, Any]:
    """Run layout + tiled detector + assembler + MusicXML validation on strips."""

    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("at least one pipeline seed is required")
    conf = _validate_threshold(conf, "conf")
    nms_iou = _validate_threshold(nms_iou, "nms_iou")
    if int(max_det) < 0:
        raise ValueError("max_det must be non-negative")
    if int(grid_per_beat) <= 0:
        raise ValueError("grid_per_beat must be positive")
    detector = _coerce_detector(model_or_detector)
    results: list[dict[str, Any]] = []
    total = len(seed_list)
    for index, seed in enumerate(seed_list, start=1):
        image, _labels = render_strip(int(seed))
        layout = analyze_layout(np.asarray(image))
        detections = detect_layout_tiles(
            layout,
            detector,
            conf=conf,
            iou=nms_iou,
            max_det=int(max_det),
        )
        assembly = assemble_page(
            layout,
            detections,
            name=f"synth-{int(seed)}",
            time_sig=(4, 4),
            grid_per_beat=int(grid_per_beat),
            source_path="synthetic",
        )
        score = assembly.score if assembly.score is not None else assembly.chart
        xml = render_musicxml(score)
        xml_errors = validate_musicxml(xml)
        systems = len(layout.systems)
        layout_bars = len(layout.bars)
        parsed_bars = int(assembly.chart.bars)
        accepted_detections = int(
            assembly.counts.get("detections", len(detections))
        )
        accepted_noteheads = int(assembly.counts.get("notehead_detections", 0))
        events = int(assembly.counts.get("events", len(assembly.events)))
        checks = {
            "systems": systems >= 1,
            "layout_bars": layout_bars >= 1,
            "parsed_bars": parsed_bars >= 1,
            "events": events > 0,
            "musicxml_valid": not xml_errors,
        }
        ok = all(checks.values())
        result = {
            "seed": int(seed),
            "ok": bool(ok),
            "checks": checks,
            "image_size": [int(image.width), int(image.height)],
            "systems": int(systems),
            "layout_bars": int(layout_bars),
            "parsed_bars": int(parsed_bars),
            "model_detections": int(len(detections)),
            "accepted_detections": int(accepted_detections),
            "accepted_notehead_detections": int(accepted_noteheads),
            "events": int(events),
            "triplet_groups": int(assembly.counts.get("triplet_groups", 0)),
            "musicxml_valid": bool(not xml_errors),
            "musicxml_errors": list(xml_errors),
            "warnings": list(assembly.warnings),
            "counts": {str(k): int(v) for k, v in assembly.counts.items()},
        }
        results.append(result)
        _emit(
            progress,
            f"[pipeline] {index}/{total} seed={seed} ok={ok} "
            f"systems={systems} bars={parsed_bars} events={events} "
            f"xml_errors={len(xml_errors)}",
        )
    return {
        "seeds": seed_list,
        "results": results,
        "summary": summarize_pipeline(results),
    }


def summarize_pipeline(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    items = list(results)
    errors = sum(len(item.get("musicxml_errors", [])) for item in items)
    return {
        "strips": len(items),
        "passed": sum(1 for item in items if item.get("ok")),
        "all_passed": bool(items) and all(bool(item.get("ok")) for item in items),
        "total_systems": sum(int(item.get("systems", 0)) for item in items),
        "total_layout_bars": sum(
            int(item.get("layout_bars", 0)) for item in items
        ),
        "total_parsed_bars": sum(
            int(item.get("parsed_bars", 0)) for item in items
        ),
        "total_model_detections": sum(
            int(item.get("model_detections", 0)) for item in items
        ),
        "total_accepted_detections": sum(
            int(item.get("accepted_detections", 0)) for item in items
        ),
        "total_accepted_notehead_detections": sum(
            int(item.get("accepted_notehead_detections", 0)) for item in items
        ),
        "total_events": sum(int(item.get("events", 0)) for item in items),
        "total_musicxml_errors": int(errors),
    }


def build_report(
    *,
    model_path: str | Path,
    seeds: Sequence[int],
    detection: Mapping[str, Any],
    pipeline: Mapping[str, Any] | None = None,
    augment: bool = False,
    iou_threshold: float = DEFAULT_IOU,
    conf: float = DEFAULT_CONF,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_det: int = DEFAULT_MAX_DET,
    pipeline_seeds: Sequence[int] = (),
) -> dict[str, Any]:
    """Assemble the deterministic JSON-serialisable benchmark report."""

    if pipeline is None:
        pipeline_payload: dict[str, Any] = {
            "skipped": True,
            "seeds": [],
            "results": [],
            "summary": summarize_pipeline([]),
        }
    else:
        pipeline_payload = {
            "skipped": False,
            **dict(pipeline),
        }
    seed_list = [int(seed) for seed in seeds]
    return {
        "schema": SCHEMA_VERSION,
        "config": {
            "model": str(model_path),
            "model_name": Path(str(model_path)).name,
            "seeds": seed_list,
            "seed_count": len(seed_list),
            "augment": bool(augment),
            "iou_threshold": float(iou_threshold),
            "conf": float(conf),
            "nms_iou": float(nms_iou),
            "max_det": int(max_det),
            "pipeline_seeds": [int(seed) for seed in pipeline_seeds],
        },
        "detection": dict(detection),
        "pipeline": pipeline_payload,
    }


def run_benchmark(
    model_path: str | Path,
    seeds: Sequence[int],
    *,
    augment: bool = False,
    iou_threshold: float = DEFAULT_IOU,
    conf: float = DEFAULT_CONF,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_det: int = DEFAULT_MAX_DET,
    pipeline_seeds: Sequence[int] = (1, 2, 3, 4),
    skip_pipeline: bool = False,
    progress: bool | Callable[[str], None] = False,
) -> dict[str, Any]:
    """Run detection + optional pipeline smoke evaluation and build a report."""

    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("at least one seed is required")
    pipe_seed_list = [] if skip_pipeline else [int(seed) for seed in pipeline_seeds]
    detector = Detector(model_path)
    detection = evaluate_detection(
        detector,
        seed_list,
        augment=augment,
        iou_threshold=iou_threshold,
        conf=conf,
        nms_iou=nms_iou,
        max_det=max_det,
        progress=progress,
    )
    pipeline = None
    if not skip_pipeline:
        if not pipe_seed_list:
            raise ValueError(
                "pipeline_seeds must not be empty unless --skip-pipeline is used"
            )
        pipeline = evaluate_pipeline(
            detector,
            pipe_seed_list,
            conf=conf,
            nms_iou=nms_iou,
            max_det=max_det,
            progress=progress,
        )
    return build_report(
        model_path=model_path,
        seeds=seed_list,
        detection=detection,
        pipeline=pipeline,
        augment=augment,
        iou_threshold=iou_threshold,
        conf=conf,
        nms_iou=nms_iou,
        max_det=max_det,
        pipeline_seeds=pipe_seed_list,
    )


# ---------------------------------------------------------------------------
# Text / Markdown rendering
# ---------------------------------------------------------------------------
def format_per_class_table(detection_summary: Mapping[str, Any]) -> str:
    """Render a fixed-width per-class table plus micro notehead/overall rows."""

    columns = (
        f"{'Class':<28} {'GT':>5} {'Pred':>5} {'TP':>5} {'FP':>5} "
        f"{'FN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7} {'CntErr':>7}"
    )
    lines = [columns, "-" * len(columns)]
    per_class = detection_summary["per_class"]
    for name, row in per_class.items():
        lines.append(
            f"{name:<28} {row['gt']:5d} {row['pred']:5d} "
            f"{row['tp']:5d} {row['fp']:5d} {row['fn']:5d} "
            f"{row['precision']:7.3f} {row['recall']:7.3f} "
            f"{row['f1']:7.3f} {row['count_error']:+7d}"
        )
    micro = detection_summary["micro"]
    lines.append("-" * len(columns))
    lines.append(
        f"{'MICRO overall':<28} {micro['gt']:5d} {micro['pred']:5d} "
        f"{micro['tp']:5d} {micro['fp']:5d} {micro['fn']:5d} "
        f"{micro['precision']:7.3f} {micro['recall']:7.3f} "
        f"{micro['f1']:7.3f} {micro['pred'] - micro['gt']:+7d}"
    )
    nh = detection_summary["noteheads"]
    lines.append(
        f"{'MICRO noteheads':<28} {nh['gt']:5d} {nh['pred']:5d} "
        f"{nh['tp']:5d} {nh['fp']:5d} {nh['fn']:5d} "
        f"{nh['precision']:7.3f} {nh['recall']:7.3f} "
        f"{nh['f1']:7.3f} {nh['pred'] - nh['gt']:+7d}"
    )
    return "\n".join(lines)


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the complete benchmark report as deterministic Markdown."""

    config = report.get("config", {})
    detection = report.get("detection", {})
    summary = detection.get("summary", {})
    micro = summary.get("micro", {})
    noteheads = summary.get("noteheads", {})
    lines: list[str] = [
        "# Synthetic OMR Benchmark Report",
        "",
        f"Schema: `{report.get('schema', SCHEMA_VERSION)}`",
        "",
        "## Configuration",
        "",
        f"- Model: `{config.get('model', '')}`",
        f"- Seeds: `{config.get('seeds', [])}`",
        f"- Augment: `{bool(config.get('augment', False))}`",
        f"- Box matching IoU: `{config.get('iou_threshold', '')}`",
        f"- Detection conf: `{config.get('conf', '')}`",
        f"- NMS IoU: `{config.get('nms_iou', '')}`",
        f"- Max detections: `{config.get('max_det', '')}`",
        "",
        "## Detection benchmark",
        "",
        "### Overall metrics",
        "",
        "| Scope | GT | Pred | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Micro overall | {micro.get('gt', 0)} | {micro.get('pred', 0)} | "
            f"{micro.get('tp', 0)} | {micro.get('fp', 0)} | "
            f"{micro.get('fn', 0)} | {micro.get('precision', 0.0):.3f} | "
            f"{micro.get('recall', 0.0):.3f} | {micro.get('f1', 0.0):.3f} |"
        ),
        (
            f"| Noteheads (micro) | {noteheads.get('gt', 0)} | "
            f"{noteheads.get('pred', 0)} | {noteheads.get('tp', 0)} | "
            f"{noteheads.get('fp', 0)} | {noteheads.get('fn', 0)} | "
            f"{noteheads.get('precision', 0.0):.3f} | "
            f"{noteheads.get('recall', 0.0):.3f} | "
            f"{noteheads.get('f1', 0.0):.3f} |"
        ),
        "",
        "### Per-class metrics",
        "",
        "| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Count error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary.get("per_class", {}).items():
        lines.append(
            f"| `{name}` | {row.get('gt', 0)} | {row.get('pred', 0)} | "
            f"{row.get('tp', 0)} | {row.get('fp', 0)} | "
            f"{row.get('fn', 0)} | {row.get('precision', 0.0):.3f} | "
            f"{row.get('recall', 0.0):.3f} | {row.get('f1', 0.0):.3f} | "
            f"{row.get('count_error', 0):+d} |"
        )

    lines.extend(
        [
            "",
            "### Class confusion and count errors",
            "",
        ]
    )
    spatial = summary.get("spatial", {})
    lines.append(
        f"- Class-agnostic spatial matches: {spatial.get('matched', 0)} "
        f"(precision {spatial.get('precision', 0.0):.3f}, "
        f"recall {spatial.get('recall', 0.0):.3f})"
    )
    mismatches = summary.get("class_confusion_mismatches", [])
    if mismatches:
        lines.extend(
            [
                "",
                "| GT class | Predicted class | Matched boxes |",
                "| --- | --- | ---: |",
            ]
        )
        for item in mismatches:
            lines.append(
                f"| `{item['gt_class']}` | `{item['pred_class']}` | "
                f"{item['count']} |"
            )
    else:
        lines.append("- No cross-class matched predictions.")
    count_errors = summary.get("class_count_errors", {})
    lines.extend(
        [
            "",
            f"- Total signed count error: {count_errors.get('total_signed', 0):+d}",
            f"- Total absolute count error: {count_errors.get('total_abs', 0)}",
        ]
    )
    nonzero_errors = [
        (name, row)
        for name, row in count_errors.get("per_class", {}).items()
        if row.get("signed", 0) != 0
    ]
    if nonzero_errors:
        lines.extend(
            [
                "",
                "| Class | GT | Pred | Signed error | Absolute error |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, row in nonzero_errors:
            lines.append(
                f"| `{name}` | {row['gt']} | {row['pred']} | "
                f"{row['signed']:+d} | {row['abs']} |"
            )

    lines.extend(["", "## Event / pipeline smoke", ""])
    pipeline = report.get("pipeline", {})
    if pipeline.get("skipped"):
        lines.append("Pipeline smoke evaluation was skipped.")
    else:
        pipe_summary = pipeline.get("summary", {})
        lines.extend(
            [
                f"- Seeds: `{pipeline.get('seeds', config.get('pipeline_seeds', []))}`",
                f"- Passed: {pipe_summary.get('passed', 0)}/"
                f"{pipe_summary.get('strips', 0)} "
                f"(all passed: `{bool(pipe_summary.get('all_passed', False))}`)",
                f"- Systems: {pipe_summary.get('total_systems', 0)}, "
                f"layout bars: {pipe_summary.get('total_layout_bars', 0)}, "
                f"parsed bars: {pipe_summary.get('total_parsed_bars', 0)}",
                f"- Model detections: "
                f"{pipe_summary.get('total_model_detections', 0)}, "
                f"accepted detections: "
                f"{pipe_summary.get('total_accepted_detections', 0)}, "
                f"accepted notehead detections: "
                f"{pipe_summary.get('total_accepted_notehead_detections', 0)}",
                f"- Events: {pipe_summary.get('total_events', 0)}, "
                f"MusicXML errors: "
                f"{pipe_summary.get('total_musicxml_errors', 0)}",
                "",
                "| Seed | OK | Systems | Layout bars | Parsed bars | Detections | "
                "Accepted noteheads | Events | MusicXML valid |",
                "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for item in pipeline.get("results", []):
            lines.append(
                f"| {item.get('seed')} | {item.get('ok')} | "
                f"{item.get('systems', 0)} | {item.get('layout_bars', 0)} | "
                f"{item.get('parsed_bars', 0)} | "
                f"{item.get('model_detections', 0)} | "
                f"{item.get('accepted_notehead_detections', 0)} | "
                f"{item.get('events', 0)} | "
                f"{item.get('musicxml_valid', False)} |"
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Synthetic strips use geometric glyphs without real engraving "
            "fonts, page texture, overlapping voices or full-page layouts.",
            "- Detection metrics use greedy per-class box matching at the "
            "configured IoU threshold; class confusion uses separate "
            "class-agnostic spatial matching.",
            "- Pipeline smoke evaluation checks wiring, counts and MusicXML "
            "validity on fixed 4/4 assembly; it is not a rhythm transcription "
            "accuracy benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(
    report: Mapping[str, Any],
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown reports, creating parent directories."""

    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m omr.evaluate",
        description=(
            "Deterministic synthetic drum-OMR detection benchmark and "
            "event/pipeline smoke evaluation."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Path to detector ONNX model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--seeds",
        default=DEFAULT_SEEDS,
        help=(
            "Reserved deterministic detection seeds, e.g. 5000-5049 or "
            f"1,3,5-7 (default: {DEFAULT_SEEDS})"
        ),
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply deterministic scan distortions (rotation/perspective/"
        "blur/brightness/noise) to synthetic strips and GT boxes",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU,
        help=f"Box matching IoU threshold (default: {DEFAULT_IOU})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help=f"Detector confidence threshold (default: {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=DEFAULT_NMS_IOU,
        help=f"Detector NMS IoU threshold (default: {DEFAULT_NMS_IOU})",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=DEFAULT_MAX_DET,
        help=f"Maximum detections per strip/tile (default: {DEFAULT_MAX_DET})",
    )
    parser.add_argument(
        "--pipeline-seeds",
        default=DEFAULT_PIPELINE_SEEDS,
        help=(
            "Small seed subset for layout+assembler smoke evaluation "
            f"(default: {DEFAULT_PIPELINE_SEEDS})"
        ),
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip event/pipeline smoke evaluation",
    )
    parser.add_argument(
        "--out",
        help="Write JSON report to this path",
    )
    parser.add_argument(
        "--markdown",
        help="Write Markdown report to this path",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-strip progress on stderr",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = parse_seed_spec(args.seeds)
        pipeline_seeds = (
            [] if args.skip_pipeline else parse_seed_spec(args.pipeline_seeds)
        )
    except ValueError as exc:
        parser.error(str(exc))
    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"error: ONNX model not found: {model_path}", file=sys.stderr)
        return 2
    try:
        report = run_benchmark(
            model_path,
            seeds,
            augment=bool(args.augment),
            iou_threshold=float(args.iou),
            conf=float(args.conf),
            nms_iou=float(args.nms_iou),
            max_det=int(args.max_det),
            pipeline_seeds=pipeline_seeds,
            skip_pipeline=bool(args.skip_pipeline),
            progress=not bool(args.quiet),
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_per_class_table(report["detection"]["summary"]))
    if report["pipeline"].get("skipped"):
        print("\nPipeline smoke: skipped")
    else:
        pipe_summary = report["pipeline"]["summary"]
        print(
            "\nPipeline smoke: "
            f"{pipe_summary['passed']}/{pipe_summary['strips']} passed; "
            f"systems={pipe_summary['total_systems']} "
            f"layout_bars={pipe_summary['total_layout_bars']} "
            f"parsed_bars={pipe_summary['total_parsed_bars']} "
            f"events={pipe_summary['total_events']} "
            f"detections={pipe_summary['total_model_detections']} "
            f"accepted_noteheads="
            f"{pipe_summary['total_accepted_notehead_detections']} "
            f"musicxml_errors={pipe_summary['total_musicxml_errors']}"
        )

    try:
        write_reports(
            report,
            json_path=args.out,
            markdown_path=args.markdown,
        )
    except OSError as exc:
        print(f"error: could not write report: {exc}", file=sys.stderr)
        return 2
    if args.out:
        print(f"JSON report: {args.out}")
    if args.markdown:
        print(f"Markdown report: {args.markdown}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
