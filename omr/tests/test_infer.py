"""Unit tests for ONNX preprocessing, decoding and NMS."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from omr.drum_omr_synth import CLASSES
from omr.infer import (
    Detector,
    decode_predictions,
    format_predictions,
    letterbox_image,
    nms,
    preprocess,
)


def test_letterbox_preserves_aspect_ratio_and_records_geometry():
    # Wide image: height is the limiting dimension.
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :, 0] = 200
    padded, info = letterbox_image(image, 640)
    assert padded.shape == (640, 640, 3)
    assert padded.dtype == np.uint8
    # 200x100 -> 640x320, padded 160 top/bottom, no horizontal pad.
    assert info.resized_width == 640
    assert info.resized_height == 320
    assert info.pad_x == 0
    assert info.pad_y == 160
    assert info.scale_x == pytest.approx(3.2, rel=1e-6)
    assert info.scale_y == pytest.approx(3.2, rel=1e-6)
    # Padding is Ultralytics grey 114.
    assert np.all(padded[0, 0] == 114)
    assert np.all(padded[-1, -1] == 114)
    # Content is still RGB.
    assert tuple(padded[320, 320]) == (200, 0, 0)

    # Tall image: width is limiting; pad appears left/right.
    tall = np.zeros((200, 100, 3), dtype=np.uint8)
    padded_tall, info_tall = letterbox_image(tall, 640)
    assert padded_tall.shape == (640, 640, 3)
    assert info_tall.resized_width == 320
    assert info_tall.resized_height == 640
    assert info_tall.pad_x == 160
    assert info_tall.pad_y == 0


def test_preprocess_tensor_shape_and_range():
    image = Image.fromarray(np.full((120, 160, 3), 255, dtype=np.uint8))
    tensor, info = preprocess(image, 64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert float(tensor.max()) <= 1.0
    assert float(tensor.min()) >= 0.0
    assert info.input_width == 64 and info.input_height == 64


def test_format_predictions_transposes_channels_first():
    raw = np.zeros((1, 4 + len(CLASSES), 7), dtype=np.float32)
    formatted = format_predictions(raw, len(CLASSES))
    assert formatted.shape == (7, 4 + len(CLASSES))
    raw_transposed = np.zeros((1, 7, 4 + len(CLASSES)), dtype=np.float32)
    assert format_predictions(raw_transposed, len(CLASSES)).shape == (
        7,
        4 + len(CLASSES),
    )
    with pytest.raises(ValueError):
        format_predictions(np.zeros((1, 25, 7)), 20)


def test_nms_class_aware_and_agnostic():
    boxes = np.array(
        [
            [0, 0, 10, 10],
            [1, 1, 11, 11],  # high IoU with box 0
            [0, 0, 10, 10],  # same location, different class
            [50, 50, 60, 60],  # separate
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.85, 0.7], dtype=np.float32)
    classes = np.array([1, 1, 2, 1])
    keep = nms(boxes, scores, 0.45, classes)
    assert set(keep) == {0, 2, 3}
    keep_agnostic = nms(boxes, scores, 0.45, classes, agnostic=True)
    # Box 0 (same class) and box 2 (different class) both suppress box 1;
    # keep highest-score box 0, plus box 3.
    assert set(keep_agnostic) == {0, 3}
    assert nms(np.empty((0, 4)), np.array([]), 0.45) == []


def test_decode_predictions_scales_to_original_and_suppresses_duplicates():
    num_classes = len(CLASSES)
    num_anchors = 5
    raw = np.zeros((1, 4 + num_classes, num_anchors), dtype=np.float32)
    # Raw coordinates are in a 640x640 letterboxed image.
    # Box 0/1/2 are centered at (100, 240); box 3 at (300, 300).
    raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = 100, 240, 40, 40
    raw[0, 0, 1], raw[0, 1, 1], raw[0, 2, 1], raw[0, 3, 1] = 102, 240, 40, 40
    raw[0, 0, 2], raw[0, 1, 2], raw[0, 2, 2], raw[0, 3, 2] = 100, 240, 40, 40
    raw[0, 0, 3], raw[0, 1, 3], raw[0, 2, 3], raw[0, 3, 3] = 300, 300, 20, 20
    raw[0, 0, 4], raw[0, 1, 4], raw[0, 2, 4], raw[0, 3, 4] = 500, 500, 20, 20
    raw[0, 4, 0] = 0.90  # class 0
    raw[0, 4, 1] = 0.80  # same class duplicate
    raw[0, 6, 2] = 0.85  # class 2, overlapping but different class
    raw[0, 4, 3] = 0.70  # separate class 0
    raw[0, 4, 4] = 0.10  # below threshold

    # Letterbox geometry: original 320x160 -> 640x320, pad 160 top/bottom.
    # Map boxes is easier with 1:1 scale/no pad first.
    dets = decode_predictions(
        raw,
        CLASSES,
        conf_threshold=0.25,
        iou_threshold=0.45,
        letterbox=None,
    )
    assert len(dets) == 3
    by_class = {d.class_name for d in dets}
    assert CLASSES[0] in by_class and CLASSES[2] in by_class
    class0 = [d for d in dets if d.class_name == CLASSES[0]]
    assert len(class0) == 2
    assert class0[0].confidence == pytest.approx(0.90, abs=1e-6)
    assert class0[0].x1 == pytest.approx(80, abs=1e-3)
    assert class0[0].x2 == pytest.approx(120, abs=1e-3)

    # Now verify scaling back with letterbox padding.
    from omr.infer import LetterboxInfo

    info = LetterboxInfo(
        input_width=640,
        input_height=640,
        scale_x=2.0,
        scale_y=2.0,
        pad_x=0,
        pad_y=160,
        resized_width=640,
        resized_height=320,
    )
    scaled = decode_predictions(
        raw,
        CLASSES,
        conf_threshold=0.25,
        iou_threshold=0.45,
        letterbox=info,
        orig_size=(320, 160),
    )
    c0 = [d for d in scaled if d.class_name == CLASSES[0] and d.confidence > 0.89][0]
    # Raw box x [80,120] -> orig [40,60]; raw y [220,260] subtract pad 160
    # -> [60,100] -> orig [30,50].
    assert c0.x1 == pytest.approx(40.0, abs=1e-2)
    assert c0.x2 == pytest.approx(60.0, abs=1e-2)
    assert c0.y1 == pytest.approx(30.0, abs=1e-2)
    assert c0.y2 == pytest.approx(50.0, abs=1e-2)


def test_class_confidence_filter_allows_accent_override():
    from omr.infer import Detection
    from omr.scan_page import filter_detections_by_class_conf

    dets = [
        Detection(18, "accent", 0.12, 0, 0, 10, 10),
        Detection(4, "notehead_normal_filled", 0.20, 20, 20, 30, 30),
        Detection(4, "notehead_normal_filled", 0.40, 40, 40, 50, 50),
    ]
    # Default behavior: every class uses the main threshold.
    default = filter_detections_by_class_conf(dets, 0.25, None)
    assert [d.confidence for d in default] == [0.40]
    # Lower accent threshold keeps the accent but not low-confidence notes.
    with_accent = filter_detections_by_class_conf(dets, 0.25, 0.10)
    assert [d.confidence for d in with_accent] == [0.12, 0.40]


def test_model_class_order_matches_synth_classes(model_path):
    detector = Detector(model_path)
    assert detector.class_names == list(CLASSES)
    assert detector.output_shape == [1, 4 + len(CLASSES), 18900]
    assert detector.imgsz == (960, 960)


def test_confidence_deadband_perturbation_stability_and_report():
    from omr.infer import Detection
    from omr.scan_page import apply_confidence_threshold

    def dets(eps=0.0):
        # Two near-boundary detections perturbed by +/- eps around 0.25, plus
        # one clearly-above detection and an accent near its own threshold.
        return [
            Detection(4, "notehead_x", 0.25202 + eps, 10, 10, 30, 30),
            Detection(4, "notehead_x", 0.24760 - eps, 40, 40, 60, 60),
            Detection(4, "notehead_x", 0.256789 + eps, 70, 70, 90, 90),
            Detection(18, "accent", 0.2485 + eps, 100, 100, 120, 120),
        ]

    kept_a, report_a = apply_confidence_threshold(
        dets(0.0), 0.25, None, deadband=0.005
    )
    kept_b, report_b = apply_confidence_threshold(
        dets(1e-4), 0.25, None, deadband=0.005
    )
    # The detection just above 0.25 is dropped inside the dead-band, the one
    # just below is already rejected, and the clearly-above detection stays
    # identically accepted under the tiny score perturbation.
    assert [d.confidence for d in kept_a][0] == pytest.approx(0.256789, abs=1e-6)
    assert len(kept_a) == len(kept_b) == 1
    assert [d.box for d in kept_a] == [d.box for d in kept_b]
    assert [d.class_name for d in kept_a] == ["notehead_x"]
    assert report_a["deadband"] == pytest.approx(0.005)
    assert report_a["dropped_above_threshold"] == 1
    assert report_a["rejected_borderline"] == 3  # 0.252, 0.2476, accent 0.2485
    assert report_a["rejected_by_class"]["notehead_x"] == 2
    assert report_a["rejected_by_class"]["accent"] == 1
    assert report_b["dropped_above_threshold"] == report_a["dropped_above_threshold"]
    assert report_b["rejected_by_class"] == report_a["rejected_by_class"]
    assert [item["confidence"] for item in report_a["dropped_items"]] == [
        pytest.approx(0.25202, abs=1e-6)
    ]
    # Zero dead-band reproduces the historical inclusive-threshold semantics.
    legacy_kept, legacy_report = apply_confidence_threshold(
        dets(0.0), 0.25, None, deadband=0.0
    )
    assert len(legacy_kept) == 2
    assert legacy_report["rejected_borderline"] == 0


def test_confidence_deadband_accent_override_and_order_preservation():
    from omr.infer import Detection
    from omr.scan_page import apply_confidence_threshold

    dets = [
        Detection(18, "accent", 0.102, 30, 30, 40, 40),
        Detection(4, "notehead_normal_filled", 0.30, 0, 0, 10, 10),
        Detection(18, "accent", 0.15, 20, 20, 30, 30),
        Detection(4, "notehead_normal_filled", 0.248, 50, 50, 60, 60),
    ]
    kept, report = apply_confidence_threshold(
        dets, 0.25, 0.10, deadband=0.005
    )
    # Accent threshold is 0.10: 0.102 is inside its dead-band and dropped,
    # 0.15 survives; input order is preserved among survivors.
    assert [d.confidence for d in kept] == [0.30, 0.15]
    assert report["accent_threshold"] == pytest.approx(0.10)
    assert report["dropped_above_threshold"] == 1
    assert report["below_threshold_in_band"] == 1  # notehead 0.248
