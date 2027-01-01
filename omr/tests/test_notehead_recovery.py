"""Synthetic pixel tests for conservative open hi-hat recovery."""

from __future__ import annotations

import cv2
import numpy as np
from types import SimpleNamespace

from omr import notehead_recovery
from omr.infer import Detection
from omr.layout import Staff, StaffLine, System


def _fake_layout(image, *, space=20.0, top=60.0):
    lines = tuple(
        StaffLine(
            y=float(top + i * space),
            x0=20.0,
            x1=220.0,
            thickness=2.0,
        )
        for i in range(5)
    )
    staff = Staff(lines=lines, space=float(space), x0=20.0, x1=220.0)
    system = System(
        index=0,
        staves=(staff,),
        barlines=(),
        bars=(),
        space=float(space),
    )
    return SimpleNamespace(
        working_image=image,
        systems=(system,),
        deskew_angle_deg=0.0,
        to_working_box=lambda box: tuple(float(v) for v in box),
        to_original_box=lambda box: tuple(float(v) for v in box),
    )


def _page_image(*, draw_hat: bool = True, draw_repeat: bool = False):
    image = np.full((160, 260), 255, dtype=np.uint8)
    for i in range(5):
        cv2.line(image, (10, 60 + i * 20), (250, 60 + i * 20), 0, 2)
    if draw_hat:
        # Circle-x / open hi-hat glyph above the top line (position ~-1.85)
        # plus its tall upward stem, mimicking the Rosanna mislabeled box.
        cx, cy = 110, 40
        cv2.ellipse(image, (cx, cy), (12, 8), 0, 0, 360, 0, 2)
        cv2.line(image, (cx - 8, cy - 6), (cx + 8, cy + 6), 0, 2)
        cv2.line(image, (cx - 8, cy + 6), (cx + 8, cy - 6), 0, 2)
        cv2.line(image, (cx - 17, cy), (cx + 17, cy), 0, 2)
        cv2.line(image, (cx + 9, cy - 22), (cx + 10, cy + 25), 0, 3)
    if draw_repeat:
        # Thin/thick barline pair with repeat dots inside the staff.
        cv2.line(image, (188, 57), (188, 143), 0, 2)
        cv2.rectangle(image, (197, 57), (203, 143), 0, -1)
        for cy in (88, 108):
            cv2.circle(image, (178, cy), 3, 0, -1)
    return image


def test_mislabeled_repeat_box_recovers_open_hat_glyph():
    layout = _fake_layout(_page_image(draw_hat=True))
    seed = Detection(2, "repeat_barline", 0.35, 90, 5, 128, 110)
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, [seed]
    )
    assert warnings == []
    assert report.scanned_repeat_seeds == 1
    assert report.recovered_count == 1
    recovered = report.recovered[0]
    assert recovered.source == "geometric_open_hat_recovery"
    assert recovered.holes >= 2
    assert -3.5 <= recovered.staff_position <= 0.0
    assert len(out) == 1
    det = out[0]
    assert det.class_name == "notehead_circle_x"
    assert det.source == "geometric_open_hat_recovery"
    assert det.confidence >= 0.25
    assert det.x1 == recovered.box[0] and det.x2 == recovered.box[2]
    # The recovered box is the glyph, not the tall stem+glyph repeat box.
    assert det.height < det.width * 1.2
    assert det.height < 0.5 * (110 - 5)
    serialized = det.to_dict()
    assert serialized["source"] == "geometric_open_hat_recovery"
    assert Detection.from_dict(serialized).source == "geometric_open_hat_recovery"


def test_true_barline_and_non_hat_box_are_rejected():
    layout = _fake_layout(_page_image(draw_hat=False, draw_repeat=True))
    seed = Detection(2, "repeat_barline", 0.9, 165, 50, 210, 150)
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, [seed]
    )
    assert warnings == []
    assert report.recovered_count == 0
    assert report.rejected.get("no_verified_glyph", 0) == 1
    assert out == [seed]
    assert all(det.class_name != "notehead_circle_x" for det in out)

    # A bare stem/beam (Rosanna's false intra-bar repeat box) is also rejected.
    stem_image = _page_image(draw_hat=False)
    cv2.line(stem_image, (110, 12), (112, 105), 0, 4)
    cv2.rectangle(stem_image, (80, 12), (145, 24), 0, -1)
    stem_layout = _fake_layout(stem_image)
    stem_seed = Detection(2, "repeat_barline", 0.68, 85, 8, 140, 112)
    out2, report2, _ = notehead_recovery.recover_open_hat_noteheads(
        stem_layout, [stem_seed]
    )
    assert report2.recovered_count == 0
    assert out2 == [stem_seed]


def test_existing_notehead_is_not_doubled():
    layout = _fake_layout(_page_image(draw_hat=True))
    seed = Detection(2, "repeat_barline", 0.3, 90, 5, 128, 110)
    existing = Detection(4, "notehead_circle_x", 0.9, 93, 32, 117, 51)
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, [seed, existing]
    )
    assert report.recovered_count == 0
    assert report.suppressed_duplicates == 1
    assert any("suppressed duplicate" in warning for warning in warnings)
    circle_dets = [d for d in out if d.class_name == "notehead_circle_x"]
    assert circle_dets == [existing]
    # The mislabeled repeat seed is removed once its pixels are verified.
    assert all(d.class_name != "repeat_barline" for d in out)


def _plain_x_image(draw_hat: bool = False):
    if draw_hat:
        return _page_image(draw_hat=True)
    image = _page_image(draw_hat=False)
    cx, cy = 110, 40
    cv2.line(image, (cx - 8, cy - 6), (cx + 8, cy + 6), 0, 2)
    cv2.line(image, (cx - 8, cy + 6), (cx + 8, cy - 6), 0, 2)
    cv2.line(image, (cx + 9, cy - 22), (cx + 10, cy + 25), 0, 3)
    return image


def test_ringed_notehead_x_is_reclassified_keeping_box_and_confidence():
    layout = _fake_layout(_page_image(draw_hat=True))
    det = Detection(6, "notehead_x", 0.61, 95, 30, 121, 53)
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, [det]
    )
    assert warnings == []
    assert report.scanned_notehead_x == 1
    assert report.reclassified_count == 1
    assert report.seedless_recovered_count == 0
    assert report.recovered[0].source == "geometric_open_hat_reclass"
    assert report.recovered[0].holes >= 2
    assert len(out) == 1
    reclassified = out[0]
    assert reclassified.class_name == "notehead_circle_x"
    assert reclassified.source == "geometric_open_hat_reclass"
    assert reclassified.confidence == det.confidence
    assert reclassified.box == det.box
    assert Detection.from_dict(reclassified.to_dict()).source == (
        "geometric_open_hat_reclass"
    )
    # Seedless pass sees the same (now occupied) glyph and must not duplicate.
    assert report.seedless_suppressed_duplicates == 1


def test_plain_closed_x_is_not_reclassified():
    layout = _fake_layout(_plain_x_image(draw_hat=False))
    det = Detection(6, "notehead_x", 0.7, 95, 30, 121, 53)
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, [det]
    )
    assert warnings == []
    assert report.scanned_notehead_x == 1
    assert report.reclassified_count == 0
    assert report.seedless_recovered_count == 0
    assert out == [det]
    assert all(
        d.class_name == "notehead_x" and d.source == "model" for d in out
    )


def test_seedless_scan_recovers_open_hat_without_any_detection():
    layout = _fake_layout(_page_image(draw_hat=True))
    out, report, warnings = notehead_recovery.recover_open_hat_noteheads(
        layout, []
    )
    assert warnings == []
    assert report.scanned_staves == 1
    assert report.seedless_recovered_count == 1
    assert report.recovered_count == 1
    assert len(out) == 1
    det = out[0]
    assert det.class_name == "notehead_circle_x"
    assert det.source == "geometric_open_hat_seedless"
    assert det.confidence >= 0.25
    assert det.height < det.width * 1.2
    assert report.recovered[0].source == "geometric_open_hat_seedless"
    assert report.recovered[0].holes >= 2


def test_seedless_scan_rejects_non_symbols_ring_only_text_and_beam():
    # Empty staff: nothing recovered.
    layout = _fake_layout(_page_image(draw_hat=False))
    out, report, _ = notehead_recovery.recover_open_hat_noteheads(layout, [])
    assert out == []
    assert report.seedless_recovered_count == 0

    # Ring/oval only (no cross bar), text, barline and beam: all rejected.
    image = _page_image(draw_hat=False)
    cv2.ellipse(image, (60, 40), (12, 8), 0, 0, 360, 0, 2)
    cv2.line(image, (58, 18), (59, 65), 0, 3)
    cv2.putText(
        image, "8", (120, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2
    )
    cv2.line(image, (160, 4), (166, 58), 0, 4)
    cv2.rectangle(image, (180, 18), (240, 23), 0, -1)
    layout = _fake_layout(image)
    out, report, _ = notehead_recovery.recover_open_hat_noteheads(layout, [])
    assert out == []
    assert report.seedless_recovered_count == 0
    assert all(
        d.class_name != "notehead_circle_x" for d in out
    )


def test_seedless_duplicate_is_suppressed():
    layout = _fake_layout(_page_image(draw_hat=True))
    existing = Detection(4, "notehead_circle_x", 0.9, 93, 32, 117, 51)
    out, report, _ = notehead_recovery.recover_open_hat_noteheads(
        layout, [existing]
    )
    assert report.seedless_recovered_count == 0
    assert report.seedless_suppressed_duplicates == 1
    assert out == [existing]


def test_one_hole_ring_cross_fallback_is_tight_and_conservative():
    component = np.zeros((24, 43), dtype=np.uint8)
    cv2.ellipse(component, (24, 12), (11, 9), 0, 0, 360, 255, 3)
    component[10:14, :] = 255
    component[0:8, 12:22] = 0  # open the top hole; one enclosed lower hole
    area = int((component > 0).sum())
    assert notehead_recovery._component_holes(component)[0] == 1
    geometry = notehead_recovery._component_geometry(
        component, width=43.0, height=24.0, area=float(area), space=20.8
    )
    assert geometry is not None
    assert geometry[0] == 1

    # Ring only (no full-width cross bar) has one hole but must be rejected.
    ring = np.zeros((24, 43), dtype=np.uint8)
    cv2.ellipse(ring, (24, 12), (11, 9), 0, 0, 360, 255, 3)
    ring_area = int((ring > 0).sum())
    assert notehead_recovery._component_geometry(
        ring, width=43.0, height=24.0, area=float(ring_area), space=20.8
    ) is None

    # Plain closed x (diagonal strokes, no holes) must be rejected.
    plain = np.zeros((24, 43), dtype=np.uint8)
    cv2.line(plain, (2, 2), (40, 22), 255, 4)
    cv2.line(plain, (2, 22), (40, 2), 255, 4)
    plain_area = int((plain > 0).sum())
    assert notehead_recovery._component_geometry(
        plain, width=43.0, height=24.0, area=float(plain_area), space=20.8
    ) is None
