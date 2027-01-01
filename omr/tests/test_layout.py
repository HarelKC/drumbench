"""Layout tests on synthetic drum strips (no model needed)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from omr import layout
from omr.drum_omr_synth import render_strip


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_layout_finds_staff_system_and_bars_on_synthetic_strip(seed):
    image, labels = render_strip(seed)
    page = layout.analyze_layout(np.asarray(image))

    assert len(page.systems) >= 1
    assert len(page.bars) >= 1
    for system in page.systems:
        assert len(system.staves) >= 1
        staff = system.staves[0]
        assert len(staff.lines) == 5
        assert staff.space > 0
        ys = [line.y for line in staff.lines]
        diffs = np.diff(ys)
        assert np.allclose(diffs, np.median(diffs), atol=max(2.0, staff.space * 0.25))
        assert len(system.bars) >= 1
        for bar in system.bars:
            assert bar.x1 > bar.x0

    # Layout knows about barlines from the synthetic ground truth.
    truth_barline_xs = sorted(
        (x1 + x2) * 0.5
        for name, x1, y1, x2, y2 in labels
        if name in {"barline", "repeat_barline"}
    )
    assert truth_barline_xs
    detected_xs = [x for system in page.systems for x in system.barlines]
    assert detected_xs
    # Every ground-truth barline has a detected barline within a few pixels.
    for truth_x in truth_barline_xs:
        nearest = min(abs(truth_x - x) for x in detected_xs)
        assert nearest < 8.0, (seed, truth_x, detected_xs)


def test_layout_tiles_wide_strip_with_overlap_and_max_width():
    image, _ = render_strip(13)
    assert image.width > 1000
    page = layout.analyze_layout(np.asarray(image), max_tile_width=1000, horizontal_overlap=120)
    assert len(page.tiles) >= 2
    for tile in page.tiles:
        assert tile.width <= 1000
        assert tile.height > 0
        assert 0 <= tile.x0 < tile.x1 <= page.width
        assert 0 <= tile.y0 < tile.y1 <= page.height
    # Overlapping consecutive tiles within a system.
    system0_tiles = sorted(
        (t for t in page.tiles if t.system_index == 0), key=lambda t: t.x0
    )
    assert system0_tiles[1].x0 < system0_tiles[0].x1


def test_layout_deskews_slightly_rotated_scanned_strip():
    image, _ = render_strip(1)
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    rotation_deg = -2.0
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotation_deg, 1.0)
    rotated = cv2.warpAffine(
        arr,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(250, 248, 243),
    )
    angle = layout.estimate_skew_angle(rotated)
    # Rotation used to *create* the tilted strip was -2 deg; the correction
    # angle passed to getRotationMatrix2D has opposite sign (+2 deg).
    assert angle == pytest.approx(-rotation_deg, abs=0.7)
    page = layout.analyze_layout(rotated)
    assert len(page.systems) >= 1
    assert len(page.bars) >= 1
    staff = page.systems[0].staves[0]
    assert len(staff.lines) == 5


def test_layout_local_skew_handles_differently_rotated_systems():
    img1, _ = render_strip(1)
    img2, _ = render_strip(2)
    a1 = np.asarray(img1)
    a2 = np.asarray(img2)

    def rot(a, deg):
        h, w = a.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        return cv2.warpAffine(
            a,
            mat,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(250, 248, 243),
        )

    r1 = rot(a1, -3.0)
    r2 = rot(a2, 2.0)
    width = max(r1.shape[1], r2.shape[1])
    canvas = np.full(
        (r1.shape[0] + r2.shape[0] + 40, width, 3), 250, dtype=np.uint8
    )
    canvas[: r1.shape[0], : r1.shape[1]] = r1
    top = r1.shape[0] + 40
    canvas[top : top + r2.shape[0], : r2.shape[1]] = r2
    page = layout.analyze_layout(canvas)
    # The two systems need different local skew corrections; a single global
    # angle cannot straighten both.
    assert len(page.systems) == 2
    for system in page.systems:
        assert len(system.staves[0].lines) == 5
        assert len(system.bars) >= 1
    assert max(page.system_skew_angles_deg) - min(page.system_skew_angles_deg) > 3.0


def test_layout_local_skew_tracks_bowed_strip():
    image, _ = render_strip(3)
    a = np.asarray(image)
    h, w = a.shape[:2]
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    # Bow the staff lines downward toward the page edges.
    shift = 8.0 * ((xs - w / 2.0) / (w / 2.0)) ** 2
    canvas = np.full((h + 40, w, 3), 250, dtype=np.uint8)
    canvas[:h] = a
    curved = cv2.remap(
        canvas,
        xs,
        ys + shift + 5.0,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(250, 248, 243),
    )
    page = layout.analyze_layout(curved)
    assert len(page.systems) >= 1
    staff = page.systems[0].staves[0]
    assert len(staff.lines) == 5
    # Curved lines are modeled with a quadratic term or at least remain staff
    # lines with valid bars on the page.
    assert len(page.bars) >= 1
    assert any(abs(line.curvature) > 1e-7 for line in staff.lines)


def test_build_system_bars_keeps_pickup_but_not_clef_prefix():
    from omr.layout import Staff, StaffLine, build_system_bars

    lines = tuple(
        StaffLine(y=100.0 + i * 20.0, x0=100.0, x1=1000.0) for i in range(5)
    )
    staff = Staff(lines=lines, space=20.0, x0=100.0, x1=1000.0)

    # Wide prefix (a pickup group before a double barline) starts at x0.
    bars, nxt = build_system_bars(
        0, [staff], [540.0, 900.0], next_bar_index=0
    )
    assert nxt == 2
    assert len(bars) == 2
    assert bars[0].x0 == pytest.approx(100.0)
    assert bars[0].x1 == pytest.approx(540.0)
    assert bars[1].x0 == pytest.approx(540.0)

    # A short clef/time prefix merely starts at the first real barline.
    bars_small, _ = build_system_bars(
        0, [staff], [190.0, 900.0], next_bar_index=0
    )
    assert len(bars_small) == 1
    assert bars_small[0].x0 == pytest.approx(190.0)


def test_real_rosanna_layout_bars_and_systems(rosanna_pdf):
    image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
    page = layout.analyze_layout(image)
    assert len(page.systems) == 6
    assert 15 <= len(page.bars) <= 20
    for system in page.systems:
        assert system.bars
        for bar in system.bars:
            # No zero/tiny bogus bars (stem/clef/rest strokes), including the
            # short pickup bar which is still over 8 staff spaces wide.
            assert bar.width > system.space * 8.0
    system0 = page.systems[0]
    assert len(system0.bars) == 3
    assert system0.bars[0].x0 < system0.x0 + system0.space * 1.5
    # The false stem line ~471 must not survive as a boundary; the real
    # boundary is the double barline around x~574.
    boundaries = [bar.x0 for bar in system0.bars] + [system0.bars[-1].x1]
    assert all(abs(x - 471.0) > 10.0 for x in boundaries)
    assert min(abs(x - 574.0) for x in boundaries) < 12.0


def test_merge_detections_deduplicates_overlapping_crops():
    from omr.infer import Detection

    a = Detection(4, "notehead_normal_filled", 0.8, 10, 10, 30, 30)
    b = Detection(4, "notehead_normal_filled", 0.9, 11, 10, 31, 30)
    c = Detection(6, "notehead_x", 0.85, 10, 10, 30, 30)
    d = Detection(4, "notehead_normal_filled", 0.7, 100, 100, 120, 120)
    merged = layout.merge_detections([a, b, c, d])
    # Same-class duplicates collapse (higher confidence kept); other class
    # and separate box survive.
    assert len(merged) == 3
    kept = [m for m in merged if m.class_name == "notehead_normal_filled"]
    assert len(kept) == 2
    assert any(m.confidence == pytest.approx(0.9) for m in kept)
