"""Tests for geometric repeat direction classification and beam/stem cleanup."""

from __future__ import annotations

import cv2
import numpy as np
from types import SimpleNamespace

from omr import assemble, cleanup, repeats
from omr.drum_omr_synth import CLASSES
from omr.infer import Detection
from omr.layout import Staff, StaffLine, System


def _fake_layout(image, *, space=20.0, top=60.0):
    lines = tuple(
        StaffLine(y=float(top + i * space), x0=20.0, x1=220.0, thickness=2.0)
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
    )


def _repeat_image(dots_side: str, *, draw_bars: bool = True, space: float = 20.0):
    image = np.full((160, 260), 255, dtype=np.uint8)
    for i in range(5):
        y = int(round(60 + i * space))
        cv2.line(image, (10, y), (250, y), 0, 2)
    if draw_bars:
        # Thin bar on the left, thick bar on the right (pair centre ~125).
        cv2.line(image, (119, 57), (119, 143), 0, 2)
        cv2.rectangle(image, (128, 57), (134, 143), 0, -1)
    # Two repeat dots in the middle two staff spaces.
    if dots_side in {"left", "both"}:
        for cy in (90, 110):
            cv2.circle(image, (109, cy), 3, 0, -1)
    if dots_side in {"right", "both"}:
        for cy in (90, 110):
            cv2.circle(image, (145, cy), 3, 0, -1)
    return image


def _repeat_box():
    return (105.0, 55.0, 150.0, 145.0)


def test_classify_repeat_direction_geometry_left_right_both_and_unknown():
    for side, expected in (
        ("left", "backward"),
        ("right", "forward"),
        ("both", "both"),
    ):
        image = _repeat_image(side)
        layout = _fake_layout(image)
        result = repeats.classify_repeat_direction(
            layout, box=_repeat_box(), working_coords=True
        )
        assert result.direction == expected, (side, result)
        assert result.confidence >= 0.7
        assert result.barline_pair is True
        if side in {"left", "both"}:
            assert result.dots_left >= 2
        if side in {"right", "both"}:
            assert result.dots_right >= 2

    # A double barline without repeat dots is not silently assigned a side.
    no_dots = _repeat_image("none")
    result = repeats.classify_repeat_direction(
        _fake_layout(no_dots), box=_repeat_box(), working_coords=True
    )
    assert result.direction == "unknown"
    assert result.barline_pair is True
    assert "without" in result.reason or "dot" in result.reason

    # A single stem/note glyph is not a repeat barline.
    false_image = np.full((160, 260), 255, dtype=np.uint8)
    for i in range(5):
        cv2.line(false_image, (10, 60 + i * 20), (250, 60 + i * 20), 0, 2)
    cv2.line(false_image, (130, 15), (130, 145), 0, 3)
    cv2.circle(false_image, (125, 110), 7, 0, -1)
    result = repeats.classify_repeat_direction(
        _fake_layout(false_image), box=(110.0, 70.0, 150.0, 145.0), working_coords=True
    )
    assert result.direction == "unknown"
    assert result.barline_pair is False


def test_cleanup_dedupes_and_filters_unanchored_beams_and_stems():
    note = Detection(4, "notehead_normal_filled", 0.9, 100, 100, 120, 120)
    good_beam = Detection(14, "beam", 0.8, 100, 78, 180, 86)
    dup_beam = Detection(14, "beam", 0.4, 102, 78, 178, 86)
    tiny_beam = Detection(14, "beam", 0.7, 100, 40, 106, 42)
    far_beam = Detection(14, "beam", 0.7, 500, 500, 580, 508)
    good_stem = Detection(15, "stem", 0.8, 145, 84, 151, 120)
    far_stem = Detection(15, "stem", 0.8, 500, 600, 506, 660)
    layout = SimpleNamespace(
        systems=(SimpleNamespace(space=20.0, top_y_at=lambda x: 0.0, bottom_y_at=lambda x: 100.0),),
        deskew_angle_deg=0.0,
        deskew_matrix=None,
        to_working_box=lambda box: tuple(float(v) for v in box),
    )
    dets = [note, good_beam, dup_beam, tiny_beam, far_beam, good_stem, far_stem]
    cleaned, report = cleanup.cleanup_non_note_detections(dets, layout)
    assert report.before == {"beam": 4, "stem": 2}
    assert report.after == {"beam": 1, "stem": 1}
    assert report.removed == {"beam": 3, "stem": 1}
    assert report.removed_by_reason["duplicate"] == 1
    assert report.removed_by_reason["fragment"] == 1
    assert report.removed_by_reason["unanchored"] == 2
    assert [d.class_name for d in cleaned] == [
        "notehead_normal_filled",
        "beam",
        "stem",
    ]


def test_overlapping_false_accent_is_not_matched_to_note():
    # Use a real synthetic page so assembly runs end-to-end.
    from omr import layout as layout_mod
    from omr.drum_omr_synth import render_strip

    strip_image, _labels = render_strip(1)
    page = layout_mod.analyze_layout(np.asarray(strip_image))
    staff = page.systems[0].staves[0]
    bar = page.systems[0].bars[-1]
    cx = (bar.x0 + bar.x1) * 0.5
    sy = staff.top_y_at(cx) + 3.0 * staff.space * 0.5
    note = Detection(
        CLASSES.index("notehead_normal_filled"),
        "notehead_normal_filled",
        0.9,
        cx - 10,
        sy - 10,
        cx + 10,
        sy + 10,
    )
    # Accent-looking box directly over a stem/repeat detection: must be
    # rejected so no false accent is attached to the snare note.
    stem = Detection(
        CLASSES.index("stem"),
        "stem",
        0.8,
        cx - 3,
        sy - 2.5 * staff.space,
        cx + 3,
        sy - 0.5 * staff.space,
    )
    accent = Detection(
        CLASSES.index("accent"),
        "accent",
        0.12,
        cx - 8,
        sy - 2.7 * staff.space,
        cx + 8,
        sy - 1.8 * staff.space,
    )
    result = assemble.assemble_page(
        page,
        [note, stem, accent],
        name="false-accent",
        time_sig=(4, 4),
        adjust_first_bar_for_clef_time=False,
    )
    snare_events = [e for e in result.events if e.bar == bar.bar_index]
    assert snare_events
    assert all(not e.accent for e in snare_events)
    assert result.rhythm_summary["accent_matching"]["rejected_overlap"] == 1
    assert result.rhythm_summary["accent_matching"]["matched_onsets"] == 0

    # A clean isolated accent above the same note still matches.
    clean_accent = Detection(
        CLASSES.index("accent"),
        "accent",
        0.9,
        cx - 8,
        sy - 3.0 * staff.space,
        cx + 8,
        sy - 1.8 * staff.space,
    )
    result2 = assemble.assemble_page(
        page,
        [note, clean_accent],
        name="clean-accent",
        time_sig=(4, 4),
        adjust_first_bar_for_clef_time=False,
    )
    snare_events2 = [e for e in result2.events if e.bar == bar.bar_index]
    assert snare_events2
    assert any(e.accent for e in snare_events2)
    assert result2.rhythm_summary["accent_matching"]["matched_onsets"] == 1
