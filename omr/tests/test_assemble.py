"""Unit tests for the notehead -> voice/chart assembler."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from omr import assemble, layout, notation
from omr.drum_omr_synth import CLASSES, render_strip
from omr.infer import Detection


def test_voice_map_matches_roland_default_profile():
    profile = assemble.load_kit_profile("roland_default")
    validated = assemble.validate_voice_map(None, profile)
    assert set(validated) == assemble.NOTEHEAD_CLASSES
    # Explicit checks for the calibrated real-notation anchor heuristic.
    # Normal noteheads: middle staff = snare, bottom space = kick, upper = toms.
    assert assemble.map_notehead("notehead_normal_filled", 3.0).pad == "snare_head"
    assert assemble.map_notehead("notehead_normal_filled", 7.0).pad == "kick"
    assert assemble.map_notehead("notehead_normal_filled", 7.5).pad == "kick"
    assert assemble.map_notehead("notehead_normal_filled", 5.0).pad == "snare_head"
    assert assemble.map_notehead("notehead_normal_filled", 2.0).pad == "tom3_head"
    assert assemble.map_notehead("notehead_normal_filled", 1.0).pad == "tom2_head"
    assert assemble.map_notehead("notehead_normal_filled", 0.0).pad == "tom1_head"
    assert assemble.map_notehead("notehead_normal_open", 3.0).pad == "snare_head"
    # Above-staff x noteheads are closed hi-hats; crashes sit higher, ride near
    # the top line.
    assert assemble.map_notehead("notehead_x", -1.0).pad == "hihat_closed_bow"
    assert assemble.map_notehead("notehead_x", -1.5).pad == "hihat_closed_bow"
    assert assemble.map_notehead("notehead_x", -2.5).pad == "crash1_bow"
    assert assemble.map_notehead("notehead_x", 0.0).pad == "ride_bow"
    assert assemble.map_notehead("notehead_x", 5.0).pad == "snare_xstick"
    assert assemble.map_notehead("notehead_circle_x", -1.0).pad == "hihat_open_bow"
    assert assemble.map_notehead("notehead_diamond", -1.0).pad == "ride_bell"
    assert assemble.map_notehead("notehead_triangle", 1.0).pad == "snare_rim"
    assert assemble.map_notehead("notehead_normal_filled", 3.0).midi_note == 38


def test_voice_map_json_override_partial(tmp_path):
    path = tmp_path / "voice_map.json"
    path.write_text(
        '{"notehead_x": [{"position": -1.0, "group": "crash1", '
        '"pad": "crash1_bow", "midi": 49}]}',
        encoding="utf-8",
    )
    override = assemble.load_voice_map_file(path)
    # Omitted classes fall back to defaults; overridden class uses JSON anchors.
    assert assemble.map_notehead("notehead_x", -1.0, override).pad == "crash1_bow"
    assert assemble.map_notehead("notehead_normal_filled", 7.0, override).pad == "kick"


def test_quantize_beat_offset_handles_bar_edges_and_grid():
    step = 1.0 / 12.0
    assert assemble.quantize_beat_offset(100, 100, 500, 4.0, grid_per_beat=12) == 0.0
    assert assemble.quantize_beat_offset(300, 100, 500, 4.0, grid_per_beat=12) == 2.0
    beat = assemble.quantize_beat_offset(500, 100, 500, 4.0, grid_per_beat=12)
    assert 0.0 <= beat < 4.0
    assert abs(beat / step - round(beat / step)) < 1e-4
    # 2/2 has four quarter-note beats per bar as well.
    from omr.assemble import beats_per_bar

    assert beats_per_bar(2, 2) == 4.0
    assert beats_per_bar(12, 8) == 6.0


def test_assemble_synthetic_strip_from_exact_boxes():
    image, labels = render_strip(1)
    page = layout.analyze_layout(np.asarray(image))
    assert len(page.bars) == 2
    detections = [
        Detection(CLASSES.index(name), name, 0.95, x1, y1, x2, y2)
        for name, x1, y1, x2, y2 in labels
    ]
    result = assemble.assemble_page(
        page,
        detections,
        name="synthetic-1",
        time_sig=(4, 4),
        grid_per_beat=12,
        source_path="synthetic",
    )
    assert result.counts["events"] > 0
    assert len(result.events) == len(result.event_records)
    assert len(result.chart.events) == len(result.events)
    assert result.chart.time_sig_num == 4
    assert result.chart.time_sig_den == 4
    pads = {event.target_pad for event in result.events}
    # The synthetic strip contains hi-hat/x cymbals, snare and kick notes.
    assert any("hihat" in pad or "crash" in pad or "ride" in pad for pad in pads)
    assert any(pad == "kick" for pad in pads)
    for event in result.events:
        assert 0 <= event.bar < result.chart.bars
        assert 0.0 <= event.beat_offset < 4.0

    xml = assemble.render_musicxml(result.chart)
    root = ET.fromstring(xml)
    assert root.tag == "score-partwise"
    assert len(root.findall(".//measure")) == result.chart.bars


def test_assemble_custom_voice_map_and_accent_matching():
    image, _ = render_strip(1)
    page = layout.analyze_layout(np.asarray(image))
    staff = page.systems[0].staves[0]
    bar0 = page.systems[0].bars[0]
    # A snare notehead in the middle of bar 0 and an accent above it.
    cx = (bar0.x0 + bar0.x1) * 0.5
    snare_y = staff.top_y_at(cx) + 5.0 * staff.space * 0.5
    note = Detection(
        4,
        "notehead_normal_filled",
        0.9,
        cx - 10,
        snare_y - 10,
        cx + 10,
        snare_y + 10,
    )
    accent = Detection(
        18,
        "accent",
        0.9,
        cx - 8,
        snare_y - 3.0 * staff.space,
        cx + 8,
        snare_y - 1.8 * staff.space,
    )
    result = assemble.assemble_page(
        page, [note, accent], name="accent", time_sig=(4, 4)
    )
    assert len(result.events) == 1
    event = result.events[0]
    assert event.target_pad == "snare_head"
    assert event.midi_note == 38
    assert event.accent is True


def _synthetic_page_and_bar(seed: int = 1):
    image, _ = render_strip(seed)
    page = layout.analyze_layout(np.asarray(image))
    system = page.systems[0]
    bar = system.bars[-1]
    staff = system.staves[0]
    return page, bar, staff


def _note_detection_at_beat(
    page,
    bar,
    staff,
    beat_offset: float,
    *,
    class_name: str = "notehead_x",
    position: float = -1.0,
    bar_beats: float = 4.0,
    size: float = 12.0,
) -> Detection:
    fraction = float(beat_offset) / float(bar_beats)
    cx = bar.x0 + fraction * (bar.x1 - bar.x0)
    cy = staff.top_y_at(cx) + float(position) * staff.space * 0.5
    half = size * 0.5
    return Detection(
        CLASSES.index(class_name),
        class_name,
        0.95,
        cx - half,
        cy - half,
        cx + half,
        cy + half,
    )


def _assemble_synthetic_notes(offsets, *, repeat_markers=None, extra_detections=()):
    page, bar, staff = _synthetic_page_and_bar(1)
    detections = [
        _note_detection_at_beat(page, bar, staff, offset)
        for offset in offsets
    ]
    detections.extend(extra_detections)
    result = assemble.assemble_page(
        page,
        detections,
        name="synthetic-rhythm",
        time_sig=(4, 4),
        grid_per_beat=12,
        adjust_first_bar_for_clef_time=False,
        repeat_markers=repeat_markers,
    )
    return page, bar, staff, result


def test_assembler_infers_durations_to_next_onset_and_bar_end():
    page, bar, staff, result = _assemble_synthetic_notes([0.0, 1.0, 3.0])
    events = sorted(result.events, key=lambda event: event.beat_offset)
    assert len(events) == 3
    assert all(event.bar == bar.bar_index for event in events)
    assert [event.beat_offset for event in events] == pytest.approx([0.0, 1.0, 3.0], abs=0.01)
    assert [event.duration_beats for event in events] == pytest.approx(
        [1.0, 2.0, 1.0], abs=0.001
    )
    # Events in the single voice never overlap and the last reaches the bar end.
    for current, following in zip(events, events[1:]):
        assert current.beat_offset + current.duration_beats <= following.beat_offset + 1e-4
    assert events[-1].beat_offset + events[-1].duration_beats == pytest.approx(4.0, abs=0.01)

    records = result.event_records
    assert [record["duration_beats"] for record in records] == pytest.approx(
        [1.0, 2.0, 1.0], abs=0.001
    )
    assert records[0]["voice"] == 1
    assert records[0]["note_type"] == "quarter"
    assert records[1]["note_type"] == "half"
    assert result.score is not None
    assert len(result.score.events) == 3
    assert result.rhythm_summary["duration_distribution"] == {"1": 2, "2": 1}
    assert result.rhythm_summary["triplet_groups"] == 0

    # The unused earlier bar is an explicit full-bar rest.
    assert result.rhythm_summary["empty_bars"] == [0]
    assert result.rhythm_summary["empty_bar_count"] == 1
    xml = assemble.render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = root.findall(".//part/measure")
    assert len(measures) == result.chart.bars
    empty_measure = measures[0]
    rest = empty_measure.find("note/rest")
    assert rest is not None and rest.attrib.get("measure") == "yes"


def test_assembler_clamps_last_note_to_one_grid_unit_at_bar_end():
    _page, bar, _staff, result = _assemble_synthetic_notes([47.0 / 12.0])
    assert len(result.events) == 1
    event = result.events[0]
    assert event.beat_offset == pytest.approx(47.0 / 12.0, abs=0.001)
    assert event.duration_beats == pytest.approx(1.0 / 12.0, abs=0.001)
    assert event.beat_offset + event.duration_beats == pytest.approx(4.0, abs=0.002)
    assert notation.validate_musicxml(assemble.render_musicxml(result.score)) == []


def test_assembler_detects_triplets_and_marks_tuplets():
    offsets = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    page, bar, staff, result = _assemble_synthetic_notes(offsets)
    events = sorted(result.events, key=lambda event: event.beat_offset)
    assert [event.beat_offset for event in events] == pytest.approx(
        offsets, abs=0.02
    )
    assert [event.duration_beats for event in events[:3]] == pytest.approx(
        [1.0 / 3.0] * 3, abs=0.001
    )
    assert events[3].duration_beats == pytest.approx(3.0, abs=0.01)
    assert result.rhythm_summary["triplet_groups"] == 1
    assert result.rhythm_summary["triplet_events"] == 3
    assert result.counts["triplet_groups"] == 1

    records = sorted(result.event_records, key=lambda record: record["beat_offset"])
    assert records[0]["tuplet_position"] == "start"
    assert records[1]["tuplet_position"] == "middle"
    assert records[2]["tuplet_position"] == "stop"
    assert records[0]["tuplet_group"] == records[1]["tuplet_group"] == records[2]["tuplet_group"]
    assert records[0]["tuplet_actual_notes"] == 3
    assert records[0]["tuplet_normal_notes"] == 2
    assert records[3]["tuplet_group"] is None

    score_events = sorted(result.score.events, key=lambda event: event.beat_offset)
    assert score_events[0].tuplet is not None
    assert score_events[0].tuplet.position == "start"
    assert score_events[2].tuplet.position == "stop"

    xml = assemble.render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    assert len(root.findall(".//time-modification")) == 3
    assert len(root.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root.findall(".//notations/tuplet[@type='stop']")) == 1


def test_assembler_explicit_repeat_marker_injection():
    page, bar, staff = _synthetic_page_and_bar(1)
    result = assemble.assemble_page(
        page,
        [_note_detection_at_beat(page, bar, staff, 0.0)],
        name="repeat-inject",
        time_sig=(4, 4),
        grid_per_beat=12,
        adjust_first_bar_for_clef_time=False,
        repeat_markers=[(0, "forward"), (bar.bar_index, "backward")],
    )
    marks = [(mark.bar, mark.direction) for mark in result.repeat_markers]
    assert marks == [(0, "forward"), (bar.bar_index, "backward")]
    assert result.rhythm_summary["repeat_forward_bars"] == [0]
    assert result.rhythm_summary["repeat_backward_bars"] == [bar.bar_index]
    assert result.rhythm_summary["repeat_marker_count"] == 2

    xml = assemble.render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = root.findall(".//part/measure")
    assert measures[0].find("barline/repeat").attrib["direction"] == "forward"
    assert measures[bar.bar_index].find("barline/repeat").attrib["direction"] == "backward"


def test_assembler_maps_repeat_barline_detections_to_bar_markers():
    page, bar, staff = _synthetic_page_and_bar(1)
    first_bar = page.systems[0].bars[0]
    # Near left edge of first bar -> forward; near right edge of last bar ->
    # backward.
    forward_det = Detection(
        CLASSES.index("repeat_barline"),
        "repeat_barline",
        0.9,
        first_bar.x0 + 2.0,
        staff.top_y_at(first_bar.x0) + 1.0 * staff.space,
        first_bar.x0 + 12.0,
        staff.top_y_at(first_bar.x0) + 3.0 * staff.space,
    )
    backward_cx = bar.x1 - max(3.0, 0.03 * bar.width)
    backward_det = Detection(
        CLASSES.index("repeat_barline"),
        "repeat_barline",
        0.9,
        backward_cx - 6.0,
        staff.top_y_at(backward_cx) + 1.0 * staff.space,
        backward_cx + 6.0,
        staff.top_y_at(backward_cx) + 3.0 * staff.space,
    )
    result = assemble.assemble_page(
        page,
        [
            _note_detection_at_beat(page, bar, staff, 0.0),
            forward_det,
            backward_det,
        ],
        name="repeat-detect",
        time_sig=(4, 4),
        grid_per_beat=12,
        adjust_first_bar_for_clef_time=False,
    )
    marks = {(mark.bar, mark.direction) for mark in result.repeat_markers}
    assert (first_bar.bar_index, "forward") in marks
    assert (bar.bar_index, "backward") in marks
    xml = assemble.render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []


def test_fit_beat_grid_recovers_padding_scale_and_triplets():
    page, bar, staff = _synthetic_page_and_bar(1)
    width = bar.x1 - bar.x0
    padding = 0.07 * width
    beat_px = 0.225 * width  # ~10% compression vs linear barline mapping
    beats = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0]
    xs = [bar.x0 + padding + beat * beat_px for beat in beats]
    grid = assemble.fit_beat_grid(
        xs,
        bar_x0=bar.x0,
        bar_x1=bar.x1,
        bar_beats=4.0,
        grid_per_beat=12,
        space=staff.space,
    )
    assert grid is not None and grid.calibrated
    assert grid.left_pad_px == pytest.approx(padding, abs=width * 0.015)
    assert grid.scale == pytest.approx(beat_px / (width / 4.0), abs=0.02)
    recovered = [grid.snapped_beat_offset(x) for x in xs]
    assert recovered == pytest.approx(beats, abs=1e-6)

    # Missing onsets (rests) and a chord column still fit cleanly.
    sparse_beats = [0.0, 1.0 / 3.0, 2.0 / 3.0, 2.0]
    sparse_xs = [
        bar.x0 + padding + beat * beat_px for beat in sparse_beats
    ] + [bar.x0 + padding + (1.0 / 3.0) * beat_px + 0.8]
    grid_sparse = assemble.fit_beat_grid(
        sparse_xs,
        bar_x0=bar.x0,
        bar_x1=bar.x1,
        bar_beats=4.0,
        grid_per_beat=12,
        space=staff.space,
    )
    assert grid_sparse is not None
    assert [grid_sparse.snapped_beat_offset(x) for x in sparse_xs[:4]] == (
        pytest.approx(sparse_beats, abs=1e-6)
    )

    # Too few onsets must not overfit to a phase-shifted grid.
    assert (
        assemble.fit_beat_grid(
            [bar.x0 + padding, bar.x0 + padding + 0.5 * width],
            bar_x0=bar.x0,
            bar_x1=bar.x1,
            bar_beats=4.0,
            grid_per_beat=12,
            space=staff.space,
        )
        is None
    )


def test_assemble_calibrates_padded_triplets_and_unsnaps_noise():
    page, bar, staff = _synthetic_page_and_bar(1)
    width = bar.x1 - bar.x0
    padding = 0.06 * width
    beat_px = 0.228 * width
    beats = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0]
    dets = []
    for idx, beat in enumerate(beats):
        cx = bar.x0 + padding + beat * beat_px
        cy = staff.top_y_at(cx) - 1.0 * staff.space * 0.5
        dets.append(
            Detection(
                6,
                "notehead_x",
                0.9,
                cx - 10,
                cy - 10,
                cx + 10,
                cy + 10,
            )
        )
        if idx == 1:
            # A chord note at the same onset, slightly shifted in x.
            dets.append(
                Detection(
                    4,
                    "notehead_normal_filled",
                    0.85,
                    cx + 0.8 - 10,
                    staff.top_y_at(cx) + 3.0 * staff.space * 0.5 - 10,
                    cx + 0.8 + 10,
                    staff.top_y_at(cx) + 3.0 * staff.space * 0.5 + 10,
                )
            )
    result = assemble.assemble_page(
        page,
        dets,
        name="calibrated",
        time_sig=(4, 4),
        grid_per_beat=12,
        adjust_first_bar_for_clef_time=False,
    )
    assert result.events
    assert all(event.bar == bar.bar_index for event in result.events)
    offsets = sorted({round(event.beat_offset, 6) for event in result.events})
    assert offsets == pytest.approx(beats, abs=1e-6)
    # The two triplet groups of three onsets are marked as tuplets.
    assert result.rhythm_summary["triplet_groups"] == 2
    assert result.rhythm_summary["grid_calibration"]["calibrated_bars"] == 1
    assert result.rhythm_summary["empty_bars"] == [0]


def test_spurious_noteheads_are_filtered():
    page, bar, staff = _synthetic_page_and_bar(1)
    cx = (bar.x0 + bar.x1) * 0.5
    good_cy = staff.top_y_at(cx) - 0.5 * staff.space
    note_x = Detection(
        6,
        "notehead_x",
        0.9,
        cx - 10,
        good_cy - 10,
        cx + 10,
        good_cy + 10,
    )
    far_above = Detection(
        4,
        "notehead_normal_filled",
        0.9,
        cx - 5,
        staff.top_y_at(cx) - 5.0 * staff.space - 8,
        cx + 5,
        staff.top_y_at(cx) - 5.0 * staff.space + 8,
    )
    far_below = Detection(
        4,
        "notehead_normal_filled",
        0.9,
        cx - 5,
        staff.bottom_y_at(cx) + 4.0 * staff.space - 8,
        cx + 5,
        staff.bottom_y_at(cx) + 4.0 * staff.space + 8,
    )
    tiny_dot = Detection(
        4,
        "notehead_normal_filled",
        0.6,
        bar.x0 + 0.25 * (bar.x1 - bar.x0) - 3,
        staff.top_y_at(cx) + 4.0 * staff.space - 3,
        bar.x0 + 0.25 * (bar.x1 - bar.x0) + 3,
        staff.top_y_at(cx) + 4.0 * staff.space + 3,
    )
    overlapping_duplicate = Detection(
        5,
        "notehead_normal_open",
        0.7,
        cx - 9,
        good_cy - 9,
        cx + 9,
        good_cy + 9,
    )
    result = assemble.assemble_page(
        page,
        [note_x, far_above, far_below, tiny_dot, overlapping_duplicate],
        name="filtered",
        time_sig=(4, 4),
        grid_per_beat=12,
        adjust_first_bar_for_clef_time=False,
    )
    assert len(result.events) == 1
    assert result.events[0].target_pad == "hihat_closed_bow"
    assert any("spurious notehead" in warning for warning in result.warnings)


def test_render_musicxml_accepts_legacy_chart():
    _page, _bar, _staff, result = _assemble_synthetic_notes([0.0, 1.0])
    xml = assemble.render_musicxml(result.chart)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    assert root.tag == "score-partwise"
    assert root.attrib["version"] == "4.0"
    assert len(root.findall(".//part/measure")) == result.chart.bars


def test_assembler_normalizes_compound_gap_durations_and_emits_typed_rests():
    # 5/12 beat gap between onsets is not a single standard note value; the
    # attack gets a grid-aligned triplet eighth and the leftover gap is a
    # typed triplet rest.  Onsets and event count are preserved.
    _page, bar, _staff, result = _assemble_synthetic_notes([0.0, 5.0 / 12.0])
    events = sorted(result.events, key=lambda event: event.beat_offset)
    assert [e.beat_offset for e in events] == pytest.approx(
        [0.0, 5.0 / 12.0], abs=1e-3
    )
    assert all(event.bar == bar.bar_index for event in events)
    assert result.rhythm_summary["note_type_distribution"]
    assert "unknown" not in result.rhythm_summary["note_type_distribution"]
    assert all(record["note_type"] is not None for record in result.event_records)
    first = result.event_records[0]
    assert first["duration_beats"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert first["tuplet_position"] == "start-stop"

    xml = assemble.render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    for measure in root.findall(".//part/measure"):
        for note in measure.findall("note"):
            rest = note.find("rest")
            is_measure_rest = (
                rest is not None and rest.attrib.get("measure") == "yes"
            )
            if not is_measure_rest:
                assert note.findtext("type") is not None
        notes = measure.findall("note")
        if notes:
            total = sum(
                int(note.findtext("duration", "0"))
                for note in notes
                if note.find("chord") is None
            )
            divisions = int(
                root.findtext(".//attributes/divisions") or "12"
            )
            assert total == 4 * divisions


def test_beam_triplet_override_fixes_mixed_triplet_spacing():
    from types import SimpleNamespace

    bar = SimpleNamespace(x0=0.0, x1=800.0)
    staff = SimpleNamespace(
        space=20.0,
        top_y_at=lambda x: 100.0,
        bottom_y_at=lambda x: 180.0,
    )
    width = bar.x1 - bar.x0
    # Two beamed triplet groups whose affine grid mapping lands on non-triplet
    # offsets, followed by two longer notes.
    xs = [
        bar.x0 + fraction * width
        for fraction in (0.0625, 0.1667, 0.2708, 0.3542, 0.4375, 0.5208, 0.670, 0.790)
    ]
    clusters = []
    for cx in xs:
        cy = staff.top_y_at(cx) - 0.5 * staff.space
        clusters.append(
            [
                {
                    "raw_cx": cx,
                    "cx": cx,
                    "box": (cx - 6, cy - 6, cx + 6, cy + 6),
                    "detection": SimpleNamespace(class_name="notehead_x"),
                }
            ]
        )
    working_dets = []
    for group in ([0, 1, 2], [3, 4, 5]):
        x1 = xs[group[0]] - 0.15 * staff.space
        x2 = xs[group[2]] + 0.20 * staff.space
        y = staff.top_y_at(x1) - 2.6 * staff.space
        beam = SimpleNamespace(class_name="beam", confidence=0.8)
        working_dets.append(
            {
                "detection": beam,
                "box": (x1, y, x2, y + 0.35 * staff.space),
                "cx": (x1 + x2) * 0.5,
                "cy": y + 0.175 * staff.space,
                "width": x2 - x1,
                "height": 0.35 * staff.space,
            }
        )
    grid = assemble.linear_beat_grid(bar.x0, bar.x1, 4.0, 12)
    override = assemble._beam_triplet_override(
        clusters,
        working_dets=working_dets,
        system=SimpleNamespace(index=0),
        bar=bar,
        staff=staff,
        space=staff.space,
        eff_bar_beats=4.0,
        grid=grid,
    )
    assert override == pytest.approx(
        {
            0: 0.0,
            1: 1.0 / 3.0,
            2: 2.0 / 3.0,
            3: 1.0,
            4: 4.0 / 3.0,
            5: 5.0 / 3.0,
            6: 2.0,
            7: 3.0,
        },
        abs=1e-6,
    )
