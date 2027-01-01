"""Tests for structured manual OMR corrections/overrides."""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from omr import corrections, layout as layout_mod, scan_page
from omr.assemble import assemble_page, render_musicxml
from omr.drum_omr_synth import render_strip
from omr.notation import validate_musicxml


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _empty_assembly():
    image, _ = render_strip(1)
    page = layout_mod.analyze_layout(np.asarray(image))
    return assemble_page(
        page,
        [],
        name="Correction Test",
        time_sig=(4, 4),
        auto_pickup=False,
        detect_multi_rests=False,
    )


def _event(
    bar: int,
    offset: float,
    group: str,
    pad: str,
    **extra,
):
    data = {
        "bar": bar,
        "beat_offset": offset,
        "group": group,
        "pad": pad,
    }
    data.update(extra)
    return data


def test_template_and_schema_validation(tmp_path):
    assembly = _empty_assembly()
    replaced = corrections.apply_corrections(
        assembly,
        {
            "schema_version": 1,
            "events": [
                _event(
                    0,
                    0.0,
                    "hihat",
                    "hihat_closed_bow",
                    duration_beats=1.0,
                    notehead="x",
                ),
                _event(
                    0,
                    1.0,
                    "snare",
                    "snare_head",
                    duration_beats=1.0,
                ),
            ],
            "repeat_markers": [
                {"bar": 0, "direction": "forward"},
                {"bar": 0, "direction": "backward", "times": 2},
            ],
        },
    )
    template = corrections.build_corrections_template(replaced)
    assert template["schema_version"] == corrections.SCHEMA_VERSION
    assert len(template["events"]) == 2
    assert template["events"][0]["pad"] == "hihat_closed_bow"
    assert template["repeat_markers"] == [
        {"bar": 0, "direction": "forward", "times": None},
        {"bar": 0, "direction": "backward", "times": 2},
    ]
    assert "operations" in template and template["operations"] == []
    path = tmp_path / "corrections.json"
    written = corrections.write_corrections_template(path, replaced)
    assert written == path
    loaded = corrections.load_corrections(path)
    assert loaded["events"] == template["events"]
    assert loaded["repeat_markers"] == template["repeat_markers"]

    # Valid aliases are normalized.
    alias_doc = corrections.validate_corrections(
        {
            "ops": [],
            "repeats": [{"bar": 1, "direction": "backward"}],
        }
    )
    assert alias_doc["operations"] == []
    assert alias_doc["repeat_markers"] == [
        {"bar": 1, "direction": "backward", "times": None}
    ]

    with pytest.raises(ValueError, match="not found"):
        corrections.load_corrections(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid corrections JSON"):
        corrections.load_corrections(bad_json)


def test_event_replacement_update_add_remove_and_profile_validation():
    assembly = _empty_assembly()
    bars = assembly.chart.bars
    assert bars >= 2

    replaced = corrections.apply_corrections(
        assembly,
        {
            "events": [
                _event(
                    0,
                    0.0,
                    "hihat",
                    "hihat_closed_bow",
                    duration_beats=1.0,
                    sticking="R",
                ),
                _event(
                    0,
                    1.0,
                    "snare",
                    "snare_head",
                    duration_beats=1.0,
                    sticking="R",
                ),
                _event(
                    0,
                    2.0,
                    "kick",
                    "kick",
                    duration_beats=1.0,
                    sticking="F",
                ),
            ]
        },
    )
    assert len(replaced.score.events) == 3
    assert len(replaced.chart.events) == 3
    assert len(replaced.event_records) == 3
    assert validate_musicxml(render_musicxml(replaced.score)) == []

    updated = corrections.apply_corrections(
        replaced,
        {
            "operations": [
                {
                    "op": "update",
                    "match": {
                        "bar": 0,
                        "beat_offset": 0.0002,
                        "pad": "hihat_closed_bow",
                        "tolerance": 0.001,
                    },
                    "set": {
                        "group": "ride",
                        "pad": "ride_bow",
                        "midi_note": 51,
                        "sticking": "L",
                        "accent": True,
                        "ghost": True,
                    },
                },
                {
                    "op": "add",
                    "event": _event(
                        1,
                        0.0,
                        "kick",
                        "kick",
                        duration_beats=0.5,
                        sticking="F",
                    ),
                },
                {
                    "op": "remove",
                    "match": {
                        "bar": 0,
                        "beat_offset": 2.0,
                        "group": "kick",
                    },
                },
            ]
        },
    )
    summary = updated.corrections_summary
    assert summary["operations"] == {
        "total": 3,
        "add": 1,
        "update": 1,
        "remove": 1,
    }
    assert summary["events_before"] == 3
    assert summary["events_after"] == 3
    assert summary["events_added"] == 1
    assert summary["events_removed"] == 1
    events = list(updated.score.events)
    ride = [e for e in events if e.bar == 0 and abs(e.beat_offset) < 1e-9][0]
    assert ride.target_group == "ride"
    assert ride.target_pad == "ride_bow"
    assert ride.midi_note == 51
    assert ride.sticking == "L"
    assert ride.accent is True and ride.ghost is True
    assert not any(
        e.bar == 0 and e.target_group == "kick" for e in events
    )
    assert any(e.bar == 1 and e.target_group == "kick" for e in events)
    assert updated.corrections_summary["events_after"] == len(updated.event_records)
    assert validate_musicxml(render_musicxml(updated.score)) == []

    # Voice/profile validation for invalid or mismatched kit entries.
    with pytest.raises(ValueError, match="does not match profile"):
        corrections.apply_corrections(
            assembly,
            {
                "events": [
                    _event(
                        0,
                        0.0,
                        "snare",
                        "snare_head",
                        midi_note=36,
                    )
                ]
            },
        )
    with pytest.raises(ValueError, match="midi_note is required"):
        corrections.apply_corrections(
            assembly,
            {"events": [_event(0, 0.0, "snare", "not_a_real_pad")]},
        )
    with pytest.raises(ValueError, match="MIDI note 128|<= 127"):
        corrections.validate_corrections(
            {"events": [_event(0, 0.0, "snare", "snare_head", midi_note=128)]}
        )
    with pytest.raises(ValueError, match="sticking"):
        corrections.validate_corrections(
            {"events": [_event(0, 0.0, "snare", "snare_head", sticking="X")]}
        )


def test_duration_rest_recomputation_and_triplets():
    assembly = _empty_assembly()

    # Adding an onset without duration infers the gap and clamps the previous
    # explicit duration at the new onset; the missing measure gets a full rest.
    result = corrections.apply_corrections(
        assembly,
        {
            "events": [
                _event(
                    0,
                    0.0,
                    "snare",
                    "snare_head",
                    duration_beats=2.0,
                ),
                _event(
                    0,
                    2.0,
                    "kick",
                    "kick",
                    duration_beats=1.0,
                ),
            ],
            "operations": [
                {
                    "op": "add",
                    "event": _event(0, 1.0, "hihat", "hihat_closed_bow"),
                }
            ],
        },
    )
    by_offset = {round(e.beat_offset, 6): e for e in result.score.events}
    assert round(by_offset[0.0].duration_beats, 6) == 1.0
    assert round(by_offset[1.0].duration_beats, 6) == 1.0
    assert round(by_offset[2.0].duration_beats, 6) == 1.0
    assert any("clamped to next onset" in w for w in result.warnings)
    assert result.corrections_summary["warnings"]
    xml = render_musicxml(result.score)
    assert validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    # Empty second measure is emitted as a full-bar rest.
    measures = root.findall(".//part/measure")
    assert len(measures) == result.score.bars
    assert measures[1].find("note/rest[@measure='yes']") is not None
    # Partial measure gaps are filled with typed rests.
    measure_notes = measures[0].findall("note")
    assert any(n.find("rest") is not None for n in measure_notes)

    # Derived triplet gaps get balanced tuplet metadata and valid MusicXML.
    triplet = corrections.apply_corrections(
        assembly,
        {
            "events": [
                _event(0, 0.0, "snare", "snare_head"),
                _event(0, 1.0 / 3.0, "snare", "snare_head"),
                _event(0, 2.0 / 3.0, "snare", "snare_head"),
                _event(0, 1.0, "snare", "snare_head"),
            ]
        },
    )
    bar0 = sorted(
        (e for e in triplet.score.events if e.bar == 0),
        key=lambda e: e.beat_offset,
    )
    assert all(e.tuplet is not None for e in bar0[:3])
    assert [e.tuplet.position for e in bar0[:3]] == ["start", "middle", "stop"]
    assert all(abs(e.duration_beats - 1.0 / 3.0) < 1e-5 for e in bar0[:3])
    assert triplet.rhythm_summary["triplet_groups"] >= 1
    assert triplet.rhythm_summary["triplet_events"] >= 3
    assert validate_musicxml(render_musicxml(triplet.score)) == []

    # Explicit unrepresentable duration is rejected clearly.
    with pytest.raises(ValueError, match="not a representable"):
        corrections.apply_corrections(
            assembly,
            {
                "events": [
                    _event(
                        0,
                        0.0,
                        "snare",
                        "snare_head",
                        duration_beats=0.3,
                    )
                ]
            },
        )


def test_repeat_marker_and_pickup_overrides():
    assembly = _empty_assembly()
    result = corrections.apply_corrections(
        assembly,
        {
            "events": [
                _event(
                    0,
                    0.0,
                    "kick",
                    "kick",
                    duration_beats=0.5,
                )
            ],
            "repeat_markers": [
                {"bar": 0, "direction": "forward"},
                {"bar": 0, "direction": "backward", "times": 3},
            ],
            "pickup_beats": 1.0,
        },
    )
    assert [(r.bar, r.direction, r.times) for r in result.score.repeats] == [
        (0, "forward", None),
        (0, "backward", 3),
    ]
    assert result.score.pickup_beats == pytest.approx(1.0)
    assert result.corrections_summary["repeats_changed"] is True
    assert result.corrections_summary["pickup_beats_changed"] is True
    assert result.rhythm_summary["repeat_markers"] == [
        {"bar": 0, "direction": "forward", "times": None},
        {"bar": 0, "direction": "backward", "times": 3},
    ]
    assert result.rhythm_summary["pickup"]["beats"] == pytest.approx(1.0)
    xml = render_musicxml(result.score)
    assert validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = root.findall(".//part/measure")
    assert measures[0].attrib["number"] == "0"
    assert measures[0].attrib["implicit"] == "yes"
    backwards = root.findall(".//barline/repeat[@direction='backward']")
    assert backwards and backwards[0].attrib.get("times") == "3"

    # Empty repeat_markers clears existing markers.
    cleared = corrections.apply_corrections(result, {"repeat_markers": []})
    assert cleared.score.repeats == ()
    assert cleared.rhythm_summary["repeat_marker_count"] == 0
    assert validate_musicxml(render_musicxml(cleared.score)) == []

    with pytest.raises(ValueError, match="exceeds bar length"):
        corrections.apply_corrections(assembly, {"pickup_beats": 5.0})
    with pytest.raises(ValueError, match="outside bar"):
        corrections.apply_corrections(
            assembly,
            {
                "events": [
                    _event(
                        0,
                        1.2,
                        "kick",
                        "kick",
                        duration_beats=0.25,
                    )
                ],
                "pickup_beats": 1.0,
            },
        )


def test_invalid_corrections_errors():
    assembly = _empty_assembly()
    invalid_docs = [
        ({"unknown_key": 1}, "unknown field"),
        ({"schema_version": 2}, "unsupported version"),
        ({"events": "not-a-list"}, "expected a list"),
        ({"events": [{"bar": 0}]}, "missing required field"),
        (
            {"events": [_event(0, 0.0, "snare", "snare_head", extra=1)]},
            "unknown field",
        ),
        ({"operations": [{"op": "frobnicate"}]}, "unknown op"),
        (
            {
                "operations": [
                    {
                        "op": "add",
                        "event": _event(0, 0.0, "snare", "snare_head"),
                        "match": {"bar": 0, "beat_offset": 0.0, "pad": "x"},
                    }
                ]
            },
            "accepts only",
        ),
        (
            {
                "operations": [
                    {
                        "op": "update",
                        "match": {"bar": 0, "beat_offset": 0.0},
                        "set": {"sticking": "L"},
                    }
                ]
            },
            "include 'pad' and/or 'group'",
        ),
        (
            {"repeat_markers": [{"bar": 0, "direction": "sideways"}]},
            "must be 'forward' or 'backward'",
        ),
        (
            {
                "repeat_markers": [
                    {"bar": 0, "direction": "forward"},
                    {"bar": 0, "direction": "forward"},
                ]
            },
            "duplicate marker",
        ),
        ({"pickup_beats": -1}, ">= 0"),
    ]
    for doc, match in invalid_docs:
        with pytest.raises(ValueError, match=match):
            corrections.validate_corrections(doc)

    # Apply-time errors.
    with pytest.raises(ValueError, match="out of range"):
        corrections.apply_corrections(
            assembly,
            {"events": [_event(999, 0.0, "snare", "snare_head")]},
        )
    with pytest.raises(ValueError, match="no event matches"):
        corrections.apply_corrections(
            assembly,
            {
                "operations": [
                    {
                        "op": "remove",
                        "match": {
                            "bar": 0,
                            "beat_offset": 0.0,
                            "pad": "snare_head",
                        },
                    }
                ]
            },
        )
    with pytest.raises(ValueError, match="duplicate event"):
        corrections.apply_corrections(
            assembly,
            {
                "events": [
                    _event(0, 0.0, "snare", "snare_head"),
                    _event(0, 0.0, "snare", "snare_head"),
                ]
            },
        )


def test_cli_synthetic_strip_with_corrections(model_path, tmp_path):
    image, _ = render_strip(1)
    input_path = tmp_path / "strip.png"
    image.save(input_path)
    out1 = tmp_path / "out1"
    rc = scan_page.main(
        [
            str(input_path),
            "--model",
            str(model_path),
            "--out",
            str(out1),
            "--name",
            "Corr Synth",
            "--time-sig",
            "4/4",
            "--conf",
            "0.25",
        ]
    )
    assert rc == 0
    template_path = out1 / "corr-synth-corrections.json"
    assert template_path.is_file()
    template = json.loads(template_path.read_text(encoding="utf-8"))
    score_before = json.loads((out1 / "score.json").read_text(encoding="utf-8"))
    assert len(template["events"]) == len(score_before["score"]["events"])
    assert template["repeat_markers"] == score_before["score"]["repeats"]
    assert template["pickup_beats"] == score_before["score"]["pickup_beats"]
    original_detections_path = out1 / "detections.json"
    original_detections_hash = _sha256(original_detections_path)

    corrected = copy.deepcopy(template)
    assert corrected["events"]
    corrected["events"][0]["sticking"] = "L"
    removed = corrected["events"].pop()
    corrected["repeat_markers"] = [{"bar": 0, "direction": "forward"}]
    corrected_path = tmp_path / "corr-synth-edited.json"
    corrected_path.write_text(
        json.dumps(corrected, indent=2) + "\n", encoding="utf-8"
    )
    corrected_hash = _sha256(corrected_path)

    out2 = tmp_path / "out2"
    rc = scan_page.main(
        [
            str(input_path),
            "--model",
            str(model_path),
            "--out",
            str(out2),
            "--name",
            "Corr Synth",
            "--time-sig",
            "4/4",
            "--conf",
            "0.25",
            "--corrections",
            str(corrected_path),
        ]
    )
    assert rc == 0
    assert _sha256(original_detections_path) == original_detections_hash
    assert _sha256(corrected_path) == corrected_hash

    score_after = json.loads((out2 / "score.json").read_text(encoding="utf-8"))
    assert len(score_after["score"]["events"]) == len(
        score_before["score"]["events"]
    ) - 1
    assert score_after["score"]["events"][0]["sticking"] == "L"
    assert score_after["score"]["repeats"] == [
        {"bar": 0, "direction": "forward", "times": None}
    ]
    assert score_after["corrections"]["applied"] is True
    assert score_after["corrections"]["events_removed"] == 1
    assert score_after["corrections"]["repeats_changed"] is True
    assert score_after["musicxml_validation"]["valid"] is True
    det_after = json.loads(
        (out2 / "detections.json").read_text(encoding="utf-8")
    )
    assert det_after["corrections"]["applied"] is True
    assert det_after["corrections_template_path"] == str(
        out2 / "corr-synth-corrections.json"
    )
    assert (out2 / "corr-synth-corrections.json").is_file()
    new_template = json.loads(
        (out2 / "corr-synth-corrections.json").read_text(encoding="utf-8")
    )
    assert len(new_template["events"]) == len(
        score_after["score"]["events"]
    )
    assert removed is not None
    xml_path = out2 / "corr-synth.musicxml"
    assert validate_musicxml(xml_path.read_text(encoding="utf-8")) == []
    html = (out2 / "corr-synth-review.html").read_text(encoding="utf-8")
    assert 'id="corrections"' in html
    assert "Corrections applied" in html
    assert "corr-synth-corrections.json" in html


def test_cli_rosanna_corrections_integration(model_path, rosanna_pdf, tmp_path):
    out1 = tmp_path / "rosanna"
    result = scan_page.run_scan(
        rosanna_pdf,
        model_path=model_path,
        out_dir=out1,
        name="Rosanna Corr",
        book="Rosanna",
        page=1,
        time_sig="auto",
        conf=0.25,
    )
    template_path = out1 / "rosanna-corr-corrections.json"
    assert Path(result["corrections_template_path"]) == template_path
    assert template_path.is_file()
    template = json.loads(template_path.read_text(encoding="utf-8"))
    score_before = json.loads((out1 / "score.json").read_text(encoding="utf-8"))
    assert len(template["events"]) == 141
    assert len(template["events"]) == len(score_before["score"]["events"])
    assert template["repeat_markers"] == score_before["score"]["repeats"]
    assert template["pickup_beats"] == pytest.approx(1.0)
    open_hats = [
        event
        for event in template["events"]
        if event["bar"] == 22 and event["pad"] == "hihat_open_bow"
    ]
    assert sorted(event["beat_offset"] for event in open_hats) == pytest.approx(
        [2.0, 3.0]
    )
    assert all(event["midi_note"] == 46 for event in open_hats)
    original_detections = out1 / "detections.json"
    original_detections_hash = _sha256(original_detections)

    corrected = copy.deepcopy(template)
    # Add one event into an expanded multi-rest measure (bar 8) and set a
    # repeat count on the backward marker at bar 7.
    corrected["operations"] = [
        {
            "op": "add",
            "event": _event(
                8,
                0.0,
                "kick",
                "kick",
                midi_note=36,
                duration_beats=1.0,
                sticking="F",
            ),
        }
    ]
    for marker in corrected["repeat_markers"]:
        if marker["bar"] == 7 and marker["direction"] == "backward":
            marker["times"] = 2
    corrected_path = tmp_path / "rosanna-edited-corrections.json"
    corrected_path.write_text(
        json.dumps(corrected, indent=2) + "\n", encoding="utf-8"
    )
    corrected_hash = _sha256(corrected_path)

    out2 = tmp_path / "rosanna_corrected"
    rc = scan_page.main(
        [
            str(rosanna_pdf),
            "--model",
            str(model_path),
            "--page",
            "1",
            "--time-sig",
            "auto",
            "--name",
            "Rosanna Corr",
            "--book",
            "Rosanna",
            "--out",
            str(out2),
            "--corrections",
            str(corrected_path),
        ]
    )
    assert rc == 0
    assert _sha256(original_detections) == original_detections_hash
    assert _sha256(corrected_path) == corrected_hash

    score_after = json.loads((out2 / "score.json").read_text(encoding="utf-8"))
    assert score_after["corrections"]["applied"] is True
    assert score_after["corrections"]["events_before"] == 141
    assert score_after["corrections"]["events_after"] == 142
    assert score_after["corrections"]["events_added"] == 1
    assert score_after["corrections"]["repeats_changed"] is True
    assert len(score_after["score"]["events"]) == 142
    assert len(score_after["score"]["rests"]) == 11
    assert score_after["musicxml_validation"]["valid"] is True
    assert {
        (r["bar"], r["direction"], r["times"])
        for r in score_after["score"]["repeats"]
    } >= {(7, "backward", 2)}
    assert score_after["rhythm_summary"]["empty_bar_count"] == 11
    xml_text = (out2 / "rosanna-corr.musicxml").read_text(encoding="utf-8")
    assert validate_musicxml(xml_text) == []
    root = ET.fromstring(xml_text)
    assert len(root.findall(".//part/measure/note/rest[@measure='yes']")) == 11
    detections_after = json.loads(
        (out2 / "detections.json").read_text(encoding="utf-8")
    )
    assert detections_after["corrections"]["applied"] is True
    assert len(detections_after["events"]) == 142
    assert detections_after["corrections_template_path"] == str(
        out2 / "rosanna-corr-corrections.json"
    )
    corrected_template = json.loads(
        (out2 / "rosanna-corr-corrections.json").read_text(encoding="utf-8")
    )
    assert len(corrected_template["events"]) == 142
    html = (out2 / "rosanna-corr-review.html").read_text(encoding="utf-8")
    assert 'id="corrections"' in html
    assert "Corrections applied" in html
    assert "rosanna-corr-corrections.json" in html
    assert "http://" not in html and "https://" not in html
