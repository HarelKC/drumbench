"""Unit tests for the rich score model and MusicXML 4.0 emitter."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from omr import assemble, notation
from omr.notation import RepeatMark, Score, ScoreEvent, ScoreRest, TupletInfo


def _measures(root: ET.Element) -> list[ET.Element]:
    return [child for child in root.find("part") if child.tag == "measure"]


def _texts(elem: ET.Element, path: str) -> list[str]:
    return [node.text or "" for node in elem.findall(path)]


def _all_notes(measure: ET.Element) -> list[ET.Element]:
    return [child for child in measure if child.tag == "note"]


def _voice_duration_sums(measure: ET.Element) -> dict[str, int]:
    totals: dict[str, int] = {}
    for note in _all_notes(measure):
        if note.find("chord") is not None:
            continue
        duration = int(note.findtext("duration", "0"))
        voice = note.findtext("voice", "1")
        totals[voice] = totals.get(voice, 0) + duration
    return totals


def test_rich_emitter_chords_rests_noteheads_accents_and_lyrics():
    score = Score(
        name="Rich drum test",
        time_sig_num=4,
        time_sig_den=4,
        bars=2,
        subdivisions_per_beat=12,
        events=(
            ScoreEvent(
                0,
                0.0,
                1.0,
                "kick",
                "kick",
                36,
                sticking="F",
                accent=True,
            ),
            ScoreEvent(
                0,
                0.0,
                1.0,
                "hihat",
                "hihat_closed_bow",
                42,
                sticking="R",
            ),
            ScoreEvent(
                0,
                2.0,
                0.5,
                "snare",
                "snare_head",
                38,
                sticking="L",
                ghost=True,
            ),
            ScoreEvent(
                0,
                3.0,
                0.5,
                "ride",
                "ride_bow",
                51,
                sticking="R",
            ),
        ),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []

    root = ET.fromstring(xml)
    assert root.tag == "score-partwise"
    assert root.attrib["version"] == "4.0"
    measures = _measures(root)
    assert len(measures) == 2

    # Part list instruments and percussion mapping.
    instrument_ids = {
        elem.attrib["id"]
        for elem in root.findall(".//score-part/score-instrument")
    }
    assert len(instrument_ids) == 4
    unpitched = {
        int(elem.findtext("midi-unpitched"))
        for elem in root.findall(".//midi-instrument")
    }
    # midi-unpitched is 1-based in MusicXML.
    assert unpitched == {36 + 1, 42 + 1, 38 + 1, 51 + 1}

    # Measure 1 attributes: divisions, time signature, percussion clef.
    attrs = measures[0].find("attributes")
    assert attrs is not None
    assert attrs.findtext("divisions") == "12"
    assert attrs.findtext("time/beats") == "4"
    assert attrs.findtext("time/beat-type") == "4"
    assert attrs.findtext("clef/sign") == "percussion"

    # Notes: kick + hihat chord, snare (ghost), ride (x notehead).
    notes = [n for n in _all_notes(measures[0]) if n.find("rest") is None]
    assert len(notes) == 4
    assert notes[0].find("chord") is None
    assert notes[1].find("chord") is not None
    assert [n.findtext("duration") for n in notes] == ["12", "12", "6", "6"]
    types = [n.findtext("type") for n in notes]
    assert types == ["quarter", "quarter", "eighth", "eighth"]
    noteheads = [(n.findtext("notehead"), n.find("notehead").attrib) for n in notes]
    assert noteheads[0][0] == "normal"
    assert noteheads[1][0] == "x"
    assert noteheads[2][0] == "normal"
    assert noteheads[2][1].get("parentheses") == "yes"
    assert noteheads[3][0] == "x"
    assert _texts(notes[0], "notations/articulations/accent") == [""]
    assert [n.findtext("lyric/text") for n in notes] == ["F", "R", "L", "R"]

    # Explicit gap rests after the chord, after snare and after ride.
    rests = [n for n in _all_notes(measures[0]) if n.find("rest") is not None]
    assert [(r.findtext("duration"), r.findtext("type")) for r in rests] == [
        ("12", "quarter"),
        ("6", "eighth"),
        ("6", "eighth"),
    ]
    assert _voice_duration_sums(measures[0]) == {"1": 48}

    # Empty second measure is an explicit full-bar rest.
    empty_notes = _all_notes(measures[1])
    assert len(empty_notes) == 1
    rest = empty_notes[0].find("rest")
    assert rest is not None and rest.attrib.get("measure") == "yes"
    assert empty_notes[0].findtext("duration") == "48"
    assert empty_notes[0].findtext("voice") == "1"
    assert _voice_duration_sums(measures[1]) == {"1": 48}


def test_rich_emitter_triplets_dots_explicit_rests_and_repeats():
    triplet = TupletInfo(actual_notes=3, normal_notes=2, group_id=7)
    score = Score(
        name="Triplets",
        time_sig_num=4,
        time_sig_den=4,
        bars=3,
        subdivisions_per_beat=12,
        events=(
            ScoreEvent(0, 0.0, 1.0 / 3.0, "snare", "snare_head", 38, sticking="R",
                       tuplet=TupletInfo(3, 2, "start", 7)),
            ScoreEvent(0, 1.0 / 3.0, 1.0 / 3.0, "snare", "snare_head", 38, sticking="L",
                       tuplet=TupletInfo(3, 2, "middle", 7)),
            ScoreEvent(0, 2.0 / 3.0, 1.0 / 3.0, "snare", "snare_head", 38, sticking="R",
                       tuplet=TupletInfo(3, 2, "stop", 7)),
            ScoreEvent(0, 1.0, 1.5, "kick", "kick", 36, sticking="F"),
            ScoreEvent(1, 0.0, 0.75, "hihat", "hihat_closed_bow", 42, sticking="R"),
            ScoreEvent(2, 1.5, 2.5, "ride", "ride_bow", 51, sticking="R"),
        ),
        rests=(ScoreRest(0, 2.5, 1.0, voice=1),),
        repeats=(
            RepeatMark(0, "forward"),
            RepeatMark(1, "backward", times=2),
        ),
    )
    assert triplet.scale == pytest.approx(2.0 / 3.0)
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = _measures(root)

    notes_m0 = _all_notes(measures[0])
    unpitched_notes = [n for n in notes_m0 if n.find("unpitched") is not None]
    assert len(unpitched_notes) == 4
    triplet_notes = unpitched_notes[:3]
    assert [n.findtext("duration") for n in triplet_notes] == ["4", "4", "4"]
    assert [n.findtext("type") for n in triplet_notes] == ["eighth"] * 3
    for note in triplet_notes:
        assert note.findtext("time-modification/actual-notes") == "3"
        assert note.findtext("time-modification/normal-notes") == "2"
    assert len(measures[0].findall(".//notations/tuplet[@type='start']")) == 1
    assert len(measures[0].findall(".//notations/tuplet[@type='stop']")) == 1

    dotted_quarter = unpitched_notes[3]
    assert dotted_quarter.findtext("duration") == "18"
    assert dotted_quarter.findtext("type") == "quarter"
    assert dotted_quarter.findall("dot")
    # Triplet (12 divisions) + dotted quarter (18) + explicit quarter rest (12)
    # + trailing eighth rest (6) = 48 divisions.
    rests_m0 = [n for n in notes_m0 if n.find("rest") is not None]
    assert [(r.findtext("duration"), r.findtext("type")) for r in rests_m0] == [
        ("12", "quarter"),
        ("6", "eighth"),
    ]
    assert _voice_duration_sums(measures[0]) == {"1": 48}

    # Dotted eighth in measure 2.
    notes_m1 = [n for n in _all_notes(measures[1]) if n.find("unpitched") is not None]
    assert notes_m1[0].findtext("duration") == "9"
    assert notes_m1[0].findtext("type") == "eighth"
    assert len(notes_m1[0].findall("dot")) == 1
    assert _voice_duration_sums(measures[1]) == {"1": 48}

    # Measure 3 has a sparse event then automatic rests to the bar end.
    assert _voice_duration_sums(measures[2]) == {"1": 48}

    # Repeat barlines: forward on left of measure 1, backward right of measure 2.
    barlines = measures[0].findall("barline")
    assert any(
        b.attrib.get("location") == "left"
        and b.find("repeat").attrib.get("direction") == "forward"
        for b in barlines
    )
    back_barlines = measures[1].findall("barline")
    backward = [
        b for b in back_barlines
        if b.find("repeat") is not None
        and b.find("repeat").attrib.get("direction") == "backward"
    ]
    assert len(backward) == 1
    assert backward[0].attrib.get("location") == "right"
    assert backward[0].find("repeat").attrib.get("times") == "2"


def test_explicit_rest_only_measure_and_validator_catches_duration_error():
    score = Score(
        name="Rests",
        time_sig_num=4,
        time_sig_den=4,
        bars=1,
        subdivisions_per_beat=12,
        events=(),
        rests=(
            ScoreRest(0, 0.0, 1.0, voice=1),
            ScoreRest(0, 1.0, 3.0, voice=1),
        ),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    rests = root.findall(".//measure/note")
    assert len(rests) == 2
    assert rests[0].findtext("duration") == "12"
    assert rests[0].findtext("type") == "quarter"
    assert rests[1].findtext("duration") == "36"
    assert rests[1].findtext("type") == "half"
    assert len(rests[1].findall("dot")) == 1

    # Corrupt a duration and confirm the validator reports the mismatch.
    broken = ET.fromstring(xml)
    broken.find(".//measure/note/duration").text = "6"
    errors = notation.validate_musicxml(broken)
    assert any("duration sum" in error for error in errors)


def test_rich_musicxml_roundtrips_through_framework_parser():
    score = Score(
        name="Roundtrip",
        time_sig_num=4,
        time_sig_den=4,
        bars=3,
        subdivisions_per_beat=12,
        events=(
            ScoreEvent(0, 0.0, 1.0, "kick", "kick", 36, sticking="F"),
            ScoreEvent(0, 0.0, 1.0, "hihat", "hihat_closed_bow", 42, sticking="R"),
            ScoreEvent(
                0, 2.0, 0.5, "snare", "snare_head", 38,
                sticking="L", accent=True, ghost=True,
            ),
            ScoreEvent(1, 0.0, 1.0 / 3.0, "hihat", "hihat_closed_bow", 42,
                       tuplet=TupletInfo(3, 2, "start", 0)),
            ScoreEvent(1, 1.0 / 3.0, 1.0 / 3.0, "hihat", "hihat_closed_bow", 42,
                       tuplet=TupletInfo(3, 2, "middle", 0)),
            ScoreEvent(1, 2.0 / 3.0, 1.0 / 3.0, "hihat", "hihat_closed_bow", 42,
                       tuplet=TupletInfo(3, 2, "stop", 0)),
            ScoreEvent(1, 1.0, 0.5, "ride", "ride_bow", 51, sticking="R"),
        ),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []

    profile = assemble.load_kit_profile("roland_default")
    from drum_bench.charts.musicxml import parse_musicxml_text

    parsed = parse_musicxml_text(xml, profile)
    chart = parsed.chart
    assert chart.bars == 3
    assert chart.time_sig_num == 4
    assert chart.time_sig_den == 4
    assert chart.bars == 3
    # Empty measure rest is skipped; all 7 hit events round-trip.
    assert len(chart.events) == 7
    assert not any(
        "duration" in warning.lower() or "skipped" in warning.lower()
        for warning in parsed.warnings
    ), parsed.warnings

    events_by_bar: dict[int, list] = {}
    for event in chart.events:
        events_by_bar.setdefault(event.bar, []).append(event)
    assert set(events_by_bar) == {0, 1}
    bar0 = sorted(events_by_bar[0], key=lambda event: event.midi_note)
    assert [event.midi_note for event in bar0] == [36, 38, 42]
    assert bar0[0].duration_beats == pytest.approx(1.0)
    assert bar0[2].duration_beats == pytest.approx(1.0)
    snare = bar0[1]
    assert snare.beat_offset == pytest.approx(2.0)
    assert snare.duration_beats == pytest.approx(0.5)
    assert snare.accent is True
    assert snare.ghost is True
    assert snare.sticking == "L"

    bar1 = events_by_bar[1]
    hihats = sorted(
        (e for e in bar1 if e.midi_note == 42), key=lambda e: e.beat_offset
    )
    assert [e.beat_offset for e in hihats] == pytest.approx([0.0, 1.0 / 3.0, 2.0 / 3.0])
    assert [e.duration_beats for e in hihats] == pytest.approx([1.0 / 3.0] * 3)


def test_compound_durations_decompose_into_tied_typed_notes():
    score = Score(
        name="Compound ties",
        time_sig_num=4,
        time_sig_den=4,
        bars=1,
        subdivisions_per_beat=12,
        events=(
            ScoreEvent(0, 0.0, 5.0 / 12.0, "snare", "snare_head", 38),
            ScoreEvent(0, 5.0 / 12.0, 1.0 / 3.0, "kick", "kick", 36),
            ScoreEvent(0, 3.0 / 4.0, 3.25, "hihat", "hihat_closed_bow", 42),
        ),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measure = _measures(root)[0]
    notes = _all_notes(measure)
    assert notes
    assert all(note.findtext("type") for note in notes)
    # The 5/12 snare and 3.25 hi-hat are split into tied standard values;
    # the isolated 1/3 kick becomes a single triplet eighth.
    tied_starts = [n for n in notes if any(
        tie.attrib.get("type") == "start" for tie in n.findall("tie")
    )]
    tied_stops = [n for n in notes if any(
        tie.attrib.get("type") == "stop" for tie in n.findall("tie")
    )]
    assert len(tied_starts) >= 2
    assert len(tied_starts) == len(tied_stops)
    for note in tied_starts + tied_stops:
        assert note.findall("notations/tied")
    # Bar duration stays exact after decomposition.
    assert _voice_duration_sums(measure) == {"1": 48}


def test_compound_rests_are_split_into_typed_values():
    score = Score(
        name="Compound rests",
        time_sig_num=4,
        time_sig_den=4,
        bars=1,
        subdivisions_per_beat=12,
        events=(
            ScoreEvent(0, 0.0, 1.0, "kick", "kick", 36),
        ),
        rests=(
            ScoreRest(0, 1.0, 5.0 / 12.0, voice=1),
            ScoreRest(0, 1.0 + 5.0 / 12.0, 3.0 - 5.0 / 12.0, voice=1),
        ),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    rests = [
        n for n in _all_notes(_measures(root)[0])
        if n.find("rest") is not None
    ]
    assert len(rests) >= 2
    assert all(rest.findtext("type") for rest in rests)
    assert sum(int(rest.findtext("duration", "0")) for rest in rests) == 36


def test_validator_rejects_untyped_note_and_unbalanced_tie():
    score = Score(
        name="Validate",
        time_sig_num=4,
        time_sig_den=4,
        bars=1,
        subdivisions_per_beat=12,
        events=(ScoreEvent(0, 0.0, 1.0, "kick", "kick", 36),),
    )
    xml = notation.emit_musicxml(score)
    assert notation.validate_musicxml(xml) == []

    broken_type = ET.fromstring(xml)
    note = broken_type.find(".//measure/note")
    assert note is not None
    type_elem = note.find("type")
    assert type_elem is not None
    note.remove(type_elem)
    errors = notation.validate_musicxml(broken_type)
    assert any("missing <type>" in error for error in errors)

    broken_tie = ET.fromstring(xml)
    note = broken_tie.find(".//measure/note")
    assert note is not None
    tie = ET.Element("tie", {"type": "start"})
    # Insert after duration to mimic valid element ordering.
    note.insert(list(note).index(note.find("duration")) + 1, tie)
    errors = notation.validate_musicxml(broken_tie)
    assert any("unbalanced ties" in error for error in errors)
