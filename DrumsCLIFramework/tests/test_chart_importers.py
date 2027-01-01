"""Tests for MusicXML/MXL, MIDI, ABC, ASCII and Guitar Pro chart import,
exporters, import renderer and the chart import/export CLI commands."""

from __future__ import annotations

import io
import json
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import mido
import pytest
from rich.console import Console
from typer.testing import CliRunner

from drum_bench.charts import (
    Chart,
    ChartEvent,
    ImportResult,
    SUPPORTED_IMPORT_SUFFIXES,
    emit_abc_chart,
    emit_midi_chart,
    emit_musicxml,
    import_chart_file,
    parse_abc_chart,
    parse_guitarpro_chart,
    parse_midi_chart,
    parse_musicxml_chart,
    parse_musicxml_text,
)
from drum_bench.cli import app as cli_app
from drum_bench.profiles import load_profile
from drum_bench.ui import render_chart_import

runner = CliRunner()


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


def render_plain(renderable: object) -> str:
    console = Console(record=True, width=140)
    console.print(renderable)
    return console.export_text(clear=False)


SAMPLE_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Drum Song</work-title></work>
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
      <score-instrument id="P1-I1"><instrument-name>Piano</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-unpitched>61</midi-unpitched></midi-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>Drum Set</part-name>
      <score-instrument id="P2-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P2-I2"><instrument-name>Kick</instrument-name></score-instrument>
      <score-instrument id="P2-I3"><instrument-name>Hi-hat</instrument-name></score-instrument>
      <midi-instrument id="P2-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
      <midi-instrument id="P2-I2"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
      <midi-instrument id="P2-I3"><midi-channel>10</midi-channel><midi-unpitched>43</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign></clef>
      </attributes>
      <direction><sound tempo="132"/></direction>
      <note>
        <unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I3"/>
        <lyric number="1"><text>R</text></lyric>
        <notations><articulations><accent/></articulations></notations>
      </note>
      <note>
        <chord/>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I2"/>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I1"/>
        <notehead parentheses="yes">normal</notehead>
        <lyric number="1"><text>L</text></lyric>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I1"/>
      </note>
      <note><grace/><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><instrument id="P2-I1"/></note>
      <note><rest/><duration>2</duration></note>
    </measure>
    <measure number="2">
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>8</duration>
        <instrument id="P2-I1"/>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _event_signature(events):
    return [
        (
            event.bar,
            round(float(event.beat_offset), 6),
            event.target_group,
            int(event.midi_note),
            event.sticking,
            bool(event.accent),
            bool(event.ghost),
        )
        for event in events
    ]


# ---------------------------------------------------------------------------
# MusicXML import
# ---------------------------------------------------------------------------
def test_parse_musicxml_selects_drum_part_and_maps_events(profile) -> None:
    result = parse_musicxml_text(SAMPLE_MUSICXML, profile)
    chart = result.chart
    assert result.source_format == "musicxml"
    assert chart.name == "Drum Song"
    assert chart.source == "musicxml"
    assert chart.time_sig_num == 4
    assert chart.time_sig_den == 4
    assert chart.bars == 2
    assert chart.tempo_bpm == 132.0
    assert chart.subdivisions_per_beat == 4
    assert len(chart.events) == 5

    bar0 = [event for event in chart.events if event.bar == 0]
    assert [(e.beat_offset, e.target_group, e.sticking) for e in bar0] == [
        (0.0, "kick", "F"),
        (0.0, "hihat", "R"),
        (1.0, "snare", "L"),
        (2.0, "snare", "R"),
    ]
    hihat = next(e for e in bar0 if e.target_group == "hihat")
    assert hihat.midi_note == 42
    assert hihat.accent is True
    assert hihat.ghost is False
    assert hihat.duration_beats == 1.0
    snare_ghost = next(e for e in bar0 if e.target_group == "snare" and e.beat_offset == 1.0)
    assert snare_ghost.ghost is True
    assert snare_ghost.accent is False
    bar1 = [event for event in chart.events if event.bar == 1]
    assert len(bar1) == 1
    assert bar1[0].beat_offset == 0.0
    assert bar1[0].target_group == "snare"
    assert bar1[0].duration_beats == 4.0
    assert all(event.velocity is None for event in chart.events)
    # Grace note plus the short measure 1 (3 beats) are reported.
    assert any("grace" in warning for warning in result.warnings)
    assert len(result.warnings) == 1
    # Piano part was not selected, so its pitched note is absent.
    assert all(event.midi_note != 61 for event in chart.events)


def test_parse_musicxml_explicit_part_selection(profile) -> None:
    for selector in ("P2", "p2", "2", "drum"):
        result = parse_musicxml_text(SAMPLE_MUSICXML, profile, part=selector)
        assert result.chart.bars == 2
        assert len(result.chart.events) == 5
    with pytest.raises(ValueError, match="not found") as excinfo:
        parse_musicxml_text(SAMPLE_MUSICXML, profile, part="missing")
    message = str(excinfo.value)
    assert "P1 (Piano)" in message
    assert "P2 (Drum Set)" in message
    # Explicitly selecting the pitched piano part fails with a clear error.
    with pytest.raises(ValueError, match="no unpitched percussion/drum part found"):
        parse_musicxml_text(SAMPLE_MUSICXML, profile, part="P1")


def test_parse_musicxml_rejects_pitched_only_and_timewise(profile) -> None:
    pitched_only = SAMPLE_MUSICXML.replace("P2", "P9")
    pitched_only = pitched_only.replace("<unpitched>", "<pitch><step>C</step><octave>4</octave></pitch><dummy>")
    pitched_only = pitched_only.replace("</unpitched>", "</dummy>")
    with pytest.raises(ValueError, match="no unpitched percussion/drum part found"):
        parse_musicxml_text(pitched_only, profile)

    with pytest.raises(ValueError, match="score-timewise"):
        parse_musicxml_text("<score-timewise version='4.0'></score-timewise>", profile)
    with pytest.raises(ValueError, match="unsupported MusicXML root"):
        parse_musicxml_text("<score-foo></score-foo>", profile)
    with pytest.raises(ValueError, match="invalid MusicXML"):
        parse_musicxml_text("<score-partwise>", profile)
    with pytest.raises(ValueError, match="must be a string"):
        parse_musicxml_text(b"<score-partwise/>", profile)  # type: ignore[arg-type]


def test_parse_musicxml_emits_expected_warnings_for_unmapped_and_changes(profile) -> None:
    xml = """<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Unknown</instrument-name></score-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
    </measure>
    <measure number="2">
      <attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>X</display-step><display-octave>9</display-octave></unpitched><duration>1</duration><instrument id="P1-I2"/></note>
    </measure>
  </part>
</score-partwise>
"""
    result = parse_musicxml_text(xml, profile)
    warnings = " | ".join(result.warnings)
    # P1-I2 has no midi-unpitched and its display position is unknown.
    assert "without a usable instrument mapping" in warnings
    assert "fallback for 1 note(s)" in warnings
    assert "measure 1 lasts 1 beat(s), expected 4" in warnings
    assert "time signature change at measure 2 ignored (keeping 4/4)" in warnings
    assert len(result.chart.events) == 1

    xml_unmapped = xml.replace(
        '<score-instrument id="P1-I2"><instrument-name>Unknown</instrument-name></score-instrument>',
        '<score-instrument id="P1-I2"><instrument-name>Unknown</instrument-name></score-instrument>\n'
        '      <midi-instrument id="P1-I2"><midi-channel>10</midi-channel><midi-unpitched>100</midi-unpitched></midi-instrument>',
    )
    result_unmapped = parse_musicxml_text(xml_unmapped, profile)
    assert any("unmapped" in warning and "99 x1" in warning for warning in result_unmapped.warnings)
    assert len(result_unmapped.chart.events) == 1


def test_parse_musicxml_fallback_names_and_display_position(profile) -> None:
    xml = """<?xml version="1.0"?>
<score-partwise version="4.0">
  <movement-title>Movement Name</movement-title>
  <part-list>
    <score-part id="P1"><part-name>Percussion</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare Drum</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Bass Drum</instrument-name></score-instrument>
      <score-instrument id="P1-I3"><instrument-name>Closed Hi-Hat</instrument-name></score-instrument>
      <score-instrument id="P1-I4"><instrument-name>Ride Cymbal</instrument-name></score-instrument>
      <score-instrument id="P1-I5"><instrument-name>Crash Cymbal</instrument-name></score-instrument>
      <score-instrument id="P1-I6"><instrument-name>Floor Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I7"><instrument-name>High Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I8"><instrument-name>Mid Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I9"><instrument-name>Bad Value</instrument-name></score-instrument>
      <midi-instrument id="P1-I9"><midi-channel>10</midi-channel><midi-unpitched>200</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>1</duration><instrument id="P1-I2"/></note>
      <note><unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I3"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I4"/></note>
      <note><unpitched><display-step>A</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I5"/></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I6"/></note>
      <note><unpitched><display-step>D</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I7"/></note>
      <note><unpitched><display-step>E</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I8"/></note>
    </measure>
    <measure number="2">
      <note><unpitched><display-step>X</display-step><display-octave>9</display-octave></unpitched><duration>4</duration><instrument id="P1-I9"/></note>
    </measure>
  </part>
</score-partwise>
"""
    result = parse_musicxml_text(xml, profile)
    chart = result.chart
    assert chart.name == "Movement Name"
    assert chart.bars == 2
    assert {event.midi_note for event in chart.events} == {38, 36, 42, 51, 49, 43, 48, 45}
    warnings = " | ".join(result.warnings)
    assert "midi-unpitched" in warnings
    assert "200" in warnings
    assert "fallback for 8 note(s)" in warnings
    assert all(event.sticking == ("F" if event.target_group == "kick" else "R") for event in chart.events)


def test_parse_musicxml_pitched_notes_use_profile_mapping(profile) -> None:
    xml = """<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>1</duration></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>
"""
    result = parse_musicxml_text(xml, profile)
    # C2 = MIDI 36 (kick in the profile) is accepted, C5 = MIDI 72 is unmapped.
    assert [(e.beat_offset, e.target_group) for e in result.chart.events] == [
        (0.0, "kick"),
        (2.0, "kick"),
    ]
    assert any("unmapped" in warning and "72 x1" in warning for warning in result.warnings)


def test_parse_musicxml_repeats_backup_forward_and_measure_repeat(profile) -> None:
    xml = """<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Kick</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
      <midi-instrument id="P1-I2"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <barline location="left"><repeat direction="forward"/></barline>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><instrument id="P1-I2"/></note>
      <forward><duration>4</duration></forward>
      <backup><duration>8</duration></backup>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><instrument id="P1-I2"/></note>
      <barline location="right"><repeat direction="backward" times="3"/></barline>
    </measure>
    <measure number="2">
      <measure-repeat type="start">1</measure-repeat>
    </measure>
    <measure number="3">
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>16</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>
"""
    result = parse_musicxml_text(xml, profile)
    chart = result.chart
    # measure 1 repeated 3 times total, measure 2 copies measure 1, plus measure 3.
    assert chart.bars == 5
    bar_counts = {}
    for event in chart.events:
        bar_counts.setdefault(event.bar, []).append(event)
    # Measure 1 has events at beat 0, 1, 2 (backup returns to beat 1 then notes at 1,2).
    for bar in range(4):
        assert [(e.beat_offset, e.target_group) for e in bar_counts[bar]] == [
            (0.0, "snare"),
            (1.0, "kick"),
            (1.0, "snare"),
            (2.0, "kick"),
        ]
    assert [(e.beat_offset, e.target_group) for e in bar_counts[4]] == [(0.0, "snare")]
    warnings = " | ".join(result.warnings)
    assert "expanded repeat" in warnings and "x3" in warnings
    assert "measure-repeat" in warnings


def test_parse_musicxml_nested_repeat_warning_and_out_of_bar(profile) -> None:
    xml = """<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Drums</part-name>
    <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
  </score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <barline location="left"><repeat direction="forward"/></barline>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <forward><duration>3</duration></forward>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <barline location="left"><repeat direction="forward"/></barline>
      <barline location="right"><repeat direction="backward" times="2"/></barline>
    </measure>
    <measure number="2">
      <backup><duration>2</duration></backup>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>16</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>
"""
    result = parse_musicxml_text(xml, profile)
    warnings = " | ".join(result.warnings)
    assert "end of a bar" in warnings
    assert "negative note onset" in warnings
    # The second forward puts a note exactly at beat 4 (skipped).
    assert any(e.bar == 0 and e.beat_offset == 0.0 for e in result.chart.events)


def test_parse_musicxml_from_path_and_mxl(tmp_path: Path, profile) -> None:
    xml_path = tmp_path / "groove.musicxml"
    xml_path.write_text(SAMPLE_MUSICXML, encoding="utf-8")
    result = parse_musicxml_chart(xml_path, profile)
    assert result.chart.source_path == str(xml_path)
    assert result.chart.name == "Drum Song"

    # Missing title falls back to the file stem.
    no_title = SAMPLE_MUSICXML.replace("<work><work-title>Drum Song</work-title></work>", "")
    no_title = no_title.replace("<part-name>Drum Set</part-name>", "<part-name></part-name>")
    no_title = no_title.replace("<part-name>Piano</part-name>", "<part-name></part-name>")
    no_title_path = tmp_path / "my_groove.xml"
    no_title_path.write_text(no_title, encoding="utf-8")
    assert parse_musicxml_chart(no_title_path, profile).chart.name == "my_groove"

    with pytest.raises(FileNotFoundError, match="missing.musicxml"):
        parse_musicxml_chart(tmp_path / "missing.musicxml", profile)
    with pytest.raises(ValueError, match="must be XML text"):
        parse_musicxml_chart(123, profile)  # type: ignore[arg-type]

    container = (
        '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles><rootfile full-path=\"scores/main.musicxml\"/></rootfiles></container>"
    )
    mxl_path = tmp_path / "groove.mxl"
    with zipfile.ZipFile(mxl_path, "w") as archive:
        archive.writestr("META-INF/container.xml", container)
        archive.writestr("scores/main.musicxml", SAMPLE_MUSICXML)
    result_mxl = parse_musicxml_chart(mxl_path, profile)
    assert result_mxl.chart.name == "Drum Song"
    assert len(result_mxl.chart.events) == 5
    assert result_mxl.chart.source_path == str(mxl_path)

    # Container missing -> first .xml/.musicxml member is used.
    mxl_no_container = tmp_path / "fallback.mxl"
    with zipfile.ZipFile(mxl_no_container, "w") as archive:
        archive.writestr("notes/other.xml", SAMPLE_MUSICXML)
    assert parse_musicxml_chart(mxl_no_container, profile).chart.bars == 2

    # Zip magic with a .xml suffix is also detected as compressed.
    disguised = tmp_path / "compressed.xml"
    disguised.write_bytes(mxl_path.read_bytes())
    assert parse_musicxml_chart(disguised, profile).chart.bars == 2

    bad_mxl = tmp_path / "bad.mxl"
    bad_mxl.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="invalid MXL archive"):
        parse_musicxml_chart(bad_mxl, profile)


# ---------------------------------------------------------------------------
# MusicXML export
# ---------------------------------------------------------------------------
def test_emit_musicxml_structure_and_round_trip(profile) -> None:
    chart = Chart(
        name="XML <Test>",
        time_sig_num=3,
        time_sig_den=4,
        bars=2,
        subdivisions_per_beat=4,
        tempo_bpm=100.0,
        events=(
            ChartEvent(0, 0.0, "snare", "snare_head", sticking="R", accent=True, midi_note=38),
            ChartEvent(0, 0.0, "kick", "kick", sticking="F", midi_note=36),
            ChartEvent(0, 1.0, "hihat", "hihat_closed", sticking="L", ghost=True, midi_note=42),
            ChartEvent(1, 2.5, "ride", "ride_bow", sticking="R", accent=True, midi_note=51),
            ChartEvent(1, 0.0, "crash1", "crash1_bow", sticking="R", midi_note=49),
        ),
    )
    xml = emit_musicxml(chart)
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert '<score-partwise version="4.0">' in xml
    assert "<work-title>XML &lt;Test&gt;</work-title>" in xml
    assert '<part-name>Drums</part-name>' in xml
    assert "<midi-channel>10</midi-channel>" in xml
    assert "<midi-unpitched>39</midi-unpitched>" in xml  # snare MIDI 38
    assert "<midi-unpitched>37</midi-unpitched>" in xml  # kick MIDI 36
    assert "<divisions>4</divisions>" in xml
    assert "<beats>3</beats>" in xml
    assert "<sign>percussion</sign>" in xml
    assert '<sound tempo="100"' in xml
    assert '<notehead parentheses="yes">' in xml
    assert ">x</notehead>" in xml
    assert "<accent" in xml
    assert "<text>L</text>" in xml
    assert "<backup>" in xml and "<forward>" in xml

    parsed = parse_musicxml_text(xml, profile)
    assert parsed.chart.name == "XML <Test>"
    assert parsed.chart.bars == 2
    assert parsed.chart.time_sig_num == 3
    assert parsed.chart.time_sig_den == 4
    assert parsed.chart.tempo_bpm == 100.0
    assert parsed.warnings == ()
    expected = sorted(
        (
            event.bar,
            round(float(event.beat_offset), 6),
            event.target_group,
            int(event.midi_note),
            event.sticking,
            bool(event.accent),
            bool(event.ghost),
        )
        for event in chart.events
    )
    assert _event_signature(parsed.chart.events) == [tuple(item) for item in expected]
    for original, restored in sorted(
        zip(
            sorted(chart.events, key=lambda e: (e.bar, e.beat_offset, e.target_group)),
            sorted(parsed.chart.events, key=lambda e: (e.bar, e.beat_offset, e.target_group)),
        ),
        key=lambda pair: (pair[0].bar, pair[0].beat_offset, pair[0].target_group),
    ):
        assert restored.duration_beats == pytest.approx(original.duration_beats)


def test_emit_musicxml_empty_bars_and_divisions_inference(profile) -> None:
    chart = Chart(
        name="Odd Offset",
        bars=2,
        subdivisions_per_beat=4,
        events=(ChartEvent(0, 1.0 / 3.0, "snare", "snare_head", midi_note=38),),
    )
    xml = emit_musicxml(chart, profile=profile)
    parsed = parse_musicxml_text(xml, profile)
    assert parsed.chart.bars == 2
    assert len(parsed.chart.events) == 1
    assert parsed.chart.events[0].beat_offset == pytest.approx(1.0 / 3.0, abs=1e-6)
    # Empty silent bar emits a measure rest.
    assert 'measure="yes"' in xml


# ---------------------------------------------------------------------------
# MIDI import / export
# ---------------------------------------------------------------------------
def _midi_bytes_from_track(
    build,
    *,
    ticks_per_beat: int = 480,
) -> bytes:
    midi = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    build(track)
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def test_parse_midi_chart_channel10_trim_velocity_and_quantize(profile, tmp_path: Path) -> None:
    def build(track):
        track.append(mido.MetaMessage("track_name", name="MIDI Groove", time=0))
        track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(100), time=0))
        track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        # Leading empty bar (beat 4 start), then simultaneous snare + kick.
        track.append(mido.Message("note_on", note=38, velocity=110, channel=9, time=4 * 480))
        track.append(mido.Message("note_on", note=36, velocity=80, channel=9, time=0))
        track.append(mido.Message("note_off", note=38, velocity=0, channel=9, time=240))
        track.append(mido.Message("note_on", note=38, velocity=30, channel=9, time=0))
        track.append(mido.Message("note_off", note=36, velocity=0, channel=9, time=0))
        track.append(mido.Message("note_off", note=38, velocity=0, channel=9, time=240))
        # Unmapped note on channel 10 and a melodic note on channel 1.
        track.append(mido.Message("note_on", note=35, velocity=90, channel=9, time=0))
        track.append(mido.Message("note_on", note=60, velocity=90, channel=0, time=0))
        track.append(mido.Message("note_on", note=51, velocity=120, channel=9, time=480))

    data = _midi_bytes_from_track(build)
    path = tmp_path / "groove.mid"
    path.write_bytes(data)
    result = parse_midi_chart(path, profile)
    chart = result.chart
    assert result.source_format == "midi"
    assert chart.name == "MIDI Groove"
    assert chart.source == "midi"
    assert chart.source_path == str(path)
    assert chart.time_sig_num == 4 and chart.time_sig_den == 4
    assert chart.tempo_bpm == pytest.approx(100.0)
    assert chart.bars == 1
    assert len(chart.events) == 4
    assert [(e.beat_offset, e.midi_note, e.target_group) for e in chart.events] == [
        (0.0, 36, "kick"),
        (0.0, 38, "snare"),
        (0.5, 38, "snare"),
        (2.0, 51, "ride"),
    ]
    by_pair = {(e.beat_offset, e.midi_note): e for e in chart.events}
    assert by_pair[(0.0, 38)].velocity == 110
    assert by_pair[(0.0, 38)].accent is True
    assert by_pair[(0.0, 38)].ghost is False
    assert by_pair[(0.5, 38)].velocity == 30
    assert by_pair[(0.5, 38)].ghost is True
    assert by_pair[(0.0, 36)].sticking == "F"
    assert by_pair[(0.0, 38)].sticking == "R"
    assert all(e.duration_beats == 0.25 for e in chart.events)
    assert any("35 x1" in warning and "unmapped" in warning for warning in result.warnings)
    assert not any(event.midi_note == 60 for event in chart.events)

    # Same bytes with explicit name/default_name/source_path overrides.
    parsed_bytes = parse_midi_chart(data, profile, name="Explicit", default_name="ignored", source_path="/tmp/x.mid")
    assert parsed_bytes.chart.name == "Explicit"
    assert parsed_bytes.chart.source_path == "/tmp/x.mid"
    parsed_default = parse_midi_chart(_midi_bytes_from_track(lambda t: (
        t.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)),
        t.append(mido.Message("note_on", note=38, velocity=76, channel=9, time=0)),
    )), profile, default_name="Stem Name")
    assert parsed_default.chart.name == "Stem Name"
    assert parsed_default.chart.name != "midi chart"


def test_parse_midi_chart_fallbacks_and_errors(profile, tmp_path: Path) -> None:
    def other_channel(track):
        track.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
        track.append(mido.Message("note_on", note=38, velocity=100, channel=0, time=0))
        track.append(mido.Message("note_on", note=38, velocity=100, channel=0, time=480))

    result = parse_midi_chart(_midi_bytes_from_track(other_channel), profile)
    assert result.chart.name == "midi chart"
    assert result.chart.time_sig_num == 3
    assert len(result.chart.events) == 2
    assert any("channel 10" in warning for warning in result.warnings)

    def unmapped_only(track):
        track.append(mido.Message("note_on", note=35, velocity=100, channel=9, time=0))

    with pytest.raises(ValueError, match="no drum notes recognised"):
        parse_midi_chart(_midi_bytes_from_track(unmapped_only), profile)

    with pytest.raises(ValueError, match="invalid MIDI file"):
        parse_midi_chart(b"not a midi file", profile)
    with pytest.raises(FileNotFoundError, match="missing.mid"):
        parse_midi_chart(tmp_path / "missing.mid", profile)


def test_parse_midi_chart_time_signature_changes_and_bar_boundary(profile) -> None:
    def build(track):
        track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        track.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
        track.append(mido.Message("note_on", note=38, velocity=90, channel=9, time=0))
        # Just shy of beat 4 quantizes to beat 4 -> next bar start.
        track.append(mido.Message("note_on", note=38, velocity=90, channel=9, time=4 * 480 - 1))

    result = parse_midi_chart(_midi_bytes_from_track(build), profile)
    assert any("time signature changes ignored" in warning for warning in result.warnings)
    offsets = [(e.bar, e.beat_offset) for e in result.chart.events]
    assert offsets == [(0, 0.0), (1, 0.0)]
    assert result.chart.bars == 2


def test_emit_midi_chart_round_trip_and_validation(profile) -> None:
    chart = Chart(
        name="Midi Out",
        time_sig_num=3,
        time_sig_den=4,
        bars=2,
        subdivisions_per_beat=4,
        tempo_bpm=100.0,
        events=(
            ChartEvent(0, 0.0, "snare", "snare_head", sticking="R", accent=True, midi_note=38),
            ChartEvent(0, 0.0, "kick", "kick", sticking="F", midi_note=36),
            ChartEvent(0, 1.0, "hihat", "hihat_closed", sticking="R", ghost=True, midi_note=42),
            ChartEvent(1, 2.0, "ride", "ride_bow", sticking="R", velocity=95, midi_note=51, duration_beats=0.5),
        ),
    )
    data = emit_midi_chart(chart)
    assert data[:4] == b"MThd"
    midi = mido.MidiFile(file=io.BytesIO(data))
    assert midi.ticks_per_beat == 480
    messages = list(midi.tracks[0])
    metas = {msg.type: msg for msg in messages if msg.is_meta}
    assert metas["track_name"].name == "Midi Out"
    assert metas["time_signature"].numerator == 3
    assert metas["time_signature"].denominator == 4
    assert metas["set_tempo"].tempo == mido.bpm2tempo(100)
    note_ons = [msg for msg in messages if msg.type == "note_on" and msg.velocity > 0]
    assert len(note_ons) == 4
    assert all(msg.channel == 9 for msg in note_ons)
    assert {msg.note: msg.velocity for msg in note_ons}[38] == 112
    assert {msg.note: msg.velocity for msg in note_ons}[42] == 32
    assert {msg.note: msg.velocity for msg in note_ons}[51] == 95

    # Check the ride note's duration ticks via absolute note_on/off pairing.
    tick = 0
    note_on_tick = note_off_tick = None
    for msg in messages:
        tick += msg.time
        if msg.type == "note_on" and msg.note == 51 and msg.velocity > 0:
            note_on_tick = tick
        if msg.type == "note_off" and msg.note == 51:
            note_off_tick = tick
    assert note_on_tick is not None and note_off_tick is not None
    assert note_off_tick - note_on_tick == 240

    parsed = parse_midi_chart(data, profile)
    assert parsed.chart.name == "Midi Out"
    assert parsed.chart.bars == 2
    assert parsed.chart.time_sig_num == 3
    assert parsed.chart.tempo_bpm == pytest.approx(100.0)
    assert len(parsed.chart.events) == 4
    restored = {(e.bar, round(e.beat_offset, 6), e.midi_note): e for e in parsed.chart.events}
    assert restored[(0, 0.0, 38)].velocity == 112 and restored[(0, 0.0, 38)].accent
    assert restored[(0, 1.0, 42)].ghost
    assert restored[(1, 2.0, 51)].velocity == 95
    assert restored[(0, 0.0, 36)].sticking == "F"

    with pytest.raises(ValueError, match="ticks_per_beat"):
        emit_midi_chart(chart, ticks_per_beat=0)
    with pytest.raises(ValueError, match="ticks_per_beat"):
        emit_midi_chart(chart, ticks_per_beat=True)  # type: ignore[arg-type]

    silent = Chart(name="Silent")
    silent_data = emit_midi_chart(silent)
    with pytest.raises(ValueError, match="no drum notes recognised"):
        parse_midi_chart(silent_data, profile)


# ---------------------------------------------------------------------------
# ABC import / export
# ---------------------------------------------------------------------------
def test_parse_abc_chart_headers_notes_rests_and_repeats(profile, tmp_path: Path) -> None:
    text = """X:1
T:ABC Groove
M:4/4
L:1/8
Q:1/4=90
K:perc clef=perc
V:1
% a comment
|: g g c g | F z d z :|
"""
    result = parse_abc_chart(text, profile)
    chart = result.chart
    assert result.source_format == "abc"
    assert chart.name == "ABC Groove"
    assert chart.source == "abc"
    assert chart.time_sig_num == 4 and chart.time_sig_den == 4
    assert chart.tempo_bpm == pytest.approx(90.0)
    assert chart.bars == 4
    assert len(chart.events) == 12
    assert [(e.beat_offset, e.midi_note, e.duration_beats) for e in chart.events[:4]] == [
        (0.0, 42, 0.5),
        (0.5, 42, 0.5),
        (1.0, 38, 0.5),
        (1.5, 42, 0.5),
    ]
    assert any("repeat" in warning for warning in result.warnings)

    explicit = parse_abc_chart(text, profile, name="Override", default_name="stem.abc", source_path="/x/a.abc")
    assert explicit.chart.name == "Override"
    assert explicit.chart.source_path == "/x/a.abc"
    untitled = parse_abc_chart("M:4/4\nL:1/8\ng c |\n", profile, default_name="file-stem")
    assert untitled.chart.name == "file-stem"
    no_name = parse_abc_chart("M:4/4\nL:1/8\ng c |\n", profile)
    assert no_name.chart.name == "abc chart"

    path = tmp_path / "groove.abc"
    path.write_text(text, encoding="utf-8")
    via_file = import_chart_file(path, profile)
    assert via_file.chart.name == "ABC Groove"
    assert via_file.chart.source_path == str(path)
    assert via_file.source_format == "abc"


def test_parse_abc_lengths_chords_tuplets_and_drummap(profile) -> None:
    text = """X:1
T:Lengths
M:4/4
L:1/8
K:perc
%%MIDI channel 10
%%MIDI drummap ^G 46
g2 g/ g/2 g3/2 g// |
[gc]2 (3ggg z |
^G B A' F c |
"""
    result = parse_abc_chart(text, profile)
    chart = result.chart
    assert chart.bars == 3
    bar0 = sorted(
        (e.beat_offset, e.midi_note, e.duration_beats)
        for e in chart.events
        if e.bar == 0
    )
    assert bar0[0] == (0.0, 42, 1.0)
    assert bar0[1] == (1.0, 42, 0.25)
    assert bar0[2] == (1.25, 42, 0.25)
    assert bar0[3] == (1.5, 42, 0.75)
    assert bar0[4] == (2.25, 42, 0.125)

    bar1 = sorted(
        (round(e.beat_offset, 6), e.midi_note, round(e.duration_beats, 6))
        for e in chart.events
        if e.bar == 1
    )
    assert (0.0, 38) in {(offset, note) for offset, note, _ in bar1}
    assert (0.0, 42) in {(offset, note) for offset, note, _ in bar1}
    # Triplet g's at beat 1.0 with 1/3 durations after the 2-unit chord.
    triplets = [item for item in bar1 if 1.0 <= item[0] < 2.0 and item[1] == 42]
    assert [item[0] for item in triplets] == [1.0, 1.333333, 1.666667]
    assert all(item[2] == pytest.approx(1.0 / 3.0, abs=1e-5) for item in triplets)

    # Bar 2: ^g overrides default to 46 (open hi-hat), B pedal maps to F sticking,
    # A' crash, F kick, c snare.
    bar2 = {e.midi_note: e for e in chart.events if e.bar == 2}
    assert 46 in bar2 and 49 in bar2 and 36 in bar2 and 38 in bar2 and 44 in bar2
    assert bar2[44].sticking == "F"
    assert bar2[36].sticking == "F"
    assert bar2[38].sticking == "R"

    # Unmapped/unresolved warnings.
    warning_text = """M:4/4
L:1/8
a g |
"""
    warned = parse_abc_chart(warning_text, profile)
    joined = " | ".join(warned.warnings)
    assert "unmapped pitch token" in joined and "'a' x1" in joined
    urn_text = """M:4/4
L:1/8
%%MIDI drummap A 100
A |
"""
    unmapped = parse_abc_chart(urn_text, profile)
    assert any("unmapped note(s): 100 x1" in warning for warning in unmapped.warnings)
    assert unmapped.chart.events == ()


def test_parse_abc_c_notation_default_length_and_tempos(profile) -> None:
    cut = parse_abc_chart("T:Cut\nM:C|\nQ:1/2=60\nK:perc\ng c |\n", profile)
    assert cut.chart.time_sig_num == 2 and cut.chart.time_sig_den == 2
    assert cut.chart.tempo_bpm == pytest.approx(120.0)
    common = parse_abc_chart("T:Common\nM:C\nQ:120\nK:perc\ng c |\n", profile)
    assert common.chart.time_sig_num == 4 and common.chart.time_sig_den == 4
    assert common.chart.tempo_bpm == pytest.approx(120.0)
    # Default L: 1/8 when omitted.
    default_l = parse_abc_chart("M:4/4\ng g c g |\n", profile)
    assert all(e.duration_beats == 0.5 for e in default_l.chart.events)
    eighth_tempo = parse_abc_chart("M:4/4\nL:1/8\nQ:1/8=120\nK:perc\ng c |\n", profile)
    assert eighth_tempo.chart.tempo_bpm == pytest.approx(60.0)


def test_parse_abc_warnings_inline_grace_ties_broken_multi_voice(profile) -> None:
    text = """X:1
T:Warnings
M:4/4
L:1/8
K:perc
V:1
[M:3/4] {g}c-g>c ? g c |
V:2
M:3/4
g c |
"""
    result = parse_abc_chart(text, profile)
    warnings = " | ".join(result.warnings)
    assert "inline field" in warnings
    assert "grace note" in warnings
    assert "tie" in warnings
    assert "broken-rhythm" in warnings
    assert "unrecognized character" in warnings
    assert "multiple voices" in warnings
    assert "meter change after body" in warnings


def test_parse_abc_errors(profile) -> None:
    with pytest.raises(ValueError, match="no music body"):
        parse_abc_chart("X:1\nT:Empty\n", profile)
    with pytest.raises(ValueError, match="no music body"):
        parse_abc_chart("X:1\nK:perc\n", profile)
    with pytest.raises(ValueError, match="invalid ABC meter"):
        parse_abc_chart("M:4/5/6\ng |\n", profile)
    with pytest.raises(ValueError, match="invalid ABC unit note length"):
        parse_abc_chart("L:abc\ng |\n", profile)
    with pytest.raises(ValueError, match="invalid ABC tempo"):
        parse_abc_chart("Q:Allegro\ng |\n", profile)
    with pytest.raises(ValueError, match="unterminated chord"):
        parse_abc_chart("[gc g |\n", profile)
    with pytest.raises(ValueError, match="must be a string"):
        parse_abc_chart(b"g |", profile)  # type: ignore[arg-type]


def test_emit_abc_chart_round_trip_and_errors(profile) -> None:
    chart = Chart(
        name="ABC Out",
        time_sig_num=4,
        time_sig_den=4,
        bars=2,
        subdivisions_per_beat=4,
        tempo_bpm=110.0,
        events=(
            ChartEvent(0, 0.0, "snare", "snare_head", sticking="R", accent=True, midi_note=38),
            ChartEvent(0, 0.0, "kick", "kick", sticking="F", midi_note=36),
            ChartEvent(0, 0.5, "hihat", "hihat_closed", sticking="R", ghost=True, midi_note=42),
            ChartEvent(1, 2.5, "ride", "ride_bow", sticking="R", midi_note=51),
        ),
    )
    text = emit_abc_chart(chart)
    assert text.startswith("X:1\n")
    assert "T:ABC Out" in text
    assert "M:4/4" in text
    assert "L:1/16" in text
    assert "Q:1/4=110" in text
    assert "%%MIDI channel 10" in text
    for midi_note in (36, 38, 42, 51):
        assert f" {midi_note}" in text
    assert "[Fc]" in text  # kick + snare chord at beat 0
    assert text.rstrip().endswith("|]")

    parsed = parse_abc_chart(text, profile)
    restored = parsed.chart
    assert restored.name == "ABC Out"
    assert restored.bars == 2
    assert restored.time_sig_num == 4 and restored.time_sig_den == 4
    assert restored.tempo_bpm == pytest.approx(110.0)
    assert parsed.warnings == ()
    assert sorted(
        (e.bar, round(e.beat_offset, 6), e.midi_note) for e in restored.events
    ) == [(0, 0.0, 36), (0, 0.0, 38), (0, 0.5, 42), (1, 2.5, 51)]
    # Sticking is recomputed from the profile after round-trip.
    foot = next(e for e in restored.events if e.midi_note == 36)
    assert foot.sticking == "F"

    empty = Chart(name="Silent ABC", bars=2, events=())
    empty_text = emit_abc_chart(empty)
    assert "z16" in empty_text
    empty_parsed = parse_abc_chart(empty_text, profile)
    assert empty_parsed.chart.bars == 2
    assert empty_parsed.chart.events == ()

    bad_slots = Chart(name="Bad Slots", time_sig_num=7, time_sig_den=8, subdivisions_per_beat=3)
    with pytest.raises(ValueError, match="integer number of grid slots"):
        emit_abc_chart(bad_slots)
    bad_offset = Chart(
        name="Bad Offset",
        bars=1,
        subdivisions_per_beat=4,
        events=(ChartEvent(0, 3.99, "snare", "snare_head", midi_note=38),),
    )
    with pytest.raises(ValueError, match="outside"):
        emit_abc_chart(bad_offset)


# ---------------------------------------------------------------------------
# Guitar Pro optional stub
# ---------------------------------------------------------------------------
def test_parse_guitarpro_missing_dependency(profile, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "song.gp5"
    path.write_bytes(b"fake gp data")
    monkeypatch.setitem(sys.modules, "guitarpro", None)
    with pytest.raises(ValueError) as excinfo:
        parse_guitarpro_chart(path, profile)
    message = str(excinfo.value)
    assert "PyGuitarPro" in message
    assert "drum-bench[gp]" in message

    with pytest.raises(ValueError) as wrapped:
        import_chart_file(path, profile)
    assert str(path) in str(wrapped.value)
    assert "PyGuitarPro" in str(wrapped.value)


def test_parse_guitarpro_best_effort_with_fake_module(profile, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "fake.gp5"
    path.write_bytes(b"fake")
    measure = SimpleNamespace(
        start=0,
        voices=[
            SimpleNamespace(
                beats=[
                    SimpleNamespace(start=0, notes=[SimpleNamespace(value=36)]),
                    SimpleNamespace(start=240, notes=[SimpleNamespace(value=38), SimpleNamespace(value=200)]),
                ]
            )
        ],
    )
    song = SimpleNamespace(
        title="GP Song",
        tempo=140,
        tickResolution=480,
        measureHeaders=[SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=4))],
        tracks=[SimpleNamespace(isPercussionTrack=True, measures=[measure])],
    )
    fake_module = types.ModuleType("guitarpro")
    fake_module.parse = lambda path_str: song
    monkeypatch.setitem(sys.modules, "guitarpro", fake_module)
    result = parse_guitarpro_chart(path, profile)
    assert result.source_format == "guitarpro"
    assert result.chart.name == "GP Song"
    assert result.chart.source == "guitarpro"
    assert result.chart.source_path == str(path)
    assert result.chart.tempo_bpm == 140.0
    assert [(e.beat_offset, e.midi_note) for e in result.chart.events] == [
        (0.0, 36),
        (0.5, 38),
    ]
    warnings = " | ".join(result.warnings)
    assert "best-effort" in warnings
    assert "skipped 1 Guitar Pro note(s)" in warnings

    no_perc_song = SimpleNamespace(
        title="Guitar only",
        tickResolution=480,
        measureHeaders=[],
        tracks=[SimpleNamespace(isPercussionTrack=False, name="Guitar", measures=[measure])],
    )
    fake_module.parse = lambda path_str: no_perc_song
    with pytest.raises(ValueError, match="no percussion/drum track"):
        parse_guitarpro_chart(path, profile)


# ---------------------------------------------------------------------------
# import_chart_file dispatch, metadata overrides and slicing
# ---------------------------------------------------------------------------
def test_import_chart_file_ascii_metadata_and_slice(profile, tmp_path: Path) -> None:
    tab = """NAME: Header Name
M: 4/4
BPM: 100
SUB: 4
BOOK: Header Book
PAGE: 3
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
BD|o-------o-------|o-------o-------|
"""
    path = tmp_path / "file-stem.txt"
    path.write_text(tab, encoding="utf-8")
    result = import_chart_file(path, profile)
    assert isinstance(result, ImportResult)
    assert result.source_format == "ascii"
    assert result.warnings == ()
    assert result.chart.name == "file-stem"
    assert result.chart.source == "ascii"
    assert result.chart.source_path == str(path)
    assert result.chart.book == "Header Book"
    assert result.chart.page == 3

    overridden = import_chart_file(
        path,
        profile,
        name="Custom",
        book="Custom Book",
        page=9,
        description="Desc",
        tags=("rock", "hard"),
        notes="Practice slow",
        start_bar=2,
        end_bar=2,
    )
    chart = overridden.chart
    assert chart.name == "Custom"
    assert chart.book == "Custom Book"
    assert chart.page == 9
    assert chart.description == "Desc"
    assert chart.tags == ("rock", "hard")
    assert chart.notes == "Practice slow"
    assert chart.bars == 1
    assert chart.events and all(event.bar == 0 for event in chart.events)
    assert len(chart.events) == 12

    # end_bar without start_bar starts at bar 1.
    first_bar = import_chart_file(path, profile, end_bar=1)
    assert first_bar.chart.bars == 1
    assert first_bar.chart.events and all(event.bar == 0 for event in first_bar.chart.events)

    tab_file = tmp_path / "other.tab"
    tab_file.write_text(
        "M: 4/4\nSUB: 4\nHH|x-x-x-x-x-x-x-x-|\n", encoding="utf-8"
    )
    tab_result = import_chart_file(tab_file, profile, name="Tab")
    assert tab_result.chart.source == "ascii"
    assert tab_result.chart.name == "Tab"

    with pytest.raises(ValueError, match="start_bar"):
        import_chart_file(path, profile, start_bar=3)
    with pytest.raises(ValueError, match="end_bar"):
        import_chart_file(path, profile, start_bar=2, end_bar=3)
    with pytest.raises(ValueError, match="page must be >= 0"):
        import_chart_file(path, profile, page=-1)


def test_import_chart_file_dispatch_errors_and_formats(profile, tmp_path: Path) -> None:
    missing = tmp_path / "missing.abc"
    with pytest.raises(FileNotFoundError) as excinfo:
        import_chart_file(missing, profile)
    assert str(missing) in str(excinfo.value)

    directory = tmp_path / "folder"
    directory.mkdir()
    with pytest.raises(ValueError, match="not a file"):
        import_chart_file(directory, profile)
    unsupported = tmp_path / "chart.foo"
    unsupported.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        import_chart_file(unsupported, profile)
    message = str(excinfo.value)
    assert "unsupported chart file suffix" in message
    assert ".abc" in message and ".midi" in message and ".mxl" in message
    assert ".musicxml" in SUPPORTED_IMPORT_SUFFIXES and ".mxl" in SUPPORTED_IMPORT_SUFFIXES

    # Parser errors are wrapped with the file path.
    bad_xml = tmp_path / "bad.musicxml"
    bad_xml.write_text("<score-partwise>", encoding="utf-8")
    with pytest.raises(ValueError) as wrapped:
        import_chart_file(bad_xml, profile)
    assert str(bad_xml) in str(wrapped.value)
    assert "invalid MusicXML" in str(wrapped.value)

    bad_abc = tmp_path / "bad.abc"
    bad_abc.write_text("X:1\n", encoding="utf-8")
    with pytest.raises(ValueError) as wrapped_abc:
        import_chart_file(bad_abc, profile)
    assert str(bad_abc) in str(wrapped_abc.value)
    assert "no music body" in str(wrapped_abc.value)

    bad_midi = tmp_path / "bad.mid"
    bad_midi.write_bytes(b"junk")
    with pytest.raises(ValueError) as wrapped_midi:
        import_chart_file(bad_midi, profile)
    assert str(bad_midi) in str(wrapped_midi.value)
    assert "invalid MIDI file" in str(wrapped_midi.value)

    # Real files for each supported family.
    xml_path = tmp_path / "song.musicxml"
    xml_path.write_text(SAMPLE_MUSICXML, encoding="utf-8")
    xml_result = import_chart_file(xml_path, profile, name="Imported XML", tags=("a", "b"))
    assert xml_result.source_format == "musicxml"
    assert xml_result.chart.name == "Imported XML"
    assert xml_result.chart.tags == ("a", "b")
    assert xml_result.chart.source_path == str(xml_path)

    mxl_path = tmp_path / "song.mxl"
    with zipfile.ZipFile(mxl_path, "w") as archive:
        archive.writestr("main.xml", SAMPLE_MUSICXML)
    assert import_chart_file(mxl_path, profile, part="2").chart.bars == 2

    abc_path = tmp_path / "song.abc"
    abc_path.write_text("T:ABC File\nM:4/4\nL:1/8\ng c |\n", encoding="utf-8")
    abc_result = import_chart_file(abc_path, profile, description="An ABC chart")
    assert abc_result.source_format == "abc"
    assert abc_result.chart.name == "ABC File"
    assert abc_result.chart.description == "An ABC chart"

    def build_midi(track):
        track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        track.append(mido.Message("note_on", note=38, velocity=90, channel=9, time=0))
        track.append(mido.Message("note_on", note=36, velocity=90, channel=9, time=240))

    midi_data = _midi_bytes_from_track(build_midi)
    midi_path = tmp_path / "song.mid"
    midi_path.write_bytes(midi_data)
    midi_result = import_chart_file(midi_path, profile)
    assert midi_result.source_format == "midi"
    assert midi_result.chart.name == "song"
    assert len(midi_result.chart.events) == 2

    gp_path = tmp_path / "song.gp5"
    gp_path.write_bytes(b"gp")
    with pytest.raises(ValueError) as gp_error:
        import_chart_file(gp_path, profile)
    assert str(gp_path) in str(gp_error.value)


def test_import_result_dataclass() -> None:
    chart = Chart(name="Empty")
    result = ImportResult(chart=chart)
    assert result.warnings == ()
    assert result.source_format == ""
    with pytest.raises(Exception):
        result.chart = chart  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
def test_render_chart_import_metadata_warnings_and_saved_state(profile) -> None:
    chart = Chart(
        name="Rendered Import",
        source="abc",
        source_path="/tmp/song.abc",
        bars=1,
        events=(ChartEvent(0, 0.0, "snare", "snare_head", midi_note=38),),
    )
    plain = render_plain(render_chart_import(chart))
    assert "Chart Import" in plain
    assert "Rendered Import" in plain
    assert "No import warnings" in plain
    assert "not saved" in plain
    assert "Bar Grid" in plain

    warned = render_plain(
        render_chart_import(
            chart,
            ("skipped 1 unmapped note(s): 35 x1", "expanded repeat ending at measure 1 x2"),
            saved=True,
            saved_id="rendered-import",
        )
    )
    assert "Warnings (2)" in warned
    assert "skipped 1 unmapped note(s)" in warned
    assert "rendered-import" in warned
    assert "not saved" not in warned


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_chart_import_help_and_export_help() -> None:
    chart_help = runner.invoke(cli_app, ["chart", "--help"])
    assert chart_help.exit_code == 0, chart_help.output
    assert "import" in chart_help.output
    import_help = runner.invoke(cli_app, ["chart", "import", "--help"])
    assert import_help.exit_code == 0, import_help.output
    for option in ("--name", "--part", "--start-bar", "--end-bar", "--profile", "--dry-run"):
        assert option in import_help.output
    export_help = runner.invoke(cli_app, ["chart", "export", "--help"])
    assert export_help.exit_code == 0, export_help.output
    assert "musicxml" in export_help.output and "midi" in export_help.output


def test_cli_chart_import_dry_run_and_save_flow(tmp_path: Path) -> None:
    db = tmp_path / "charts.db"
    abc_path = tmp_path / "groove.abc"
    abc_path.write_text("X:1\nT:CLI Groove\nM:4/4\nL:1/8\ng c |\n", encoding="utf-8")

    dry = runner.invoke(
        cli_app,
        ["chart", "import", str(abc_path), "--dry-run", "--db", str(db)],
    )
    assert dry.exit_code == 0, dry.output
    assert "dry run" in dry.output
    assert "Chart Import" in dry.output
    assert "CLI Groove" in dry.output
    listed_empty = runner.invoke(cli_app, ["chart", "list", "--json", "--db", str(db)])
    assert listed_empty.exit_code == 0, listed_empty.output
    assert json.loads(listed_empty.output) == []

    imported = runner.invoke(
        cli_app,
        [
            "chart",
            "import",
            str(abc_path),
            "--name",
            "Saved Groove",
            "--description",
            "Imported from ABC",
            "--book",
            "Book X",
            "--page",
            "7",
            "--tags",
            "rock, basic",
            "--notes",
            "slow practice",
            "--db",
            str(db),
        ],
    )
    assert imported.exit_code == 0, imported.output
    assert "saved" in imported.output
    assert "saved-groove" in imported.output
    assert "Chart Import" in imported.output

    listed = runner.invoke(cli_app, ["chart", "list", "--json", "--db", str(db)])
    payload = json.loads(listed.output)
    assert len(payload) == 1
    entry = payload[0]
    assert entry["id"] == "saved-groove"
    assert entry["name"] == "Saved Groove"
    assert entry["description"] == "Imported from ABC"
    assert entry["book"] == "Book X"
    assert entry["page"] == 7
    assert entry["tags"] == ["rock", "basic"]
    assert entry["notes"] == "slow practice"
    assert entry["source"] == "abc"
    assert entry["source_path"] == str(abc_path)
    assert entry["bars"] == 1
    assert len(entry["events"]) == 2

    duplicate = runner.invoke(
        cli_app,
        ["chart", "import", str(abc_path), "--name", "Saved Groove", "--db", str(db)],
    )
    assert duplicate.exit_code != 0
    assert "already exists" in duplicate.output
    forced = runner.invoke(
        cli_app,
        [
            "chart",
            "import",
            str(abc_path),
            "--name",
            "Saved Groove",
            "--force",
            "--db",
            str(db),
        ],
    )
    assert forced.exit_code == 0, forced.output


def test_cli_chart_import_musicxml_slice_midi_and_errors(tmp_path: Path) -> None:
    db = tmp_path / "charts.db"
    xml_path = tmp_path / "sample.musicxml"
    xml_path.write_text(SAMPLE_MUSICXML, encoding="utf-8")
    result = runner.invoke(
        cli_app,
        [
            "chart",
            "import",
            str(xml_path),
            "--part",
            "P2",
            "--start-bar",
            "1",
            "--end-bar",
            "1",
            "--name",
            "XML Clip",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "saved" in result.output
    listed = runner.invoke(cli_app, ["chart", "list", "--json", "--db", str(db)])
    entry = json.loads(listed.output)[0]
    assert entry["id"] == "xml-clip"
    assert entry["source"] == "musicxml"
    assert entry["bars"] == 1
    assert all(event["bar"] == 0 for event in entry["events"])

    abc_path = tmp_path / "notes.txt"
    abc_path.write_text("NAME: Txt\nM: 4/4\nSUB: 4\nHH|x-x-x-x-x-x-x-x-|\n", encoding="utf-8")
    txt_result = runner.invoke(
        cli_app,
        ["chart", "import", str(abc_path), "--db", str(db)],
    )
    assert txt_result.exit_code == 0, txt_result.output
    listed = runner.invoke(cli_app, ["chart", "list", "--json", "--db", str(db)])
    payload = json.loads(listed.output)
    assert any(item["name"] == "notes" and item["source"] == "ascii" for item in payload)

    midi_path = tmp_path / "beat.mid"
    midi_path.write_bytes(
        _midi_bytes_from_track(
            lambda track: (
                track.append(mido.MetaMessage("track_name", name="MIDI CLI", time=0)),
                track.append(mido.Message("note_on", note=38, velocity=90, channel=9, time=0)),
            )
        )
    )
    midi_result = runner.invoke(
        cli_app,
        ["chart", "import", str(midi_path), "--db", str(db)],
    )
    assert midi_result.exit_code == 0, midi_result.output
    assert "midi-cli" in midi_result.output

    missing = runner.invoke(
        cli_app,
        ["chart", "import", str(tmp_path / "missing.abc"), "--db", str(db)],
    )
    assert missing.exit_code != 0
    assert "chart file not found" in missing.output
    assert "missing.abc" in missing.output

    bad_xml = tmp_path / "bad.musicxml"
    bad_xml.write_text("<score-timewise/>", encoding="utf-8")
    bad = runner.invoke(
        cli_app,
        ["chart", "import", str(bad_xml), "--db", str(db)],
    )
    assert bad.exit_code != 0
    assert "score-timewise" in bad.output
    assert str(bad_xml) in "".join(bad.output.split())

    bad_slice = runner.invoke(
        cli_app,
        [
            "chart",
            "import",
            str(xml_path),
            "--start-bar",
            "99",
            "--db",
            str(db),
        ],
    )
    assert bad_slice.exit_code != 0
    assert "start_bar" in bad_slice.output

    bad_profile = runner.invoke(
        cli_app,
        ["chart", "import", str(xml_path), "--profile", "no_such_profile", "--db", str(db)],
    )
    assert bad_profile.exit_code != 0
    assert "not found" in bad_profile.output

    neg_page = runner.invoke(
        cli_app,
        ["chart", "import", str(xml_path), "--page", "-1", "--db", str(db)],
    )
    assert neg_page.exit_code != 0
    assert "page must be >= 0" in neg_page.output


def test_cli_chart_export_all_formats(tmp_path: Path) -> None:
    db = tmp_path / "charts.db"
    source = tmp_path / "tab.txt"
    source.write_text(
        "NAME: Export Me\nM: 4/4\nSUB: 4\nBPM: 100\n"
        "HH|x-x-x-x-x-x-x-x-|\nSD|----o-------o---|\nBD|o-------o-------|\n",
        encoding="utf-8",
    )
    imported = runner.invoke(
        cli_app,
        ["chart", "import", str(source), "--name", "Export Me", "--db", str(db)],
    )
    assert imported.exit_code == 0, imported.output

    ascii_out = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "ascii", "--db", str(db)],
    )
    assert ascii_out.exit_code == 0, ascii_out.output
    assert "HH|" in ascii_out.output
    txt_out = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "txt", "--db", str(db)],
    )
    assert txt_out.exit_code == 0, txt_out.output
    assert "HH|" in txt_out.output

    musicxml_out = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "musicxml", "--db", str(db)],
    )
    assert musicxml_out.exit_code == 0, musicxml_out.output
    assert "<score-partwise" in musicxml_out.output

    xml_file = tmp_path / "out" / "chart.musicxml"
    exported_xml = runner.invoke(
        cli_app,
        [
            "chart",
            "export",
            "export-me",
            "--format",
            "musicxml",
            "--out",
            str(xml_file),
            "--db",
            str(db),
        ],
    )
    assert exported_xml.exit_code == 0, exported_xml.output
    assert xml_file.exists()
    assert "<score-partwise" in xml_file.read_text(encoding="utf-8")

    abc_out = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "abc", "--db", str(db)],
    )
    assert abc_out.exit_code == 0, abc_out.output
    assert abc_out.output.startswith("X:1")
    assert "%%MIDI channel 10" in abc_out.output

    abc_file = tmp_path / "out" / "chart.abc"
    exported_abc = runner.invoke(
        cli_app,
        [
            "chart",
            "export",
            "export-me",
            "--format",
            "abc",
            "--out",
            str(abc_file),
            "--db",
            str(db),
        ],
    )
    assert exported_abc.exit_code == 0, exported_abc.output
    assert abc_file.exists()
    assert "T:Export Me" in abc_file.read_text(encoding="utf-8")

    midi_no_out = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "midi", "--db", str(db)],
    )
    assert midi_no_out.exit_code != 0
    assert "midi export requires --out PATH" in midi_no_out.output

    midi_file = tmp_path / "out" / "chart.mid"
    exported_midi = runner.invoke(
        cli_app,
        [
            "chart",
            "export",
            "export-me",
            "--format",
            "midi",
            "--out",
            str(midi_file),
            "--db",
            str(db),
        ],
    )
    assert exported_midi.exit_code == 0, exported_midi.output
    assert midi_file.read_bytes()[:4] == b"MThd"
    midi = mido.MidiFile(str(midi_file))
    assert any(
        message.type == "note_on" and message.velocity > 0
        for message in midi.tracks[0]
    )

    unsupported = runner.invoke(
        cli_app,
        ["chart", "export", "export-me", "--format", "pdf", "--db", str(db)],
    )
    assert unsupported.exit_code != 0
    assert "unsupported export format" in unsupported.output

    missing_chart = runner.invoke(
        cli_app,
        ["chart", "export", "nope", "--format", "abc", "--db", str(db)],
    )
    assert missing_chart.exit_code != 0
    assert "chart not found" in missing_chart.output
