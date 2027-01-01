"""Tests for the chart model, ASCII tab I/O, storage, drill integration and CLI."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from rich.console import Console
from rich.console import Group
from typer.testing import CliRunner

from drum_bench.charts import (
    Chart,
    ChartEvent,
    beats_per_bar,
    compile_chart,
    derive_event_velocity,
    emit_ascii_chart,
    infer_subdivisions,
    parse_ascii_chart,
    slice_chart,
    slice_pattern,
    slugify_chart_id,
)
from drum_bench.cli import app as cli_app
from drum_bench.db import SessionStore
from drum_bench.engine import DrillConfig, DrillEngine
from drum_bench.midi.generator import generate_pattern
from drum_bench.models import (
    DrillHitRecord,
    HitEvent,
    SessionSummary,
)
from drum_bench.profiles import load_profile
from drum_bench.ui import render_chart

runner = CliRunner()

ROCK_TAB = """# optional comment
NAME: Rock beat
M: 4/4
BPM: 100
SUB: 4
BOOK: Syncopation
PAGE: 12
NOTES: practice slowly
TAGS: rock, basic,
HH: x-x-x-x-x-x-x-x-
SD: ----o-------o---
BD: o-------o-------
"""

TWO_BAR_TAB = """NAME: Two Bar Groove
M: 4/4
SUB: 4
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
BD|o-------o-------|o-------o-------|
"""


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


def render_plain(renderable: object) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text(clear=False)


def make_chart(**overrides: object) -> Chart:
    values: dict[str, object] = {
        "name": "Test Chart",
        "time_sig_num": 4,
        "time_sig_den": 4,
        "bars": 2,
        "subdivisions_per_beat": 4,
        "events": (
            ChartEvent(0, 0.0, "snare", "snare_head", sticking="R", accent=True),
            ChartEvent(0, 1.0, "kick", "kick", sticking="F", midi_note=36),
            ChartEvent(1, 2.5, "hihat", "hihat_closed", sticking="R", midi_note=42),
        ),
        "source": "ascii",
    }
    values.update(overrides)
    return Chart(**values)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chart model
# ---------------------------------------------------------------------------
def test_chart_defaults_and_frozen() -> None:
    chart = Chart(name="Empty")
    assert chart.time_sig_num == 4
    assert chart.time_sig_den == 4
    assert chart.bars == 1
    assert chart.subdivisions_per_beat == 4
    assert chart.events == ()
    assert chart.tags == ()
    assert chart.id == ""
    with pytest.raises(FrozenInstanceError):
        chart.name = "Other"  # type: ignore[misc]


def test_chart_normalizes_list_events_and_tags() -> None:
    event = ChartEvent(0, 0.0, "snare", "snare_head")
    chart = Chart(name="Lists", events=[event], tags=["rock", "basic"])  # type: ignore[arg-type]
    assert chart.events == (event,)
    assert chart.tags == ("rock", "basic")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_sig_num": 0},
        {"time_sig_den": 0},
        {"bars": 0},
        {"subdivisions_per_beat": 0},
        {"subdivisions_per_beat": 97},
        {"page": -1},
        {"tempo_bpm": 0},
        {"time_sig_num": 4.0},
        {"bars": True},
    ],
)
def test_chart_validation_metadata(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Chart(name="Bad", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bar": -1},
        {"beat_offset": -0.25},
        {"beat_offset": float("nan")},
        {"target_group": ""},
        {"target_pad": "  "},
        {"sticking": "X"},
        {"velocity": 0},
        {"velocity": 128},
        {"midi_note": -1},
        {"midi_note": 128},
        {"bar": True},
    ],
)
def test_chart_event_validation(kwargs: dict[str, object]) -> None:
    values: dict[str, object] = {
        "bar": 0,
        "beat_offset": 0.0,
        "target_group": "snare",
        "target_pad": "snare_head",
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        ChartEvent(**values)  # type: ignore[arg-type]


def test_chart_rejects_event_out_of_bar_and_out_of_chart() -> None:
    with pytest.raises(ValueError, match="bar 2 is out of range"):
        Chart(name="Bad", bars=2, events=(ChartEvent(2, 0.0, "snare", "snare_head"),))
    with pytest.raises(ValueError, match="out of bar range"):
        Chart(name="Bad", events=(ChartEvent(0, 4.0, "snare", "snare_head"),))
    with pytest.raises(ValueError, match="out of bar range"):
        Chart(
            name="Bad",
            time_sig_num=3,
            time_sig_den=4,
            events=(ChartEvent(0, 3.0, "snare", "snare_head"),),
        )


def test_chart_to_dict_from_dict_round_trip() -> None:
    chart = make_chart(
        description="desc",
        tempo_bpm=92.5,
        book="Book",
        page=7,
        source_path="/tmp/x.txt",
        tags=("a", "b"),
        notes="notes",
        id="test-chart",
    )
    payload = chart.to_dict()
    assert isinstance(payload["events"], list)
    assert payload["tags"] == ["a", "b"]
    assert payload["events"][0]["target_group"] == "snare"
    encoded = json.dumps(payload)
    restored = Chart.from_dict(json.loads(encoded))
    assert restored == chart
    assert restored.id == "test-chart"


def test_chart_from_dict_minimal_and_invalid() -> None:
    minimal = Chart.from_dict({"name": "Minimal"})
    assert minimal == Chart(name="Minimal")
    with pytest.raises(ValueError, match="missing required field 'name'"):
        Chart.from_dict({})
    with pytest.raises(ValueError, match="must be an object"):
        Chart.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Chart.from_dict({"name": "Bad", "events": "oops"})


def test_chart_event_dict_round_trip() -> None:
    event = ChartEvent(1, 0.25, "snare", "snare_head", sticking="L", ghost=True, velocity=40)
    assert ChartEvent.from_dict(event.to_dict()) == event
    with pytest.raises(ValueError):
        ChartEvent.from_dict({"bar": 0})


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Rock Beat #1", "rock-beat-1"),
        ("  --Hello   World-- ", "hello-world"),
        ("", "chart"),
        ("!!!", "chart"),
        ("simple", "simple"),
    ],
)
def test_slugify_chart_id(name: str, expected: str) -> None:
    assert slugify_chart_id(name) == expected


def test_slugify_chart_id_caps_length() -> None:
    slug = slugify_chart_id("word " * 40)
    assert len(slug) <= 64
    assert not slug.endswith("-")


@pytest.mark.parametrize(
    ("num", "den", "expected"),
    [(4, 4, 4.0), (3, 4, 3.0), (6, 8, 3.0), (5, 4, 5.0), (3, 8, 1.5), (7, 8, 3.5)],
)
def test_beats_per_bar(num: int, den: int, expected: float) -> None:
    assert beats_per_bar(num, den) == pytest.approx(expected)


def test_derive_event_velocity() -> None:
    assert derive_event_velocity(ChartEvent(0, 0, "snare", "snare_head")) == 76
    assert (
        derive_event_velocity(ChartEvent(0, 0, "snare", "snare_head", accent=True))
        == 112
    )
    assert (
        derive_event_velocity(ChartEvent(0, 0, "snare", "snare_head", ghost=True))
        == 32
    )
    assert (
        derive_event_velocity(
            ChartEvent(0, 0, "snare", "snare_head", accent=True, ghost=True)
        )
        == 112
    )
    assert (
        derive_event_velocity(
            ChartEvent(0, 0, "snare", "snare_head", accent=True, velocity=99)
        )
        == 99
    )


# ---------------------------------------------------------------------------
# Compilation and slicing
# ---------------------------------------------------------------------------
def test_compile_chart_sorts_and_maps_events() -> None:
    chart = Chart(
        name="Compile",
        description="My chart",
        time_sig_num=3,
        time_sig_den=4,
        bars=2,
        subdivisions_per_beat=4,
        events=(
            ChartEvent(1, 2.5, "kick", "kick", sticking="F", midi_note=36, velocity=90),
            ChartEvent(0, 1.0, "snare", "snare_head", sticking="L", accent=True),
            ChartEvent(0, 0.0, "hihat", "hihat_closed", ghost=True, midi_note=42),
            ChartEvent(0, 0.0, "kick", "kick", sticking="F", midi_note=36),
        ),
        source="musicxml",
    )
    pattern = compile_chart(chart, level=3, name="Compiled")
    assert pattern.name == "Compiled"
    assert pattern.description == "My chart"
    assert (pattern.time_sig_num, pattern.time_sig_den) == (3, 4)
    assert pattern.bars == 2
    assert pattern.subdivisions_per_beat == 4
    assert pattern.level == 3

    keys = [
        (step.bar_offset_beats, step.target_group, step.subdivision_index)
        for step in pattern.steps
    ]
    assert keys == sorted(keys)
    first = pattern.steps[0]
    assert first.bar_offset_beats == 0.0
    assert first.target_group == "hihat"
    assert first.accent is False
    assert first.cue_velocity == 32
    kick_zero = pattern.steps[1]
    assert kick_zero.target_group == "kick"
    assert kick_zero.sticking == "F"
    assert kick_zero.cue_velocity == 76
    snare = next(step for step in pattern.steps if step.target_group == "snare")
    assert snare.bar_offset_beats == 1.0
    assert snare.subdivision_index == 4
    assert snare.sticking == "L"
    assert snare.cue_velocity == 112
    late_kick = pattern.steps[-1]
    assert late_kick.bar_offset_beats == 3.0 + 2.5
    assert late_kick.subdivision_index == 10
    assert late_kick.cue_velocity == 90


def test_compile_chart_description_fallbacks_and_empty() -> None:
    from_ascii = Chart(name="A", source="ascii")
    assert compile_chart(from_ascii).description == "Imported chart (ascii)"
    custom = Chart(name="B")
    assert compile_chart(custom).description == "Custom chart"
    given = Chart(name="C", description="Given", source="ascii")
    assert compile_chart(given).description == "Given"
    empty = compile_chart(make_chart(events=()))
    assert empty.steps == ()
    assert empty.bars == 2


def test_compile_chart_does_not_mutate() -> None:
    chart = make_chart()
    before = chart.to_dict()
    compile_chart(chart)
    assert chart.to_dict() == before


def test_slice_chart_inclusive_and_metadata() -> None:
    events = tuple(
        ChartEvent(bar, 0.0, "snare", "snare_head") for bar in range(4)
    ) + (ChartEvent(3, 2.0, "kick", "kick", sticking="F", midi_note=36),)
    chart = Chart(
        name="Long",
        description="desc",
        bars=4,
        events=events,
        tempo_bpm=110.0,
        book="Book",
        page=4,
        source="generated",
        source_path="p",
        tags=("a",),
        notes="notes",
        id="long-id",
    )
    sliced = slice_chart(chart, 2, 3)
    assert sliced.name == "Long"
    assert sliced.id == "long-id"
    assert sliced.bars == 2
    assert [event.bar for event in sliced.events] == [0, 1]
    assert sliced.description == "desc"
    assert sliced.tempo_bpm == 110.0
    assert sliced.book == "Book"
    assert sliced.page == 4
    assert sliced.source == "generated"
    assert sliced.source_path == "p"
    assert sliced.tags == ("a",)
    assert sliced.notes == "notes"

    renamed = slice_chart(chart, 2, rename="Renamed")
    assert renamed.bars == 3
    assert renamed.name == "Renamed"
    assert [event.bar for event in renamed.events] == [0, 1, 2, 2]

    whole = slice_chart(chart, 1, 4)
    assert whole == chart
    assert slice_chart(chart, 1, 4, rename="New").name == "New"


@pytest.mark.parametrize(
    ("start", "end"),
    [(0, 1), (5, None), (3, 2), (1, 5), (1.0, 2), (1, 2.0)],
)
def test_slice_chart_errors(start: object, end: object) -> None:
    chart = make_chart(bars=4, events=())
    with pytest.raises(ValueError):
        slice_chart(chart, start, end)  # type: ignore[arg-type]


def test_slice_pattern_one_based_inclusive() -> None:
    pattern = generate_pattern("paradiddle", bars=4, level=1)
    sliced = slice_pattern(pattern, 2, 3)
    assert sliced.bars == 2
    assert sliced.name == "paradiddle"
    assert len(sliced.steps) == 32
    assert min(step.bar_offset_beats for step in sliced.steps) == 0.0
    assert max(step.bar_offset_beats for step in sliced.steps) < 8.0
    # Original bar 2 starts at beat 4 and becomes beat 0 in the slice.
    original_second_bar = [
        step
        for step in pattern.steps
        if 4.0 <= step.bar_offset_beats < 8.0
    ]
    assert [
        (step.bar_offset_beats, step.subdivision_index, step.target_pad, step.sticking)
        for step in sliced.steps[: len(original_second_bar)]
    ] == [
        (
            step.bar_offset_beats - 4.0,
            step.subdivision_index,
            step.target_pad,
            step.sticking,
        )
        for step in original_second_bar
    ]
    renamed = slice_pattern(pattern, 4, rename="Tail")
    assert renamed.bars == 1
    assert renamed.name == "Tail"


def test_slice_pattern_errors() -> None:
    pattern = generate_pattern("single_stroke", bars=2)
    with pytest.raises(ValueError):
        slice_pattern(pattern, 0)
    with pytest.raises(ValueError):
        slice_pattern(pattern, 1, 3)
    with pytest.raises(ValueError):
        slice_pattern(pattern, 2, 1)


def test_slice_pattern_handles_non_four_four() -> None:
    chart = Chart(
        name="Waltz",
        time_sig_num=3,
        time_sig_den=4,
        bars=2,
        events=(ChartEvent(1, 1.0, "snare", "snare_head", sticking="R"),),
    )
    pattern = compile_chart(chart)
    sliced = slice_pattern(pattern, 2, 2)
    assert sliced.bars == 1
    assert sliced.steps[0].bar_offset_beats == 1.0


@pytest.mark.parametrize(
    ("offsets", "default", "max_value", "expected"),
    [
        ([], 4, 48, 4),
        ([0.0, 0.5, 1.0], 4, 48, 4),
        ([0.0, 1 / 3, 2 / 3], 4, 48, 6),
        ([0.0, 0.25, 0.5], 1, 48, 4),
        ([0.0, 0.1, 0.2], 4, 48, 10),
    ],
)
def test_infer_subdivisions(
    offsets: list[float], default: int, max_value: int, expected: int
) -> None:
    assert infer_subdivisions(offsets, default=default, max_value=max_value) == expected


def test_infer_subdivisions_falls_back_to_max_and_validates() -> None:
    assert infer_subdivisions([0.123456], default=4, max_value=8) == 8
    with pytest.raises(ValueError):
        infer_subdivisions([], default=0)
    with pytest.raises(ValueError):
        infer_subdivisions([], default=8, max_value=4)


# ---------------------------------------------------------------------------
# ASCII parser / emitter
# ---------------------------------------------------------------------------
def test_parse_ascii_rock_beat() -> None:
    chart = parse_ascii_chart(ROCK_TAB)
    assert chart.name == "Rock beat"
    assert chart.source == "ascii"
    assert chart.tempo_bpm == 100.0
    assert chart.book == "Syncopation"
    assert chart.page == 12
    assert chart.notes == "practice slowly"
    assert chart.tags == ("rock", "basic")
    assert (chart.time_sig_num, chart.time_sig_den, chart.bars, chart.subdivisions_per_beat) == (
        4,
        4,
        1,
        4,
    )
    assert len(chart.events) == 12
    hh = [event for event in chart.events if event.target_group == "hihat"]
    assert len(hh) == 8
    assert all(event.sticking == "R" for event in hh)
    assert all(event.target_pad == "hihat_closed" for event in hh)
    assert all(event.midi_note == 42 for event in hh)
    assert [event.beat_offset for event in hh] == [0.5 * index for index in range(8)]
    assert all(event.velocity is None and event.duration_beats == 0.25 for event in hh)
    kick = [event for event in chart.events if event.target_group == "kick"]
    assert all(event.sticking == "F" for event in kick)
    assert all(event.midi_note == 36 for event in kick)
    assert all(not event.accent and not event.ghost for event in chart.events)


def test_parse_ascii_pipe_multi_bar() -> None:
    chart = parse_ascii_chart(TWO_BAR_TAB)
    assert chart.name == "Two Bar Groove"
    assert chart.bars == 2
    # 2 bars x (8 HH + 2 SD + 2 BD)
    assert len(chart.events) == 24
    assert {event.bar for event in chart.events} == {0, 1}
    snare = [event for event in chart.events if event.target_group == "snare"]
    assert [event.bar for event in snare] == [0, 0, 1, 1]
    assert snare[0].beat_offset == 1.0


def test_parse_ascii_single_bar_colon_and_spaces() -> None:
    text = """
    name : Spaces Chart
    m: 4/4
    sub: 4
    hh : x - x - x - x - x - x - x - x -
    sd : ---- o--- ---- o---
    """
    chart = parse_ascii_chart(text)
    assert chart.name == "Spaces Chart"
    assert len(chart.events) == 10
    assert chart.source == "ascii"


def test_parse_ascii_accents_ghosts_and_normal_variants() -> None:
    chart = parse_ascii_chart(
        "M: 4/4\nSUB: 4\nSD: X-g-O--.--------\n"
    )
    assert len(chart.events) == 3
    by_col = {round(event.beat_offset * 4): event for event in chart.events}
    assert set(by_col) == {0, 2, 4}
    assert by_col[0].accent is True and by_col[0].ghost is False
    assert by_col[2].ghost is True and by_col[2].accent is False
    assert by_col[4].accent is False and by_col[4].ghost is False


def test_parse_ascii_long_aliases_and_foot_sticking() -> None:
    text = """
    M: 4/4
    SUB: 4
    HIHAT: x---------------
    OPEN: -o--------------
    PEDAL: --x-------------
    CRASH: ---x------------
    RIDE: ----o-----------
    SNARE: -----o----------
    CROSS: ------o---------
    TOM1: -------o--------
    TOM2: --------o-------
    FLOOR: ---------o------
    KICK: ----------o-----
    B: ------------o---
    K: -------------o--
    """
    chart = parse_ascii_chart(text)
    by_pad = {event.target_pad: event for event in chart.events}
    assert set(by_pad) == {
        "hihat_closed",
        "hihat_open",
        "hihat_pedal",
        "crash1_bow",
        "ride_bow",
        "snare_head",
        "snare_xstick",
        "tom1_head",
        "tom2_head",
        "tom3_head",
        "kick",
    }
    assert by_pad["hihat_pedal"].sticking == "F"
    assert by_pad["hihat_pedal"].midi_note == 44
    assert by_pad["kick"].sticking == "F"
    assert by_pad["snare_xstick"].midi_note == 37
    assert by_pad["crash1_bow"].target_group == "crash1"
    assert by_pad["crash1_bow"].midi_note == 49
    assert by_pad["tom3_head"].midi_note == 43


def test_parse_ascii_explicit_overrides_and_source_path() -> None:
    chart = parse_ascii_chart(
        ROCK_TAB,
        name="Override",
        description="explicit desc",
        book="Explicit Book",
        page=0,
        notes="explicit notes",
        tags=("x", "y"),
        tempo_bpm=88.0,
        source_path="/tmp/rock.txt",
    )
    assert chart.name == "Override"
    assert chart.description == "explicit desc"
    assert chart.book == "Explicit Book"
    assert chart.page == 0
    assert chart.notes == "explicit notes"
    assert chart.tags == ("x", "y")
    assert chart.tempo_bpm == 88.0
    assert chart.source_path == "/tmp/rock.txt"
    assert chart.source == "ascii"


def test_parse_ascii_untitled_fallback() -> None:
    chart = parse_ascii_chart("SD: ----------------\n")
    assert chart.name == "untitled"
    assert chart.events == ()
    assert chart.bars == 1


def test_parse_ascii_empty_bar_token_expands_to_rests() -> None:
    chart = parse_ascii_chart("SUB: 1\nHH|x-x-|x-x-|\nSD||----|\n")
    # SUB 1 in 4/4 => 4 columns per bar.
    assert chart.bars == 2
    assert len([event for event in chart.events if event.target_group == "hihat"]) == 4
    assert not [event for event in chart.events if event.target_group == "snare"]


def test_parse_ascii_partial_metadata_args() -> None:
    chart = parse_ascii_chart(ROCK_TAB, name="", book="", page=None, notes="", tags=())
    assert chart.name == "Rock beat"
    assert chart.book == "Syncopation"
    assert chart.page == 12
    assert chart.notes == "practice slowly"
    assert chart.tags == ("rock", "basic")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only comments\n\n",
        "NAME: no grid\n",
    ],
)
def test_parse_ascii_empty_chart_errors(text: str) -> None:
    with pytest.raises(ValueError, match="no grid lines"):
        parse_ascii_chart(text)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("ZZ: ----------------\n", "unknown drum label"),
        ("HH|----q-----------|\n", "invalid cell"),
        ("just some text\n", "expected a directive"),
        ("M: fourfour\nHH: ----\n", "invalid time signature"),
        ("M: 4/4\nSUB: x\nHH: ----\n", "invalid subdivision"),
        ("M: 4/4\nSUB: 4\nPAGE: -1\nHH: ----\n", "page must be >= 0"),
        ("M: 4/4\nSUB: 4\nBPM: -5\nHH: ----\n", "BPM must be a positive"),
        ("M: 4/4\nSUB: 4\nHH: ----\nSD: ----\n", "expected 16"),
        ("M: 4/4\nSUB: 1\nHH|----|----|\nSD|----|\n", "bar\\(s\\), expected 2"),
        ("M: 5/8\nSUB: 3\nHH: -------\n", "integer number of columns"),
    ],
)
def test_parse_ascii_invalid_input(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_ascii_chart(text)


def test_parse_ascii_invalid_cell_reports_line_and_column() -> None:
    with pytest.raises(ValueError, match=r"line 3: invalid cell 'q'.*column 3"):
        parse_ascii_chart("M: 4/4\nSUB: 4\nSD: --q-------------\n")


def test_emit_ascii_round_trip() -> None:
    chart = parse_ascii_chart(TWO_BAR_TAB)
    text = emit_ascii_chart(chart)
    assert "NAME: Two Bar Groove" in text
    assert "M: 4/4" in text
    assert "SUB: 4" in text
    assert "HH|" in text
    assert "SD|" in text
    assert "BD|" in text
    reparsed = parse_ascii_chart(text)
    assert reparsed.name == chart.name
    assert reparsed.bars == chart.bars
    assert (reparsed.time_sig_num, reparsed.time_sig_den) == (
        chart.time_sig_num,
        chart.time_sig_den,
    )
    assert reparsed.subdivisions_per_beat == chart.subdivisions_per_beat
    assert len(reparsed.events) == len(chart.events)

    def signature(events):
        return sorted(
            (
                event.bar,
                round(event.beat_offset, 6),
                event.target_group,
                event.target_pad,
                event.midi_note,
                event.sticking,
                event.accent,
                event.ghost,
            )
            for event in events
        )

    assert signature(reparsed.events) == signature(chart.events)


def test_emit_ascii_header_and_metadata() -> None:
    chart = parse_ascii_chart(ROCK_TAB)
    text = emit_ascii_chart(chart)
    for expected in (
        "NAME: Rock beat",
        "M: 4/4",
        "BPM: 100",
        "SUB: 4",
        "BOOK: Syncopation",
        "PAGE: 12",
        "TAGS: rock, basic",
        "# practice slowly",
    ):
        assert expected in text
    assert "\nHH|o-o-o-o-o-o-o-o-|\n" in text


def test_emit_ascii_round_trip_accents_ghosts_and_priority() -> None:
    chart = Chart(
        name="Dynamics",
        bars=1,
        subdivisions_per_beat=4,
        events=(
            ChartEvent(0, 0.0, "snare", "snare_head", accent=True),
            ChartEvent(0, 0.0, "snare", "snare_head"),
            ChartEvent(0, 0.25, "snare", "snare_head", ghost=True),
            ChartEvent(0, 0.25, "snare", "snare_head"),
            ChartEvent(0, 0.5, "snare", "snare_head"),
        ),
        source="generated",
    )
    text = emit_ascii_chart(chart)
    assert "SD|Xgo-------------|" in text
    reparsed = parse_ascii_chart(text)
    assert [(event.beat_offset, event.accent, event.ghost) for event in reparsed.events] == [
        (0.0, True, False),
        (0.25, False, True),
        (0.5, False, False),
    ]


def test_emit_ascii_fallback_pad_mapping() -> None:
    chart = Chart(
        name="Fallback",
        bars=1,
        subdivisions_per_beat=4,
        events=(
            ChartEvent(0, 0.0, "hihat", "hihat_closed_bow"),
            ChartEvent(0, 0.25, "hihat", "hihat_open_bow"),
            ChartEvent(0, 0.5, "snare", "snare_rim"),
            ChartEvent(0, 0.75, "ride", "ride_bell"),
            ChartEvent(0, 1.0, "crash", "crash_edge"),
            ChartEvent(0, 1.25, "tom1", "tom1_rim"),
            ChartEvent(0, 1.5, "tom2", "tom2_rim"),
            ChartEvent(0, 1.75, "tom3", "tom3_rim"),
            ChartEvent(0, 2.0, "kick", "kick_alt"),
        ),
    )
    text = emit_ascii_chart(chart)
    for prefix in ("HH|", "OH|", "CS|", "RD|", "CC|", "HT|", "MT|", "FT|", "BD|"):
        assert f"\n{prefix}" in text
    reparsed = parse_ascii_chart(text)
    groups = {event.target_group for event in reparsed.events}
    assert groups == {"hihat", "snare", "ride", "crash1", "tom1", "tom2", "tom3", "kick"}


def test_emit_ascii_unknown_pad_raises() -> None:
    chart = Chart(
        name="Cowbell",
        events=(ChartEvent(0, 0.0, "cowbell", "cowbell"),),
    )
    with pytest.raises(ValueError, match="cannot represent pad"):
        emit_ascii_chart(chart)


def test_emit_ascii_empty_chart_preserves_bars() -> None:
    chart = Chart(name="Silent", bars=2, events=())
    text = emit_ascii_chart(chart)
    assert "HH|----------------|----------------|" in text
    reparsed = parse_ascii_chart(text)
    assert reparsed.bars == 2
    assert reparsed.events == ()


def test_emit_ascii_invalid_geometry_raises() -> None:
    chart = Chart(
        name="Odd",
        time_sig_num=5,
        time_sig_den=8,
        subdivisions_per_beat=3,
    )
    with pytest.raises(ValueError, match="integer column count"):
        emit_ascii_chart(chart)


# ---------------------------------------------------------------------------
# Storage and migrations
# ---------------------------------------------------------------------------
OLD_SCHEMA_SQL = """
CREATE TABLE schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE sessions (
    session_id       TEXT PRIMARY KEY,
    mode             TEXT NOT NULL CHECK (mode IN ('monitor', 'drill')),
    profile          TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    ended_at         TEXT NOT NULL,
    duration_s       REAL NOT NULL,
    total_hits       INTEGER NOT NULL,
    bpm_start        REAL,
    bpm_peak         REAL,
    mean_jitter_ms   REAL,
    ghost_ratio      REAL,
    hand_balance     REAL,
    fatigue_onset_s  REAL,
    notes            TEXT NOT NULL DEFAULT ''
);
CREATE TABLE pad_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    pad             TEXT NOT NULL,
    group_name      TEXT NOT NULL,
    hit_count       INTEGER NOT NULL,
    vel_min         INTEGER NOT NULL,
    vel_avg         REAL NOT NULL,
    vel_p10         REAL NOT NULL,
    vel_p90         REAL NOT NULL,
    vel_max         INTEGER NOT NULL,
    histogram_json  TEXT NOT NULL
);
CREATE TABLE drill_bars (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    bar_index           INTEGER NOT NULL,
    pattern_name        TEXT NOT NULL,
    bpm                 REAL NOT NULL,
    level               INTEGER NOT NULL,
    expected_count      INTEGER NOT NULL,
    matched_count       INTEGER NOT NULL,
    tight_count         INTEGER NOT NULL,
    good_count          INTEGER NOT NULL,
    miss_count          INTEGER NOT NULL,
    extra_count         INTEGER NOT NULL,
    accuracy_pct        REAL NOT NULL,
    mean_offset_ms      REAL NOT NULL,
    jitter_ms           REAL NOT NULL,
    rmse_ms             REAL NOT NULL,
    hand_balance_ratio  REAL,
    left_offset_ms      REAL,
    right_offset_ms     REAL
);
CREATE TABLE raw_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    session_time_s  REAL NOT NULL,
    event_type      TEXT NOT NULL,
    note            INTEGER,
    velocity        INTEGER,
    control         INTEGER,
    value           INTEGER,
    pad             TEXT,
    hihat_cc4       INTEGER,
    position_cc     INTEGER
);
CREATE TABLE drill_hits (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    bar_index         INTEGER NOT NULL,
    slot_index        INTEGER NOT NULL,
    pattern_name      TEXT NOT NULL,
    expected_sticking TEXT NOT NULL,
    target_pad        TEXT NOT NULL,
    target_group      TEXT NOT NULL,
    pad               TEXT,
    delta_ms          REAL,
    velocity          INTEGER,
    classification    TEXT NOT NULL
);
INSERT INTO schema_meta (key, value) VALUES ('schema_version', '1');
"""


def test_old_database_migrates_additively(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(OLD_SCHEMA_SQL)
    conn.execute(
        "INSERT INTO sessions (session_id, mode, profile, started_at, ended_at, "
        "duration_s, total_hits, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy",
            "drill",
            "roland_default",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:01:00+00:00",
            60.0,
            10,
            "old note",
        ),
    )
    conn.execute(
        "INSERT INTO drill_hits (session_id, bar_index, slot_index, pattern_name, "
        "expected_sticking, target_pad, target_group, classification) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("legacy", 0, 0, "paradiddle", "R", "snare_head", "snare", "miss"),
    )
    conn.commit()
    conn.close()

    store = SessionStore(db_path)
    try:
        columns = {
            "sessions": {
                row[1] for row in store.connection.execute("PRAGMA table_info(sessions)")
            },
            "drill_hits": {
                row[1] for row in store.connection.execute("PRAGMA table_info(drill_hits)")
            },
        }
        assert {"chart_id", "next_step"} <= columns["sessions"]
        assert "expected_offset_beats" in columns["drill_hits"]
        tables = {
            row[0]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert "charts" in tables

        record = store.get_session("legacy")
        assert record is not None
        summary = record["summary"]
        assert summary.session_id == "legacy"
        assert summary.chart_id is None
        assert summary.next_step == ""
        assert summary.notes == "old note"

        hits = store.load_drill_hits("legacy")
        assert len(hits) == 1
        assert hits[0].expected_offset_beats is None

        # Re-running the schema/migration is idempotent and keeps version 1.
        store._apply_schema()
        version = store.connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        assert version == "1"

        # New writes work against the migrated database.
        chart = make_chart(id="migrated")
        assert store.save_chart(chart) == chart
        new_summary = SessionSummary(
            session_id="new",
            mode="drill",
            profile="roland_default",
            started_at="2026-01-02T00:00:00+00:00",
            ended_at="2026-01-02T00:01:00+00:00",
            duration_s=60.0,
            total_hits=1,
            chart_id="migrated",
            next_step="next",
        )
        hit = DrillHitRecord(
            session_id="new",
            bar_index=0,
            slot_index=0,
            pattern_name="Test Chart",
            expected_sticking="R",
            target_pad="snare_head",
            target_group="snare",
            pad=None,
            delta_ms=None,
            velocity=None,
            classification="miss",
            expected_offset_beats=0.0,
        )
        store.save_session(new_summary, drill_hits=[hit])
        reloaded = store.get_session("new")
        assert reloaded is not None
        assert reloaded["summary"] == new_summary
        assert store.load_drill_hits("new") == [hit]
    finally:
        store.close()


def test_chart_crud_and_resolution(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "charts.db")
    try:
        chart = make_chart(name="Rock Beat", description="first")
        saved = store.save_chart(chart)
        assert saved.id == "rock-beat"
        assert saved.events == chart.events

        assert store.get_chart("rock-beat") == saved
        assert store.get_chart("ROCK-BEAT") == saved
        assert store.get_chart("rock beat") == saved
        assert store.get_chart("missing") is None
        assert store.resolve_chart_id("Rock Beat") == "rock-beat"
        assert store.resolve_chart_id("missing") is None

        with pytest.raises(ValueError, match="chart already exists: rock-beat"):
            store.save_chart(chart)

        updated = make_chart(
            name="Rock Beat",
            description="updated",
            bars=1,
            events=(ChartEvent(0, 0.0, "snare", "snare_head"),),
        )
        saved_again = store.save_chart(updated, overwrite=True)
        assert saved_again.id == "rock-beat"
        loaded = store.get_chart("rock-beat")
        assert loaded is not None
        assert loaded.description == "updated"
        assert loaded.bars == 1
        row = store.connection.execute(
            "SELECT created_at, updated_at FROM charts WHERE id = 'rock-beat'"
        ).fetchone()
        assert row["created_at"] <= row["updated_at"]

        explicit = store.save_chart(
            make_chart(name="Zed", id="custom-id")
        )
        assert explicit.id == "custom-id"
        alpha = store.save_chart(make_chart(name="Alpha"))
        assert [c.id for c in store.list_charts()] == [
            "alpha",
            "rock-beat",
            "custom-id",
        ] or [c.id for c in store.list_charts()] == [
            "alpha",
            "custom-id",
            "rock-beat",
        ]
        names = [c.name.lower() for c in store.list_charts()]
        assert names == sorted(names)

        assert store.delete_chart("alpha") is True
        assert store.delete_chart("alpha") is False
        assert store.delete_chart("missing") is False
        assert store.get_chart("alpha") is None
        # Delete by unambiguous name.
        assert store.delete_chart("Zed") is True
        assert store.get_chart("custom-id") is None
    finally:
        store.close()


def test_chart_name_ambiguity_raises(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "ambiguous.db")
    try:
        store.save_chart(make_chart(name="Same", id="chart-a"))
        store.save_chart(make_chart(name="Same", id="chart-b"))
        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            store.get_chart("same")
        assert "chart-a" in str(excinfo.value)
        assert "chart-b" in str(excinfo.value)
        with pytest.raises(ValueError, match="ambiguous"):
            store.delete_chart("same")
        with pytest.raises(ValueError, match="ambiguous"):
            store.list_sessions_for_chart("same")
        assert store.get_chart("chart-a") is not None
        assert store.get_chart("chart-b") is not None
    finally:
        store.close()


def test_session_chart_linkage_and_exports(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions.db")
    try:
        now = datetime.now(timezone.utc)
        summaries = []
        for index, session_id in enumerate(("older", "newer")):
            summary = SessionSummary(
                session_id=session_id,
                mode="drill",
                profile="roland_default",
                started_at=(now + timedelta(minutes=index)).isoformat(),
                ended_at=(now + timedelta(minutes=index + 1)).isoformat(),
                duration_s=60.0,
                total_hits=10,
                chart_id="rock-beat" if index == 0 else "two-bar",
                next_step="slow down" if index == 0 else "",
                notes="note",
            )
            hit = DrillHitRecord(
                session_id=session_id,
                bar_index=0,
                slot_index=index,
                pattern_name="Rock Beat",
                expected_sticking="R",
                target_pad="snare_head",
                target_group="snare",
                pad=None,
                delta_ms=None,
                velocity=None,
                classification="miss",
                expected_offset_beats=0.5 * index,
            )
            store.save_session(summary, drill_hits=[hit])
            summaries.append(summary)

        record = store.get_session("older")
        assert record is not None
        assert record["summary"].chart_id == "rock-beat"
        assert record["summary"].next_step == "slow down"
        assert store.load_drill_hits("older")[0].expected_offset_beats == 0.0
        assert store.load_drill_hits("newer")[0].expected_offset_beats == 0.5
        assert len(store.load_sticking_samples()) == 2

        by_chart = store.list_chart_sessions("rock-beat")
        assert [session.session_id for session in by_chart] == ["older"]
        assert store.list_chart_sessions("missing") == []
        assert [s.session_id for s in store.list_sessions_for_chart("rock-beat")] == [
            "older"
        ]
        assert store.list_sessions_for_chart("missing") == []

        payload = json.loads(store.export_session_json("older"))
        assert set(payload) == {"summary", "pad_stats", "drill_bars", "raw_events"}
        assert payload["summary"]["chart_id"] == "rock-beat"
        assert payload["summary"]["next_step"] == "slow down"

        version = store.connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        assert version == "1"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Drill engine integration
# ---------------------------------------------------------------------------
def perfect_hits_for_slots(slots: list) -> list[HitEvent]:
    return [
        HitEvent(
            timestamp_ns=slot.expected_ns,
            session_time_s=slot.expected_ns / 1_000_000_000.0,
            note=slot.step.midi_note,
            velocity=slot.step.cue_velocity,
            pad=slot.step.target_pad,
            group=slot.step.target_group,
            zone="head",
        )
        for slot in slots
    ]


def _run_chart_cycle(engine: DrillEngine) -> None:
    start_ns = 1_000_000_000
    engine.start_cycle(start_ns)
    _, bar_ns, _ = _engine_bar_lengths(engine)
    bars = int(engine.pattern.bars)
    call_start = start_ns + bar_ns
    response_start = (
        call_start if engine.config.play_along else call_start + bars * bar_ns
    )
    response_end = response_start + bars * bar_ns
    for hit in perfect_hits_for_slots(list(engine.response_slots)):
        engine.ingest(hit)
    engine.advance_phase(response_end)
    engine.evaluate_response()


def _engine_bar_lengths(engine: DrillEngine):
    pattern = engine.pattern
    den = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
    bpb = pattern.time_sig_num * (4.0 / den)
    beat_ns = 60_000_000_000.0 / engine.bpm
    return bpb, int(round(beat_ns * bpb)), beat_ns


def test_drill_engine_compiles_chart_and_records_metadata(
    profile, tmp_path: Path
) -> None:
    chart = parse_ascii_chart(TWO_BAR_TAB)
    store = SessionStore(tmp_path / "drill.db")
    try:
        saved = store.save_chart(chart)
        config = DrillConfig(
            chart=saved,
            chart_id=saved.id,
            bpm=100.0,
            bars=4,
            adaptive=False,
            play_along=True,
            seed=1,
        )
        engine = DrillEngine(
            profile,
            config=config,
            session_id="chart-session",
            notes="handoff note",
            next_step="start slow",
        )
        assert engine.pattern.name == "Two Bar Groove"
        assert engine.pattern.bars == 2
        expected_pattern = compile_chart(saved, level=engine.level)
        assert engine.pattern.steps == expected_pattern.steps

        _run_chart_cycle(engine)
        assert len(engine.bar_results) == 2
        assert [bar.expected_count for bar in engine.bar_results] == [12, 12]
        assert engine.drill_hits
        offsets = {hit.expected_offset_beats for hit in engine.drill_hits}
        assert None not in offsets
        assert offsets == {
            float(step.bar_offset_beats) for step in engine.pattern.steps
        }
        first_hit = engine.drill_hits[0]
        assert first_hit.expected_offset_beats == 0.0
        assert first_hit.pattern_name == "Two Bar Groove"

        summary, pad_stats, drill_bars = engine.finalize(store=store)
        assert summary.chart_id == "two-bar-groove"
        assert summary.notes == "handoff note"
        assert summary.next_step == "start slow"
        assert len(drill_bars) == 2
        assert pad_stats

        stored = store.get_session("chart-session")
        assert stored is not None
        assert stored["summary"].chart_id == "two-bar-groove"
        assert stored["summary"].next_step == "start slow"
        assert len(store.list_chart_sessions("two-bar-groove")) == 1
        loaded_hits = store.load_drill_hits("chart-session")
        assert all(hit.expected_offset_beats is not None for hit in loaded_hits)
    finally:
        store.close()


def test_drill_engine_section_slicing_chart_and_builtin(profile) -> None:
    chart = parse_ascii_chart(TWO_BAR_TAB)
    config = DrillConfig(
        chart=chart,
        bpm=100.0,
        adaptive=False,
        play_along=True,
        section_start_bar=2,
        section_end_bar=2,
    )
    engine = DrillEngine(profile, config=config)
    assert engine.pattern.bars == 1
    expected = slice_pattern(compile_chart(chart), 2, 2)
    assert engine.pattern.steps == expected.steps
    assert all(step.bar_offset_beats < 4.0 for step in engine.pattern.steps)

    _run_chart_cycle(engine)
    assert len(engine.bar_results) == 1
    assert engine.bar_results[0].expected_count == 12
    assert all(
        hit.expected_offset_beats is not None and hit.expected_offset_beats < 4.0
        for hit in engine.drill_hits
    )
    summary, _, drill_bars = engine.finalize()
    assert summary.chart_id is None  # freshly parsed chart has no stored id
    assert summary.next_step == ""
    assert len(drill_bars) == 1

    builtin = DrillEngine(
        profile,
        config=DrillConfig(
            pattern_name="paradiddle",
            bars=2,
            adaptive=False,
            play_along=True,
            section_start_bar=2,
            section_end_bar=2,
        ),
    )
    assert builtin.pattern.bars == 1
    assert len(builtin.pattern.steps) == 16

    with pytest.raises(ValueError):
        DrillEngine(
            profile,
            config=DrillConfig(
                chart=chart,
                section_start_bar=3,
            ),
        )


def test_drill_engine_chart_uses_chart_name_over_default_pattern(profile) -> None:
    chart = make_chart(name="Named Chart", events=())
    engine = DrillEngine(
        profile,
        config=DrillConfig(chart=chart, adaptive=False, play_along=True),
    )
    assert engine.pattern.name == "Named Chart"
    assert engine.pattern.steps == ()
    _run_chart_cycle(engine)
    assert engine.bar_results == []


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
def test_render_chart_contains_metadata_lanes_and_counts() -> None:
    chart = parse_ascii_chart(TWO_BAR_TAB)
    chart = replace(chart, description="A two bar groove", notes="watch the backbeat")
    rendered = render_chart(chart)
    assert isinstance(rendered, Group)
    text = render_plain(rendered)
    assert "Practice Chart" in text
    assert "Two Bar Groove" in text
    assert "Bar Grid" in text
    assert "hihat" in text
    assert "snare" in text
    assert "kick" in text
    assert "HH" in text and "SD" in text and "BD" in text
    assert "A two bar groove" in text
    assert "watch the backbeat" in text
    assert "o-o-o-o-o-o-o-o-" in text


def test_render_chart_empty_and_dynamics() -> None:
    empty_text = render_plain(render_chart(Chart(name="Empty Chart")))
    assert "Empty Chart" in empty_text
    assert "No events in this chart" in empty_text

    dynamic = Chart(
        name="Dynamics",
        subdivisions_per_beat=4,
        events=(
            ChartEvent(0, 0.0, "snare", "snare_head", accent=True),
            ChartEvent(0, 0.25, "snare", "snare_head", ghost=True),
            ChartEvent(0, 0.5, "snare", "snare_head"),
        ),
    )
    text = render_plain(render_chart(dynamic))
    assert "Xgo" in text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_cli_chart_help_lists_commands() -> None:
    result = runner.invoke(cli_app, ["chart", "--help"])
    assert result.exit_code == 0, result.output
    for command in ("new", "list", "show", "edit", "delete", "export"):
        assert command in result.output


def test_cli_chart_new_list_show_export_delete(tmp_path: Path) -> None:
    db = tmp_path / "charts.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)

    created = runner.invoke(
        cli_app,
        [
            "chart",
            "new",
            "Two Bar Groove",
            "--from-file",
            str(source),
            "--description",
            "Imported groove",
            "--db",
            str(db),
        ],
    )
    assert created.exit_code == 0, created.output
    assert "saved" in created.output
    assert "two-bar-groove" in created.output
    assert "Practice Chart" in created.output

    duplicate = runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )
    assert duplicate.exit_code != 0
    assert "already exists" in duplicate.output

    forced = runner.invoke(
        cli_app,
        [
            "chart",
            "new",
            "Two Bar Groove",
            "--from-file",
            str(source),
            "--book",
            "Book X",
            "--page",
            "9",
            "--tags",
            "groove, odd",
            "--force",
            "--db",
            str(db),
        ],
    )
    assert forced.exit_code == 0, forced.output

    listed = runner.invoke(cli_app, ["chart", "list", "--db", str(db)])
    assert listed.exit_code == 0, listed.output
    assert "Two Bar Groove" in listed.output
    assert "two-bar-groove" in listed.output
    assert "Book X p.9" in listed.output
    assert "groove, odd" in listed.output

    listed_json = runner.invoke(cli_app, ["chart", "list", "--json", "--db", str(db)])
    assert listed_json.exit_code == 0, listed_json.output
    payload = json.loads(listed_json.output)
    assert len(payload) == 1
    assert payload[0]["id"] == "two-bar-groove"
    assert payload[0]["book"] == "Book X"
    assert payload[0]["tags"] == ["groove", "odd"]

    shown = runner.invoke(
        cli_app, ["chart", "show", "two-bar-groove", "--db", str(db)]
    )
    assert shown.exit_code == 0, shown.output
    assert "Practice Chart" in shown.output
    assert "Bar Grid" in shown.output
    assert "Two Bar Groove" in shown.output

    shown_ascii = runner.invoke(
        cli_app,
        ["chart", "show", "two-bar-groove", "--format", "ascii", "--db", str(db)],
    )
    assert shown_ascii.exit_code == 0, shown_ascii.output
    assert "HH|" in shown_ascii.output
    reparsed = parse_ascii_chart(shown_ascii.output)
    assert reparsed.bars == 2
    assert len(reparsed.events) == 24

    shown_json = runner.invoke(
        cli_app,
        ["chart", "show", "two-bar-groove", "--format", "json", "--db", str(db)],
    )
    assert shown_json.exit_code == 0, shown_json.output
    shown_payload = json.loads(shown_json.output)
    assert shown_payload["id"] == "two-bar-groove"
    assert len(shown_payload["events"]) == 24

    shown_bar = runner.invoke(
        cli_app,
        [
            "chart",
            "show",
            "two-bar-groove",
            "--bar",
            "2",
            "--format",
            "json",
            "--db",
            str(db),
        ],
    )
    assert shown_bar.exit_code == 0, shown_bar.output
    bar_payload = json.loads(shown_bar.output)
    assert bar_payload["bars"] == 1
    assert all(event["bar"] == 0 for event in bar_payload["events"])

    bad_bar = runner.invoke(
        cli_app,
        ["chart", "show", "two-bar-groove", "--bar", "3", "--db", str(db)],
    )
    assert bad_bar.exit_code != 0
    assert "start_bar" in bad_bar.output

    bad_format = runner.invoke(
        cli_app,
        ["chart", "show", "two-bar-groove", "--format", "xml", "--db", str(db)],
    )
    assert bad_format.exit_code != 0
    assert "unsupported show format" in bad_format.output

    missing = runner.invoke(
        cli_app, ["chart", "show", "does-not-exist", "--db", str(db)]
    )
    assert missing.exit_code != 0
    assert "chart not found" in missing.output

    ascii_out = tmp_path / "out" / "chart.txt"
    exported_ascii = runner.invoke(
        cli_app,
        [
            "chart",
            "export",
            "two-bar-groove",
            "--format",
            "ascii",
            "--out",
            str(ascii_out),
            "--db",
            str(db),
        ],
    )
    assert exported_ascii.exit_code == 0, exported_ascii.output
    assert ascii_out.exists()
    assert "HH|" in ascii_out.read_text(encoding="utf-8")

    json_out = tmp_path / "out" / "chart.json"
    exported_json = runner.invoke(
        cli_app,
        [
            "chart",
            "export",
            "two-bar-groove",
            "--format",
            "json",
            "--out",
            str(json_out),
            "--db",
            str(db),
        ],
    )
    assert exported_json.exit_code == 0, exported_json.output
    assert json.loads(json_out.read_text(encoding="utf-8"))["id"] == "two-bar-groove"

    stdout_export = runner.invoke(
        cli_app,
        ["chart", "export", "two-bar-groove", "--format", "json", "--db", str(db)],
    )
    assert stdout_export.exit_code == 0, stdout_export.output
    assert json.loads(stdout_export.output)["name"] == "Two Bar Groove"

    bad_export = runner.invoke(
        cli_app,
        ["chart", "export", "two-bar-groove", "--format", "pdf", "--db", str(db)],
    )
    assert bad_export.exit_code != 0
    assert "unsupported export format" in bad_export.output

    no_yes = runner.invoke(cli_app, ["chart", "delete", "two-bar-groove", "--db", str(db)])
    assert no_yes.exit_code != 0
    assert "--yes" in no_yes.output

    deleted = runner.invoke(
        cli_app, ["chart", "delete", "two-bar-groove", "--yes", "--db", str(db)]
    )
    assert deleted.exit_code == 0, deleted.output
    assert "deleted" in deleted.output

    deleted_again = runner.invoke(
        cli_app, ["chart", "delete", "two-bar-groove", "--yes", "--db", str(db)]
    )
    assert deleted_again.exit_code != 0
    assert "chart not found" in deleted_again.output


def test_cli_chart_edit_json_preserves_id_and_updates(tmp_path: Path) -> None:
    db = tmp_path / "edit.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)
    created = runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )
    assert created.exit_code == 0, created.output

    store = SessionStore(db)
    try:
        existing = store.get_chart("two-bar-groove")
    finally:
        store.close()
    assert existing is not None
    data = existing.to_dict()
    data.pop("id")
    data["name"] = "Renamed Groove"
    data["description"] = "edited"
    data["bars"] = 1
    data["events"] = [
        event.to_dict() for event in existing.events if event.bar == 0
    ]
    edit_file = _write(tmp_path, "edit.json", json.dumps(data))

    edited = runner.invoke(
        cli_app,
        [
            "chart",
            "edit",
            "two-bar-groove",
            "--from-file",
            str(edit_file),
            "--db",
            str(db),
        ],
    )
    assert edited.exit_code == 0, edited.output
    assert "saved" in edited.output

    store = SessionStore(db)
    try:
        updated = store.get_chart("two-bar-groove")
        assert updated is not None
        assert updated.id == "two-bar-groove"
        assert updated.name == "Renamed Groove"
        assert updated.description == "edited"
        assert updated.bars == 1
        assert len(updated.events) == 12
        # Renamed charts remain resolvable by id.
        assert store.get_chart("Renamed Groove") == updated
    finally:
        store.close()

    bad_json = _write(tmp_path, "bad.json", "{not json")
    invalid = runner.invoke(
        cli_app,
        [
            "chart",
            "edit",
            "two-bar-groove",
            "--from-file",
            str(bad_json),
            "--db",
            str(db),
        ],
    )
    assert invalid.exit_code != 0
    assert "invalid chart JSON" in invalid.output

    invalid_chart = _write(tmp_path, "invalid.json", json.dumps({"name": "Bad", "bars": 0}))
    invalid_result = runner.invoke(
        cli_app,
        [
            "chart",
            "edit",
            "two-bar-groove",
            "--from-file",
            str(invalid_chart),
            "--db",
            str(db),
        ],
    )
    assert invalid_result.exit_code != 0
    assert "invalid chart" in invalid_result.output


def test_cli_chart_new_invalid_and_empty(tmp_path: Path) -> None:
    db = tmp_path / "bad.db"
    bad = _write(tmp_path, "bad.txt", "ZZ: ----------------\n")
    result = runner.invoke(
        cli_app,
        ["chart", "new", "Bad Chart", "--from-file", str(bad), "--db", str(db)],
    )
    assert result.exit_code != 0
    assert "unknown drum label" in result.output

    empty = _write(tmp_path, "empty.txt", "  \n")
    empty_result = runner.invoke(
        cli_app,
        ["chart", "new", "Empty", "--from-file", str(empty), "--db", str(db)],
    )
    assert empty_result.exit_code != 0
    assert "empty" in empty_result.output.lower()

    missing_file = runner.invoke(
        cli_app,
        [
            "chart",
            "new",
            "Missing",
            "--from-file",
            str(tmp_path / "nope.txt"),
            "--db",
            str(db),
        ],
    )
    assert missing_file.exit_code != 0
    assert "cannot read" in missing_file.output

    blank_name = runner.invoke(
        cli_app,
        ["chart", "new", " ", "--from-file", str(empty), "--db", str(db)],
    )
    assert blank_name.exit_code != 0
    assert "must not be blank" in blank_name.output


def test_cli_drill_with_chart_section_note_and_next(tmp_path: Path) -> None:
    db = tmp_path / "drill.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)
    created = runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )
    assert created.exit_code == 0, created.output

    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--chart",
            "two-bar-groove",
            "--cycles",
            "1",
            "--seed",
            "1",
            "--section",
            "1-1",
            "--note",
            "handoff",
            "--next",
            "start slow",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output
    assert "Session Recap" in result.output

    store = SessionStore(db)
    try:
        sessions = store.list_sessions()
        assert len(sessions) == 1
        summary = sessions[0]
        assert summary.chart_id == "two-bar-groove"
        assert summary.notes == "handoff"
        assert summary.next_step == "start slow"
        record = store.get_session(summary.session_id)
        assert record is not None
        assert len(record["drill_bars"]) == 1
        hits = store.load_drill_hits(summary.session_id)
        assert hits
        assert all(hit.expected_offset_beats is not None for hit in hits)
        assert all(
            hit.expected_offset_beats is not None and hit.expected_offset_beats < 4.0
            for hit in hits
        )
        assert [s.session_id for s in store.list_chart_sessions("two-bar-groove")] == [
            summary.session_id
        ]
    finally:
        store.close()


def test_cli_drill_chart_defaults_to_chart_bars_and_ignores_pattern(tmp_path: Path) -> None:
    db = tmp_path / "drill.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)
    created = runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )
    assert created.exit_code == 0, created.output

    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--chart",
            "Two Bar Groove",
            "--pattern",
            "not_a_pattern",
            "--cycles",
            "1",
            "--seed",
            "2",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    store = SessionStore(db)
    try:
        record = store.get_session(store.list_sessions()[0].session_id)
        assert record is not None
        assert len(record["drill_bars"]) == 2
        assert record["drill_bars"][0].pattern_name == "Two Bar Groove"
    finally:
        store.close()


def test_cli_drill_chart_errors_cleanly(tmp_path: Path) -> None:
    db = tmp_path / "drill.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)
    runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )

    missing = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--chart",
            "nope",
            "--db",
            str(db),
        ],
    )
    assert missing.exit_code != 0
    assert "chart not found" in missing.output

    bad_section = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--chart",
            "two-bar-groove",
            "--section",
            "3-4",
            "--db",
            str(db),
        ],
    )
    assert bad_section.exit_code != 0
    assert "invalid section" in bad_section.output

    malformed_section = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--chart",
            "two-bar-groove",
            "--section",
            "abc",
            "--db",
            str(db),
        ],
    )
    assert malformed_section.exit_code != 0
    assert "invalid section" in malformed_section.output


def test_cli_ladder_with_chart_and_section(tmp_path: Path) -> None:
    db = tmp_path / "ladder.db"
    source = _write(tmp_path, "two_bar.txt", TWO_BAR_TAB)
    created = runner.invoke(
        cli_app,
        ["chart", "new", "Two Bar Groove", "--from-file", str(source), "--db", str(db)],
    )
    assert created.exit_code == 0, created.output

    result = runner.invoke(
        cli_app,
        [
            "ladder",
            "--mock",
            "--chart",
            "two-bar-groove",
            "--section",
            "1-1",
            "--start-bpm",
            "60",
            "--max-bpm",
            "60",
            "--max-rungs",
            "1",
            "--seed",
            "1",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Tempo Ladder" in result.output
    assert "Two Bar Groove" in result.output

    missing = runner.invoke(
        cli_app,
        ["ladder", "--mock", "--chart", "missing", "--db", str(db)],
    )
    assert missing.exit_code != 0
    assert "chart not found" in missing.output

    bad_section = runner.invoke(
        cli_app,
        [
            "ladder",
            "--mock",
            "--chart",
            "two-bar-groove",
            "--section",
            "1-5",
            "--db",
            str(db),
        ],
    )
    assert bad_section.exit_code != 0
    assert "invalid section" in bad_section.output
