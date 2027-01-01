"""Tests for configurable click patterns, gap click and the tempo ladder."""

from __future__ import annotations

import pytest
from rich.console import Console
from typer.testing import CliRunner

from drum_bench.cli import _parse_click_beats
from drum_bench.cli import app as cli_app
from drum_bench.db import SessionStore
from drum_bench.engine import DrillConfig, next_bpm, summarize_ladder
from drum_bench.midi import build_cycle_cues
from drum_bench.models import (
    ClickPattern,
    DrillBarResult,
    GridSlot,
    PatternStep,
)
from drum_bench.ui.render import render_ladder_report

runner = CliRunner()

NOTE_SNARE = 38
CLICK_NOTE = 37


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_step(note: int = NOTE_SNARE, velocity: int = 90) -> PatternStep:
    return PatternStep(
        bar_offset_beats=0.0,
        subdivision_index=0,
        target_group="snare",
        target_pad="snare_head",
        sticking="R",
        accent=False,
        midi_note=note,
        cue_velocity=velocity,
    )


def make_slot(expected_ns: int) -> GridSlot:
    return GridSlot(
        slot_index=0,
        bar_index=0,
        expected_ns=int(expected_ns),
        step=make_step(),
    )


def make_bar(
    *,
    bar_index: int = 0,
    expected: int = 16,
    tight: int = 0,
    good: int = 0,
    matched: int | None = None,
    mean_offset_ms: float = 0.0,
    jitter_ms: float = 0.0,
) -> DrillBarResult:
    matched_count = tight + good if matched is None else int(matched)
    return DrillBarResult(
        bar_index=bar_index,
        pattern_name="paradiddle",
        bpm=100.0,
        level=1,
        expected_count=int(expected),
        matched_count=matched_count,
        tight_count=int(tight),
        good_count=int(good),
        miss_count=max(0, int(expected) - matched_count),
        extra_count=0,
        accuracy_pct=(
            100.0 * (tight + good) / expected if expected > 0 else 0.0
        ),
        mean_offset_ms=float(mean_offset_ms),
        jitter_ms=float(jitter_ms),
        rmse_ms=abs(float(mean_offset_ms)),
        hand_balance_ratio=None,
        left_offset_ms=None,
        right_offset_ms=None,
    )


def clean_bar(bar_index: int = 0) -> DrillBarResult:
    return make_bar(bar_index=bar_index, tight=14, good=2)


def render_plain(renderable: object) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text(clear=False)


# ---------------------------------------------------------------------------
# ClickPattern
# ---------------------------------------------------------------------------
def test_click_pattern_defaults() -> None:
    click = ClickPattern()

    assert click.beats == (0, 1, 2, 3)
    assert click.subdivisions_per_beat == 1
    assert click.click_bars == 1
    assert click.gap_bars == 0
    assert (click.accent_velocity, click.normal_velocity, click.subdivision_velocity) == (
        104,
        72,
        60,
    )
    assert click.click_note == CLICK_NOTE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"subdivisions_per_beat": 0},
        {"subdivisions_per_beat": 9},
        {"subdivisions_per_beat": 2.5},
        {"click_bars": 0},
        {"gap_bars": -1},
        {"beats": (-1,)},
        {"beats": (0, "1")},
        {"beats": (True,)},
        {"accent_velocity": 0},
        {"normal_velocity": 128},
        {"subdivision_velocity": 0},
        {"click_note": -1},
        {"click_note": 128},
    ],
)
def test_click_pattern_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ClickPattern(**kwargs)


def test_click_pattern_bar_is_active() -> None:
    always = ClickPattern(click_bars=2, gap_bars=0)
    assert all(always.bar_is_active(index) for index in range(9))

    alternating = ClickPattern(click_bars=1, gap_bars=1)
    assert [alternating.bar_is_active(index) for index in range(6)] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]

    two_on_one_off = ClickPattern(click_bars=2, gap_bars=1)
    assert [two_on_one_off.bar_is_active(index) for index in range(7)] == [
        True,
        True,
        False,
        True,
        True,
        False,
        True,
    ]


def test_drill_config_defaults_to_classic_click() -> None:
    assert DrillConfig().click == ClickPattern()

    custom = ClickPattern(beats=(0, 2), gap_bars=1)
    assert DrillConfig(click=custom).click is custom


# ---------------------------------------------------------------------------
# build_cycle_cues
# ---------------------------------------------------------------------------
def test_build_cycle_cues_default_matches_legacy_sequence() -> None:
    start_ns = 1_000_000_000
    beat_ns = 500_000_000
    response_start = start_ns + 12 * beat_ns
    call_slot = make_slot(start_ns + 8 * beat_ns)

    expected = (
        (1_000_000_000, CLICK_NOTE, 108),
        (1_500_000_000, CLICK_NOTE, 76),
        (2_000_000_000, CLICK_NOTE, 76),
        (2_500_000_000, CLICK_NOTE, 76),
        (3_000_000_000, CLICK_NOTE, 108),
        (3_500_000_000, CLICK_NOTE, 76),
        (4_000_000_000, CLICK_NOTE, 76),
        (4_500_000_000, CLICK_NOTE, 76),
        (5_000_000_000, NOTE_SNARE, 90),
        (7_000_000_000, CLICK_NOTE, 104),
        (7_500_000_000, CLICK_NOTE, 72),
        (8_000_000_000, CLICK_NOTE, 72),
        (8_500_000_000, CLICK_NOTE, 72),
    )

    legacy = build_cycle_cues(
        start_ns=start_ns,
        beat_ns=beat_ns,
        bars=1,
        beats_per_bar=4,
        call_slots=[call_slot],
        response_start_ns=response_start,
        count_in_bars=2,
    )
    explicit_default = build_cycle_cues(
        start_ns=start_ns,
        beat_ns=beat_ns,
        bars=1,
        beats_per_bar=4,
        call_slots=[call_slot],
        response_start_ns=response_start,
        count_in_bars=2,
        click=ClickPattern(),
    )

    assert legacy == expected
    assert explicit_default == expected


def test_build_cycle_cues_legacy_click_note_argument_still_works() -> None:
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=1_000_000_000,
        bars=1,
        beats_per_bar=4,
        call_slots=[],
        response_start_ns=4_000_000_000,
        count_in_bars=1,
        click_note=99,
    )
    click_notes = {note for _, note, _ in cues}
    assert click_notes == {99}


def test_build_cycle_cues_pattern_click_note_wins() -> None:
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=1_000_000_000,
        bars=1,
        beats_per_bar=4,
        call_slots=[],
        response_start_ns=4_000_000_000,
        count_in_bars=1,
        click_note=99,
        click=ClickPattern(click_note=42),
    )

    assert {note for _, note, _ in cues} == {42}


def test_build_cycle_cues_custom_beats_only_click_selected_beats() -> None:
    response_start = 5_000_000_000
    beat_ns = 250_000_000
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=beat_ns,
        bars=2,
        beats_per_bar=4,
        call_slots=[],
        response_start_ns=response_start,
        count_in_bars=0,
        click=ClickPattern(beats=(0, 2)),
    )

    assert cues == (
        (response_start, CLICK_NOTE, 104),
        (response_start + 2 * beat_ns, CLICK_NOTE, 72),
        (response_start + 4 * beat_ns, CLICK_NOTE, 104),
        (response_start + 6 * beat_ns, CLICK_NOTE, 72),
    )


def test_build_cycle_cues_subdivisions_use_quieter_velocity() -> None:
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=1_000_000_000,
        bars=1,
        beats_per_bar=4,
        call_slots=[],
        response_start_ns=10_000_000_000,
        count_in_bars=0,
        click=ClickPattern(beats=(0,), subdivisions_per_beat=2),
    )

    assert cues == (
        (10_000_000_000, CLICK_NOTE, 104),
        (10_500_000_000, CLICK_NOTE, 60),
    )


def test_build_cycle_cues_gap_click_alternates_and_restarts_at_response() -> None:
    response_start = 100_000_000_000
    beat_ns = 100_000_000
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=beat_ns,
        bars=4,
        beats_per_bar=4,
        call_slots=[make_slot(4 * beat_ns)],
        response_start_ns=response_start,
        count_in_bars=0,
        click=ClickPattern(click_bars=1, gap_bars=1),
    )

    # The call slot is preserved and there are no extra metronome clicks in
    # the call phase; the click cycle restarts on response bar 0.
    response_cues = [cue for cue in cues if cue[0] >= response_start]
    expected_offsets = [
        (0, 104),
        (1, 72),
        (2, 72),
        (3, 72),
        (8, 104),
        (9, 72),
        (10, 72),
        (11, 72),
    ]
    assert response_cues == [
        (response_start + beat * beat_ns, CLICK_NOTE, velocity)
        for beat, velocity in expected_offsets
    ]
    assert (4 * beat_ns, NOTE_SNARE, 90) in cues


def test_build_cycle_cues_empty_beats_leaves_only_count_in() -> None:
    cues = build_cycle_cues(
        start_ns=0,
        beat_ns=500_000_000,
        bars=2,
        beats_per_bar=4,
        call_slots=[],
        response_start_ns=10_000_000_000,
        count_in_bars=1,
        click=ClickPattern(beats=()),
    )

    assert len(cues) == 4
    assert [note for _, note, _ in cues] == [CLICK_NOTE] * 4
    assert [velocity for _, _, velocity in cues] == [108, 76, 76, 76]


# ---------------------------------------------------------------------------
# CLI click parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("all", (0, 1, 2, 3)),
        ("ALL", (0, 1, 2, 3)),
        ("1,3", (0, 2)),
        ("1 3", (0, 2)),
        ("1-3", (0, 1, 2)),
        ("2-4 1", (0, 1, 2, 3)),
        ("3,1,3", (0, 2)),
        ("4", (3,)),
    ],
)
def test_parse_click_beats_valid(spec: str, expected: tuple[int, ...]) -> None:
    assert _parse_click_beats(spec, 4) == expected


@pytest.mark.parametrize(
    ("spec", "beats_per_bar"),
    [
        ("", 4),
        ("   ", 4),
        ("0", 4),
        ("5", 4),
        ("0-2", 4),
        ("3-1", 4),
        ("1-", 4),
        ("-2", 4),
        ("a", 4),
        ("1,x", 4),
        ("1", 0),
    ],
)
def test_parse_click_beats_invalid(spec: str, beats_per_bar: int) -> None:
    with pytest.raises(ValueError):
        _parse_click_beats(spec, beats_per_bar)


@pytest.mark.parametrize(
    "extra",
    [
        ["--gap-click", "--click-subdivisions", "2", "--click-beats", "1,3"],
        ["--no-gap-click", "--click-subdivisions", "1", "--click-beats", "all"],
        ["--gap-click", "--click-subdivisions", "2", "--click-beats", "1-3"],
    ],
)
def test_cli_drill_with_click_options_persists_session(tmp_path, extra) -> None:
    db = tmp_path / "click-drill.db"
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--cycles",
            "1",
            "--bars",
            "1",
            "--db",
            str(db),
            *extra,
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output
    assert "Session Recap" in result.output

    store = SessionStore(db)
    try:
        sessions = store.list_sessions()
        record = store.get_session(sessions[0].session_id)
    finally:
        store.close()
    assert len(sessions) == 1
    assert sessions[0].mode == "drill"
    assert record is not None
    assert len(record["drill_bars"]) == 1


@pytest.mark.parametrize("spec", ["0", "5", "3-1"])
def test_cli_drill_rejects_bad_click_beats(tmp_path, spec: str) -> None:
    db = tmp_path / "bad-click.db"
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--bars",
            "1",
            "--db",
            str(db),
            "--click-beats",
            spec,
        ],
    )

    assert result.exit_code != 0
    assert "click" in result.output.lower()


# ---------------------------------------------------------------------------
# Ladder math
# ---------------------------------------------------------------------------
def test_next_bpm_steps_clamps_and_stops() -> None:
    assert next_bpm(60.0, 5.0, 240.0) == 65.0
    assert next_bpm(238.0, 5.0, 240.0) == 240.0
    assert next_bpm(240.0, 5.0, 240.0) is None
    assert next_bpm(250.0, 5.0, 240.0) is None

    with pytest.raises(ValueError):
        next_bpm(60.0, 0.0, 240.0)


def test_summarize_ladder_all_clean_reaches_max() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        65.0,
        [(60.0, [clean_bar(0)]), (65.0, [clean_bar(0), clean_bar(1)])],
    )

    assert [rung.bpm for rung in result.rungs] == [60.0, 65.0]
    assert all(rung.clean for rung in result.rungs)
    assert result.rungs[1].accuracy_pct == 100.0
    assert result.max_clean_bpm == 65.0
    assert result.stopped_reason == "max_bpm"


def test_summarize_ladder_first_rung_failure() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        100.0,
        [(60.0, [make_bar(tight=0, good=2)])],
    )

    assert result.rungs[0].clean is False
    assert result.max_clean_bpm is None
    assert result.stopped_reason == "first_rung_failed"


def test_summarize_ladder_failed_rung_keeps_previous_clean_bpm() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        100.0,
        [(60.0, [clean_bar()]), (65.0, [make_bar(tight=2, good=2)])],
    )

    assert result.rungs[-1].clean is False
    assert result.max_clean_bpm == 60.0
    assert result.stopped_reason == "failed_rung"


def test_summarize_ladder_max_clean_bpm_not_necessarily_last() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        100.0,
        [
            (60.0, [clean_bar()]),
            (65.0, [make_bar(tight=0, good=0)]),
            (70.0, [clean_bar()]),
        ],
    )

    assert [rung.clean for rung in result.rungs] == [True, False, True]
    assert result.max_clean_bpm == 70.0
    assert result.stopped_reason == "max_bpm"


def test_summarize_ladder_weights_offsets_by_matched_hits() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        60.0,
        [
            (
                60.0,
                [
                    make_bar(
                        expected=4,
                        tight=3,
                        good=0,
                        matched=3,
                        mean_offset_ms=0.0,
                        jitter_ms=6.0,
                    ),
                    make_bar(
                        expected=4,
                        tight=1,
                        good=0,
                        matched=1,
                        mean_offset_ms=20.0,
                        jitter_ms=14.0,
                    ),
                ],
            )
        ],
    )

    rung = result.rungs[0]
    assert rung.accuracy_pct == 50.0
    assert rung.mean_offset_ms == pytest.approx(5.0)
    assert rung.mean_abs_offset_ms == pytest.approx(5.0)
    assert rung.jitter_ms == pytest.approx(8.0)
    assert rung.clean is False


def test_summarize_ladder_unweighted_fallback_without_matched_hits() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        60.0,
        [
            (
                60.0,
                [
                    make_bar(matched=0, mean_offset_ms=0.0, jitter_ms=6.0),
                    make_bar(matched=0, mean_offset_ms=20.0, jitter_ms=14.0),
                ],
            )
        ],
    )

    rung = result.rungs[0]
    assert rung.mean_offset_ms == pytest.approx(10.0)
    assert rung.mean_abs_offset_ms == pytest.approx(10.0)
    assert rung.jitter_ms == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("bar", "clean"),
    [
        (make_bar(tight=13, good=2), True),  # 93.75%
        (make_bar(tight=14, good=0), False),  # 87.5% is below the default 90
        (make_bar(tight=14, good=1), True),  # 93.75%
        (make_bar(tight=13, good=1), False),  # 87.5%
        (make_bar(tight=14, good=2, mean_offset_ms=25.0), True),
        (make_bar(tight=14, good=2, mean_offset_ms=-25.1), False),
        (make_bar(tight=14, good=2, jitter_ms=25.0), True),
        (make_bar(tight=14, good=2, jitter_ms=25.1), False),
    ],
)
def test_summarize_ladder_clean_thresholds(bar: DrillBarResult, clean: bool) -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        60.0,
        [(60.0, [bar])],
        clean_accuracy=90.0,
        max_abs_offset_ms=25.0,
        max_jitter_ms=25.0,
    )

    assert result.rungs[0].clean is clean


def test_summarize_ladder_no_bars_rung_is_not_clean() -> None:
    result = summarize_ladder(
        "paradiddle",
        60.0,
        5.0,
        100.0,
        [(60.0, [])],
    )

    rung = result.rungs[0]
    assert rung.bars == ()
    assert rung.accuracy_pct == 0.0
    assert rung.mean_offset_ms is None
    assert rung.mean_abs_offset_ms is None
    assert rung.jitter_ms is None
    assert rung.clean is False
    assert result.max_clean_bpm is None
    assert result.stopped_reason == "first_rung_failed"


# ---------------------------------------------------------------------------
# Ladder rendering
# ---------------------------------------------------------------------------
def test_render_ladder_report_shows_bpm_and_clean_state() -> None:
    result = summarize_ladder(
        "paradiddle",
        80.0,
        20.0,
        160.0,
        [(80.0, [clean_bar()]), (100.0, [make_bar(tight=1, good=1)])],
    )

    output = render_plain(render_ladder_report(result))

    assert "Tempo Ladder" in output
    assert "paradiddle" in output
    assert "Max clean BPM" in output
    assert "80 BPM" in output
    assert "Rungs" in output
    assert "✓" in output
    assert "✗" in output


def test_render_ladder_report_empty_state() -> None:
    result = summarize_ladder("paradiddle", 60.0, 5.0, 100.0, [])

    output = render_plain(render_ladder_report(result))

    assert "No rungs were completed." in output
    assert "none" in output


# ---------------------------------------------------------------------------
# CLI ladder
# ---------------------------------------------------------------------------
def test_cli_ladder_mock_reaches_max_clean_bpm() -> None:
    result = runner.invoke(
        cli_app,
        [
            "ladder",
            "--mock",
            "--start-bpm",
            "80",
            "--step",
            "20",
            "--max-bpm",
            "160",
            "--bars",
            "1",
            "--mock-jitter-ms",
            "8",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Tempo Ladder" in result.output
    assert "Max clean BPM" in result.output
    assert "reached max BPM" in result.output
    assert "160 BPM" in result.output


def test_cli_ladder_max_rungs_safety_limit() -> None:
    result = runner.invoke(
        cli_app,
        [
            "ladder",
            "--mock",
            "--start-bpm",
            "80",
            "--step",
            "20",
            "--max-bpm",
            "200",
            "--max-rungs",
            "2",
            "--bars",
            "1",
            "--mock-jitter-ms",
            "0",
            "--no-play-along",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "stopped at rung limit" in result.output
    assert "Max clean BPM" in result.output


def test_cli_ladder_high_jitter_fails_early() -> None:
    result = runner.invoke(
        cli_app,
        [
            "ladder",
            "--mock",
            "--start-bpm",
            "80",
            "--step",
            "20",
            "--max-bpm",
            "160",
            "--bars",
            "1",
            "--mock-jitter-ms",
            "40",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "first rung failed" in result.output
    assert "none" in result.output


def test_cli_ladder_rejects_max_below_start() -> None:
    result = runner.invoke(
        cli_app,
        ["ladder", "--mock", "--start-bpm", "100", "--max-bpm", "80"],
    )

    assert result.exit_code != 0
    assert "max-bpm" in result.output
    assert "start-bpm" in result.output


def test_cli_ladder_rejects_unknown_pattern() -> None:
    result = runner.invoke(cli_app, ["ladder", "--mock", "--pattern", "nope"])

    assert result.exit_code != 0
    assert "unknown pattern" in result.output
    assert "paradiddle" in result.output
