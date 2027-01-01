"""Tests for the drill report, personal bests and their CLI/rendering surfaces."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console
from rich.console import Group
from typer.testing import CliRunner

from drum_bench.analysis.records import build_records
from drum_bench.analysis.report import (
    ERROR_WINDOW_MS,
    build_drill_report,
    detect_recurring_errors,
)
from drum_bench.cli import app as cli_app
from drum_bench.db import SessionStore
from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_GOOD,
    TIMING_LOOSE,
    TIMING_MISS,
    TIMING_TIGHT,
    DrillBarResult,
    DrillHitRecord,
    SessionSummary,
)
from drum_bench.ui.render import render_drill_report, render_records_report

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def render_plain(renderable: object) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text(clear=False)


def make_summary(
    session_id: str = "session-1",
    *,
    mode: str = "drill",
    started_at: str = "2026-01-01T10:00:00+00:00",
    duration_s: float = 120.0,
) -> SessionSummary:
    started = datetime.fromisoformat(started_at)
    return SessionSummary(
        session_id=session_id,
        mode=mode,
        profile="roland_default",
        started_at=started.isoformat(),
        ended_at=(started + timedelta(seconds=duration_s)).isoformat(),
        duration_s=duration_s,
        total_hits=64,
        bpm_start=100.0,
        bpm_peak=120.0,
        mean_jitter_ms=8.0,
        ghost_ratio=0.1,
        hand_balance=0.95,
    )


def make_literal_summary(session_id: str, started_at: str) -> SessionSummary:
    """Build a summary without parsing ``started_at`` (for malformed-data tests)."""

    return SessionSummary(
        session_id=session_id,
        mode="drill",
        profile="roland_default",
        started_at=started_at,
        ended_at=started_at,
        duration_s=60.0,
        total_hits=0,
    )


def make_bar(
    bar_index: int = 0,
    *,
    pattern_name: str = "single_stroke",
    bpm: float = 100.0,
    expected: int = 16,
    matched: int = 16,
    tight: int = 12,
    good: int = 4,
    miss: int = 0,
    extra: int = 0,
    accuracy: float = 100.0,
    mean_offset: float = 0.0,
    jitter: float = 5.0,
) -> DrillBarResult:
    return DrillBarResult(
        bar_index=bar_index,
        pattern_name=pattern_name,
        bpm=bpm,
        level=1,
        expected_count=expected,
        matched_count=matched,
        tight_count=tight,
        good_count=good,
        miss_count=miss,
        extra_count=extra,
        accuracy_pct=accuracy,
        mean_offset_ms=mean_offset,
        jitter_ms=jitter,
        rmse_ms=jitter,
        hand_balance_ratio=0.5,
        left_offset_ms=0.0,
        right_offset_ms=0.0,
    )


def make_hit(
    slot_index: int = 0,
    *,
    bar_index: int = 0,
    session_id: str = "session-1",
    sticking: str = "R",
    target_pad: str = "snare_head",
    target_group: str = "snare",
    pad: str | None = "snare_head",
    delta_ms: float | None = 0.0,
    classification: str = TIMING_GOOD,
    velocity: int | None = 100,
) -> DrillHitRecord:
    return DrillHitRecord(
        session_id=session_id,
        bar_index=bar_index,
        slot_index=slot_index,
        pattern_name="single_stroke",
        expected_sticking=sticking,
        target_pad=target_pad,
        target_group=target_group,
        pad=pad,
        delta_ms=delta_ms,
        velocity=velocity,
        classification=classification,
    )


def make_bars(
    *accuracies: float,
    pattern_name: str = "single_stroke",
    bpm: float = 100.0,
) -> list[DrillBarResult]:
    return [
        make_bar(
            index,
            pattern_name=pattern_name,
            bpm=bpm,
            accuracy=accuracy,
            matched=16 if accuracy >= 90 else 8,
        )
        for index, accuracy in enumerate(accuracies)
    ]


def histories(
    session_id: str, *accuracies: float, pattern_name: str = "single_stroke", bpm: float = 100.0
) -> tuple[SessionSummary, list[DrillBarResult]]:
    return make_summary(session_id), make_bars(
        *accuracies, pattern_name=pattern_name, bpm=bpm
    )


# ---------------------------------------------------------------------------
# Report: aggregation
# ---------------------------------------------------------------------------
def test_empty_report_is_zeroed_and_does_not_raise() -> None:
    report = build_drill_report("empty", [], [])

    assert report.session_id == "empty"
    assert report.bars == ()
    assert report.hits == ()
    assert report.pad_errors == ()
    assert report.recurring == ()
    assert report.overall_accuracy_pct == 0.0
    assert report.expected_count == 0
    assert report.matched_count == 0
    assert report.tight_count == 0
    assert report.good_count == 0
    assert report.miss_count == 0
    assert report.extra_count == 0
    assert report.mean_offset_ms is None
    assert report.jitter_ms is None
    assert report.early_count == 0
    assert report.late_count == 0
    assert report.best_bar is None
    assert report.worst_bar is None


def test_all_clean_report_sums_counts_and_accuracy() -> None:
    bars = [
        make_bar(0, expected=16, matched=16, tight=12, good=4, accuracy=100.0),
        make_bar(1, expected=16, matched=16, tight=10, good=4, accuracy=87.5),
    ]
    hits = [make_hit(index, delta_ms=1.0) for index in range(8)]

    report = build_drill_report("clean", bars, hits)

    assert report.overall_accuracy_pct == pytest.approx(93.75)
    assert report.expected_count == 32
    assert report.matched_count == 32
    assert report.tight_count == 22
    assert report.good_count == 8
    assert report.miss_count == 0
    assert report.extra_count == 0
    assert report.best_bar is not None and report.best_bar.bar_index == 0
    assert report.worst_bar is not None and report.worst_bar.bar_index == 1


def test_overall_accuracy_is_clamped() -> None:
    bars = [make_bar(0, expected=4, tight=8, good=8, accuracy=100.0)]
    report = build_drill_report("clamped", bars, [])
    assert report.overall_accuracy_pct == 100.0


def test_mean_jitter_and_early_late_math() -> None:
    hits = [
        make_hit(0, delta_ms=10.0),
        make_hit(1, delta_ms=-10.0),
        make_hit(2, delta_ms=20.0),
        make_hit(3, delta_ms=-20.0),
        make_hit(4, pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(5, delta_ms=100.0, classification=TIMING_EXTRA),
    ]

    report = build_drill_report("math", [], hits)

    assert report.mean_offset_ms == pytest.approx(0.0)
    assert report.jitter_ms == pytest.approx(15.811388, rel=1e-5)
    assert report.early_count == 1
    assert report.late_count == 1


def test_early_late_threshold_edges() -> None:
    hits = [
        make_hit(0, delta_ms=ERROR_WINDOW_MS),
        make_hit(1, delta_ms=-ERROR_WINDOW_MS),
        make_hit(2, delta_ms=ERROR_WINDOW_MS + 0.1),
        make_hit(3, delta_ms=-ERROR_WINDOW_MS - 0.1),
    ]

    report = build_drill_report("edges", [], hits)

    assert report.early_count == 1
    assert report.late_count == 1


def test_best_and_worst_bar_tie_break_by_bar_index() -> None:
    bars = [
        make_bar(0, accuracy=90.0),
        make_bar(1, accuracy=90.0),
        make_bar(2, accuracy=60.0),
        make_bar(3, accuracy=60.0),
    ]

    report = build_drill_report("ties", bars, [])

    assert report.best_bar is not None and report.best_bar.bar_index == 0
    assert report.worst_bar is not None and report.worst_bar.bar_index == 2


# ---------------------------------------------------------------------------
# Report: per-pad summaries and bias labels
# ---------------------------------------------------------------------------
def test_pad_bias_labels() -> None:
    late = build_drill_report(
        "late", [], [make_hit(index, delta_ms=20.0) for index in range(4)]
    ).pad_errors[0]
    early = build_drill_report(
        "early", [], [make_hit(index, delta_ms=-20.0) for index in range(4)]
    ).pad_errors[0]
    centred = build_drill_report(
        "centred", [], [make_hit(index, delta_ms=2.0) for index in range(4)]
    ).pad_errors[0]
    unknown = build_drill_report(
        "unknown", [], [make_hit(index, delta_ms=2.0) for index in range(3)]
    ).pad_errors[0]

    assert late.bias == "late"
    assert early.bias == "early"
    assert centred.bias == "centred"
    assert unknown.bias == "unknown"


def test_pad_summary_counts_and_first_group() -> None:
    hits = [
        make_hit(0, target_group="snare", delta_ms=10.0),
        make_hit(1, target_group="snare", delta_ms=-10.0),
        make_hit(2, target_group="other", delta_ms=30.0),
        make_hit(3, target_group="other", pad=None, delta_ms=None, classification=TIMING_MISS),
    ]

    report = build_drill_report("pads", [], hits)
    pad = report.pad_errors[0]

    assert pad.pad == "snare_head"
    assert pad.group == "snare"
    assert pad.expected == 4
    assert pad.matched == 3
    assert pad.miss == 1
    assert pad.mean_delta_ms == pytest.approx(10.0)
    assert pad.mean_abs_delta_ms == pytest.approx((10 + 10 + 30) / 3)
    # Three matched hits is below the four-hit threshold for a bias label.
    assert pad.bias == "unknown"


def test_pad_errors_sorted_by_miss_rate_then_expected_then_name() -> None:
    hits = [
        make_hit(0, target_pad="alpha", delta_ms=0.0),
        make_hit(1, target_pad="alpha", pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(2, target_pad="gamma", delta_ms=0.0),
        make_hit(3, target_pad="gamma", delta_ms=0.0),
        make_hit(4, target_pad="gamma", pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(5, target_pad="gamma", pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(6, target_pad="beta", delta_ms=0.0),
        make_hit(7, target_pad="beta", delta_ms=0.0),
        make_hit(8, target_pad="beta", delta_ms=0.0),
        make_hit(9, target_pad="beta", pad=None, delta_ms=None, classification=TIMING_MISS),
    ]

    pads = [item.pad for item in build_drill_report("sort", [], hits).pad_errors]

    # gamma 2/4 = 50% with 4 expected, alpha 1/2 = 50% with 2 expected, then beta.
    assert pads == ["gamma", "alpha", "beta"]


def test_pad_errors_tie_break_by_name() -> None:
    hits = [
        make_hit(0, target_pad="zzz", delta_ms=0.0),
        make_hit(1, target_pad="zzz", pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(2, target_pad="aaa", delta_ms=0.0),
        make_hit(3, target_pad="aaa", pad=None, delta_ms=None, classification=TIMING_MISS),
    ]

    pads = [item.pad for item in build_drill_report("names", [], hits).pad_errors]

    assert pads == ["aaa", "zzz"]


# ---------------------------------------------------------------------------
# Report: recurring errors
# ---------------------------------------------------------------------------
def test_late_pad_detection_and_severity() -> None:
    hits = [make_hit(index, delta_ms=20.0) for index in range(4)]

    errors = detect_recurring_errors([], hits)

    late = [error for error in errors if error.kind == "late_pad"]
    assert len(late) == 1
    assert late[0].label == "snare_head late"
    assert late[0].count == 4
    assert late[0].severity == pytest.approx(20.0 / 30.0 * 4.0 / 8.0)
    assert "snare_head" in late[0].detail
    assert "+20.0 ms" in late[0].detail
    assert "4 matched" in late[0].detail


def test_early_pad_detection() -> None:
    hits = [make_hit(index, delta_ms=-13.0) for index in range(8)]

    errors = detect_recurring_errors([], hits)

    early = [error for error in errors if error.kind == "early_pad"]
    assert len(early) == 1
    assert early[0].label == "snare_head early"
    assert early[0].severity == pytest.approx(13.0 / 30.0)


def test_late_pad_requires_evidence_and_threshold() -> None:
    too_few = [make_hit(index, delta_ms=40.0) for index in range(3)]
    too_early = [make_hit(index, delta_ms=11.9) for index in range(8)]

    assert not [
        error
        for error in detect_recurring_errors([], too_few)
        if error.kind == "late_pad"
    ]
    assert not [
        error
        for error in detect_recurring_errors([], too_early)
        if error.kind == "late_pad"
    ]


def test_missed_pad_detection() -> None:
    hits = [
        make_hit(0, delta_ms=0.0),
        make_hit(1, pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(2, pad=None, delta_ms=None, classification=TIMING_MISS),
        make_hit(3, pad=None, delta_ms=None, classification=TIMING_MISS),
    ]

    errors = detect_recurring_errors([], hits)

    missed = [error for error in errors if error.kind == "missed_pad"]
    assert len(missed) == 1
    assert missed[0].label == "snare_head missed"
    assert missed[0].severity == pytest.approx(0.75)
    assert "3 of 4" in missed[0].detail


def test_missed_pad_threshold_edges() -> None:
    at_threshold = [
        make_hit(index, delta_ms=0.0) for index in range(3)
    ] + [make_hit(3, pad=None, delta_ms=None, classification=TIMING_MISS)]
    below_rate = [
        make_hit(index, delta_ms=0.0) for index in range(4)
    ] + [make_hit(4, pad=None, delta_ms=None, classification=TIMING_MISS)]

    assert [
        error
        for error in detect_recurring_errors([], at_threshold)
        if error.kind == "missed_pad"
    ]
    assert not [
        error
        for error in detect_recurring_errors([], below_rate)
        if error.kind == "missed_pad"
    ]


def test_weak_bar_repeated_across_cycles() -> None:
    bars = [
        make_bar(0, accuracy=50.0),
        make_bar(0, accuracy=60.0),
        make_bar(1, accuracy=95.0),
    ]

    errors = detect_recurring_errors(bars, [])

    weak = [error for error in errors if error.kind == "weak_bar"]
    assert len(weak) == 1
    assert weak[0].label == "bar 1 weak"
    assert weak[0].count == 2
    assert weak[0].severity == pytest.approx(0.45)
    assert "bar 1 averages 55.0% across 2 cycles" in weak[0].detail


def test_weak_bar_respects_min_evidence() -> None:
    bars = [make_bar(0, accuracy=40.0), make_bar(0, accuracy=40.0)]

    assert not detect_recurring_errors(bars, [], min_evidence=3)


def test_weak_bar_single_pass_fallback() -> None:
    weak = [
        error
        for error in detect_recurring_errors([make_bar(0, accuracy=40.0)], [])
        if error.kind == "weak_bar"
    ]
    fine = [
        error
        for error in detect_recurring_errors([make_bar(0, accuracy=60.0)], [])
        if error.kind == "weak_bar"
    ]

    assert len(weak) == 1
    assert weak[0].count == 1
    assert weak[0].severity == pytest.approx(0.6)
    assert fine == []


def test_hand_bias_detects_the_later_hand() -> None:
    right_late = [make_hit(index, sticking="R", delta_ms=20.0) for index in range(4)]
    right_late += [make_hit(index, sticking="L", delta_ms=0.0) for index in range(4)]
    left_late = [make_hit(index, sticking="R", delta_ms=0.0) for index in range(4)]
    left_late += [make_hit(index, sticking="L", delta_ms=20.0) for index in range(4)]

    right_errors = [
        error
        for error in detect_recurring_errors([], right_late)
        if error.kind == "hand_bias"
    ]
    left_errors = [
        error
        for error in detect_recurring_errors([], left_late)
        if error.kind == "hand_bias"
    ]

    assert len(right_errors) == 1
    assert right_errors[0].label == "right hand late"
    assert right_errors[0].severity == pytest.approx(20.0 / 30.0)
    assert len(left_errors) == 1
    assert left_errors[0].label == "left hand late"


def test_hand_bias_thresholds() -> None:
    small_diff = [make_hit(index, sticking="R", delta_ms=9.9) for index in range(4)]
    small_diff += [make_hit(index, sticking="L", delta_ms=0.0) for index in range(4)]
    too_few = [make_hit(index, sticking="R", delta_ms=40.0) for index in range(3)]
    too_few += [make_hit(index, sticking="L", delta_ms=0.0) for index in range(4)]

    assert not [
        error
        for error in detect_recurring_errors([], small_diff)
        if error.kind == "hand_bias"
    ]
    assert not [
        error
        for error in detect_recurring_errors([], too_few)
        if error.kind == "hand_bias"
    ]


def test_weak_hand_detection() -> None:
    hits = [
        make_hit(index, sticking="L", classification=TIMING_TIGHT)
        for index in range(2)
    ]
    hits += [
        make_hit(index, sticking="L", classification=TIMING_LOOSE, delta_ms=40.0)
        for index in range(2, 8)
    ]
    hits += [
        make_hit(index, sticking="R", classification=TIMING_TIGHT)
        for index in range(6)
    ]
    hits += [
        make_hit(index, sticking="R", classification=TIMING_LOOSE, delta_ms=40.0)
        for index in range(6, 8)
    ]

    errors = [
        error
        for error in detect_recurring_errors([], hits)
        if error.kind == "weak_hand"
    ]

    assert len(errors) == 1
    assert errors[0].label == "left hand weak"
    assert errors[0].count == 8
    assert errors[0].severity == pytest.approx(0.5)
    assert "left hand 25.0%" in errors[0].detail
    assert "right hand 75.0%" in errors[0].detail


def test_weak_hand_thresholds() -> None:
    low_evidence = [
        make_hit(index, sticking="L", classification=TIMING_LOOSE)
        for index in range(7)
    ]
    low_evidence += [
        make_hit(index, sticking="R", classification=TIMING_TIGHT)
        for index in range(8)
    ]
    small_diff = [
        make_hit(index, sticking="L", classification=TIMING_TIGHT)
        for index in range(4)
    ]
    small_diff += [
        make_hit(index, sticking="L", classification=TIMING_LOOSE)
        for index in range(4, 8)
    ]
    small_diff += [
        make_hit(index, sticking="R", classification=TIMING_TIGHT)
        for index in range(5)
    ]
    small_diff += [
        make_hit(index, sticking="R", classification=TIMING_LOOSE)
        for index in range(5, 8)
    ]

    assert not [
        error
        for error in detect_recurring_errors([], low_evidence)
        if error.kind == "weak_hand"
    ]
    assert not [
        error
        for error in detect_recurring_errors([], small_diff)
        if error.kind == "weak_hand"
    ]


def test_recurring_errors_sorted_by_severity_then_kind_then_label() -> None:
    bars = [
        make_bar(0, accuracy=40.0),
        make_bar(0, accuracy=40.0),
        make_bar(1, accuracy=60.0),
        make_bar(1, accuracy=60.0),
    ]
    hits = [make_hit(index, delta_ms=30.0) for index in range(8)]
    hits += [
        make_hit(index, sticking="L", classification=TIMING_LOOSE)
        for index in range(8)
    ]

    errors = detect_recurring_errors(bars, hits)
    keys = [(-error.severity, error.kind, error.label) for error in errors]

    assert keys == sorted(keys)
    assert {error.kind for error in errors} >= {"late_pad", "weak_bar", "weak_hand"}


def test_recurring_errors_empty_inputs() -> None:
    assert detect_recurring_errors([], []) == ()


# ---------------------------------------------------------------------------
# Storage: drill hit loading
# ---------------------------------------------------------------------------
def test_load_drill_hits_round_trip_and_ordering(tmp_path) -> None:
    store = SessionStore(tmp_path / "hits.db")
    try:
        summary = make_summary("hits-session")
        hits = [
            make_hit(2, bar_index=1, delta_ms=8.0, velocity=101, session_id="hits-session"),
            make_hit(0, bar_index=0, delta_ms=-4.0, velocity=90, session_id="hits-session"),
            make_hit(
                1,
                bar_index=0,
                pad=None,
                delta_ms=None,
                velocity=None,
                classification=TIMING_MISS,
                session_id="hits-session",
            ),
            make_hit(
                2,
                bar_index=0,
                sticking="L",
                target_pad="snare_head",
                delta_ms=30.0,
                classification=TIMING_LOOSE,
                session_id="hits-session",
            ),
        ]
        store.save_session(summary, drill_hits=hits)

        loaded = store.load_drill_hits("hits-session")

        assert [(hit.bar_index, hit.slot_index) for hit in loaded] == [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 2),
        ]
        assert loaded[1].pad is None
        assert loaded[1].classification == TIMING_MISS
        assert loaded[2].expected_sticking == "L"
        assert loaded[2].delta_ms == pytest.approx(30.0)
        assert set(loaded) == set(hits)

        samples = store.load_sticking_samples()
        assert [(hit.bar_index, hit.slot_index) for hit in samples] == [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 2),
        ]
        assert set(samples) == set(hits)
    finally:
        store.close()


def test_load_drill_hits_missing_session_returns_empty(tmp_path) -> None:
    store = SessionStore(tmp_path / "empty-hits.db")
    try:
        assert store.load_drill_hits("nope") == []
        assert store.load_sticking_samples() == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Records: clean streaks and bests
# ---------------------------------------------------------------------------
def test_clean_streak_longest_and_current() -> None:
    sessions = [
        histories("s1", 95.0, 50.0, 95.0),
        histories("s2", 95.0, 95.0),
        histories("s3", 50.0, 50.0),
    ]

    report = build_records(sessions)

    assert report.longest_clean_streak.bars == 3
    assert report.longest_clean_streak.session_id == "s2"
    assert report.current_clean_streak.bars == 0
    assert report.current_clean_streak.session_id is None


def test_current_clean_streak_trailing_run() -> None:
    sessions = [
        histories("s1", 95.0, 50.0),
        histories("s2", 95.0, 95.0),
    ]

    report = build_records(sessions)

    assert report.longest_clean_streak.bars == 2
    assert report.current_clean_streak.bars == 2
    assert report.current_clean_streak.session_id == "s2"


def test_clean_streak_empty_and_all_clean() -> None:
    empty = build_records([])
    assert empty.longest_clean_streak.bars == 0
    assert empty.current_clean_streak.bars == 0

    all_clean = build_records([histories("s1", 95.0, 96.0, 97.0)])
    assert all_clean.longest_clean_streak.bars == 3
    assert all_clean.current_clean_streak.bars == 3
    assert all_clean.current_clean_streak.session_id == "s1"


def test_clean_accuracy_threshold_is_configurable() -> None:
    sessions = [histories("s1", 94.0, 95.0)]

    report = build_records(sessions, clean_accuracy=95.0)

    assert report.longest_clean_streak.bars == 1
    assert report.highest_clean_bpm is not None
    assert report.highest_clean_bpm.value == pytest.approx(100.0)


def test_best_session_accuracy_tie_breaks_later_session() -> None:
    sessions = [
        histories("earlier", 90.0, 100.0),
        histories("later", 95.0, 95.0),
    ]

    report = build_records(sessions)

    assert report.best_session_accuracy is not None
    assert report.best_session_accuracy.value == pytest.approx(95.0)
    assert report.best_session_accuracy.session_id == "later"


def test_best_session_accuracy_ignores_sessions_without_bars() -> None:
    sessions = [
        histories("drill", 80.0, 82.0),
        (make_summary("monitor", mode="monitor"), []),
    ]

    report = build_records(sessions)

    assert report.best_session_accuracy is not None
    assert report.best_session_accuracy.session_id == "drill"
    assert report.best_session_accuracy.value == pytest.approx(81.0)
    assert report.session_count == 2
    assert report.drill_session_count == 1


def test_highest_clean_bpm_tie_breaks_accuracy_then_session() -> None:
    first = make_bars(90.0, bpm=120.0)
    second = make_bars(95.0, bpm=120.0)
    later = make_bars(95.0, bpm=120.0)
    sessions = [
        (make_summary("s1"), first + second),
        (make_summary("s2"), later),
    ]

    report = build_records(sessions)

    assert report.highest_clean_bpm is not None
    assert report.highest_clean_bpm.value == pytest.approx(120.0)
    assert report.highest_clean_bpm.session_id == "s2"
    assert "95.0%" in report.highest_clean_bpm.detail


def test_highest_clean_bpm_ignores_unclean_and_keeps_max() -> None:
    sessions = [
        (
            make_summary("s1"),
            make_bars(95.0, bpm=110.0) + make_bars(89.0, bpm=200.0),
        )
    ]

    report = build_records(sessions)

    assert report.highest_clean_bpm is not None
    assert report.highest_clean_bpm.value == pytest.approx(110.0)


def test_per_pattern_best_bpm_sorted_and_clean_only() -> None:
    sessions = [
        (
            make_summary("s1"),
            make_bars(95.0, pattern_name="rock", bpm=100.0)
            + make_bars(92.0, pattern_name="rock", bpm=110.0)
            + make_bars(95.0, pattern_name="funk", bpm=90.0)
            + make_bars(99.0, pattern_name="funk", bpm=80.0)
            + make_bars(50.0, pattern_name="funk", bpm=200.0),
        )
    ]

    report = build_records(sessions)

    assert report.per_pattern_best_bpm == (("funk", 90.0), ("rock", 110.0))


# ---------------------------------------------------------------------------
# Records: practice-day streaks
# ---------------------------------------------------------------------------
def test_practice_day_streaks_consecutive_and_gap() -> None:
    sessions = [
        (make_summary("d1", started_at="2026-01-01T10:00:00+00:00"), []),
        (make_summary("d2", started_at="2026-01-02T23:00:00+00:00"), []),
        (make_summary("d3", started_at="2026-01-03T01:00:00+00:00"), []),
        (make_summary("d4", started_at="2026-01-05T12:00:00+00:00"), []),
        (make_summary("d5", started_at="2026-01-06T12:00:00+00:00"), []),
    ]

    report = build_records(sessions)

    assert report.longest_practice_day_streak.days == 3
    assert report.longest_practice_day_streak.start_date == "2026-01-01"
    assert report.longest_practice_day_streak.end_date == "2026-01-03"
    assert report.current_practice_day_streak.days == 2
    assert report.current_practice_day_streak.start_date == "2026-01-05"
    assert report.current_practice_day_streak.end_date == "2026-01-06"


def test_practice_day_streak_same_day_and_z_suffix() -> None:
    sessions = [
        (make_summary("a", started_at="2026-02-01T08:00:00Z"), []),
        (make_summary("b", started_at="2026-02-01T20:00:00Z"), []),
    ]

    report = build_records(sessions)

    assert report.longest_practice_day_streak.days == 1
    assert report.current_practice_day_streak.days == 1
    assert report.current_practice_day_streak.start_date == "2026-02-01"


def test_practice_day_streak_uses_utc_for_aware_timestamps() -> None:
    sessions = [
        (make_summary("a", started_at="2026-01-02T10:00:00+00:00"), []),
        (make_summary("b", started_at="2026-01-02T23:30:00-05:00"), []),
    ]

    report = build_records(sessions)

    # 23:30 at -05:00 is 04:30 UTC on the following day.
    assert report.longest_practice_day_streak.days == 2
    assert report.longest_practice_day_streak.end_date == "2026-01-03"


def test_practice_day_streak_skips_unparseable_timestamps() -> None:
    sessions = [
        (make_summary("a", started_at="2026-03-01T10:00:00+00:00"), []),
        (make_literal_summary("broken", "not-a-date"), []),
        (make_summary("b", started_at="2026-03-02T10:00:00+00:00"), []),
    ]

    report = build_records(sessions)

    assert report.longest_practice_day_streak.days == 2
    assert report.current_practice_day_streak.days == 2
    assert report.session_count == 3


def test_practice_day_streak_empty() -> None:
    report = build_records([])
    assert report.longest_practice_day_streak.days == 0
    assert report.longest_practice_day_streak.start_date is None
    assert report.current_practice_day_streak.days == 0


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def test_render_drill_report_contains_all_sections() -> None:
    bars = [
        make_bar(0, expected=16, matched=16, tight=12, good=4, accuracy=100.0),
        make_bar(1, expected=16, matched=12, tight=6, good=4, miss=4, accuracy=62.5),
    ]
    hits = [make_hit(index, delta_ms=20.0) for index in range(8)]

    report = build_drill_report("render-drill", bars, hits)
    plain = render_plain(render_drill_report(report, make_summary("render-drill")))

    assert "Drill Report" in plain
    assert "render-drill" in plain
    assert "single_stroke" in plain
    assert "Overall accuracy" in plain
    assert "Per-Bar Errors" in plain
    assert "Per-Pad Errors" in plain
    assert "Recurring Errors" in plain
    assert "snare_head late" in plain
    assert "Mean |Δ|" in plain
    assert "100.0%" in plain
    assert "+20.0 ms" in plain


def test_render_drill_report_empty_state() -> None:
    report = build_drill_report("empty", [], [])
    plain = render_plain(render_drill_report(report, make_summary("empty")))

    assert isinstance(render_drill_report(report, make_summary("empty")), Group)
    assert "No drill bars were recorded for this session." in plain


def test_render_records_report_rows_and_footer() -> None:
    sessions = [
        histories("s1", 95.0, 80.0),
        histories("s2", 95.0, 95.0),
    ]
    report = build_records(sessions)

    plain = render_plain(render_records_report(report, window_label="all time"))

    assert isinstance(render_records_report(report), Group)
    assert "Personal Bests" in plain
    assert "Best session accuracy" in plain
    assert "Highest clean BPM" in plain
    assert "Longest clean-bar streak" in plain
    assert "Current clean-bar streak" in plain
    assert "Longest practice-day streak" in plain
    assert "Current practice-day streak" in plain
    assert "Best Clean BPM by Pattern" in plain
    assert "2 sessions · 2 drill sessions · window: all time" in plain


def test_render_records_report_empty_state() -> None:
    report = build_records([])
    plain = render_plain(render_records_report(report))

    assert "no personal bests recorded yet" in plain
    assert "0 sessions · 0 drill sessions · window: all time" in plain


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def seed_drill_session(
    db_path,
    session_id: str,
    *,
    started_at: datetime | None = None,
    pattern_name: str = "single_stroke",
    bpm: float = 100.0,
    accuracy: float = 95.0,
    hits: list[DrillHitRecord] | None = None,
) -> None:
    started = started_at or datetime.now(timezone.utc) - timedelta(minutes=5)
    summary = make_summary(
        session_id,
        started_at=started.isoformat(),
    )
    bar = make_bar(
        0,
        pattern_name=pattern_name,
        bpm=bpm,
        expected=16,
        matched=16,
        tight=12,
        good=4,
        accuracy=accuracy,
    )
    store = SessionStore(db_path)
    try:
        store.save_session(summary, drill_bars=[bar], drill_hits=hits or [])
    finally:
        store.close()


def seed_monitor_session(db_path, session_id: str = "monitor-only") -> None:
    summary = make_summary(session_id, mode="monitor")
    store = SessionStore(db_path)
    try:
        store.save_session(summary)
    finally:
        store.close()


def test_cli_report_renders_drill_session(tmp_path) -> None:
    db = tmp_path / "report.db"
    hits = [
        make_hit(index, session_id="drill-report", delta_ms=20.0)
        for index in range(4)
    ]
    seed_drill_session(db, "drill-report", hits=hits)

    result = runner.invoke(
        cli_app, ["report", "--session", "drill-report", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "Drill Report" in result.output
    assert "Per-Bar Errors" in result.output
    assert "Per-Pad Errors" in result.output
    assert "Recurring Errors" in result.output
    assert "snare_head" in result.output


def test_cli_report_defaults_to_latest_session(tmp_path) -> None:
    db = tmp_path / "latest.db"
    seed_drill_session(db, "older", started_at=datetime.now(timezone.utc) - timedelta(hours=2))
    seed_drill_session(db, "newest", started_at=datetime.now(timezone.utc) - timedelta(minutes=1))

    result = runner.invoke(cli_app, ["report", "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "newest" in result.output


def test_cli_report_monitor_only_session(tmp_path) -> None:
    db = tmp_path / "monitor.db"
    seed_monitor_session(db)

    result = runner.invoke(
        cli_app, ["report", "--session", "monitor-only", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "session has no drill data" in result.output.lower()


def test_cli_bests_empty_database(tmp_path) -> None:
    db = tmp_path / "empty.db"

    result = runner.invoke(cli_app, ["bests", "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "no sessions recorded yet" in result.output.lower()


def test_cli_bests_renders_records(tmp_path) -> None:
    db = tmp_path / "bests.db"
    seed_drill_session(
        db,
        "best-session",
        pattern_name="rock",
        bpm=110.0,
        accuracy=95.0,
    )

    result = runner.invoke(cli_app, ["bests", "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "Personal Bests" in result.output
    assert "Best session accuracy" in result.output
    assert "Highest clean BPM" in result.output
    assert "Best Clean BPM by Pattern" in result.output
    assert "rock" in result.output
    assert "all time" in result.output


def test_cli_bests_window_label(tmp_path) -> None:
    db = tmp_path / "window.db"
    seed_drill_session(db, "recent")

    result = runner.invoke(cli_app, ["bests", "--last", "7d", "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "last 7d" in result.output


def test_cli_bests_rejects_bad_window(tmp_path) -> None:
    db = tmp_path / "bad-window.db"
    seed_drill_session(db, "recent")

    result = runner.invoke(cli_app, ["bests", "--last", "soon", "--db", str(db)])

    assert result.exit_code != 0
    assert "invalid duration spec" in result.output
