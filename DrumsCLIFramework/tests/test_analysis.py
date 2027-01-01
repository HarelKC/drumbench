"""Deterministic tests for the pure analytics engine (timing/dynamics/fatigue)."""

from __future__ import annotations

import math

import pytest

from drum_bench.analysis import (
    DynamicsTracker,
    FatigueTracker,
    align_hits_to_grid,
    compute_dynamic_metrics,
    compute_iois_ms,
    compute_pad_stats,
    compute_sticking_hand_balance,
    detect_alternating_runs,
    estimate_bpm,
    percentile,
    score_bar,
)
from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_GOOD,
    TIMING_LOOSE,
    TIMING_MISS,
    TIMING_TIGHT,
    GridSlot,
    HitEvent,
    PatternStep,
)

SNARE_NOTE = 38
KICK_NOTE = 36
HIHAT_NOTE = 42


def make_hit(
    t_ms: float,
    *,
    velocity: int = 100,
    group: str = "snare",
    pad: str | None = None,
    note: int = SNARE_NOTE,
    zone: str = "head",
) -> HitEvent:
    """Build a HitEvent at *t_ms* milliseconds."""
    return HitEvent(
        timestamp_ns=int(round(t_ms * 1_000_000)),
        session_time_s=t_ms / 1000.0,
        note=note,
        velocity=velocity,
        pad=pad or f"{group}_head",
        group=group,
        zone=zone,
    )


def make_step(
    *,
    target_group: str = "snare",
    sticking: str = "R",
    target_pad: str = "snare_head",
    subdivision_index: int = 0,
) -> PatternStep:
    return PatternStep(
        bar_offset_beats=0.0,
        subdivision_index=subdivision_index,
        target_group=target_group,
        target_pad=target_pad,
        sticking=sticking,
        accent=False,
        midi_note=SNARE_NOTE,
        cue_velocity=100,
    )


def make_slot(
    slot_index: int,
    bar_index: int,
    expected_ms: float,
    *,
    target_group: str = "snare",
    sticking: str = "R",
) -> GridSlot:
    return GridSlot(
        slot_index=slot_index,
        bar_index=bar_index,
        expected_ns=int(round(expected_ms * 1_000_000)),
        step=make_step(
            target_group=target_group,
            sticking=sticking,
            target_pad=f"{target_group}_head",
            subdivision_index=slot_index,
        ),
    )


def feed_window(
    tracker: FatigueTracker,
    start_s: float,
    *,
    count: int = 10,
    spacing_ms: float = 100.0,
    velocity: int = 100,
) -> list:
    """Feed *count* steady hits starting at *start_s* seconds."""
    alerts: list = []
    for index in range(count):
        hit = make_hit(start_s * 1000.0 + index * spacing_ms, velocity=velocity)
        alerts.extend(tracker.add_event(hit))
    return alerts


def feed_degraded_window(
    tracker: FatigueTracker,
    start_s: float,
    *,
    velocity: int = 75,
) -> list:
    """Feed a window of 10 hits with 80/120 ms IOIs and reduced velocity."""
    alerts: list = []
    t_ms = start_s * 1000.0
    for index in range(10):
        alerts.extend(tracker.add_event(make_hit(t_ms, velocity=velocity)))
        t_ms += 80.0 if index % 2 == 0 else 120.0
    return alerts


# ---------------------------------------------------------------------------
# IOIs and passive BPM
# ---------------------------------------------------------------------------


def test_compute_iois_ms_all_and_group_filtered() -> None:
    events = [
        make_hit(0.0, group="snare"),
        make_hit(100.0, group="kick"),
        make_hit(250.0, group="snare"),
        make_hit(400.0, group="snare"),
    ]

    assert compute_iois_ms(events) == pytest.approx([100.0, 150.0, 150.0])
    assert compute_iois_ms(events, group="snare") == pytest.approx([250.0, 150.0])
    assert compute_iois_ms(events, group="hihat") == []


def test_compute_iois_ms_sorts_out_of_order_events() -> None:
    events = [make_hit(200.0), make_hit(0.0), make_hit(100.0)]

    assert compute_iois_ms(events) == pytest.approx([100.0, 100.0])


def test_estimate_bpm_steady_120() -> None:
    events = [make_hit(i * 500.0, group="hihat", note=HIHAT_NOTE) for i in range(10)]

    assert estimate_bpm(events) == pytest.approx(120.0, abs=0.5)


def test_estimate_bpm_steady_90() -> None:
    events = [make_hit(i * (60_000.0 / 90.0), group="kick", note=KICK_NOTE) for i in range(10)]

    assert estimate_bpm(events) == pytest.approx(90.0, abs=0.5)


def test_estimate_bpm_folds_double_time_into_range() -> None:
    # 250 ms between notes is nominally 240 BPM; half-time folding => 120 BPM.
    events = [make_hit(i * 250.0, group="snare") for i in range(10)]

    assert estimate_bpm(events) == pytest.approx(120.0, abs=0.5)


def test_estimate_bpm_folds_half_time_up_into_range() -> None:
    # 2000 ms between notes is nominally 30 BPM; doubling => 60 BPM.
    events = [make_hit(i * 2000.0, group="kick", note=KICK_NOTE) for i in range(6)]

    assert estimate_bpm(events) == pytest.approx(60.0, abs=0.5)


def test_estimate_bpm_sparse_returns_none() -> None:
    events = [make_hit(0.0, group="kick"), make_hit(500.0, group="kick"), make_hit(1000.0, group="kick")]

    assert estimate_bpm(events) is None


def test_estimate_bpm_ignores_non_pulse_groups() -> None:
    # Five tom hits spaced 100 ms would look like 600 BPM; nothing usable in
    # kick/snare/hihat, so there is no estimate.
    events = [make_hit(i * 100.0, group="tom1", note=48) for i in range(6)]

    assert estimate_bpm(events) is None


def test_estimate_bpm_rejects_invalid_range() -> None:
    with pytest.raises(ValueError):
        estimate_bpm([], min_bpm=220.0, max_bpm=50.0)


# ---------------------------------------------------------------------------
# Grid alignment
# ---------------------------------------------------------------------------


def test_align_exact_hits_are_tight() -> None:
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 500.0)]
    hits = [make_hit(0.0), make_hit(500.0)]

    results = align_hits_to_grid(slots, hits)

    assert [result.classification for result in results] == [TIMING_TIGHT, TIMING_TIGHT]
    assert results[0].delta_ms == pytest.approx(0.0)
    assert results[0].hit is hits[0]
    assert results[0].slot is slots[0]


def test_align_rushing_and_dragging_offsets_are_signed() -> None:
    slots = [make_slot(0, 0, 1000.0), make_slot(1, 0, 1500.0)]
    hits = [make_hit(985.0), make_hit(1520.0)]  # early then late

    results = align_hits_to_grid(slots, hits)

    assert results[0].delta_ms == pytest.approx(-15.0)
    assert results[1].delta_ms == pytest.approx(20.0)
    assert results[0].classification == TIMING_TIGHT
    assert results[1].classification == TIMING_GOOD


def test_align_bar_boundary_early_hit_matches_next_bar_slot_zero() -> None:
    slots = [
        make_slot(0, 0, 0.0),
        make_slot(1, 0, 500.0),
        make_slot(2, 1, 1000.0),
        make_slot(3, 1, 1500.0),
    ]
    hits = [
        make_hit(0.0),
        make_hit(510.0),
        make_hit(980.0),  # 20 ms early, belongs to bar 1 slot 0
        make_hit(1500.0),
    ]

    results = align_hits_to_grid(slots, hits)

    assert [result.classification for result in results] == [
        TIMING_TIGHT,
        TIMING_TIGHT,
        TIMING_GOOD,
        TIMING_TIGHT,
    ]
    assert results[1].hit is hits[1]
    assert results[2].slot is slots[2]
    assert results[2].hit is hits[2]
    assert results[2].delta_ms == pytest.approx(-20.0)
    assert all(result.classification != TIMING_EXTRA for result in results)
    assert all(result.classification != TIMING_MISS for result in results)


def test_align_missed_notes_and_extra_hits() -> None:
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 500.0)]
    hits = [make_hit(0.0), make_hit(250.0)]

    results = align_hits_to_grid(slots, hits)

    assert results[0].classification == TIMING_TIGHT
    assert results[1].classification == TIMING_MISS
    assert results[1].slot is slots[1]
    assert results[1].hit is None
    assert results[1].delta_ms is None
    assert results[2].classification == TIMING_EXTRA
    assert results[2].slot is None
    assert results[2].hit is hits[1]


def test_align_is_one_to_one() -> None:
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 500.0)]
    hits = [make_hit(5.0), make_hit(20.0), make_hit(500.0)]

    results = align_hits_to_grid(slots, hits)

    classifications = [result.classification for result in results]
    assert classifications == [TIMING_TIGHT, TIMING_TIGHT, TIMING_EXTRA]
    # The closest hit wins slot 0, the second near-hit cannot double-book it.
    assert results[0].hit is hits[0]
    assert results[2].hit is hits[1]


def test_align_group_filtering() -> None:
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 500.0)]
    hits = [
        make_hit(0.0, group="hihat", pad="hihat_closed", note=HIHAT_NOTE),
        make_hit(500.0, group="snare"),
    ]

    filtered = align_hits_to_grid(slots, hits, match_group=True)
    assert [result.classification for result in filtered] == [
        TIMING_MISS,
        TIMING_TIGHT,
        TIMING_EXTRA,
    ]
    assert filtered[-1].hit is hits[0]

    unfiltered = align_hits_to_grid(slots, hits, match_group=False)
    assert [result.classification for result in unfiltered] == [
        TIMING_TIGHT,
        TIMING_TIGHT,
    ]
    assert unfiltered[0].hit is hits[0]


def test_align_custom_window_and_loose_classification() -> None:
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 500.0)]
    hits = [make_hit(70.0), make_hit(500.0)]

    default_results = align_hits_to_grid(slots, hits, window_ms=65.0)
    assert default_results[0].classification == TIMING_MISS
    assert default_results[2].classification == TIMING_EXTRA

    wide_results = align_hits_to_grid(slots, hits, window_ms=100.0)
    assert wide_results[0].classification == TIMING_LOOSE
    assert wide_results[0].delta_ms == pytest.approx(70.0)


def test_align_default_window_uses_slot_gap() -> None:
    # Two slots 200 ms apart: 0.45 * 200 = 90, capped at 65 ms.
    slots = [make_slot(0, 0, 0.0), make_slot(1, 0, 200.0)]
    hits = [make_hit(60.0), make_hit(140.0)]

    results = align_hits_to_grid(slots, hits)

    # 60 ms is inside the 65 ms window; 140 ms is 60 ms from slot 1.
    assert results[0].classification == TIMING_LOOSE
    assert results[1].classification == TIMING_LOOSE


def test_align_single_slot_defaults_to_50ms_window() -> None:
    slot = [make_slot(0, 0, 0.0)]
    inside = align_hits_to_grid(slot, [make_hit(49.0)])
    outside = align_hits_to_grid(slot, [make_hit(51.0)])

    assert inside[0].classification == TIMING_LOOSE
    assert outside[0].classification == TIMING_MISS
    assert outside[1].classification == TIMING_EXTRA


# ---------------------------------------------------------------------------
# Bar scoring
# ---------------------------------------------------------------------------


def test_score_bar_counts_accuracy_offsets_and_hands() -> None:
    slots = [
        make_slot(0, 0, 0.0, sticking="L"),
        make_slot(1, 0, 500.0, sticking="R"),
        make_slot(2, 0, 1000.0, sticking="L"),
        make_slot(3, 0, 1500.0, sticking="R"),
    ]
    hits = [
        make_hit(0.0, velocity=80),
        make_hit(510.0, velocity=60),
        make_hit(980.0, velocity=100),
        make_hit(250.0, velocity=50),  # extra, between slots
    ]
    results = align_hits_to_grid(slots, hits)

    bar = score_bar(0, "single_stroke", 120.0, 2, slots, results)

    assert bar.bar_index == 0
    assert bar.pattern_name == "single_stroke"
    assert bar.bpm == 120.0
    assert bar.level == 2
    assert bar.expected_count == 4
    assert bar.matched_count == 3
    assert bar.tight_count == 2
    assert bar.good_count == 1
    assert bar.miss_count == 1
    assert bar.extra_count == 1
    assert bar.accuracy_pct == pytest.approx(75.0)

    assert bar.mean_offset_ms == pytest.approx(-10.0 / 3.0)
    expected_jitter = math.sqrt(((0.0 + 10.0 / 3.0) ** 2 + (10.0 + 10.0 / 3.0) ** 2 + (-20.0 + 10.0 / 3.0) ** 2) / 3.0)
    assert bar.jitter_ms == pytest.approx(expected_jitter)
    assert bar.rmse_ms == pytest.approx(math.sqrt(500.0 / 3.0))

    assert bar.left_offset_ms == pytest.approx(-10.0)
    assert bar.right_offset_ms == pytest.approx(10.0)
    assert bar.hand_balance_ratio == pytest.approx(90.0 / 60.0)


def test_score_bar_without_matches_or_slots() -> None:
    empty = score_bar(0, "empty", 100.0, 1, [], [])

    assert empty.expected_count == 0
    assert empty.accuracy_pct == 0.0
    assert empty.mean_offset_ms == 0.0
    assert empty.jitter_ms == 0.0
    assert empty.rmse_ms == 0.0
    assert empty.hand_balance_ratio is None
    assert empty.left_offset_ms is None
    assert empty.right_offset_ms is None


def test_compute_sticking_hand_balance() -> None:
    slots = [
        make_slot(0, 0, 0.0, sticking="L"),
        make_slot(1, 0, 500.0, sticking="R"),
        make_slot(2, 0, 1000.0, sticking="L"),
    ]
    hits = [
        make_hit(0.0, velocity=70),
        make_hit(500.0, velocity=100),
        make_hit(1000.0, velocity=90),
    ]
    results = align_hits_to_grid(slots, hits)

    ratio, left_avg, right_avg = compute_sticking_hand_balance(results)

    assert left_avg == pytest.approx(80.0)
    assert right_avg == pytest.approx(100.0)
    assert ratio == pytest.approx(0.8)

    missing_ratio, missing_left, missing_right = compute_sticking_hand_balance([])
    assert missing_ratio is None
    assert missing_left is None
    assert missing_right is None


# ---------------------------------------------------------------------------
# Pad stats / percentiles
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation() -> None:
    assert percentile([0.0, 10.0], 50.0) == pytest.approx(5.0)
    assert percentile([1.0, 2.0, 3.0, 4.0], 25.0) == pytest.approx(1.75)
    assert percentile([4.0, 2.0, 1.0, 3.0], 0.0) == pytest.approx(1.0)
    assert percentile([1.0, 2.0, 3.0, 4.0], 100.0) == pytest.approx(4.0)
    assert percentile([42.0], 90.0) == pytest.approx(42.0)


def test_percentile_empty_raises() -> None:
    with pytest.raises(ValueError):
        percentile([], 50.0)


def test_compute_pad_stats() -> None:
    events = [
        make_hit(0.0, velocity=20, pad="snare_head"),
        make_hit(100.0, velocity=40, pad="snare_head"),
        make_hit(200.0, velocity=60, pad="snare_head"),
        make_hit(300.0, velocity=80, pad="snare_head"),
        make_hit(400.0, velocity=100, pad="snare_head"),
        make_hit(500.0, velocity=100, group="kick", pad="kick"),
    ]

    stats = compute_pad_stats(events)

    assert list(stats) == ["kick", "snare_head"]
    snare = stats["snare_head"]
    assert snare.pad == "snare_head"
    assert snare.group == "snare"
    assert snare.hit_count == 5
    assert snare.vel_min == 20
    assert snare.vel_max == 100
    assert snare.vel_avg == pytest.approx(60.0)
    assert snare.vel_p10 == pytest.approx(28.0)
    assert snare.vel_p90 == pytest.approx(92.0)
    assert snare.histogram == (0, 1, 1, 1, 1, 0, 1, 0)
    assert sum(snare.histogram) == 5

    kick = stats["kick"]
    assert kick.hit_count == 1
    assert kick.histogram == (0, 0, 0, 0, 0, 0, 1, 0)


def test_compute_pad_stats_rejects_bad_bins() -> None:
    with pytest.raises(ValueError):
        compute_pad_stats([], bins=0)


# ---------------------------------------------------------------------------
# Dynamic metrics
# ---------------------------------------------------------------------------


def test_compute_dynamic_metrics_velocity_bands_and_spread() -> None:
    velocities = [20, 25, 50, 60, 100, 110, 125]
    events = [
        make_hit(index * 1000.0, velocity=velocity)
        for index, velocity in enumerate(velocities)
    ]

    metrics = compute_dynamic_metrics(events)

    assert metrics.snare_hits == 7
    assert metrics.ghost_hits == 2
    assert metrics.soft_hits == 2
    assert metrics.backbeat_hits == 2
    assert metrics.accent_hits == 1
    assert metrics.ghost_ratio == pytest.approx(2.0 / 7.0)
    assert metrics.dynamic_spread == pytest.approx(93.0)
    assert metrics.alternating_runs == 0
    assert metrics.hand_balance_ratio is None
    assert metrics.left_avg_vel is None
    assert metrics.right_avg_vel is None


def test_compute_dynamic_metrics_falls_back_to_all_hits_for_spread() -> None:
    events = [
        make_hit(0.0, velocity=10, group="kick", pad="kick"),
        make_hit(1000.0, velocity=90, group="kick", pad="kick"),
    ]

    metrics = compute_dynamic_metrics(events)

    assert metrics.snare_hits == 0
    assert metrics.ghost_ratio == 0.0
    assert metrics.dynamic_spread == pytest.approx(64.0)  # p10=18, p90=82


def test_compute_dynamic_metrics_empty() -> None:
    metrics = compute_dynamic_metrics([])

    assert metrics.snare_hits == 0
    assert metrics.ghost_ratio == 0.0
    assert metrics.dynamic_spread == 0.0
    assert metrics.hand_balance_ratio is None


def test_alternating_runs_expose_stroke_symmetry_not_hands() -> None:
    # A single pad cannot reveal which hand played a stroke, so free play must
    # never report a hand balance. It can report leading vs trailing stroke
    # symmetry, which is what these alternating runs actually measure.
    events = []
    for index in range(5):
        events.append(
            make_hit(
                index * 125.0,
                velocity=100 if index % 2 == 0 else 80,
            )
        )

    runs = detect_alternating_runs(events)
    assert len(runs) == 1
    assert len(runs[0]) == len(events)

    metrics = compute_dynamic_metrics(events)
    assert metrics.alternating_runs == 1
    assert metrics.hand_balance_ratio is None
    assert metrics.left_avg_vel is None
    assert metrics.right_avg_vel is None
    assert metrics.stroke_symmetry == pytest.approx(0.8)
    assert metrics.alternating_strokes == 5
    assert metrics.dynamic_spread == pytest.approx(20.0)


def test_detect_alternating_runs_splits_on_large_gap() -> None:
    times = [0.0, 125.0, 250.0, 1000.0, 1125.0, 1250.0, 1375.0]
    events = [make_hit(t_ms) for t_ms in times]

    runs = detect_alternating_runs(events, min_run_len=4)

    assert len(runs) == 1
    assert runs[0][0].timestamp_ns == events[3].timestamp_ns
    assert len(runs[0]) == 4


def test_detect_alternating_runs_filters_other_groups_and_short_runs() -> None:
    events = [make_hit(index * 125.0, group="kick", pad="kick") for index in range(6)]

    assert detect_alternating_runs(events, group="snare") == []

    short = [make_hit(index * 125.0) for index in range(3)]
    assert detect_alternating_runs(short, min_run_len=4) == []


def test_dynamics_tracker_streaming() -> None:
    tracker = DynamicsTracker()
    tracker.add_event(make_hit(0.0, velocity=20))
    tracker.add_event(make_hit(125.0, velocity=100))
    tracker.add_event(make_hit(250.0, velocity=20, group="kick", pad="kick"))

    metrics = tracker.metrics()
    assert metrics.snare_hits == 2
    assert metrics.ghost_hits == 1
    assert metrics.ghost_ratio == pytest.approx(0.5)

    stats = tracker.pad_stats()
    assert sum(pad_stats.hit_count for pad_stats in stats.values()) == 3

    tracker.reset()
    assert tracker.events == ()
    assert tracker.metrics().snare_hits == 0
    assert tracker.pad_stats() == {}


# ---------------------------------------------------------------------------
# Fatigue
# ---------------------------------------------------------------------------


def make_fatigue_tracker(**overrides: object) -> FatigueTracker:
    params: dict = {
        "window_s": 10.0,
        "baseline_windows": 2,
        "vel_drop_threshold_pct": 15.0,
        "jitter_increase_threshold_pct": 25.0,
        "consecutive_windows": 2,
        "idle_gap_s": 5.0,
        "min_hits_per_window": 8,
        "tracked_groups": ("snare",),
    }
    params.update(overrides)
    return FatigueTracker(**params)


def test_fatigue_alerts_after_sustained_velocity_and_jitter_degradation() -> None:
    tracker = make_fatigue_tracker()

    # Two baseline windows at 100 velocity / perfectly steady 100 ms IOIs.
    assert feed_window(tracker, 0.0) == []
    assert feed_window(tracker, 10.0) == []
    assert tracker.alerts == ()

    # First degraded window: velocity -25%, IOI jitter 80/120 ms.
    assert feed_degraded_window(tracker, 20.0) == []
    # Second degraded window causes the alert once it is closed by the next hit.
    assert feed_degraded_window(tracker, 30.0) == []
    emitted = tracker.add_event(make_hit(40_000.0))

    assert len(emitted) == 1
    alert = emitted[0]
    assert alert.group == "snare"
    assert alert.timestamp_s == pytest.approx(20.0)
    assert alert.velocity_drop_pct == pytest.approx(25.0)
    assert alert.jitter_increase_pct > 25.0
    assert "fatigue" in alert.message

    assert tracker.fatigue_onset_s == pytest.approx(20.0)

    snapshot = tracker.snapshot()
    assert snapshot.baseline_ready is True
    assert len(snapshot.alerts) == 1
    state = snapshot.group_states["snare"]
    assert state.baseline_vel == pytest.approx(100.0)
    assert state.baseline_jitter_ms == pytest.approx(2.0)
    assert state.current_vel == pytest.approx(75.0)
    assert state.velocity_drop_pct == pytest.approx(25.0)
    assert state.fatigued is True


def test_fatigue_alert_is_not_duplicated_while_streak_continues() -> None:
    tracker = make_fatigue_tracker()
    feed_window(tracker, 0.0)
    feed_window(tracker, 10.0)
    feed_degraded_window(tracker, 20.0)
    feed_degraded_window(tracker, 30.0)
    tracker.add_event(make_hit(40_000.0))
    assert len(tracker.alerts) == 1

    feed_degraded_window(tracker, 40.0)
    tracker.add_event(make_hit(50_000.0))

    assert len(tracker.alerts) == 1


def test_fatigue_does_not_fire_for_intentionally_quiet_playing() -> None:
    tracker = make_fatigue_tracker()
    feed_window(tracker, 0.0, velocity=100)
    feed_window(tracker, 10.0, velocity=100)

    # 40% quieter but immaculately tight: musical dynamics, not fatigue.
    for start_s in (20.0, 30.0, 40.0, 50.0):
        assert feed_window(tracker, start_s, velocity=60) == []

    tracker.add_event(make_hit(60_000.0, velocity=60))

    assert tracker.alerts == ()
    snapshot = tracker.snapshot()
    state = snapshot.group_states["snare"]
    assert state.velocity_drop_pct == pytest.approx(40.0)
    assert state.jitter_increase_pct == pytest.approx(0.0)
    assert state.fatigued is False


def test_fatigue_excludes_idle_gaps_from_jitter() -> None:
    tracker = make_fatigue_tracker(window_s=20.0)

    def feed_with_idle(start_s: float) -> None:
        base_ms = start_s * 1000.0
        # 10 hits at 100 ms spacing, a 10 s break, then 10 more hits.
        for index in range(10):
            tracker.add_event(make_hit(base_ms + index * 100.0))
        for index in range(10):
            tracker.add_event(make_hit(base_ms + 10_900.0 + index * 100.0))

    feed_with_idle(0.0)
    feed_with_idle(20.0)
    feed_with_idle(40.0)
    tracker.add_event(make_hit(60_000.0))

    snapshot = tracker.snapshot()
    state = snapshot.group_states["snare"]
    assert state.baseline_jitter_ms == pytest.approx(2.0)
    assert state.jitter_increase_pct == pytest.approx(0.0)
    assert tracker.alerts == ()


def test_fatigue_ignores_groups_outside_tracked_set() -> None:
    tracker = make_fatigue_tracker()
    for index in range(10):
        tracker.add_event(make_hit(index * 100.0, group="tom1", pad="tom1_head"))

    snapshot = tracker.snapshot()
    assert snapshot.baseline_ready is False
    assert snapshot.group_states["snare"].baseline_vel is None
    assert tracker.fatigue_onset_s is None


def test_fatigue_tracker_validates_configuration() -> None:
    with pytest.raises(ValueError):
        FatigueTracker(window_s=0.0)
    with pytest.raises(ValueError):
        FatigueTracker(baseline_windows=0)
    with pytest.raises(ValueError):
        FatigueTracker(consecutive_windows=0)
    with pytest.raises(ValueError):
        FatigueTracker(min_hits_per_window=1)
    with pytest.raises(ValueError):
        FatigueTracker(tracked_groups=())
