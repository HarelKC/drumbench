"""Tests for the monitor and drill session engines."""

from __future__ import annotations

from dataclasses import replace

import pytest

from drum_bench.db import SessionStore
from drum_bench.engine import (
    DrillConfig,
    DrillEngine,
    DrillPhase,
    MonitorEngine,
)
from drum_bench.midi.mock import MockDrummerConfig, generate_monitor_stream
from drum_bench.models import (
    TIMING_TIGHT,
    ChokeEvent,
    GridSlot,
    HitEvent,
    PadStats,
    PedalEvent,
)
from drum_bench.profiles import load_profile

#: Default MIDI notes used by the mock and by hand-built test hits.
NOTE_KICK = 36
NOTE_SNARE = 38
NOTE_HIHAT = 42


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_hit(
    t_s: float,
    *,
    group: str = "snare",
    pad: str = "snare_head",
    velocity: int = 100,
    note: int | None = None,
    hihat_cc4: int | None = None,
    position_cc: int | None = None,
) -> HitEvent:
    """Build a HitEvent at *t_s* seconds with sensible defaults."""
    if note is None:
        note = {"snare": NOTE_SNARE, "kick": NOTE_KICK, "hihat": NOTE_HIHAT}.get(
            group, NOTE_SNARE
        )
    return HitEvent(
        timestamp_ns=int(round(t_s * 1_000_000_000)),
        session_time_s=t_s,
        note=note,
        velocity=velocity,
        pad=pad,
        group=group,
        zone="head",
        hihat_cc4=hihat_cc4,
        position_cc=position_cc,
    )


def hits_for_slots(
    slots: list[GridSlot],
    *,
    offset_ms: float = 0.0,
) -> list[HitEvent]:
    """Build perfect (optionally offset) hits for every grid slot."""
    hits: list[HitEvent] = []
    offset_ns = int(round(offset_ms * 1_000_000))
    for slot in slots:
        timestamp_ns = slot.expected_ns + offset_ns
        hits.append(
            HitEvent(
                timestamp_ns=timestamp_ns,
                session_time_s=timestamp_ns / 1_000_000_000.0,
                note=slot.step.midi_note,
                velocity=slot.step.cue_velocity,
                pad=slot.step.target_pad,
                group=slot.step.target_group,
                zone="head",
            )
        )
    return hits


def stream_config(bpm: float = 110.0, duration_s: float = 12.0) -> MockDrummerConfig:
    return MockDrummerConfig(
        bpm=bpm,
        jitter_ms=6.0,
        seed=17,
        realtime=False,
    )


# ---------------------------------------------------------------------------
# MonitorEngine
# ---------------------------------------------------------------------------
def test_monitor_ingests_realistic_mock_stream(profile):
    config = stream_config()
    events = generate_monitor_stream(profile, 12.0, config)
    hits = [event for event in events if isinstance(event, HitEvent)]
    pedals = [event for event in events if isinstance(event, PedalEvent)]
    chokes = [event for event in events if isinstance(event, ChokeEvent)]

    engine = MonitorEngine(profile, session_id="monitor-stream")
    engine.ingest_many(events)
    snapshot = engine.snapshot()

    assert snapshot.session_id == "monitor-stream"
    assert snapshot.total_hits == len(hits)
    assert engine.total_hits == len(hits)
    p = snapshot.pad_stats
    assert p
    assert "snare_head" in p and "kick" in p
    assert sum(stats.hit_count for stats in p.values()) == len(hits)

    # Dynamics: ghost notes and snare counts should match the ingested stream.
    assert snapshot.dynamics.snare_hits == sum(
        1 for hit in hits if hit.group == "snare"
    )
    assert snapshot.dynamics.ghost_hits > 0
    assert snapshot.dynamics.ghost_ratio == pytest.approx(
        snapshot.dynamics.ghost_hits / snapshot.dynamics.snare_hits
    )

    # Passive tempo estimation needs a realistic amount of playing.
    assert snapshot.estimated_bpm is not None
    assert 40.0 <= snapshot.estimated_bpm <= 240.0

    # Controller caches track the last value seen in ingestion order.
    expected_hihat: int | None = None
    expected_position: int | None = None
    for event in events:
        if isinstance(event, HitEvent):
            if event.hihat_cc4 is not None:
                expected_hihat = event.hihat_cc4
            if event.position_cc is not None:
                expected_position = event.position_cc
        elif isinstance(event, PedalEvent) and event.control == profile.hihat_cc:
            expected_hihat = event.value
    assert expected_hihat is not None
    assert snapshot.latest_hihat_cc4 == expected_hihat
    assert snapshot.latest_position_cc == expected_position

    # Choke gestures are counted, and the ring buffer keeps the last 20 hits.
    assert snapshot.choke_count == len(chokes)
    assert snapshot.choke_count > 0
    assert snapshot.recent_hits == tuple(hits[-20:])
    assert len(snapshot.recent_hits) <= 20

    # Elapsed time follows the latest semantic event.
    assert snapshot.elapsed_s == pytest.approx(
        max(event.session_time_s for event in events)
    )

    # No fatigue configured -> no alerts, but a well-formed snapshot.
    assert snapshot.fatigue.alerts == []
    assert snapshot.fatigue.baseline_ready is False


def test_monitor_fatigue_alert_and_onset(profile):
    """A quietening, shakier snare stream must raise a fatigue alert."""
    hits: list[HitEvent] = []
    windows = 8
    hits_per_window = 10
    window_s = 1.0
    for window in range(windows):
        velocity = max(20, 100 - 12 * window)
        jitter_s = 0.004 * window
        for index in range(hits_per_window):
            offset = jitter_s if index % 2 else -jitter_s
            t_s = max(0.0, window * window_s + index * 0.1 + offset)
            hits.append(make_hit(t_s, velocity=velocity))

    engine = MonitorEngine(
        profile,
        fatigue_window_s=window_s,
        fatigue_baseline_windows=2,
    )
    alerts = engine.ingest_many(hits)
    snapshot = engine.snapshot()

    assert alerts, "expected at least one fatigue alert"
    assert any(alert.group == "snare" for alert in alerts)
    assert snapshot.fatigue.alerts
    onset = min(alert.timestamp_s for alert in snapshot.fatigue.alerts)
    assert onset == pytest.approx(2.0, abs=0.5)
    assert snapshot.fatigue.group_states["snare"].fatigued is True

    summary, _ = engine.finalize()
    assert summary.fatigue_onset_s == pytest.approx(onset)


def test_monitor_persistence_round_trip(tmp_path, profile):
    store = SessionStore(tmp_path / "monitor.db")
    events = generate_monitor_stream(profile, 6.0, stream_config(bpm=120.0))
    try:
        # With raw recording enabled the full event stream is retained.
        engine = MonitorEngine(
            profile, record_raw=True, session_id="monitor-raw"
        )
        engine.ingest_many(events)
        summary, pad_stats = engine.finalize(
            store=store, ended_at="2026-01-01T00:10:00+00:00"
        )

        record = store.get_session("monitor-raw")
        assert record is not None
        assert record["summary"] == summary
        assert summary.mode == "monitor"
        assert summary.profile == profile.name
        assert record["raw_event_count"] == len(events)
        assert {stats.pad: stats for stats in record["pad_stats"]} == {
            stats.pad: stats for stats in pad_stats
        }
        assert isinstance(pad_stats[0], PadStats)

        # Without raw recording nothing extra is persisted.
        plain = MonitorEngine(profile, session_id="monitor-plain")
        plain.ingest_many(events)
        plain_summary, plain_pads = plain.finalize(store=store)
        plain_record = store.get_session("monitor-plain")
        assert plain_record is not None
        assert plain_record["summary"] == plain_summary
        assert plain_record["raw_event_count"] == 0
        assert len(plain_record["pad_stats"]) == len(plain_pads)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# DrillEngine
# ---------------------------------------------------------------------------
def test_drill_full_call_response_lifecycle(profile):
    bar_ns = int(round(4 * 60_000_000_000.0 / 100.0))  # 2.4 s at 100 BPM
    start_ns = 5_000_000_000
    engine = DrillEngine(
        profile,
        DrillConfig(bpm=100.0, bars=4, level=1, adaptive=False, seed=5),
    )

    slots = engine.start_cycle(start_ns)
    assert engine.phase == DrillPhase.COUNT_IN
    assert len(slots) == len(engine.pattern.steps)
    # One count-in bar + four call bars before the response downbeat.
    assert slots[0].expected_ns == start_ns + 5 * bar_ns

    assert engine.advance_phase(start_ns + bar_ns // 2) == DrillPhase.COUNT_IN
    assert engine.advance_phase(start_ns + bar_ns + 10) == DrillPhase.CALL
    assert engine.advance_phase(slots[0].expected_ns - 1) == DrillPhase.CALL
    assert engine.advance_phase(slots[0].expected_ns + 1) == DrillPhase.RESPONSE
    assert (
        engine.advance_phase(slots[0].expected_ns + 4 * bar_ns + 1)
        == DrillPhase.EVALUATE
    )

    bars, progression = engine.evaluate_response(hits_for_slots(slots))
    assert progression is None  # non-adaptive config
    assert [bar.bar_index for bar in bars] == [0, 1, 2, 3]
    for bar in bars:
        assert bar.expected_count == 16
        assert bar.matched_count == 16
        assert bar.tight_count == 16
        assert bar.accuracy_pct == 100.0
        assert bar.miss_count == 0
        assert bar.extra_count == 0


def test_drill_bar_boundary_early_hits_stay_in_their_bar(profile):
    engine = DrillEngine(
        profile,
        DrillConfig(bpm=100.0, bars=4, level=1, adaptive=False, seed=11),
    )
    slots = engine.start_cycle(0)
    assert len(slots) == 64

    # Every hit sits 10 ms early, except the beat-1 attack of bars 1..3 which
    # arrives 60 ms early.  A 60 ms early hit is closer to the *next* bar's
    # first slot than to the previous bar's last slot, so it must be matched to
    # the correct bar rather than being dropped or stealing the prior slot.
    hits: list[HitEvent] = []
    seen_bars: set[int] = set()
    for slot in slots:
        offset_ms = -10.0
        if slot.bar_index > 0 and slot.bar_index not in seen_bars:
            offset_ms = -60.0
        seen_bars.add(slot.bar_index)
        timestamp_ns = slot.expected_ns + int(round(offset_ms * 1_000_000))
        hits.append(
            HitEvent(
                timestamp_ns=timestamp_ns,
                session_time_s=timestamp_ns / 1_000_000_000.0,
                note=slot.step.midi_note,
                velocity=slot.step.cue_velocity,
                pad=slot.step.target_pad,
                group=slot.step.target_group,
                zone="head",
            )
        )

    bars, _ = engine.evaluate_response(hits)
    assert len(bars) == 4
    for bar in bars:
        assert bar.bar_index in (0, 1, 2, 3)
        assert bar.expected_count == 16
        assert bar.matched_count == 16
        assert bar.miss_count == 0
        assert bar.extra_count == 0
    # Bars 1..3 lost one tight hit to the 60 ms early attack, bar 0 kept all.
    assert bars[0].tight_count == 16
    assert bars[0].accuracy_pct == 100.0
    for bar in bars[1:]:
        assert bar.tight_count == 15
        assert bar.good_count == 0
        assert bar.accuracy_pct == pytest.approx(93.75)


def test_drill_adaptive_bpm_promotion_and_level_up(profile):
    config = DrillConfig(
        bpm=100.0,
        bars=4,
        level=1,
        max_level=5,
        adaptive=True,
        bpm_step=5.0,
        promote_bars=4,
    )
    engine = DrillEngine(profile, config)

    slots = engine.start_cycle(0)
    bars, event = engine.evaluate_response(hits_for_slots(slots))
    assert len(bars) == 4
    assert event is not None
    assert event.kind == "bpm_up"
    assert event.old_bpm == 100.0 and event.new_bpm == 105.0
    assert event.old_level == 1 and event.new_level == 1
    assert engine.bpm == 105.0
    assert engine.bpm_peak == 105.0
    assert engine.level == 1
    assert engine.streak_good_bars == 0

    # A second full tight cycle bumps the tempo again and raises the level.
    slots = engine.start_cycle(100_000_000_000)
    bars, event = engine.evaluate_response(hits_for_slots(slots))
    assert len(bars) == 4
    assert event is not None
    assert event.kind == "level_up"
    assert event.old_bpm == 105.0 and event.new_bpm == 110.0
    assert event.old_level == 1 and event.new_level == 2
    assert engine.bpm == 110.0
    assert engine.bpm_peak == 110.0
    assert engine.level == 2
    assert engine.pattern.level == 2


def test_drill_adaptive_demotion_on_poor_accuracy(profile):
    config = DrillConfig(
        bpm=100.0,
        bars=2,
        adaptive=True,
        bpm_step=5.0,
        demote_bars=2,
        demote_accuracy_pct=65.0,
    )
    engine = DrillEngine(profile, config)
    engine.start_cycle(0)

    bars, event = engine.evaluate_response([])  # every expected hit missed
    assert len(bars) == 2
    assert all(bar.accuracy_pct == 0.0 for bar in bars)
    assert event is not None
    assert event.kind == "bpm_down"
    assert event.old_bpm == 100.0 and event.new_bpm == 95.0
    assert engine.bpm == 95.0
    assert engine.bpm_peak == 100.0


def test_drill_non_adaptive_mode_holds_steady(profile):
    config = DrillConfig(bpm=112.0, bars=4, adaptive=False)
    engine = DrillEngine(profile, config)
    slots = engine.start_cycle(0)
    bars, event = engine.evaluate_response(hits_for_slots(slots))

    assert len(bars) == 4
    assert event is None
    assert engine.bpm == 112.0
    assert engine.level == 1
    assert engine.last_progression is None
    snapshot = engine.snapshot()
    assert snapshot.bpm == 112.0
    assert snapshot.last_progression is None


def test_drill_interactive_controls(profile):
    config = DrillConfig(bpm=100.0, min_bpm=90.0, max_bpm=110.0)
    engine = DrillEngine(profile, config)

    assert engine.adjust_bpm(5.0) == 105.0
    assert engine.snapshot().bpm_peak == 105.0
    assert engine.adjust_bpm(50.0) == 110.0
    assert engine.adjust_bpm(-100.0) == 90.0
    assert engine.snapshot().bpm_peak == 110.0

    engine.start_cycle(0)
    assert engine.toggle_pause() is True
    snapshot = engine.snapshot()
    assert snapshot.paused is True
    assert snapshot.phase == DrillPhase.PAUSED
    assert engine.advance_phase(10**12) == DrillPhase.PAUSED

    assert engine.toggle_pause() is False
    assert engine.snapshot().paused is False
    assert engine.snapshot().phase == DrillPhase.COUNT_IN

    assert engine.toggle_mute() is True
    assert engine.snapshot().click_muted is True
    assert engine.toggle_mute() is False
    assert engine.snapshot().click_muted is False


def test_drill_play_along_skips_silent_call(profile):
    config = DrillConfig(bpm=120.0, bars=2, play_along=True, adaptive=False)
    engine = DrillEngine(profile, config)
    bar_ns = int(round(4 * 60_000_000_000.0 / 120.0))

    slots = engine.start_cycle(0, include_count_in=True)
    assert engine.phase == DrillPhase.COUNT_IN
    assert slots[0].expected_ns == bar_ns
    assert engine.advance_phase(bar_ns) == DrillPhase.RESPONSE

    # No count-in: response (with click) starts immediately.
    start_ns = 10_000_000_000
    slots = engine.start_cycle(start_ns, include_count_in=False)
    assert engine.phase == DrillPhase.RESPONSE
    assert slots[0].expected_ns == start_ns

    bars, event = engine.evaluate_response(hits_for_slots(slots))
    assert event is None
    assert len(bars) == 2
    assert all(bar.accuracy_pct == 100.0 for bar in bars)


def test_drill_polyrhythm_5_4_scoring(profile):
    config = DrillConfig(
        pattern_name="polyrhythm_5_4",
        bpm=90.0,
        bars=1,
        adaptive=False,
        seed=3,
    )
    engine = DrillEngine(profile, config)
    slots = engine.start_cycle(0)
    assert len(slots) == 9  # 5 ride pulses + 2 kicks + 2 snares

    bars, _ = engine.evaluate_response(hits_for_slots(slots))
    assert len(bars) == 1
    bar = bars[0]
    assert bar.expected_count == 9
    assert bar.matched_count == 9
    assert bar.tight_count == 9
    assert bar.accuracy_pct == 100.0
    assert bar.extra_count == 0


def test_drill_live_preview_and_recent_deltas(profile):
    engine = DrillEngine(
        profile, DrillConfig(bpm=100.0, bars=4, adaptive=False, seed=7)
    )
    slots = engine.start_cycle(0)
    target = hits_for_slots(slots)[0]
    shifted = replace(target, timestamp_ns=target.timestamp_ns + 5_000_000)

    preview = engine.ingest(shifted)
    assert preview is not None
    assert preview.delta_ms == pytest.approx(5.0)
    assert preview.classification == TIMING_TIGHT

    snapshot = engine.snapshot()
    assert snapshot.total_hits == 1
    assert snapshot.recent_deltas_ms[-1] == pytest.approx(5.0)


def test_drill_persistence_round_trip(tmp_path, profile):
    store = SessionStore(tmp_path / "drill.db")
    engine = DrillEngine(
        profile,
        DrillConfig(
            bpm=100.0,
            bars=4,
            adaptive=False,
            record_raw=True,
            seed=9,
        ),
        session_id="drill-session",
        notes="persistence test",
    )
    try:
        slots = engine.start_cycle(0)
        hits = hits_for_slots(slots)
        previews = [engine.ingest(hit) for hit in hits]
        assert any(preview is not None for preview in previews)
        assert engine.total_hits == len(hits)

        bar_results, _ = engine.evaluate_response()
        assert len(bar_results) == 4

        summary, pad_stats, drill_bars = engine.finalize(
            store=store, ended_at="2026-01-01T00:20:00+00:00"
        )

        record = store.get_session("drill-session")
        assert record is not None
        assert record["summary"] == summary
        assert summary.mode == "drill"
        assert summary.bpm_start == 100.0
        assert summary.bpm_peak == 100.0
        assert summary.notes == "persistence test"
        assert record["raw_event_count"] == len(hits)
        assert len(record["drill_bars"]) == 4
        assert [bar.bar_index for bar in record["drill_bars"]] == [0, 1, 2, 3]
        assert {stats.pad: stats for stats in record["pad_stats"]} == {
            stats.pad: stats for stats in pad_stats
        }
        assert drill_bars
        assert summary.duration_s > 0.0
    finally:
        store.close()
