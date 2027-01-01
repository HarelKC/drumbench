"""Stress, scale and regression coverage for drum-bench.

These tests intentionally push volume and awkward combinations through the
persistence, analytics, engine, renderer and CLI layers.  They complement
``test_integration_and_edges.py`` (workflow/edge fidelity) by checking that
nothing degrades, double-writes, leaks state or crashes when the inputs get
large, repetitive or unusual.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console
from typer.testing import CliRunner

from drum_bench.analysis.dynamics import (
    compute_dynamic_metrics,
    compute_pad_stats,
    detect_alternating_runs,
)
from drum_bench.analysis.fatigue import FatigueTracker
from drum_bench.analysis.timing import align_hits_to_grid, estimate_bpm, score_bar
from drum_bench.cli import app as cli_app
from drum_bench.config import get_db_path
from drum_bench.db import SessionStore, parse_duration_window
from drum_bench.engine import DrillConfig, DrillEngine, MonitorEngine
from drum_bench.midi import (
    PATTERN_NAMES,
    MidiParser,
    MockDrummerConfig,
    build_grid_slots,
    generate_drill_response,
    generate_monitor_stream,
    generate_pattern,
)
from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_MISS,
    ChokeEvent,
    DrillBarResult,
    GridSlot,
    HitEvent,
    PadStats,
    PatternStep,
    PedalEvent,
    RawMidiFrame,
    SessionSummary,
)
from drum_bench.profiles import load_profile
from drum_bench.ui.render import (
    render_pad_heatmap,
    render_pattern_strip,
    render_probe_event,
    render_session_summary,
    render_stats_report,
    sparkline,
    timing_gauge,
)

runner = CliRunner()
DATA_ENV = "DRUM_BENCH_DATA_DIR"
CONFIG_ENV = "DRUM_BENCH_CONFIG_DIR"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    config = tmp_path / "config"
    config.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(DATA_ENV, str(data))
    monkeypatch.setenv(CONFIG_ENV, str(config))
    return data, config


def _hit(
    timestamp_ns: int,
    *,
    group: str = "snare",
    pad: str | None = None,
    velocity: int = 100,
    note: int = 38,
    hihat_cc4: int | None = None,
    position_cc: int | None = None,
) -> HitEvent:
    return HitEvent(
        timestamp_ns=int(timestamp_ns),
        session_time_s=timestamp_ns / 1_000_000_000.0,
        note=int(note),
        velocity=int(velocity),
        pad=pad or ("kick" if group == "kick" else f"{group}_head"),
        group=group,
        zone="head",
        hihat_cc4=hihat_cc4,
        position_cc=position_cc,
    )


def _pad(pad: str, group: str, count: int) -> PadStats:
    return PadStats(
        pad=pad,
        group=group,
        hit_count=count,
        vel_min=30,
        vel_avg=80.0,
        vel_p10=45.0,
        vel_p90=112.0,
        vel_max=120,
        histogram=(count,) + (0,) * 7,
    )


def _summary(
    session_id: str,
    *,
    mode: str = "monitor",
    started: datetime | None = None,
    duration_s: float = 30.0,
    total_hits: int = 0,
    jitter: float | None = 5.0,
    bpm_peak: float | None = 120.0,
    notes: str = "",
) -> SessionSummary:
    started = started or datetime.now(timezone.utc)
    return SessionSummary(
        session_id=session_id,
        mode=mode,
        profile="roland_default",
        started_at=started.isoformat(),
        ended_at=(started + timedelta(seconds=duration_s)).isoformat(),
        duration_s=duration_s,
        total_hits=total_hits,
        bpm_start=bpm_peak,
        bpm_peak=bpm_peak,
        mean_jitter_ms=jitter,
        ghost_ratio=0.1,
        hand_balance=0.9,
        notes=notes,
    )


def _save(
    store: SessionStore,
    session_id: str,
    *,
    pads: list[PadStats] | None = None,
    bars: list[DrillBarResult] | None = None,
    raw: list | None = None,
    **kw,
) -> str:
    store.save_session(
        _summary(session_id, **kw),
        pad_stats=pads or [],
        drill_bars=bars or [],
        raw_events=raw or [],
    )
    return session_id


def _bar(index: int = 0, pattern: str = "single_stroke") -> DrillBarResult:
    return DrillBarResult(
        bar_index=index,
        pattern_name=pattern,
        bpm=120.0,
        level=1,
        expected_count=16,
        matched_count=16,
        tight_count=14,
        good_count=2,
        miss_count=0,
        extra_count=1,
        accuracy_pct=100.0,
        mean_offset_ms=1.5,
        jitter_ms=4.0,
        rmse_ms=4.3,
        hand_balance_ratio=0.97,
        left_offset_ms=2.0,
        right_offset_ms=1.0,
    )


def _slot(index: int, expected_ns: int, group: str = "snare", bar: int = 0):
    return GridSlot(
        slot_index=index,
        bar_index=bar,
        expected_ns=int(expected_ns),
        step=PatternStep(
            bar_offset_beats=index / 4.0,
            subdivision_index=index % 4,
            target_group=group,
            target_pad="snare_head" if group == "snare" else "kick",
            sticking="R" if index % 2 == 0 else "L",
            accent=index % 4 == 0,
            midi_note=38 if group == "snare" else 36,
            cue_velocity=100,
        ),
    )


# ===========================================================================
# Persistence stress & regressions
# ===========================================================================
def test_fifty_sessions_aggregate_limit_and_export(isolated_env):
    store = SessionStore(get_db_path())
    now = datetime.now(timezone.utc)
    try:
        for index in range(50):
            mode = "drill" if index % 2 else "monitor"
            _save(
                store,
                f"s{index:02d}",
                mode=mode,
                started=now - timedelta(hours=50 - index),
                total_hits=index + 1,
                jitter=float(index % 7),
                pads=[_pad("snare_head", "snare", index + 1)],
            )

        assert len(store.list_sessions()) == 50
        assert len(store.list_sessions(limit=10)) == 10
        assert len(store.list_sessions(limit=0)) == 0
        assert len(store.list_sessions(mode="drill")) == 25
        assert len(store.list_sessions(mode="monitor")) == 25

        report = store.aggregate_stats(last="30d")
        assert report["session_count"] == 50
        assert report["total_hits"] == sum(range(1, 51))
        assert report["top_pads"] == [("snare_head", sum(range(1, 51)))]

        payload = store.export_session_json("s49")
        parsed = json.loads(payload)
        assert parsed["summary"]["session_id"] == "s49"
        assert parsed["summary"]["mode"] == "drill"
    finally:
        store.close()


def test_identical_started_at_ordering_is_stable(isolated_env):
    store = SessionStore(get_db_path())
    started = datetime.now(timezone.utc) - timedelta(minutes=5)
    try:
        for identifier in ("alpha", "bravo", "charlie", "delta"):
            _save(store, identifier, started=started)
        newest_first = [s.session_id for s in store.list_sessions()]
        assert newest_first == ["delta", "charlie", "bravo", "alpha"]
        # The tie-break is a total order and is honoured by aggregation too.
        reported = store.aggregate_stats(last="30d")["sessions"]
        assert [s.session_id for s in reported] == [
            "delta",
            "charlie",
            "bravo",
            "alpha",
        ]
    finally:
        store.close()


def test_since_and_last_resolve_to_the_latest_cutoff(isolated_env):
    store = SessionStore(get_db_path())
    now = datetime.now(timezone.utc)
    try:
        _save(store, "ten-days", started=now - timedelta(days=10))
        _save(store, "half-hour", started=now - timedelta(minutes=30))

        # since=20d includes both, but last=1h must win (max cutoff).
        only_recent = store.list_sessions(
            since=now - timedelta(days=20), last="1h"
        )
        assert [s.session_id for s in only_recent] == ["half-hour"]

        both = store.list_sessions(since=now - timedelta(days=20), last="30d")
        assert {s.session_id for s in both} == {"ten-days", "half-hour"}
    finally:
        store.close()


def test_naive_since_is_interpreted_as_utc(isolated_env):
    store = SessionStore(get_db_path())
    now = datetime.now(timezone.utc)
    try:
        _save(store, "recent", started=now - timedelta(minutes=5))
        naive_past = (now - timedelta(hours=1)).replace(tzinfo=None)
        naive_future = (now + timedelta(hours=1)).replace(tzinfo=None)
        assert len(store.list_sessions(since=naive_past)) == 1
        assert store.list_sessions(since=naive_future) == []
    finally:
        store.close()


@pytest.mark.parametrize(
    "spec,seconds",
    [
        (" 7d ", 7 * 86400),
        ("1.5h", 1.5 * 3600),
        ("90M", 90 * 60),
        ("2W", 2 * 7 * 86400),
        ("0.5m", 30),
        ("15d", 15 * 86400),
    ],
)
def test_parse_duration_window_units(spec, seconds):
    assert parse_duration_window(spec) == timedelta(seconds=seconds)


@pytest.mark.parametrize(
    "spec", ["", "0m", "-1d", "7", "d", "7d5h", "soon", "nan d"]
)
def test_parse_duration_window_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_duration_window(spec)


def test_unicode_session_id_and_notes_round_trip(isolated_env):
    store = SessionStore(get_db_path())
    try:
        session_id = "sessão com espaços/ü-01"
        notes = 'felt great — "locked in" 🥁\nsecond line'
        _save(store, session_id, total_hits=3, notes=notes)
        record = store.get_session(session_id)
        assert record is not None
        assert record["summary"].session_id == session_id
        assert record["summary"].notes == notes
        payload = json.loads(store.export_session_json(session_id))
        assert payload["summary"]["notes"] == notes
    finally:
        store.close()


def test_duplicate_save_is_atomic_and_preserves_children(isolated_env):
    store = SessionStore(get_db_path())
    try:
        raw = [_hit(1_000_000_000)]
        _save(
            store,
            "dupe",
            pads=[_pad("snare_head", "snare", 1)],
            raw=raw,
            total_hits=1,
        )
        with pytest.raises(sqlite3.IntegrityError):
            _save(
                store,
                "dupe",
                pads=[_pad("kick", "kick", 2), _pad("snare_head", "snare", 2)],
                raw=[_hit(2_000_000_000), _hit(3_000_000_000)],
                total_hits=2,
            )

        record = store.get_session("dupe")
        assert record is not None
        assert record["summary"].total_hits == 1
        assert [item.pad for item in record["pad_stats"]] == ["snare_head"]
        assert record["raw_event_count"] == 1
        counts = store.connection.execute(
            "SELECT COUNT(*) FROM pad_stats"
        ).fetchone()[0]
        assert counts == 1
    finally:
        store.close()


def test_large_raw_event_session_round_trip_and_cascade(isolated_env):
    store = SessionStore(get_db_path())
    events: list = []
    for index in range(1000):
        events.append(
            _hit(
                (index + 1) * 1_000_000,
                velocity=1 + index % 127,
                hihat_cc4=index % 128,
                position_cc=index % 64,
            )
        )
    for index in range(1000):
        events.append(
            PedalEvent(
                timestamp_ns=(index + 1) * 1_000_000,
                session_time_s=(index + 1) / 1000.0,
                control=4,
                value=index % 128,
            )
        )
    for index in range(500):
        events.append(
            ChokeEvent(
                timestamp_ns=(index + 1) * 1_000_000,
                session_time_s=(index + 1) / 1000.0,
                note=49,
                pad="crash1_bow",
                pressure=1 + index % 127,
            )
        )

    try:
        _save(store, "bulk", total_hits=1000, raw=events)
        record = store.get_session("bulk")
        assert record is not None
        assert record["raw_event_count"] == 2500

        payload = json.loads(store.export_session_json("bulk"))
        assert len(payload["raw_events"]) == 2500
        hit_payload = payload["raw_events"][0]
        assert hit_payload["event_type"] == "hit"
        assert "hihat_cc4" in hit_payload and "position_cc" in hit_payload
        choke_payload = next(
            item for item in payload["raw_events"] if item["event_type"] == "choke"
        )
        assert choke_payload["pressure"] is not None
        pedal_payload = next(
            item for item in payload["raw_events"] if item["event_type"] == "pedal"
        )
        assert pedal_payload["control"] == 4

        out = get_db_path().parent / "bulk.jsonl"
        assert store.export_session_jsonl("bulk", out) == 2500
        assert len(out.read_text(encoding="utf-8").splitlines()) == 2500

        assert store.delete_session("bulk") is True
        assert store.get_session("bulk") is None
        for table in ("pad_stats", "drill_bars", "raw_events"):
            assert (
                store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                == 0
            )
    finally:
        store.close()


def test_export_jsonl_falls_back_to_drill_bars(isolated_env):
    store = SessionStore(get_db_path())
    try:
        bars = [_bar(index) for index in range(3)]
        _save(store, "bars-only", mode="drill", bars=bars)
        out = get_db_path().parent / "bars.jsonl"
        assert store.export_session_jsonl("bars-only", out) == 3
        lines = [
            json.loads(line)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [item["bar_index"] for item in lines] == [0, 1, 2]
        assert all(item["pattern_name"] == "single_stroke" for item in lines)
    finally:
        store.close()


def test_close_is_idempotent_and_operations_fail_after_close(isolated_env):
    store = SessionStore(get_db_path())
    _save(store, "closed", total_hits=1)
    store.close()
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.list_sessions()
    with pytest.raises(RuntimeError, match="closed"):
        store.save_session(_summary("again"))


def test_schema_version_survives_repeated_reopen(isolated_env):
    path = get_db_path()
    for _ in range(3):
        store = SessionStore(path)
        store.close()
    store = SessionStore(path)
    try:
        rows = store.connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "1"
    finally:
        store.close()


@pytest.mark.parametrize("limit", [-1, -100])
def test_negative_limit_is_rejected(isolated_env, limit):
    store = SessionStore(get_db_path())
    try:
        _save(store, "one")
        with pytest.raises(ValueError, match="limit"):
            store.list_sessions(limit=limit)
    finally:
        store.close()


# ===========================================================================
# Analytics & engine stress
# ===========================================================================
def test_pad_stats_at_twenty_thousand_hits():
    events: list[HitEvent] = []
    pads = [f"pad_{index}" for index in range(12)]
    rng = random.Random(7)
    for index in range(20_000):
        pad = pads[index % len(pads)]
        events.append(
            _hit(
                index * 1_000_000,
                velocity=rng.randint(1, 127),
                pad=pad,
                group="snare" if pad.endswith("0") else "tom1",
            )
        )
    stats = compute_pad_stats(events, bins=8)
    assert len(stats) == 12
    assert sum(item.hit_count for item in stats.values()) == 20_000
    for item in stats.values():
        assert sum(item.histogram) == item.hit_count
        assert item.vel_min <= item.vel_avg <= item.vel_max
        assert item.vel_p10 <= item.vel_p90
        assert item.histogram[0] + item.histogram[-1] <= item.hit_count


def test_dynamics_two_thousand_hit_alternating_run():
    events = [_hit(index * 100_000_000, velocity=90 + index % 2 * 20) for index in range(2000)]
    runs = detect_alternating_runs(events, min_run_len=4)
    assert len(runs) == 1
    assert len(runs[0]) == 2000
    metrics = compute_dynamic_metrics(events)
    assert metrics.snare_hits == 2000
    assert metrics.alternating_runs == 1
    # Free play cannot claim hands: reported as stroke symmetry instead
    # (trailing/leading = 110/90), and hand balance stays unavailable.
    assert metrics.hand_balance_ratio is None
    assert metrics.stroke_symmetry == pytest.approx(110.0 / 90.0)
    assert metrics.alternating_strokes == 2000


def test_fatigue_long_three_group_session_invariants():
    tracker = FatigueTracker(
        window_s=10.0,
        baseline_windows=2,
        consecutive_windows=2,
        min_hits_per_window=3,
        idle_gap_s=5.0,
    )
    rng = random.Random(99)
    for window in range(40):
        start = window * 10.0
        for group in ("snare", "kick", "hihat"):
            velocity = 100 if window < 10 else max(50, 100 - window)
            for hit_index in range(6):
                offset = hit_index * 0.1 + rng.uniform(0, 0.01)
                tracker.add_event(
                    HitEvent(
                        timestamp_ns=int(round((start + offset) * 1e9)),
                        session_time_s=start + offset,
                        note=38,
                        velocity=velocity,
                        pad=f"{group}_head",
                        group=group,
                        zone="head",
                    )
                )
    tracker.add_event(
        HitEvent(
            timestamp_ns=int(400 * 1e9),
            session_time_s=400.0,
            note=48,
            velocity=90,
            pad="tom1_head",
            group="tom1",
            zone="head",
        )
    )

    snapshot = tracker.snapshot()
    assert snapshot.baseline_ready is True
    assert set(snapshot.group_states) == {"snare", "kick", "hihat"}
    for state in snapshot.group_states.values():
        assert state.current_jitter_ms >= 2.0
        assert state.velocity_drop_pct >= 0.0 or state.baseline_vel is None
    for alert in tracker.alerts:
        assert alert.velocity_drop_pct >= 15.0
        assert alert.jitter_increase_pct >= 25.0
        assert alert.timestamp_s >= 0.0
        assert "velocity down" in alert.message
    if tracker.alerts:
        assert tracker.fatigue_onset_s == pytest.approx(
            min(alert.timestamp_s for alert in tracker.alerts)
        )


def test_monitor_engine_large_stream_and_finalize(profile, tmp_path):
    events = generate_monitor_stream(
        profile,
        180.0,
        MockDrummerConfig(bpm=120.0, jitter_ms=4.0, seed=11, realtime=False),
    )
    assert len(events) > 500

    engine = MonitorEngine(profile, record_raw=True, session_id="large-monitor")
    engine.ingest_many(events)
    snapshot = engine.snapshot(now_s=180.0)
    hits = [event for event in events if isinstance(event, HitEvent)]
    assert snapshot.total_hits == len(hits)
    assert sum(item.hit_count for item in snapshot.pad_stats.values()) == len(hits)
    assert snapshot.estimated_bpm is not None
    assert 60.0 <= snapshot.estimated_bpm <= 240.0

    store = SessionStore(tmp_path / "large-monitor.db")
    try:
        summary, pad_stats = engine.finalize(store=store)
        assert summary.total_hits == len(hits)
        assert sum(item.hit_count for item in pad_stats) == len(hits)
        record = store.get_session("large-monitor")
        assert record is not None
        assert record["raw_event_count"] == len(events)
        assert record["summary"].total_hits == len(hits)
    finally:
        store.close()


def test_drill_thirty_perfect_cycles_keep_invariants(profile):
    config = DrillConfig(
        pattern_name="single_stroke",
        bpm=50.0,
        min_bpm=50.0,
        max_bpm=90.0,
        bars=1,
        adaptive=True,
        promote_bars=2,
        seed=12,
    )
    engine = DrillEngine(profile, config=config)
    cursor = 0
    for _ in range(30):
        slots = engine.start_cycle(cursor)
        for slot in slots:
            step = slot.step
            engine.ingest(
                _hit(
                    slot.expected_ns,
                    group=step.target_group,
                    pad=step.target_pad,
                    velocity=step.cue_velocity,
                    note=step.midi_note,
                )
            )
        cursor = engine._response_end_ns
        engine.advance_phase(cursor)
        results, _ = engine.evaluate_response()
        assert results
        for bar in results:
            assert bar.expected_count > 0
            assert bar.matched_count == bar.expected_count
            assert bar.miss_count == 0
            assert bar.accuracy_pct == pytest.approx(100.0)

    assert len(engine.bar_results) == 30
    assert 50.0 <= engine.bpm <= 90.0
    assert 1 <= engine.level <= engine.config.max_level
    assert engine.bpm_peak <= 90.0
    assert engine.total_hits > 0


def test_drill_scores_missing_and_extra_hits_consistently(profile):
    config = DrillConfig(
        pattern_name="single_stroke", bpm=120.0, bars=1, adaptive=False, seed=13
    )
    engine = DrillEngine(profile, config=config)
    slots = engine.start_cycle(0)
    # Keep only every second slot and rush it by 8 ms; add off-grid extras.
    for index, slot in enumerate(slots):
        if index % 2 == 0:
            step = slot.step
            engine.ingest(
                _hit(
                    slot.expected_ns + 8_000_000,
                    group=step.target_group,
                    pad=step.target_pad,
                    velocity=step.cue_velocity,
                    note=step.midi_note,
                )
            )
    engine.ingest(
        _hit(engine._response_start_ns + 50_000_000, group="tom1", velocity=60)
    )
    engine.ingest(
        _hit(engine._response_start_ns + 900_000_000, group="tom1", velocity=60)
    )
    engine.advance_phase(engine._response_end_ns)
    results, _ = engine.evaluate_response()

    assert len(results) == 1
    bar = results[0]
    assert bar.expected_count == len(slots)
    assert bar.matched_count + bar.miss_count == bar.expected_count
    assert bar.tight_count + bar.good_count <= bar.matched_count
    assert bar.extra_count >= 2
    expected_accuracy = 100.0 * (bar.tight_count + bar.good_count) / bar.expected_count
    assert bar.accuracy_pct == pytest.approx(expected_accuracy)


def test_generate_monitor_stream_is_sorted_clipped_and_type_rich(profile):
    duration = 45.0
    events = generate_monitor_stream(
        profile,
        duration,
        MockDrummerConfig(bpm=128.0, jitter_ms=5.0, seed=21, realtime=False),
    )
    assert events
    times = [event.session_time_s for event in events]
    assert times == sorted(times)
    assert all(0.0 <= when <= duration for when in times)
    kinds = {type(event).__name__ for event in events}
    assert {"HitEvent", "PedalEvent"}.issubset(kinds)
    assert "ChokeEvent" in kinds


def test_generate_drill_response_extremes(profile):
    pattern = generate_pattern("single_stroke", bars=1, level=1)
    slots = build_grid_slots(pattern, 0, 120.0)
    config = MockDrummerConfig(bpm=120.0, jitter_ms=0.0, realtime=False, seed=3)

    assert generate_drill_response(slots, profile, config, miss_prob=1.0) == []
    extra = generate_drill_response(slots, profile, config, extra_prob=1.0)
    assert len(extra) > len(slots)
    first = generate_drill_response(slots, profile, config, extra_prob=0.5)
    second = generate_drill_response(slots, profile, config, extra_prob=0.5)
    assert [(hit.timestamp_ns, hit.note) for hit in first] == [
        (hit.timestamp_ns, hit.note) for hit in second
    ]

    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError):
            generate_drill_response(slots, profile, config, miss_prob=bad)
        with pytest.raises(ValueError):
            generate_drill_response(slots, profile, config, extra_prob=bad)


def test_grid_slots_stay_inside_pattern_duration_and_are_monotonic():
    for name in PATTERN_NAMES:
        pattern = generate_pattern(name, bars=3, level=5, seed=5)
        start = 5_000_000_000
        bpm = 173.0
        slots = build_grid_slots(pattern, start, bpm)
        beat_ns = 60_000_000_000.0 / bpm
        assert slots
        assert all(slot.expected_ns >= start for slot in slots)
        assert [slot.expected_ns for slot in slots] == sorted(
            slot.expected_ns for slot in slots
        )
        assert [slot.bar_index for slot in slots] == sorted(
            slot.bar_index for slot in slots
        )
        for slot in slots:
            assert slot.expected_ns == start + int(
                round(slot.step.bar_offset_beats * beat_ns)
            )
            assert 0 <= slot.bar_index < pattern.bars


def test_estimate_bpm_survives_sparse_outliers():
    hits = [_hit(index * 500_000_000) for index in range(24)]
    # Insert two doubled gaps (half-time outliers) but keep the pulse dominant.
    shifted: list[HitEvent] = []
    extra = 0
    for index, hit in enumerate(hits):
        if index in (5, 15):
            extra += 500_000_000
        shifted.append(_hit(hit.timestamp_ns + extra))
    estimate = estimate_bpm(shifted)
    assert estimate is not None
    assert estimate == pytest.approx(120.0, abs=6.0)


def test_align_thousand_slot_grid_is_one_to_one():
    slots = [_slot(index, index * 125_000_000) for index in range(1000)]
    hits = [
        _hit(slot.expected_ns + (index % 5 - 2) * 1_000_000)
        for index, slot in enumerate(slots)
    ]
    hits.extend(_hit(2_000_000_000_000 + index) for index in range(50))

    results = align_hits_to_grid(slots, hits, window_ms=20.0)
    matched_hits = [result.hit for result in results if result.hit is not None]
    assert len(matched_hits) == len({id(hit) for hit in matched_hits})
    matched = [result for result in results if result.slot is not None]
    assert len(matched) == 1000
    assert all(
        result.classification != TIMING_MISS for result in matched
    )
    extras = [r for r in results if r.classification == TIMING_EXTRA]
    assert len(extras) >= 50

    bar = score_bar(0, "single_stroke", 120.0, 1, slots, results)
    assert bar.expected_count == 1000
    assert bar.matched_count == 1000


# ===========================================================================
# Renderer stress at compact widths
# ===========================================================================
def _rendered(renderable, width: int = 80) -> str:
    console = Console(
        record=True, width=width, force_terminal=False, color_system=None
    )
    console.print(renderable)
    return console.export_text()


def test_sparkline_long_series_downsamples_without_crashing():
    values = [math.sin(index / 13.0) * 100 + 100 for index in range(10_000)]
    line = sparkline(values, width=80)
    assert len(line) == 80
    assert set(line).issubset(set("▁▂▃▄▅▆▇█"))


def test_pad_heatmap_many_pads_renders_at_narrow_width():
    stats = [
        _pad(f"pad_{index:02d}", "snare", 1000 - index * 37)
        for index in range(12)
    ]
    text = _rendered(render_pad_heatmap(stats, total_hits=sum(s.hit_count for s in stats)), width=70)
    assert "Pad Heatmap" in text
    assert "pad_00" in text


def test_session_summary_many_bars_renders_at_narrow_width():
    bars = [_bar(index) for index in range(50)]
    text = _rendered(
        render_session_summary(
            _summary("stress-summary", mode="drill", total_hits=800),
            [_pad("snare_head", "snare", 800)],
            bars,
        ),
        width=60,
    )
    assert "Session Recap" in text
    assert "Drill Bars" in text


def test_stats_report_many_sessions_renders_at_narrow_width():
    sessions = [
        _summary(
            f"sess-{index:03d}",
            mode="drill" if index % 2 else "monitor",
            started=datetime.now(timezone.utc) - timedelta(hours=index),
            total_hits=index,
        )
        for index in range(60)
    ]
    report = {
        "session_count": 60,
        "total_hits": sum(s.total_hits for s in sessions),
        "total_duration_s": sum(s.duration_s for s in sessions),
        "peak_bpm": 190.0,
        "avg_jitter_ms": 6.5,
        "avg_ghost_ratio": 0.2,
        "avg_hand_balance": 0.95,
        "jitter_trend": [index % 9 for index in range(60)],
        "bpm_trend": [100 + index for index in range(60)],
        "sessions": sessions,
        "top_pads": [(f"pad_{index}", 1000 - index) for index in range(10)],
    }
    text = _rendered(render_stats_report(report, window_label="30d"), width=65)
    assert "Practice Stats" in text
    assert "Recent Sessions" in text


@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_pattern_strip_renders_every_pattern_at_tmux_width(name):
    pattern = generate_pattern(name, bars=2, level=5, seed=6)
    text = _rendered(render_pattern_strip(pattern, active_slot=3), width=80)
    assert "Drill Pattern" in text
    assert name in text
    assert "^" in text


def test_probe_renderers_survive_extreme_values():
    events = [
        _hit(0, velocity=0, hihat_cc4=0, position_cc=0),
        _hit(1_000_000_000, velocity=127, hihat_cc4=127, position_cc=127),
        PedalEvent(timestamp_ns=0, session_time_s=0.0, control=4, value=0),
        PedalEvent(timestamp_ns=0, session_time_s=0.0, control=4, value=127),
        ChokeEvent(
            timestamp_ns=0, session_time_s=0.0, note=49, pad="crash1_bow", pressure=0
        ),
    ]
    for event in events:
        text = _rendered(render_probe_event(event), width=60)
        assert text.strip()


def test_timing_gauge_with_ten_thousand_deltas():
    deltas = [((index % 101) - 50) * 1.7 for index in range(10_000)]
    rendered = _rendered(timing_gauge(deltas), width=80)
    lines = rendered.splitlines()
    assert len(lines) == 2
    assert "EARLY" in lines[0]
    assert len(lines[1]) == 41


# ===========================================================================
# CLI stress & regressions
# ===========================================================================
def test_cli_drill_twelve_cycles_persists_all_bars(isolated_env):
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--cycles",
            "12",
            "--bars",
            "1",
            "--pattern",
            "single_stroke",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("Bar Results") == 12

    store = SessionStore(get_db_path())
    try:
        session = store.list_sessions()[0]
        record = store.get_session(session.session_id)
        assert record is not None
        assert len(record["drill_bars"]) == 12
        # ``bar_index`` is cumulative across cycles in the session.
        assert [bar.bar_index for bar in record["drill_bars"]] == list(range(12))
        assert session.total_hits > 0
        assert session.duration_s >= 0.0
    finally:
        store.close()


def test_cli_probe_count_one_stops_after_exactly_one_event(isolated_env):
    result = runner.invoke(cli_app, ["probe", "--mock", "--count", "1"])
    assert result.exit_code == 0, result.output
    assert sum(result.output.count(tag) for tag in ("HIT", "PEDAL", "CHOKE")) == 1


def test_cli_export_jsonl_uses_drill_bars_when_no_raw(isolated_env):
    store = SessionStore(get_db_path())
    try:
        _save(store, "bar-session", mode="drill", bars=[_bar(i) for i in range(2)])
    finally:
        store.close()

    out = get_db_path().parent / "bar-export.jsonl"
    result = runner.invoke(
        cli_app,
        [
            "export",
            "bar-session",
            "--format",
            "jsonl",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert json.loads(lines[0])["bar_index"] == 0


def test_cli_validates_profile_before_creating_database(isolated_env):
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--profile",
            "missing-kit",
            "--cycles",
            "1",
        ],
    )
    assert result.exit_code != 0
    assert "not found" in result.output
    assert not get_db_path().exists()


# ===========================================================================
# MIDI parser fuzz / regressions
# ===========================================================================
def test_parser_fuzz_two_thousand_frames_never_raises(profile):
    rng = random.Random(1234)
    parser = MidiParser(profile, start_ns=1_000_000_000, debounce_ms=3.0)
    base_ns = 1_000_000_000
    for index in range(2000):
        timestamp = base_ns + rng.randint(0, 5_000_000_000)
        msg_type = rng.choice(
            ["note_on", "note_off", "control_change", "polytouch"]
        )
        if msg_type in {"note_on", "note_off"}:
            frame = RawMidiFrame(
                timestamp_ns=timestamp,
                msg_type=msg_type,
                note=rng.randint(0, 127),
                velocity=rng.randint(0, 127),
                channel=rng.randint(0, 15),
            )
        elif msg_type == "control_change":
            frame = RawMidiFrame(
                timestamp_ns=timestamp,
                msg_type=msg_type,
                control=rng.randint(0, 127),
                value=rng.randint(-20, 200),
                channel=rng.randint(0, 15),
            )
        else:
            frame = RawMidiFrame(
                timestamp_ns=timestamp,
                msg_type=msg_type,
                note=rng.randint(0, 127),
                value=rng.randint(-20, 200),
                channel=rng.randint(0, 15),
            )
        event = parser.parse(frame)
        if isinstance(event, HitEvent):
            assert 1 <= event.velocity <= 127
            assert event.pad
            assert event.group


def test_parser_clamps_negative_session_time_to_zero(profile):
    parser = MidiParser(profile, start_ns=1_000_000_000)
    event = parser.parse(
        RawMidiFrame(
            timestamp_ns=1_000_000_000 - 5_000_000_000,
            msg_type="note_on",
            note=38,
            velocity=90,
        )
    )
    assert isinstance(event, HitEvent)
    assert event.session_time_s == 0.0


def test_parser_debounce_is_scoped_per_channel(profile):
    parser = MidiParser(profile, start_ns=0, debounce_ms=10.0)
    first = parser.parse(
        RawMidiFrame(
            timestamp_ns=1_000_000_000,
            msg_type="note_on",
            note=38,
            velocity=90,
            channel=9,
        )
    )
    second = parser.parse(
        RawMidiFrame(
            timestamp_ns=1_000_000_000,
            msg_type="note_on",
            note=38,
            velocity=90,
            channel=0,
        )
    )
    assert isinstance(first, HitEvent)
    assert isinstance(second, HitEvent)


def test_parser_reset_clears_state_and_debounce(profile):
    parser = MidiParser(profile, start_ns=0, debounce_ms=1000.0)
    parser.parse(
        RawMidiFrame(
            timestamp_ns=1_000_000_000,
            msg_type="control_change",
            control=4,
            value=80,
        )
    )
    assert parser.hihat_cc4 == 80
    assert parser.parse(
        RawMidiFrame(
            timestamp_ns=1_100_000_000, msg_type="note_on", note=38, velocity=90
        )
    ) is not None
    parser.reset(start_ns=1_150_000_000)
    assert parser.hihat_cc4 is None
    assert parser.position_cc is None
    # Same note + same timestamp is accepted again because debounce state reset.
    assert parser.parse(
        RawMidiFrame(
            timestamp_ns=1_100_000_000, msg_type="note_on", note=38, velocity=90
        )
    ) is not None


# ===========================================================================
# TUI long-run regressions
# ===========================================================================
async def test_monitor_many_ticks_and_finalize_once(profile, tmp_path):
    from drum_bench.midi import MockMidiSource
    from drum_bench.ui.tui import MonitorApp

    engine = MonitorEngine(profile, session_id="stress-monitor")
    source = MockMidiSource(
        profile,
        MockDrummerConfig(bpm=220.0, jitter_ms=0.0, realtime=False, seed=4),
    )
    store = SessionStore(tmp_path / "stress-monitor.db")
    app = MonitorApp(engine, source, store=store, refresh_hz=1.0)
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for _ in range(30):
                app._tick()
            assert app.last_snapshot is not None
            assert engine.total_hits > 0
            await pilot.press("q")
            await pilot.pause()
        assert app.final_summary is not None
        assert len(store.list_sessions()) == 1
    finally:
        store.close()


async def test_drill_ticks_while_paused_are_side_effect_free(profile, tmp_path):
    from drum_bench.ui.tui import DrillApp

    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=120.0, bars=1),
        session_id="stress-drill",
    )
    store = SessionStore(tmp_path / "stress-drill.db")
    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=120.0, jitter_ms=0.0, realtime=False, seed=5
        ),
        refresh_hz=1.0,
    )
    try:
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert engine.paused is True
            cycle_before = engine.cycle_index
            for _ in range(20):
                app._tick()
            assert engine.cycle_index == cycle_before
            assert engine.bar_results == []
            await pilot.press("q")
            await pilot.pause()
        assert app.final_summary is not None
        assert len(store.list_sessions()) == 1
    finally:
        store.close()
