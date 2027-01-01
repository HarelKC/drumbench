"""Regression tests locking down every issue uncovered in the code audit."""

from __future__ import annotations

import queue
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from drum_bench.analysis.dynamics import (
    DynamicsTracker,
    compute_dynamic_metrics,
    compute_pad_stats,
    compute_sticking_hand_balance,
)
from drum_bench.analysis.fatigue import FatigueTracker
from drum_bench.analysis.timing import align_hits_to_grid, estimate_bpm, score_bar
from drum_bench.cli import _run_drill_cycles
from drum_bench.cli import app as cli_app
from drum_bench.config import get_user_profiles_dir
from drum_bench.db import SessionStore
from drum_bench.engine import DrillConfig, DrillEngine, DrillPhase, MonitorEngine
from drum_bench.midi.clock import HybridCueScheduler
from drum_bench.midi.generator import build_grid_slots, generate_pattern
from drum_bench.midi.listener import MidiParser, mido_msg_to_frame
from drum_bench.midi.mock import (
    MockDrummerConfig,
    MockMidiSource,
    generate_drill_response,
    generate_monitor_stream,
)
from drum_bench.models import (
    HitEvent,
    KitProfile,
    PadSpec,
    RawMidiFrame,
    SessionSummary,
)
from drum_bench.profiles import load_profile, parse_profile_dict
from drum_bench.ui.tui import DrillApp, _fatigue_panel, _pedal_panel

runner = CliRunner()


def _hit(
    ts_ns: int,
    *,
    group: str = "snare",
    pad: str | None = None,
    velocity: int = 100,
    note: int = 38,
) -> HitEvent:
    resolved_pad = pad or ("kick" if group == "kick" else f"{group}_head")
    return HitEvent(
        timestamp_ns=ts_ns,
        session_time_s=ts_ns / 1_000_000_000.0,
        note=note,
        velocity=velocity,
        pad=resolved_pad,
        group=group,
        zone="head",
    )


# ---------------------------------------------------------------------------
# 1. Config & Profile fixes
# ---------------------------------------------------------------------------


def test_get_user_profiles_dir_ensure_creates_profiles_leaf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "cfg"
    monkeypatch.setenv("DRUM_BENCH_CONFIG_DIR", str(cfg_root))

    profiles_dir = get_user_profiles_dir(ensure=True)
    assert profiles_dir == cfg_root / "profiles"
    assert profiles_dir.is_dir()


def test_user_profile_overrides_builtin_roland_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "cfg"
    monkeypatch.setenv("DRUM_BENCH_CONFIG_DIR", str(cfg_root))
    profiles_dir = get_user_profiles_dir(ensure=True)

    override = profiles_dir / "roland_default.yaml"
    override.write_text(
        """
name: roland_default
description: User customized override
hihat_cc: 4
hihat_invert: true
positional_cc: 2
notes:
  36: {pad: kick, group: kick, zone: head}
  38: {pad: custom_snare, group: snare, zone: head}
""",
        encoding="utf-8",
    )

    loaded = load_profile("roland_default")
    assert loaded.description == "User customized override"
    assert loaded.hihat_invert is True
    assert loaded.positional_cc == 2
    assert loaded.lookup_note(38).pad == "custom_snare"


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("hihat_cc", -1),
        ("hihat_cc", 128),
        ("positional_cc", -5),
        ("positional_cc", 200),
    ],
)
def test_profile_rejects_out_of_range_cc(field: str, bad_value: int) -> None:
    data: dict[str, Any] = {
        "name": "bad_cc",
        "notes": {36: {"pad": "kick", "group": "kick", "zone": "head"}},
        field: bad_value,
    }
    with pytest.raises(ValueError, match="between 0 and 127"):
        parse_profile_dict(data)


def test_roland_and_yamaha_ride_bell_53_edge_59_and_hihat_zones() -> None:
    roland = load_profile("roland_default")
    assert roland.lookup_note(53) == PadSpec(pad="ride_bell", group="ride", zone="bell")
    assert roland.lookup_note(59) == PadSpec(pad="ride_edge", group="ride", zone="edge")
    assert roland.lookup_note(46) == PadSpec(pad="hihat_open_bow", group="hihat", zone="open_bow")
    assert roland.lookup_note(26) == PadSpec(pad="hihat_open_edge", group="hihat", zone="open_edge")
    assert roland.lookup_note(42) == PadSpec(pad="hihat_closed_bow", group="hihat", zone="closed_bow")
    assert roland.lookup_note(22) == PadSpec(pad="hihat_closed_edge", group="hihat", zone="closed_edge")

    yamaha = load_profile("yamaha_dtx")
    assert yamaha.lookup_note(53) == PadSpec(pad="ride_bell", group="ride", zone="bell")
    assert yamaha.lookup_note(59) == PadSpec(pad="ride_edge", group="ride", zone="edge")


# ---------------------------------------------------------------------------
# 2. MIDI ingestion, HybridCueScheduler, generator & mock fixes
# ---------------------------------------------------------------------------


def test_parser_does_not_leak_cc4_or_cc16_onto_unrelated_pads() -> None:
    roland = load_profile("roland_default")
    parser = MidiParser(roland, start_ns=0)

    parser.parse(RawMidiFrame(1_000, "control_change", control=4, value=88))
    parser.parse(RawMidiFrame(2_000, "control_change", control=16, value=55))

    kick = parser.parse(RawMidiFrame(3_000, "note_on", note=36, velocity=100))
    tom = parser.parse(RawMidiFrame(4_000, "note_on", note=48, velocity=95))
    snare = parser.parse(RawMidiFrame(5_000, "note_on", note=38, velocity=105))
    hihat = parser.parse(RawMidiFrame(6_000, "note_on", note=42, velocity=80))

    assert isinstance(kick, HitEvent)
    assert kick.hihat_cc4 is None
    assert kick.position_cc is None

    assert isinstance(tom, HitEvent)
    assert tom.hihat_cc4 is None
    assert tom.position_cc is None

    assert isinstance(snare, HitEvent)
    assert snare.hihat_cc4 is None
    assert snare.position_cc == 55

    assert isinstance(hihat, HitEvent)
    assert hihat.hihat_cc4 == 88
    # The TD-25 documents strike position for snare/ride/AUX only; a hi-hat
    # must not inherit the last snare position from the controller cache.
    assert hihat.position_cc is None


def test_mido_msg_to_frame_preserves_channel_zero_and_defaults_none() -> None:
    class _FakeMsg:
        type = "note_on"
        note = 36
        velocity = 100

        def __init__(self, channel: int | None) -> None:
            self.channel = channel

    ch0 = mido_msg_to_frame(_FakeMsg(0), 1000)
    assert ch0 is not None and ch0.channel == 0

    ch_none = mido_msg_to_frame(_FakeMsg(None), 1000)
    assert ch_none is not None and ch_none.channel == 9


class _RecordingSender:
    def __init__(self) -> None:
        self.sent: list[tuple[int, int, int]] = []  # (actual_ns, note, vel)
        self.closed = False

    def send_note(
        self,
        note: int,
        velocity: int,
        channel: int = 9,
        duration_s: float = 0.03,
    ) -> bool:
        self.sent.append((time.perf_counter_ns(), note, velocity))
        return True

    def close(self) -> None:
        self.closed = True


def test_hybrid_cue_scheduler_dispatches_accurately_and_cancels() -> None:
    sender = _RecordingSender()
    muted = False
    with HybridCueScheduler(sender, muted_fn=lambda: muted) as scheduler:  # type: ignore[arg-type]
        base = time.perf_counter_ns() + 25_000_000  # +25 ms
        targets = [
            (base, 37, 108),
            (base + 30_000_000, 38, 100),
            (base + 60_000_000, 36, 104),
        ]
        scheduler.schedule(targets)
        time.sleep(0.14)
        assert len(sender.sent) == 3
        assert [note for _, note, _ in sender.sent] == [37, 38, 36]
        # Every cue should fire within a tight jitter margin (well below 15 ms).
        for (actual_ns, _, _), (target_ns, _, _) in zip(sender.sent, targets):
            error_ms = abs(actual_ns - target_ns) / 1_000_000.0
            assert error_ms < 12.0

        # Schedule far-future cues and cancel before they fire.
        before = len(sender.sent)
        far = time.perf_counter_ns() + 200_000_000
        scheduler.schedule([(far, 49, 110)])
        scheduler.cancel()
        time.sleep(0.05)
        assert len(sender.sent) == before


def test_paradiddle_and_polyrhythms_scale_across_levels() -> None:
    para_accents = []
    for level in range(1, 6):
        pat = generate_pattern("paradiddle", bars=1, level=level)
        accents = tuple(
            s.subdivision_index for s in pat.steps if s.accent and s.target_group != "kick"
        )
        para_accents.append(accents)
    # Every level 1..5 produces distinct accent placement.
    assert len(set(para_accents)) == 5

    # Polyrhythm 3:2 and 5:4 must gain complexity at higher levels.
    for name in ("polyrhythm_3_2", "polyrhythm_5_4"):
        l1 = generate_pattern(name, bars=1, level=1)
        l2 = generate_pattern(name, bars=1, level=2)
        l3 = generate_pattern(name, bars=1, level=3)
        l4 = generate_pattern(name, bars=1, level=4)
        assert len(l1.steps) < len(l2.steps) < len(l3.steps) < len(l4.steps)


def test_mock_drill_response_uses_custom_profile_notes() -> None:
    custom = KitProfile(
        name="custom_non_gm",
        description="Remapped notes",
        device_match=("Custom",),
        hihat_cc=4,
        hihat_invert=False,
        positional_cc=None,
        choke_aftertouch=False,
        notes={
            70: PadSpec(pad="kick", group="kick", zone="head"),
            71: PadSpec(pad="snare_head", group="snare", zone="head"),
            72: PadSpec(pad="hihat_closed", group="hihat", zone="closed"),
        },
    )
    pattern = generate_pattern("single_stroke", bars=1, level=1)
    slots = build_grid_slots(pattern, start_ns=0, bpm=120.0)
    hits = generate_drill_response(
        slots, custom, MockDrummerConfig(bpm=120.0, jitter_ms=0.0, seed=1)
    )
    assert len(hits) == len(slots)
    assert all(hit.note == 71 for hit in hits)
    assert all(hit.pad == "snare_head" for hit in hits)


def test_mock_midi_source_bar_counter_advances_across_sections() -> None:
    roland = load_profile("roland_default")
    source = MockMidiSource(
        roland,
        MockDrummerConfig(bpm=180.0, jitter_ms=0.0, realtime=False, seed=7),
    )
    # Use small section_bars=1 to force multiple section iterations quickly.
    source._section_bars = 1
    with source:
        time.sleep(0.08)
        events = source.drain()
    # If bar_counter did not increment, bar 0 (rock) would repeat forever and
    # bar_index % 3 == 1 (crash1 + ChokeEvent) would NEVER appear.
    from drum_bench.models import ChokeEvent

    assert any(isinstance(e, ChokeEvent) for e in events)


# ---------------------------------------------------------------------------
# 3. Analytics fixes: BPM octave disambiguation, per-group window, L/R, cache, flush
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpm", [85.0, 100.0, 110.0, 125.0])
def test_estimate_bpm_avoids_double_time_on_real_grooves(bpm: float) -> None:
    roland = load_profile("roland_default")
    stream = generate_monitor_stream(
        roland,
        duration_s=12.0,
        config=MockDrummerConfig(bpm=bpm, jitter_ms=4.0, seed=42),
    )
    hits = [e for e in stream if isinstance(e, HitEvent)]
    estimated = estimate_bpm(hits)
    assert estimated is not None
    assert estimated == pytest.approx(bpm, abs=5.0)


def test_align_hits_per_group_window_preserves_polyrhythm_tolerance() -> None:
    # 5:4 at 160 BPM: ride at beat 0.8 (300 ms) and snare at beat 1.0 (375 ms)
    # are only 75 ms apart across DIFFERENT groups. A global min-gap window
    # would shrink to 33.75 ms, missing a 40 ms ride hit even though same-group
    # ride slots are 300 ms apart.
    pattern = generate_pattern("polyrhythm_5_4", bars=1, level=1)
    slots = build_grid_slots(pattern, start_ns=0, bpm=160.0)
    ride_slots = [s for s in slots if s.step.target_group == "ride"]
    late_ride_hit = _hit(
        ride_slots[1].expected_ns + 40_000_000,
        group="ride",
        pad="ride_bow",
        note=51,
    )
    results = align_hits_to_grid(slots, [late_ride_hit], match_group=True)
    matched = [r for r in results if r.hit is late_ride_hit]
    assert len(matched) == 1
    assert matched[0].slot == ride_slots[1]
    assert matched[0].delta_ms == pytest.approx(40.0, abs=0.1)


def test_hand_balance_is_drill_only_and_monitor_reports_stroke_symmetry() -> None:
    # R=100, L=80 alternating snare strokes (leading with right hand).
    # Free play has no sticking labels, so monitor mode must refuse to claim a
    # hand balance; drill mode, which knows the sticking, still reports it.
    hits = [
        _hit(i * 125_000_000, velocity=100 if i % 2 == 0 else 80)
        for i in range(8)
    ]
    monitor_metrics = compute_dynamic_metrics(hits)
    assert monitor_metrics.hand_balance_ratio is None
    assert monitor_metrics.right_avg_vel is None
    assert monitor_metrics.left_avg_vel is None
    assert monitor_metrics.stroke_symmetry == pytest.approx(0.8)

    pattern = generate_pattern("single_stroke", bars=1, level=1)
    slots = build_grid_slots(pattern, start_ns=0, bpm=120.0)[:8]
    aligned = align_hits_to_grid(slots, hits)
    drill_ratio, drill_left, drill_right = compute_sticking_hand_balance(aligned)
    assert drill_right == pytest.approx(100.0)
    assert drill_left == pytest.approx(80.0)
    assert drill_ratio == pytest.approx(0.8)


def test_dynamics_tracker_incremental_matches_pure_functions() -> None:
    roland = load_profile("roland_default")
    stream = generate_monitor_stream(
        roland,
        duration_s=8.0,
        config=MockDrummerConfig(bpm=115.0, jitter_ms=5.0, seed=11),
    )
    hits = [e for e in stream if isinstance(e, HitEvent)]
    tracker = DynamicsTracker()
    for hit in hits:
        tracker.add_event(hit)

    assert tracker.pad_stats() == compute_pad_stats(hits)
    assert tracker.metrics() == compute_dynamic_metrics(hits)
    # Calling twice without new hits must hit the cache and remain identical.
    cached_metrics = tracker.metrics()
    assert tracker.metrics() is cached_metrics


def test_fatigue_tracker_flush_captures_final_window_on_monitor_finalize() -> None:
    roland = load_profile("roland_default")
    engine = MonitorEngine(
        roland,
        fatigue_window_s=10.0,
        fatigue_baseline_windows=2,
    )
    # Two crisp baseline windows: [0..10s), [10..20s)
    for w in range(2):
        for i in range(10):
            ts_ns = int((w * 10.0 + i * 0.1) * 1_000_000_000)
            engine.ingest(_hit(ts_ns, velocity=100))

    # Two degraded windows: [20..30s) and final [30..40s) with NO trailing hit at >= 40s!
    for w in (2, 3):
        t_s = w * 10.0
        for i in range(10):
            engine.ingest(_hit(int(t_s * 1_000_000_000), velocity=70))
            t_s += 0.08 if i % 2 == 0 else 0.12

    # Without flush(), window 3 wouldn't be evaluated yet!
    summary, _ = engine.finalize()
    assert summary.fatigue_onset_s == pytest.approx(20.0)
    # Repeated flush is a safe no-op.
    assert engine._fatigue.flush() == []


# ---------------------------------------------------------------------------
# 4. DrillEngine, DrillApp pause alignment, headless clicks, storage & CLI
# ---------------------------------------------------------------------------


def test_drill_mid_cycle_bpm_change_does_not_mislabel_scored_bar() -> None:
    roland = load_profile("roland_default")
    engine = DrillEngine(
        roland,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1, adaptive=False),
    )
    slots = engine.start_cycle(0, include_count_in=False)
    # Player bumps BPM mid-cycle; current cycle was still played at 100 BPM.
    engine.adjust_bpm(15.0)
    assert engine.bpm == 115.0

    hits = [_hit(slot.expected_ns, velocity=95) for slot in slots]
    bars, _ = engine.evaluate_response(hits)
    assert len(bars) == 1
    assert bars[0].bpm == pytest.approx(100.0)


async def test_drill_app_pause_resume_keeps_live_perf_counter_hits_aligned(
    tmp_path: Path,
) -> None:
    """Pause/resume must shift the engine grid so live perf_counter_ns hits score 100%."""
    roland = load_profile("roland_default")
    fake_now = [10_000_000_000]  # 10s monotonic start

    def fake_clock() -> int:
        return fake_now[0]

    class _QueueSource:
        port_name = "Live Fake TD-25"

        def __init__(self) -> None:
            self._q: queue.Queue[HitEvent] = queue.Queue()
            self.started = False
            self.stopped = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def push(self, hit: HitEvent) -> None:
            self._q.put(hit)

        def drain(self) -> list[HitEvent]:
            out: list[HitEvent] = []
            while True:
                try:
                    out.append(self._q.get_nowait())
                except queue.Empty:
                    return out

    source = _QueueSource()
    engine = DrillEngine(
        roland,
        config=DrillConfig(
            pattern_name="single_stroke",
            bpm=120.0,
            bars=1,
            play_along=True,
            adaptive=False,
        ),
    )
    app = DrillApp(
        engine,
        source=source,  # type: ignore[arg-type]
        mock_mode=False,
        refresh_hz=1.0,
        clock_fn=fake_clock,
    )
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        original_start = engine.response_slots[0].expected_ns

        # Pause at t=10.5s, hold for 5 full seconds, resume at t=15.5s.
        fake_now[0] += 500_000_000
        await pilot.press("space")
        await pilot.pause()
        assert engine.paused is True

        fake_now[0] += 5_000_000_000  # 5 second real-world pause!
        await pilot.press("space")
        await pilot.pause()
        assert engine.paused is False

        # Grid must have shifted by exactly +5s so live perf_counter_ns hits match!
        assert engine.response_slots[0].expected_ns == original_start + 5_000_000_000

        # Emit "real hardware" hits stamped at live clock times matching shifted slots.
        for slot in engine.response_slots:
            source.push(_hit(slot.expected_ns + 2_000_000, velocity=100))

        schedule = app._schedule
        assert schedule is not None
        fake_now[0] = schedule.response_end_ns + 1
        app._tick()

        assert len(engine.bar_results) == 1
        assert engine.bar_results[0].accuracy_pct == pytest.approx(100.0)
        assert engine.bar_results[0].matched_count == len(engine.response_slots)

        await pilot.press("q")
        await pilot.pause()


def test_headless_live_drill_sends_midi_out_cues() -> None:
    roland = load_profile("roland_default")
    engine = DrillEngine(
        roland,
        config=DrillConfig(
            pattern_name="single_stroke",
            bpm=600.0,  # fast tempo so a full 1-bar cycle completes in ~1.2s
            bars=1,
            play_along=True,
            adaptive=False,
        ),
    )
    sender = _RecordingSender()

    class _EmptySource:
        def drain(self) -> list[HitEvent]:
            return []

    _run_drill_cycles(
        engine,
        cycles=1,
        mock=False,
        mock_config=MockDrummerConfig(bpm=600.0),
        source=_EmptySource(),  # type: ignore[arg-type]
        sender=sender,  # type: ignore[arg-type]
    )
    # Count-in (4 beats) + response (4 beats) = 8 click cues expected.
    assert len(sender.sent) >= 6
    assert all(note == 37 for _, note, _ in sender.sent)


def test_storage_normalizes_z_timestamps_for_range_queries(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "tz.db")
    try:
        now = datetime.now(timezone.utc)
        z_str = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        summary = SessionSummary(
            session_id="z-session",
            mode="monitor",
            profile="roland_default",
            started_at=z_str,
            ended_at=z_str,
            duration_s=10.0,
            total_hits=5,
        )
        store.save_session(summary)
        loaded = store.get_session("z-session")
        assert loaded is not None
        assert loaded["summary"].started_at.endswith("+00:00")
        assert len(store.list_sessions(last="2h")) == 1
    finally:
        store.close()


def test_tui_fatigue_and_pedal_panels_respect_profile_and_severity() -> None:
    from drum_bench.models import FatigueGroupState, FatigueSnapshot
    from drum_bench.engine.monitor import MonitorSnapshot
    from drum_bench.models import DynamicMetrics

    snap = FatigueSnapshot(
        baseline_ready=True,
        group_states={
            "snare": FatigueGroupState(
                group="snare",
                baseline_vel=100.0,
                baseline_jitter_ms=4.0,
                current_vel=102.0,
                current_jitter_ms=4.0,
                velocity_drop_pct=-2.0,
                jitter_increase_pct=0.0,
                fatigued=False,
            )
        },
        alerts=[],
    )
    console = Console(record=True, width=80, force_terminal=True)
    console.print(_fatigue_panel(snap))
    # Healthy negative drop must NOT be styled red.
    assert "\x1b[31m-2%" not in console.export_text(styles=True)

    mon = MonitorSnapshot(
        session_id="s1",
        elapsed_s=1.0,
        total_hits=0,
        estimated_bpm=None,
        latest_hihat_cc4=50,
        latest_position_cc=None,
        choke_count=0,
        pad_stats={},
        dynamics=DynamicMetrics(0, 0, 0, 0, 0, 0.0, 0.0, None, None, None),
        fatigue=snap,
        recent_hits=(),
    )
    c2 = Console(record=True, width=80)
    c2.print(_pedal_panel(mon, positional_cc=None))
    assert "disabled" in c2.export_text()

    c3 = Console(record=True, width=80)
    c3.print(_pedal_panel(mon, positional_cc=2))
    assert "CC#2" in c3.export_text()


def test_cli_new_flags_monitor_bpm_drill_seed_and_stats_last_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cli-audit.db"
    res1 = runner.invoke(
        cli_app,
        [
            "monitor",
            "--mock",
            "--bpm",
            "120",
            "--no-tui",
            "--duration",
            "0.2",
            "--db",
            str(db_path),
        ],
    )
    assert res1.exit_code == 0, res1.output

    res2 = runner.invoke(
        cli_app,
        [
            "drill",
            "--pattern",
            "syncopated_groove",
            "--mock",
            "--no-tui",
            "--cycles",
            "1",
            "--bars",
            "1",
            "--bpm",
            "100",
            "--seed",
            "77",
            "--db",
            str(db_path),
        ],
    )
    assert res2.exit_code == 0, res2.output

    res3 = runner.invoke(
        cli_app,
        ["stats", "--last", "all", "--db", str(db_path)],
    )
    assert res3.exit_code == 0, res3.output
    assert "Sessions" in res3.output
    assert "all" in res3.output
