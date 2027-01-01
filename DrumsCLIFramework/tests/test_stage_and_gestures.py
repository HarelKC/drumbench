"""Tests for distraction-free stage mode and hands-free pad gestures."""

from __future__ import annotations

import io
import math
import time
from dataclasses import replace

import pytest
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from typer.testing import CliRunner

from drum_bench.cli import app as cli_app
from drum_bench.db import SessionStore
from drum_bench.engine import DrillConfig, DrillEngine, DrillPhase, MonitorEngine
from drum_bench.midi import (
    DEFAULT_GESTURES,
    Gesture,
    GestureAction,
    GestureDetector,
    GestureEvent,
    MockDrummerConfig,
    MockMidiSource,
)
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    HitEvent,
    MidiEvent,
    PedalEvent,
)
from drum_bench.profiles import load_profile
from drum_bench.ui import render_drill_stage, render_monitor_stage
from drum_bench.ui.tui import DrillApp, MonitorApp

runner = CliRunner()


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def render_plain(renderable: object, width: int = 80) -> str:
    console = Console(record=True, width=width, file=io.StringIO())
    console.print(renderable)
    return console.export_text(clear=False)


def make_hit(
    pad: str,
    timestamp_ns: int,
    *,
    velocity: int = 100,
    note: int = 38,
) -> HitEvent:
    group, _, zone = pad.partition("_")
    return HitEvent(
        timestamp_ns=timestamp_ns,
        session_time_s=timestamp_ns / 1_000_000_000.0,
        note=note,
        velocity=velocity,
        pad=pad,
        group=group,
        zone=zone or "head",
    )


def make_bar(**overrides: object) -> DrillBarResult:
    values: dict[str, object] = {
        "bar_index": 0,
        "pattern_name": "single_stroke",
        "bpm": 100.0,
        "level": 2,
        "expected_count": 16,
        "matched_count": 15,
        "tight_count": 10,
        "good_count": 4,
        "miss_count": 1,
        "extra_count": 0,
        "accuracy_pct": 93.75,
        "mean_offset_ms": 1.5,
        "jitter_ms": 5.0,
        "rmse_ms": 5.5,
        "hand_balance_ratio": 0.9,
        "left_offset_ms": 2.0,
        "right_offset_ms": 1.0,
    }
    values.update(overrides)
    return DrillBarResult(**values)  # type: ignore[arg-type]


class QueueSource:
    """Minimal MIDI source double exposing only drain/start/stop."""

    port_name = "Queue Source"

    def __init__(self) -> None:
        self._events: list[MidiEvent] = []
        self.started = False
        self.stopped = False

    def push(self, *events: MidiEvent) -> None:
        self._events.extend(events)

    def start(self) -> "QueueSource":
        self.started = True
        return self

    def stop(self) -> None:
        self.stopped = True

    def drain(self) -> list[MidiEvent]:
        events = self._events
        self._events = []
        return events


# ===========================================================================
# 1. GestureDetector
# ===========================================================================
def test_detector_single_hit_does_not_fire() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("hihat_pedal", 0)) is None
    assert detector.poll(1_000_000_000) is None


def test_detector_double_hit_within_window_fires_immediately() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("hihat_pedal", 0)) is None
    event = detector.feed(make_hit("hihat_pedal", 100_000_000))
    assert event is not None
    assert event.action is GestureAction.PAUSE
    assert event.pad == "hihat_pedal"
    assert event.hits == 2
    assert event.label == "double hi-hat pedal tap pauses/resumes"
    assert event.timestamp_ns == 100_000_000
    # Buffer was cleared, so a third hit starts a fresh pair.
    assert detector.feed(make_hit("hihat_pedal", 200_000_000)) is None
    assert detector.feed(make_hit("hihat_pedal", 250_000_000)) is not None


def test_detector_hits_outside_window_do_not_fire() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("hihat_pedal", 0)) is None
    # 460 ms > 450 ms window: the first hit is pruned.
    assert detector.feed(make_hit("hihat_pedal", 460_000_000)) is None
    assert detector.poll(2_000_000_000) is None


def test_detector_boundary_within_window_fires() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("hihat_pedal", 0)) is None
    # Exactly on the window edge is still inside (cutoff is inclusive).
    assert detector.feed(make_hit("hihat_pedal", 450_000_000)) is not None


def test_detector_overlapping_counts_wait_for_window_and_fire_smaller() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("snare_xstick", 0)) is None
    assert detector.feed(make_hit("snare_xstick", 100_000_000)) is None
    # The pad's largest binding window is 750 ms (the 3-hit BPM_UP binding),
    # so the 2-hit MUTE waits even past its own 500 ms window.
    assert detector.poll(600_000_000) is None
    assert detector.poll(849_000_000) is None
    event = detector.poll(850_000_000)
    assert event is not None
    assert event.action is GestureAction.MUTE
    assert event.hits == 2
    assert event.timestamp_ns == 850_000_000
    assert detector.poll(900_000_000) is None


def test_detector_triple_hit_fires_larger_binding_immediately() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("snare_xstick", 0)) is None
    assert detector.feed(make_hit("snare_xstick", 100_000_000)) is None
    event = detector.feed(make_hit("snare_xstick", 200_000_000))
    assert event is not None
    assert event.action is GestureAction.BPM_UP
    assert event.hits == 3
    assert event.timestamp_ns == 200_000_000
    assert detector.poll(5_000_000_000) is None


def test_detector_slow_hits_do_not_accrue_double_fire() -> None:
    detector = GestureDetector()
    # Two clicks far apart: each previous click is pruned relative to the new
    # hit timestamp, so no gesture fires.
    for index in range(5):
        timestamp = index * 900_000_000
        assert detector.feed(make_hit("snare_xstick", timestamp)) is None
        assert detector.poll(timestamp + 800_000_000) is None


def test_detector_custom_bindings_single_binding_fires_at_exact_count() -> None:
    detector = GestureDetector(
        [Gesture("tom1_head", 3, 400.0, GestureAction.MUTE, "triple tom")]
    )
    assert detector.feed(make_hit("tom1_head", 0)) is None
    assert detector.feed(make_hit("tom1_head", 50_000_000)) is None
    event = detector.feed(make_hit("tom1_head", 100_000_000))
    assert event is not None
    assert event.action is GestureAction.MUTE
    assert event.hits == 3


def test_detector_poll_expires_at_most_one_oldest_pending() -> None:
    detector = GestureDetector(
        [
            Gesture("pad_a", 2, 500.0, GestureAction.MUTE, "a two"),
            Gesture("pad_a", 3, 600.0, GestureAction.BPM_UP, "a three"),
            Gesture("pad_b", 2, 500.0, GestureAction.PAUSE, "b two"),
            Gesture("pad_b", 3, 600.0, GestureAction.QUIT, "b three"),
        ]
    )
    assert detector.feed(make_hit("pad_a", 0)) is None
    assert detector.feed(make_hit("pad_a", 100_000_000)) is None
    assert detector.feed(make_hit("pad_b", 50_000_000)) is None
    assert detector.feed(make_hit("pad_b", 150_000_000)) is None

    first = detector.poll(900_000_000)
    assert first is not None
    assert first.action is GestureAction.MUTE
    assert first.pad == "pad_a"
    second = detector.poll(900_000_000)
    assert second is not None
    assert second.action is GestureAction.PAUSE
    assert second.pad == "pad_b"
    assert detector.poll(900_000_000) is None


def test_detector_reset_clears_pending_buffers() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("snare_xstick", 0)) is None
    assert detector.feed(make_hit("snare_xstick", 50_000_000)) is None
    detector.reset()
    assert detector.poll(5_000_000_000) is None
    # A fresh pair still works after reset.
    assert detector.feed(make_hit("hihat_pedal", 0)) is None
    assert detector.feed(make_hit("hihat_pedal", 10_000_000)) is not None


def test_detector_ignores_unrelated_pads_and_non_hit_events() -> None:
    detector = GestureDetector()
    for index in range(4):
        assert detector.feed(make_hit("snare_head", index * 10_000_000)) is None
    assert detector.feed(
        PedalEvent(timestamp_ns=50_000_000, session_time_s=0.05, control=4, value=64)
    ) is None
    assert detector.feed(
        ChokeEvent(
            timestamp_ns=60_000_000,
            session_time_s=0.06,
            note=49,
            pad="crash1_edge",
            pressure=80,
        )
    ) is None
    assert detector.poll(5_000_000_000) is None


def test_gesture_validation_errors() -> None:
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 1, 450.0, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", True, 450.0, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, 0.0, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, -10.0, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, math.inf, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, math.nan, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("", 2, 450.0, GestureAction.PAUSE, "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, 450.0, "nope", "bad")
    with pytest.raises(ValueError):
        Gesture("hihat_pedal", 2, 450.0, None, "bad")

    duplicate = [
        Gesture("snare_xstick", 2, 450.0, GestureAction.MUTE, "one"),
        Gesture("snare_xstick", 2, 700.0, GestureAction.QUIT, "two"),
    ]
    with pytest.raises(ValueError):
        GestureDetector(duplicate)


def test_gesture_positional_forms_and_default_window() -> None:
    gesture = Gesture("tom3_head", 2, GestureAction.BPM_DOWN, "double tom")
    assert gesture.window_ms == 450.0
    assert gesture.action is GestureAction.BPM_DOWN
    assert gesture.label == "double tom"

    reordered = Gesture("tom3_head", 2, GestureAction.BPM_DOWN, "double tom", 250.0)
    assert reordered.window_ms == 250.0
    assert reordered.action is GestureAction.BPM_DOWN


def test_default_gestures_are_sane() -> None:
    assert len(DEFAULT_GESTURES) == 5
    actions = {gesture.action for gesture in DEFAULT_GESTURES}
    assert actions == set(GestureAction)
    for gesture in DEFAULT_GESTURES:
        assert gesture.pad
        assert gesture.hits >= 2
        assert gesture.window_ms > 0
        assert gesture.label
    by_key = {(gesture.pad, gesture.hits): gesture for gesture in DEFAULT_GESTURES}
    assert by_key[("hihat_pedal", 2)].action is GestureAction.PAUSE
    assert by_key[("snare_xstick", 2)].action is GestureAction.MUTE
    assert by_key[("snare_xstick", 3)].action is GestureAction.BPM_UP
    assert by_key[("tom3_head", 2)].action is GestureAction.BPM_DOWN
    assert by_key[("crash1_edge", 3)].action is GestureAction.QUIT


def test_default_gesture_triple_crash_quits_and_double_tom_downs() -> None:
    detector = GestureDetector()
    assert detector.feed(make_hit("crash1_edge", 0)) is None
    assert detector.feed(make_hit("crash1_edge", 100_000_000)) is None
    event = detector.feed(make_hit("crash1_edge", 200_000_000))
    assert event is not None and event.action is GestureAction.QUIT

    detector.reset()
    assert detector.feed(make_hit("tom3_head", 0)) is None
    down = detector.feed(make_hit("tom3_head", 100_000_000))
    assert down is not None and down.action is GestureAction.BPM_DOWN


# ===========================================================================
# 2. Stage renderables
# ===========================================================================
def _drill_snapshot(profile, **overrides: object):
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1),
        session_id="stage-drill",
    )
    engine.start_cycle(1_000_000_000)
    snapshot = engine.snapshot()
    values: dict[str, object] = {
        "bpm": 120.0,
        "level": 2,
        "last_bar_result": make_bar(),
        "streak_good_bars": 2,
    }
    values.update(overrides)
    return replace(snapshot, **values)  # type: ignore[arg-type]


def test_render_drill_stage_shows_minimal_live_fields(profile) -> None:
    snapshot = _drill_snapshot(profile, phase=DrillPhase.COUNT_IN)
    stage = render_drill_stage(
        snapshot, streak_total=4, beat_index=1, side="call"
    )
    assert isinstance(stage, Group)
    plain = render_plain(stage)
    assert "120" in plain
    assert "BPM" in plain
    assert snapshot.pattern.name in plain
    assert "Level 2" in plain
    assert "COUNT IN" in plain
    assert "93.8%" in plain
    assert "Streak 2/4" in plain
    # One highlighted beat dot, three empty dots for a 4/4 bar.
    assert "○ ● ○ ○" in plain
    assert "Drill Pattern" not in plain
    lines = [line for line in plain.splitlines() if line]
    assert all(len(line) <= 80 for line in lines)


def test_render_drill_stage_phase_labels_and_side(profile) -> None:
    base = _drill_snapshot(profile)
    cases = [
        (replace(base, phase=DrillPhase.CALL), "call", "LISTEN"),
        (replace(base, phase=DrillPhase.RESPONSE), "response", "PLAY"),
        (replace(base, phase=DrillPhase.FINISHED), None, "DONE"),
        (replace(base, phase=DrillPhase.PAUSED, paused=True), None, "PAUSED"),
    ]
    for snapshot, side, expected in cases:
        plain = render_plain(render_drill_stage(snapshot, side=side))
        assert expected in plain


def test_render_drill_stage_paused_badge_and_em_dash_accuracy(profile) -> None:
    snapshot = _drill_snapshot(
        profile,
        phase=DrillPhase.COUNT_IN,
        paused=True,
        last_bar_result=None,
        streak_good_bars=0,
        click_muted=True,
    )
    plain = render_plain(render_drill_stage(snapshot))
    assert "PAUSED" in plain
    assert "MUTED" in plain
    assert "Accuracy" in plain
    assert "—" in plain
    assert "Streak 0/4" in plain
    # No beat index supplied: all dots are empty.
    assert "●" not in plain
    assert "○ ○ ○ ○" in plain


def test_render_monitor_stage_shows_live_fields(profile) -> None:
    engine = MonitorEngine(profile, session_id="stage-monitor")
    hit = make_hit("snare_head", 1_000_000_000, velocity=96)
    snapshot = replace(
        engine.snapshot(),
        elapsed_s=125.0,
        total_hits=432,
        estimated_bpm=104.6,
        recent_hits=(hit,),
    )
    stage = render_monitor_stage(snapshot, paused=False)
    assert isinstance(stage, Group)
    plain = render_plain(stage)
    assert "2:05" in plain
    assert "432" in plain
    assert "105" in plain
    assert "BPM" in plain
    assert "snare_head" in plain
    assert "vel 96" in plain
    assert "LIVE" in plain
    assert "PAUSED" not in plain


def test_render_monitor_stage_paused_and_empty_fields(profile) -> None:
    engine = MonitorEngine(profile, session_id="stage-monitor-empty")
    snapshot = replace(
        engine.snapshot(),
        elapsed_s=0.0,
        total_hits=0,
        estimated_bpm=None,
        recent_hits=(),
    )
    plain = render_plain(render_monitor_stage(snapshot, paused=True))
    assert "PAUSED" in plain
    assert "0:00" in plain
    assert "Tempo" in plain
    assert "—" in plain
    assert "Last hit" in plain
    lines = [line for line in plain.splitlines() if line]
    assert all(len(line) <= 80 for line in lines)


def test_stage_renderables_use_no_tables_or_panels(profile) -> None:
    drill_stage = render_drill_stage(_drill_snapshot(profile))
    engine = MonitorEngine(profile, session_id="stage-shape")
    monitor_stage = render_monitor_stage(engine.snapshot())
    for stage in (drill_stage, monitor_stage):
        assert isinstance(stage, Group)
        assert not any(
            isinstance(renderable, (Table, Panel))
            for renderable in stage.renderables
        )


# ===========================================================================
# 3. TUI: stage mode
# ===========================================================================
async def test_drill_app_toggles_stage_and_still_finalizes(profile, tmp_path) -> None:
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1),
        session_id="stage-toggle-drill",
    )
    store = SessionStore(tmp_path / "stage-drill.db")
    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=100.0, jitter_ms=0.0, realtime=False, seed=3
        ),
        refresh_hz=1.0,
    )
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            stage_view = app.query_one("#stage-view")
            normal_view = app.query_one("#normal-view")
            assert app.stage is False
            assert stage_view.display is False
            assert normal_view.display is True

            await pilot.press("s")
            await pilot.pause()
            assert app.stage is True
            assert stage_view.display is True
            assert normal_view.display is False
            # Normal widgets stay mounted even while hidden.
            assert app.query_one("#phase-banner") is not None
            assert isinstance(stage_view.content, Group)

            app._tick()
            await pilot.pause()
            assert app.stage is True

            await pilot.press("s")
            await pilot.pause()
            assert app.stage is False
            assert stage_view.display is False
            assert normal_view.display is True

            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.session_id == "stage-toggle-drill"
        assert app.final_summary.mode == "drill"
        record = store.get_session("stage-toggle-drill")
        assert record is not None
    finally:
        store.close()


async def test_drill_app_starts_in_stage_and_computes_beat_index(profile) -> None:
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=120.0, bars=1),
        session_id="stage-beat-drill",
    )
    app = DrillApp(
        engine,
        mock_mode=True,
        stage=True,
        auto_start_source=False,
        refresh_hz=1.0,
        clock_fn=lambda: 0,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.stage is True
        assert app.query_one("#normal-view").display is False
        assert app.query_one("#stage-view").display is True
        schedule = app._schedule
        assert schedule is not None

        # COUNT_IN uses the cycle start and has no call/response side.
        app._now_ns = schedule.start_ns + int(schedule.beat_ns * 0.25)
        engine.advance_phase(app._now_ns)
        assert app._stage_beat_index(engine.snapshot()) == (0, None)

        # CALL uses call_start_ns, reports "call" and highlights beat 1.
        app._now_ns = schedule.call_start_ns + int(schedule.beat_ns * 1.5)
        engine.advance_phase(app._now_ns)
        assert app._stage_beat_index(engine.snapshot()) == (1, "call")
        app._refresh_view()
        stage_view = app.query_one("#stage-view")
        plain = render_plain(stage_view.content)
        assert "LISTEN" in plain
        assert "●" in plain

        # RESPONSE uses response_start_ns and reports "response".
        app._now_ns = schedule.response_start_ns + int(schedule.beat_ns * 2.25)
        engine.advance_phase(app._now_ns)
        assert app._stage_beat_index(engine.snapshot()) == (2, "response")

        # Paused suppresses the beat indicator.
        engine.toggle_pause()
        assert app._stage_beat_index(engine.snapshot()) == (None, None)

        await pilot.press("q")
        await pilot.pause()
    assert app.final_summary is not None


async def test_monitor_app_toggles_stage_and_saves(profile, tmp_path) -> None:
    engine = MonitorEngine(profile, session_id="stage-toggle-monitor")
    source = MockMidiSource(
        profile,
        MockDrummerConfig(bpm=180.0, jitter_ms=0.0, realtime=False, seed=5),
    )
    store = SessionStore(tmp_path / "stage-monitor.db")
    app = MonitorApp(engine, source, store=store, refresh_hz=2.0)
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            stage_view = app.query_one("#stage-view")
            normal_view = app.query_one("#normal-view")
            assert app.stage is False
            assert stage_view.display is False
            assert normal_view.display is True

            await pilot.press("s")
            await pilot.pause()
            assert app.stage is True
            assert stage_view.display is True
            assert normal_view.display is False
            assert app.query_one("#kpi-bar") is not None
            assert app.query_one("#heatmap") is not None
            app._tick()
            await pilot.pause()
            assert type(stage_view.content).__name__ == "Group"

            await pilot.press("s")
            await pilot.pause()
            assert app.stage is False
            assert stage_view.display is False
            assert normal_view.display is True

            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.session_id == "stage-toggle-monitor"
        assert app.final_summary.mode == "monitor"
        assert store.get_session("stage-toggle-monitor") is not None
    finally:
        store.close()


async def test_monitor_app_starts_in_stage_mode(profile) -> None:
    engine = MonitorEngine(profile, session_id="stage-start-monitor")
    source = QueueSource()
    app = MonitorApp(
        engine,
        source,  # type: ignore[arg-type]
        stage=True,
        auto_start_source=False,
        refresh_hz=1.0,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.stage is True
        assert app.query_one("#normal-view").display is False
        assert app.query_one("#stage-view").display is True
        assert type(app.query_one("#stage-view").content).__name__ == "Group"
        await pilot.press("q")
        await pilot.pause()
    assert app.final_summary is not None


# ===========================================================================
# 4. TUI: gestures in DrillApp
# ===========================================================================
async def test_drill_app_gesture_dispatch_all_actions(profile) -> None:
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1),
        session_id="gesture-dispatch-drill",
    )
    app = DrillApp(
        engine,
        mock_mode=True,
        gestures=True,
        auto_start_source=False,
        refresh_hz=1.0,
        clock_fn=lambda: 0,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.gestures is True
        assert app.gesture_detector is not None

        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.BPM_UP,
                pad="snare_xstick",
                hits=3,
                label="triple rim click raises BPM",
                timestamp_ns=1,
            )
        )
        assert engine.bpm == pytest.approx(105.0)
        assert app._last_gesture_text == "triple rim click raises BPM"

        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.BPM_DOWN,
                pad="tom3_head",
                hits=2,
                label="double tom 3 lowers BPM",
                timestamp_ns=2,
            )
        )
        assert engine.bpm == pytest.approx(100.0)

        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.MUTE,
                pad="snare_xstick",
                hits=2,
                label="double rim click mutes the click",
                timestamp_ns=3,
            )
        )
        assert engine.click_muted is True
        assert app._last_gesture_text == "double rim click mutes the click"

        assert engine.paused is False
        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.PAUSE,
                pad="hihat_pedal",
                hits=2,
                label="double hi-hat pedal tap pauses/resumes",
                timestamp_ns=4,
            )
        )
        assert engine.paused is True
        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.PAUSE,
                pad="hihat_pedal",
                hits=2,
                label="double hi-hat pedal tap pauses/resumes",
                timestamp_ns=5,
            )
        )
        assert engine.paused is False

        app._handle_gesture_event(
            GestureEvent(
                action=GestureAction.QUIT,
                pad="crash1_edge",
                hits=3,
                label="triple crash edge saves and quits",
                timestamp_ns=6,
            )
        )
        await pilot.pause()
    assert app.final_summary is not None
    assert app.final_summary.session_id == "gesture-dispatch-drill"


async def test_drill_app_gestures_from_mock_hits(profile) -> None:
    detector = GestureDetector(
        [Gesture("snare_head", 2, 500.0, GestureAction.BPM_UP, "double snare up")]
    )
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1),
        session_id="gesture-mock-drill",
    )
    app = DrillApp(
        engine,
        mock_mode=True,
        auto_start_source=False,
        refresh_hz=1.0,
        clock_fn=lambda: 0,
        gesture_detector=detector,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.gestures is True
        # Replace the generated mock performance with two quick snare hits.
        app._mock_hits = [
            make_hit("snare_head", 0),
            make_hit("snare_head", 50_000_000),
        ]
        app._mock_index = 0
        app._tick(now_ns=50_000_000)
        await pilot.pause()
        assert engine.total_hits == 2
        assert engine.bpm == pytest.approx(105.0)
        assert app._last_gesture_text == "double snare up"
        await pilot.press("q")
        await pilot.pause()
    assert app.final_summary is not None


async def test_drill_app_gestures_drain_while_paused_without_ingesting(profile) -> None:
    source = QueueSource()
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=100.0, bars=1),
        session_id="gesture-paused-drill",
    )
    app = DrillApp(
        engine,
        source=source,  # type: ignore[arg-type]
        gestures=True,
        auto_start_source=False,
        refresh_hz=1.0,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert engine.total_hits == 0

        # Unpaused: two hi-hat pedal hits are ingested and pause the drill.
        base = time.perf_counter_ns()
        source.push(
            make_hit("hihat_pedal", base),
            make_hit("hihat_pedal", base + 100_000_000),
        )
        app._tick()
        await pilot.pause()
        assert engine.total_hits == 2
        assert engine.paused is True

        # Paused: the pad gesture still resumes, but hits never reach the engine.
        base += 300_000_000
        source.push(
            make_hit("hihat_pedal", base),
            make_hit("hihat_pedal", base + 100_000_000),
        )
        app._tick()
        await pilot.pause()
        assert engine.paused is False
        assert engine.total_hits == 2

        await pilot.press("q")
        await pilot.pause()
    assert app.final_summary is not None
    assert app.final_summary.total_hits == 2


# ===========================================================================
# 5. TUI: gestures in MonitorApp
# ===========================================================================
async def test_monitor_app_gestures_pause_resume_and_quit(profile) -> None:
    source = QueueSource()
    engine = MonitorEngine(profile, session_id="gesture-monitor")
    app = MonitorApp(
        engine,
        source,  # type: ignore[arg-type]
        gestures=True,
        auto_start_source=False,
        refresh_hz=1.0,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.paused is False

        # Two pedal hits pause the monitor and are ingested while live.
        base = time.perf_counter_ns()
        source.push(
            make_hit("hihat_pedal", base),
            make_hit("hihat_pedal", base + 50_000_000),
        )
        app._tick()
        await pilot.pause()
        assert app.paused is True
        assert engine.total_hits == 2

        # While paused, pad gestures still drain: pause toggles back off but
        # the engine does not see any new hits.
        base += 200_000_000
        source.push(
            make_hit("hihat_pedal", base),
            make_hit("hihat_pedal", base + 50_000_000),
        )
        app._tick()
        await pilot.pause()
        assert app.paused is False
        assert engine.total_hits == 2

        # Non-applicable monitor gestures are harmless no-ops.
        for action in (
            GestureAction.BPM_UP,
            GestureAction.BPM_DOWN,
            GestureAction.MUTE,
        ):
            app._handle_gesture_event(
                GestureEvent(
                    action=action,
                    pad="snare_xstick",
                    hits=2,
                    label=f"{action.value} ignored",
                    timestamp_ns=1,
                )
            )
        assert app.paused is False
        assert app.final_summary is None

        # Three crash-edge hits save and quit.
        base += 200_000_000
        source.push(
            make_hit("crash1_edge", base),
            make_hit("crash1_edge", base + 50_000_000),
            make_hit("crash1_edge", base + 100_000_000),
        )
        app._tick()
        await pilot.pause()

    assert app.final_summary is not None
    assert app.final_summary.session_id == "gesture-monitor"
    assert app.final_summary.mode == "monitor"
    assert app.final_summary.total_hits == 5


def test_monitor_app_gestures_off_by_default(profile) -> None:
    source = QueueSource()
    engine = MonitorEngine(profile, session_id="gesture-monitor-off")
    app = MonitorApp(
        engine,
        source,  # type: ignore[arg-type]
        auto_start_source=False,
    )
    assert app.gestures is False
    assert app.gesture_detector is None
    assert app.stage is False


# ===========================================================================
# 6. CLI flags
# ===========================================================================
def test_cli_help_exposes_stage_and_gesture_flags() -> None:
    drill_help = runner.invoke(cli_app, ["drill", "--help"])
    assert drill_help.exit_code == 0, drill_help.output
    assert "--stage" in drill_help.output
    assert "--gestures" in drill_help.output
    assert "--no-gestures" in drill_help.output

    monitor_help = runner.invoke(cli_app, ["monitor", "--help"])
    assert monitor_help.exit_code == 0, monitor_help.output
    assert "--stage" in monitor_help.output
    assert "--gestures" in monitor_help.output
    assert "--no-gestures" in monitor_help.output


def test_cli_headless_drill_ignores_stage_and_accepts_no_gestures(tmp_path) -> None:
    db = tmp_path / "headless-stage.db"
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
            "--seed",
            "1",
            "--stage",
            "--no-gestures",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output
    assert "Session Recap" in result.output


def test_cli_headless_monitor_accepts_stage_and_gestures(tmp_path) -> None:
    db = tmp_path / "headless-monitor-stage.db"
    result = runner.invoke(
        cli_app,
        [
            "monitor",
            "--mock",
            "--no-tui",
            "--duration",
            "0.2",
            "--stage",
            "--gestures",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Session Recap" in result.output
