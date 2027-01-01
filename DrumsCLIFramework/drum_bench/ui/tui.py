"""Interactive Textual dashboards for drum-bench.

The two apps in this module are deliberately thin: every value they display is
produced by a framework-independent engine (:class:`~drum_bench.engine.monitor.MonitorEngine`
or :class:`~drum_bench.engine.drill.DrillEngine`) and rendered by a pure Rich
helper from :mod:`drum_bench.ui.render`.  The apps only own the layout, the
refresh timer, key bindings and the shutdown/finalize dance, which keeps them
usable from the CLI, from ``textual``'s ``run_test`` pilot and from tmux
sessions with a narrow terminal.

Timing model
------------
Both apps refresh their view from a timer at ``refresh_hz`` and drain incoming
MIDI events on every tick so the real-time RtMidi callback thread never blocks.
In :class:`DrillApp`, MIDI-out clicks and call cues are dispatched on a
dedicated :class:`~drum_bench.midi.clock.HybridCueScheduler` thread (hybrid
sleep + spin-wait) for sub-millisecond accuracy decoupled from UI rendering.
Pausing cancels pending cues; resuming shifts the active engine schedule
forward by the exact pause duration so live ``time.perf_counter_ns()`` MIDI
timestamps stay locked to the drill grid.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Static

from drum_bench.analysis.timing import TempoEstimate
from drum_bench.engine.drill import (
    COUNT_IN_BARS,
    DrillEngine,
    DrillPhase,
    DrillSnapshot,
    ProgressionEvent,
)
from drum_bench.engine.monitor import MonitorEngine, MonitorSnapshot
from drum_bench.midi.clock import (
    CLICK_NOTE,
    HybridCueScheduler,
    MidiOutputSender,
    build_cycle_cues,
)
from drum_bench.midi.gestures import (
    GestureAction,
    GestureDetector,
    GestureEvent,
)
from drum_bench.midi.listener import MidiListener
from drum_bench.midi.mock import (
    MockDrummerConfig,
    MockMidiSource,
    generate_drill_response,
)
from drum_bench.models import (
    DrillBarResult,
    DynamicMetrics,
    FatigueSnapshot,
    MidiEvent,
)
from drum_bench.ui.render import (
    hihat_pedal_bar,
    render_drill_stage,
    render_monitor_stage,
    render_pad_heatmap,
    render_pattern_strip,
    render_probe_event,
    timing_gauge,
)

#: How many recent probe lines the monitor log keeps on screen.
RECENT_HIT_LINES = 8

#: How many bars of history the drill table shows.
BAR_HISTORY_ROWS = 8

#: How long a progression toast stays visible, in nanoseconds of app time.
TOAST_DURATION_NS = 4_000_000_000

_PHASE_STYLE: dict[DrillPhase, str] = {
    DrillPhase.IDLE: "dim",
    DrillPhase.COUNT_IN: "bold cyan",
    DrillPhase.CALL: "bold yellow",
    DrillPhase.RESPONSE: "bold green",
    DrillPhase.EVALUATE: "bold magenta",
    DrillPhase.PAUSED: "bold blue",
    DrillPhase.FINISHED: "bold white",
}


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _clock(seconds: float | None) -> str:
    """Render elapsed seconds as ``m:ss`` / ``h:mm:ss``."""

    if seconds is None:
        return "—"
    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _num(value: float | None, spec: str = ".1f", suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):{spec}}{suffix}"
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return str(value)


def _label_value(label: str, value: str, *, value_style: str = "bold") -> Text:
    chunk = Text()
    chunk.append(f"{label} ", style="dim")
    chunk.append(value, style=value_style)
    return chunk


def _tempo_label(tempo: TempoEstimate | None) -> str:
    """Render tempo with its reliability, never as bare fact in free play."""
    if tempo is None or tempo.bpm is None:
        return "—"
    value = f"{tempo.bpm:.0f}"
    if tempo.stable:
        return value
    return f"~{value}?"


def _join(parts: list[Text], separator: str = "  │  ") -> Text:
    line = Text()
    for index, part in enumerate(parts):
        if index:
            line.append(separator, style="dim")
        line.append_text(part)
    return line


# ---------------------------------------------------------------------------
# Monitor renderables
# ---------------------------------------------------------------------------
def _monitor_kpi(snapshot: MonitorSnapshot, paused: bool) -> Text:
    dynamics = snapshot.dynamics
    parts = [
        _label_value("Elapsed", _clock(snapshot.elapsed_s)),
        _label_value("Hits", f"{snapshot.total_hits:,}"),
        _label_value("Tempo", _tempo_label(snapshot.tempo)),
        _label_value("Ghost", f"{dynamics.ghost_ratio * 100:.1f}%"),
        _label_value("Strokes", _num(dynamics.stroke_symmetry, ".2f")),
        _label_value("Chokes", f"{snapshot.choke_count:,}"),
    ]
    if paused:
        parts.append(Text("⏸ PAUSED", style="bold black on yellow"))
    else:
        parts.append(Text("● LIVE", style="bold green"))
    return _join(parts)


def _dynamics_panel(metrics: DynamicMetrics) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", no_wrap=True)
    table.add_column(justify="right", style="bold")
    table.add_column(style="dim", no_wrap=True)
    table.add_column(justify="right", style="bold")

    rows = [
        (
            "Snare hits",
            f"{metrics.snare_hits:,}",
            "Ghost hits",
            f"{metrics.ghost_hits:,}",
        ),
        (
            "Ghost ratio",
            f"{metrics.ghost_ratio * 100:.1f}%",
            "Dynamic spread",
            _num(metrics.dynamic_spread, ".1f"),
        ),
        (
            "Soft / backbeat",
            f"{metrics.soft_hits:,} / {metrics.backbeat_hits:,}",
            "Accents",
            f"{metrics.accent_hits:,}",
        ),
        (
            "Ghost cut",
            f"{metrics.ghost_threshold}",
            "Backbeat band",
            f"{metrics.backbeat_min}–{metrics.backbeat_max}",
        ),
        (
            "Stroke symmetry",
            _num(metrics.stroke_symmetry, ".2f"),
            "Alternating runs",
            f"{metrics.alternating_runs:,}",
        ),
    ]
    for left_label, left_value, right_label, right_value in rows:
        table.add_row(left_label, left_value, right_label, right_value)

    return Panel(
        table,
        title="[bold]Snare Dynamics[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


def _fatigue_panel(fatigue: FatigueSnapshot) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold", no_wrap=True)
    table.add_column(justify="right")
    table.add_column(justify="right")
    table.add_column(justify="right")
    table.add_column(justify="right")

    if not fatigue.baseline_ready:
        table.add_row(
            Text("Collecting baseline…", style="dim italic"),
            "",
            "",
            "",
            "",
        )
    else:
        for group in sorted(fatigue.group_states):
            state = fatigue.group_states[group]
            style = "bold red" if state.fatigued else "green"
            drop_style = (
                "red"
                if state.velocity_drop_pct >= 15.0
                else ("yellow" if state.velocity_drop_pct >= 8.0 else "green")
            )
            table.add_row(
                Text(state.group, style=style),
                Text(_num(state.current_vel, ".0f")),
                Text(_num(state.velocity_drop_pct, ".0f", "%"), style=drop_style),
                Text(_num(state.current_jitter_ms, ".1f", " ms")),
                Text("FATIGUED" if state.fatigued else "ok", style=style),
            )

    alerts = fatigue.alerts[-3:]
    if alerts:
        for alert in alerts:
            table.add_row(
                Text(f"⚠ {alert.group}", style="bold red"),
                "",
                Text(_num(alert.velocity_drop_pct, ".0f", "%"), style="red"),
                Text(_num(alert.jitter_increase_pct, ".0f", "%"), style="red"),
                Text(f"{alert.timestamp_s:.0f}s", style="dim"),
            )
    elif fatigue.baseline_ready:
        table.add_row(Text("No fatigue alerts", style="dim"), "", "", "", "")

    return Panel(
        table,
        title="[bold]Fatigue & Alerts[/bold]",
        border_style="yellow" if alerts else "green",
        padding=(0, 1),
    )


def _pedal_panel(snapshot: MonitorSnapshot, positional_cc: int | None = 16) -> Panel:
    if positional_cc is None:
        pos_line = Text("positional CC = disabled", style="dim")
    else:
        pos_val = snapshot.latest_position_cc if snapshot.latest_position_cc is not None else "—"
        pos_line = Text(f"position CC#{positional_cc} = {pos_val}", style="dim")
    group = Group(
        hihat_pedal_bar(snapshot.latest_hihat_cc4),
        pos_line,
    )
    return Panel(
        group,
        title="[bold]Hi-Hat Pedal[/bold]",
        border_style="blue",
        padding=(0, 1),
    )


def _recent_hits(snapshot: MonitorSnapshot) -> Panel:
    recent = snapshot.recent_hits[-RECENT_HIT_LINES:]
    if not recent:
        body: Any = Text("Waiting for the first hit…", style="dim italic")
    else:
        body = Group(*(render_probe_event(hit) for hit in recent))
    return Panel(
        body,
        title="[bold]Recent Hits[/bold]",
        border_style="magenta",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Drill renderables
# ---------------------------------------------------------------------------
def _phase_badge(phase: DrillPhase) -> Text:
    label = phase.value.replace("_", " ").upper()
    return Text(f" {label} ", style=_PHASE_STYLE.get(phase, "bold"))


def _drill_banner(
    snapshot: DrillSnapshot,
    toast: Text | None,
    streak_total: int = 4,
) -> Panel:
    parts = [
        _phase_badge(snapshot.phase),
        _label_value("Pattern", snapshot.pattern.name, value_style="bold magenta"),
        _label_value("BPM", f"{snapshot.bpm:.0f}", value_style="bold green"),
        _label_value("Peak", f"{snapshot.bpm_peak:.0f}"),
        _label_value("Level", str(snapshot.level)),
        _label_value("Streak", f"{snapshot.streak_good_bars}/{streak_total}"),
    ]
    if snapshot.click_muted:
        parts.append(Text(" MUTED ", style="bold black on yellow"))
    if snapshot.paused:
        parts.append(Text(" PAUSED ", style="bold white on blue"))
    parts.append(_label_value("Cycle", str(snapshot.cycle_index)))
    parts.append(_label_value("Hits", f"{snapshot.total_hits:,}"))

    body: list[Any] = [_join(parts)]
    if toast is not None:
        body.append(toast)
    return Panel(
        Group(*body),
        title="[bold]Drill Session[/bold]",
        border_style="magenta",
        padding=(0, 1),
    )


def _bar_history(bars: tuple[DrillBarResult, ...]) -> Table:
    table = Table(
        title="Bar History",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Bar", justify="right", width=4)
    table.add_column("BPM", justify="right", width=5)
    table.add_column("Accuracy", justify="right", width=9)
    table.add_column("Mean Δ", justify="right", width=10)
    table.add_column("Jitter", justify="right", width=9)
    table.add_column("L/R", justify="right", width=6)

    recent = bars[-BAR_HISTORY_ROWS:]
    for bar in recent:
        style = "green" if bar.accuracy_pct >= 90 else (
            "yellow" if bar.accuracy_pct >= 65 else "red"
        )
        table.add_row(
            str(bar.bar_index + 1),
            f"{bar.bpm:.0f}",
            Text(f"{bar.accuracy_pct:5.1f}%", style=style),
            f"{bar.mean_offset_ms:+.1f} ms",
            f"{bar.jitter_ms:.1f} ms",
            _num(bar.hand_balance_ratio, ".2f"),
        )
    if not recent:
        table.caption = "No bars scored yet"
    return table


def _timing_panel(snapshot: DrillSnapshot) -> Panel:
    gauge = timing_gauge(snapshot.recent_deltas_ms)
    last = snapshot.last_bar_result

    balance = Table.grid(padding=(0, 2))
    balance.add_column(style="dim", no_wrap=True)
    balance.add_column(justify="right", style="bold")
    balance.add_column(style="dim", no_wrap=True)
    balance.add_column(justify="right", style="bold")
    balance.add_row(
        "L offset",
        _num(last.left_offset_ms if last else None, "+.1f", " ms"),
        "R offset",
        _num(last.right_offset_ms if last else None, "+.1f", " ms"),
    )
    balance.add_row(
        "L/R balance",
        _num(last.hand_balance_ratio if last else None, ".2f"),
        "Last accuracy",
        f"{last.accuracy_pct:.1f}%" if last else "—",
    )

    return Panel(
        Group(gauge, balance),
        title="[bold]Timing Scatter[/bold]",
        border_style="green",
        padding=(0, 1),
    )


def _toast_text(event: ProgressionEvent) -> Text:
    arrow = "▲" if event.new_bpm >= event.old_bpm else "▼"
    return Text(
        f"{arrow} {event.message}",
        style="bold black on green" if event.new_bpm >= event.old_bpm else "bold white on red",
    )


# ---------------------------------------------------------------------------
# Monitor app
# ---------------------------------------------------------------------------
class MonitorApp(App[None]):
    """Live free-play telemetry dashboard."""

    TITLE = "drum-bench · monitor"
    SUB_TITLE = "free-play telemetry"
    BINDINGS = [
        Binding("space", "toggle_pause", "Pause", show=True),
        Binding("s", "toggle_stage", "Stage", show=True),
        Binding("q", "quit", "Quit", show=True, priority=True),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }
    #normal-view {
        height: 1fr;
    }
    #stage-view {
        width: 100%;
        height: 1fr;
        content-align: center middle;
    }
    #kpi-bar {
        height: 3;
        padding: 0 1;
        background: $panel;
        content-align: left middle;
    }
    #main-grid {
        height: 1fr;
    }
    #left-pane {
        width: 3fr;
        height: 100%;
        padding: 0 1 0 0;
    }
    #right-pane {
        width: 2fr;
        height: 100%;
    }
    #heatmap, #dynamics, #pedal, #fatigue {
        height: auto;
        margin-bottom: 1;
    }
    #recent-pane {
        height: 12;
        border-top: solid $primary;
        padding: 0 1;
    }
    #recent-hits {
        height: auto;
    }
    """

    def __init__(
        self,
        engine: MonitorEngine,
        source: MidiListener | MockMidiSource,
        store: Any | None = None,
        refresh_hz: float = 15.0,
        auto_start_source: bool = True,
        stage: bool = False,
        gestures: bool = False,
        gesture_detector: GestureDetector | None = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.source = source
        self.store = store
        self.refresh_hz = max(1.0, float(refresh_hz))
        self.auto_start_source = bool(auto_start_source)
        self.stage = bool(stage)

        self.gestures = bool(gestures) or gesture_detector is not None
        self.gesture_detector: GestureDetector | None = (
            gesture_detector
            if gesture_detector is not None
            else (GestureDetector() if self.gestures else None)
        )
        self._pending_gestures: list[GestureEvent] = []
        self._last_gesture: GestureEvent | None = None

        self.paused = False
        self.source_error: str | None = None

        self.final_summary: Any | None = None
        self.final_pad_stats: list[Any] = []
        self.last_snapshot: MonitorSnapshot | None = None

        self._finalized = False
        self._timer: Any | None = None
        self._normal_view: Any | None = None
        self._stage_view: Static | None = None
        self._kpi: Static | None = None
        self._heatmap: Static | None = None
        self._dynamics: Static | None = None
        self._pedal: Static | None = None
        self._fatigue: Static | None = None
        self._recent: Static | None = None

    # -- layout ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="normal-view"):
            yield Static(id="kpi-bar")
            with Horizontal(id="main-grid"):
                with VerticalScroll(id="left-pane"):
                    yield Static(id="heatmap")
                with VerticalScroll(id="right-pane"):
                    yield Static(id="dynamics")
                    yield Static(id="pedal")
                    yield Static(id="fatigue")
            with VerticalScroll(id="recent-pane"):
                yield Static(id="recent-hits")
        yield Static(id="stage-view")
        yield Footer()

    def on_mount(self) -> None:
        self._normal_view = self.query_one("#normal-view")
        self._stage_view = self.query_one("#stage-view", Static)
        self._kpi = self.query_one("#kpi-bar", Static)
        self._heatmap = self.query_one("#heatmap", Static)
        self._dynamics = self.query_one("#dynamics", Static)
        self._pedal = self.query_one("#pedal", Static)
        self._fatigue = self.query_one("#fatigue", Static)
        self._recent = self.query_one("#recent-hits", Static)
        self._apply_stage_visibility()

        if self.auto_start_source:
            try:
                self.source.start()
            except Exception as exc:  # noqa: BLE001 - show the problem in the UI
                self.source_error = str(exc)

        self.last_snapshot = self.engine.snapshot()
        self._render(self.last_snapshot)
        self._timer = self.set_interval(1.0 / self.refresh_hz, self._tick, name="monitor-tick")

    # -- actions ---------------------------------------------------------
    def action_toggle_pause(self) -> None:
        self.paused = not self.paused
        self._refresh_view()

    def action_toggle_stage(self) -> None:
        self.stage = not self.stage
        self._apply_stage_visibility()
        self._refresh_view()

    def action_quit(self) -> None:
        self._finalize()
        self.exit()

    # -- stage / gestures ------------------------------------------------
    def _apply_stage_visibility(self) -> None:
        if self._normal_view is not None:
            self._normal_view.display = not self.stage
        if self._stage_view is not None:
            self._stage_view.display = self.stage
        try:
            self.query_one(Header).display = not self.stage
            self.query_one(Footer).display = not self.stage
        except Exception:  # noqa: BLE001 - chrome is optional before mount
            pass

    def _handle_gesture_event(self, event: GestureEvent) -> None:
        """Dispatch one recognised pad gesture for the monitor app."""

        self._last_gesture = event
        if event.action is GestureAction.PAUSE:
            self.action_toggle_pause()
        elif event.action is GestureAction.QUIT:
            self.action_quit()
        # BPM_UP / BPM_DOWN / MUTE have no monitor equivalent and are ignored.

    def _drain_events(self) -> list[MidiEvent]:
        try:
            return list(self.source.drain())
        except Exception:  # noqa: BLE001 - a dead source must not kill the UI
            return []

    def _feed_events(self, events: list[MidiEvent]) -> None:
        if not self.gestures or self.gesture_detector is None:
            return
        for event in events:
            gesture = self.gesture_detector.feed(event)
            if gesture is not None:
                self._pending_gestures.append(gesture)

    def _drain(self) -> None:
        events = self._drain_events()
        if not events:
            return
        # While paused with gestures enabled, events are inspected by the
        # gesture detector only; the engine never sees hits until resumed.
        if not self.paused:
            self.engine.ingest_many(events)
        self._feed_events(events)

    def _poll_gestures(self, now_ns: int) -> None:
        if not self.gestures or self.gesture_detector is None:
            return
        while True:
            gesture = self.gesture_detector.poll(now_ns)
            if gesture is None:
                break
            self._pending_gestures.append(gesture)

    def _dispatch_gestures(self) -> None:
        while self._pending_gestures:
            event = self._pending_gestures.pop(0)
            self._handle_gesture_event(event)
            if self._finalized and event.action is GestureAction.QUIT:
                self._pending_gestures.clear()
                break

    # -- lifecycle -------------------------------------------------------
    def _refresh_view(self) -> None:
        snapshot = self.engine.snapshot()
        self.last_snapshot = snapshot
        self._render(snapshot)

    def _tick(self) -> None:
        if self._finalized:
            return
        if not self.paused or self.gestures:
            self._drain()
        if self.gestures:
            self._poll_gestures(time.perf_counter_ns())
            self._dispatch_gestures()
            if self._finalized:
                return
        self._refresh_view()

    def _render(self, snapshot: MonitorSnapshot) -> None:
        if self._kpi is None:
            return

        if self.stage:
            if self._stage_view is not None:
                self._stage_view.update(
                    render_monitor_stage(snapshot, paused=self.paused)
                )
            return

        kpi = _monitor_kpi(snapshot, self.paused)
        if self.source_error:
            kpi.append("\n")
            kpi.append(f"⚠ {self.source_error}", style="bold red")
        self._kpi.update(kpi)

        assert self._heatmap is not None
        assert self._dynamics is not None
        assert self._pedal is not None
        assert self._fatigue is not None
        assert self._recent is not None

        self._heatmap.update(
            render_pad_heatmap(snapshot.pad_stats, snapshot.total_hits)
        )
        self._dynamics.update(_dynamics_panel(snapshot.dynamics))
        self._pedal.update(_pedal_panel(snapshot, positional_cc=self.engine.profile.positional_cc))
        self._fatigue.update(_fatigue_panel(snapshot.fatigue))
        self._recent.update(_recent_hits(snapshot))

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001 - timer may already be gone
                pass
        try:
            self.source.stop()
        except Exception:  # noqa: BLE001 - stopping must never raise
            pass
        try:
            summary, pad_stats = self.engine.finalize(store=self.store)
        except Exception as exc:  # noqa: BLE001 - keep the CLI recap working
            self.source_error = f"failed to finalize session: {exc}"
            return
        self.final_summary = summary
        self.final_pad_stats = list(pad_stats)

    def on_unmount(self) -> None:
        self._finalize()


# ---------------------------------------------------------------------------
# Drill app
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _CycleSchedule:
    """Absolute timing of one drill cycle, mirrored from the engine grid."""

    start_ns: int
    bar_ns: int
    beat_ns: float
    bars: int
    beats_per_bar: float
    call_start_ns: int
    response_start_ns: int
    response_end_ns: int
    cues: tuple[tuple[int, int, int], ...]


class DrillApp(App[None]):
    """Real-time adaptive call/response drill dashboard."""

    TITLE = "drum-bench · drill"
    SUB_TITLE = "adaptive call / response"
    BINDINGS = [
        Binding("space", "toggle_pause", "Pause", show=True),
        Binding("s", "toggle_stage", "Stage", show=True),
        Binding("plus", "bpm_up", "BPM +5", show=True),
        Binding("equals_sign", "bpm_up", "+5", show=False),
        Binding("minus", "bpm_down", "BPM -5", show=True),
        Binding("m", "toggle_mute", "Mute", show=True),
        Binding("q", "quit", "Quit", show=True, priority=True),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }
    #normal-view {
        height: 1fr;
    }
    #stage-view {
        width: 100%;
        height: 1fr;
        content-align: center middle;
    }
    #phase-banner {
        height: auto;
        padding: 0 1;
    }
    #drill-middle {
        height: 1fr;
        padding: 0 1;
    }
    #strip-pane {
        width: 3fr;
        height: 100%;
    }
    #side-pane {
        width: 2fr;
        height: 100%;
    }
    #pattern-strip, #bar-history, #timing-pane {
        height: auto;
        margin-bottom: 1;
    }
    #progression {
        height: 3;
        padding: 0 1;
    }
    """

    def __init__(
        self,
        engine: DrillEngine,
        source: MidiListener | MockMidiSource | None = None,
        midi_out: MidiOutputSender | None = None,
        store: Any | None = None,
        mock_mode: bool = False,
        mock_config: MockDrummerConfig | None = None,
        refresh_hz: float = 20.0,
        auto_start_source: bool = True,
        clock_fn: Callable[[], int] = time.perf_counter_ns,
        stage: bool = False,
        gestures: bool = False,
        gesture_detector: GestureDetector | None = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.source = source
        self.midi_out = midi_out
        self.store = store
        self.mock_mode = bool(mock_mode)
        self.mock_config = mock_config or MockDrummerConfig()
        self.refresh_hz = max(1.0, float(refresh_hz))
        self.auto_start_source = bool(auto_start_source)
        self._clock_fn = clock_fn
        self.stage = bool(stage)

        self.gestures = bool(gestures) or gesture_detector is not None
        self.gesture_detector: GestureDetector | None = (
            gesture_detector
            if gesture_detector is not None
            else (GestureDetector() if self.gestures else None)
        )
        self._pending_gestures: list[GestureEvent] = []
        self._last_gesture_text: str | None = None

        self.source_error: str | None = None
        self.final_summary: Any | None = None
        self.final_pad_stats: list[Any] = []
        self.final_drill_bars: list[Any] = []
        self.last_snapshot: DrillSnapshot | None = None

        self._finalized = False
        self._timer: Any | None = None
        self._normal_view: Any | None = None
        self._stage_view: Static | None = None
        self._schedule: _CycleSchedule | None = None
        self._cue_scheduler = HybridCueScheduler(
            self.midi_out,
            muted_fn=lambda: self.engine.click_muted,
        )
        self._evaluated_cycle = 0

        self._now_ns = 0
        self._paused_at_ns: int | None = None

        self._mock_hits: list[Any] = []
        self._mock_index = 0

        self._toast: ProgressionEvent | None = None
        self._toast_until_ns = 0

        self._banner: Static | None = None
        self._strip: Static | None = None
        self._timing: Static | None = None
        self._history: Static | None = None
        self._progression: Static | None = None

    # -- layout ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="normal-view"):
            yield Static(id="phase-banner")
            with Horizontal(id="drill-middle"):
                with VerticalScroll(id="strip-pane"):
                    yield Static(id="pattern-strip")
                    yield Static(id="bar-history")
                with VerticalScroll(id="side-pane"):
                    yield Static(id="timing-pane")
            yield Static(id="progression")
        yield Static(id="stage-view")
        yield Footer()

    def on_mount(self) -> None:
        self._normal_view = self.query_one("#normal-view")
        self._stage_view = self.query_one("#stage-view", Static)
        self._banner = self.query_one("#phase-banner", Static)
        self._strip = self.query_one("#pattern-strip", Static)
        self._timing = self.query_one("#timing-pane", Static)
        self._history = self.query_one("#bar-history", Static)
        self._progression = self.query_one("#progression", Static)
        self._apply_stage_visibility()

        if self.source is not None and self.auto_start_source:
            try:
                self.source.start()
            except Exception as exc:  # noqa: BLE001 - surface it in the banner
                self.source_error = str(exc)

        self._now_ns = self._clock_fn()
        self._paused_at_ns = None
        self._start_cycle(self._now_ns)

        self.last_snapshot = self.engine.snapshot()
        self._render(self.last_snapshot)
        self._timer = self.set_interval(1.0 / self.refresh_hz, self._tick, name="drill-tick")

    # -- actions ---------------------------------------------------------
    def action_toggle_pause(self) -> None:
        now_ns = self._clock_fn()
        paused = self.engine.toggle_pause()
        if paused:
            self._paused_at_ns = now_ns
            self._cue_scheduler.cancel()
        else:
            if self._paused_at_ns is not None:
                pause_delta = max(0, now_ns - self._paused_at_ns)
                self._paused_at_ns = None
                if pause_delta > 0:
                    self._shift_active_schedule(pause_delta)
            self._now_ns = now_ns
            self._reschedule_remaining_cues(now_ns)
        self._refresh_view()

    def action_bpm_up(self) -> None:
        self.engine.adjust_bpm(5.0)
        self._refresh_view()

    def action_bpm_down(self) -> None:
        self.engine.adjust_bpm(-5.0)
        self._refresh_view()

    def action_toggle_mute(self) -> None:
        self.engine.toggle_mute()
        self._refresh_view()

    def action_toggle_stage(self) -> None:
        self.stage = not self.stage
        self._apply_stage_visibility()
        self._refresh_view()

    def action_quit(self) -> None:
        self._finalize()
        self.exit()

    # -- stage / gestures ------------------------------------------------
    def _apply_stage_visibility(self) -> None:
        if self._normal_view is not None:
            self._normal_view.display = not self.stage
        if self._stage_view is not None:
            self._stage_view.display = self.stage
        try:
            self.query_one(Header).display = not self.stage
            self.query_one(Footer).display = not self.stage
        except Exception:  # noqa: BLE001 - chrome is optional before mount
            pass

    def _handle_gesture_event(self, event: GestureEvent) -> None:
        """Dispatch one recognised pad gesture for the drill app."""

        self._last_gesture_text = (
            event.label
            or f"{event.action.value} on {event.pad} ({event.hits} hits)"
        )
        action = event.action
        if action is GestureAction.PAUSE:
            self.action_toggle_pause()
        elif action is GestureAction.BPM_UP:
            self.action_bpm_up()
        elif action is GestureAction.BPM_DOWN:
            self.action_bpm_down()
        elif action is GestureAction.MUTE:
            self.action_toggle_mute()
        elif action is GestureAction.QUIT:
            self.action_quit()

    def _poll_gestures(self, now_ns: int) -> None:
        if not self.gestures or self.gesture_detector is None:
            return
        while True:
            gesture = self.gesture_detector.poll(now_ns)
            if gesture is None:
                break
            self._pending_gestures.append(gesture)

    def _dispatch_gestures(self) -> None:
        while self._pending_gestures:
            event = self._pending_gestures.pop(0)
            self._handle_gesture_event(event)
            if self._finalized and event.action is GestureAction.QUIT:
                self._pending_gestures.clear()
                break

    # -- cycle scheduling ------------------------------------------------
    def _bar_lengths(self) -> tuple[float, int, float]:
        pattern = self.engine.pattern
        denominator = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
        beats_per_bar = pattern.time_sig_num * (4.0 / denominator)
        beat_ns = 60_000_000_000.0 / self.engine.bpm
        bar_ns = int(round(beat_ns * beats_per_bar))
        return beats_per_bar, bar_ns, beat_ns

    def _start_cycle(self, now_ns: int) -> None:
        start = int(now_ns)
        self.engine.start_cycle(start)

        beats_per_bar, bar_ns, beat_ns = self._bar_lengths()
        bars = max(1, int(self.engine.pattern.bars))
        call_start = start + COUNT_IN_BARS * bar_ns
        if self.engine.config.play_along:
            call_end = call_start
        else:
            call_end = call_start + bars * bar_ns
        response_start = call_end
        response_end = response_start + bars * bar_ns

        cues = build_cycle_cues(
            start_ns=start,
            beat_ns=beat_ns,
            bars=bars,
            beats_per_bar=beats_per_bar,
            call_slots=self.engine.call_slots,
            response_start_ns=response_start,
            count_in_bars=COUNT_IN_BARS,
            click=self.engine.config.click,
        )

        self._schedule = _CycleSchedule(
            start_ns=start,
            bar_ns=bar_ns,
            beat_ns=beat_ns,
            bars=bars,
            beats_per_bar=beats_per_bar,
            call_start_ns=call_start,
            response_start_ns=response_start,
            response_end_ns=response_end,
            cues=cues,
        )
        if self.midi_out is not None and not self.engine.paused:
            self._cue_scheduler.schedule(cues)

        self._mock_hits = []
        self._mock_index = 0
        if self.mock_mode:
            self._mock_hits = generate_drill_response(
                list(self.engine.response_slots),
                self.engine.profile,
                self.mock_config,
            )

    def _shift_active_schedule(self, delta_ns: int) -> None:
        """Shift engine, schedule, toast, and pending mock hits forward after pause."""
        self.engine.shift_schedule(delta_ns)
        if self._schedule is not None:
            sched = self._schedule
            self._schedule = _CycleSchedule(
                start_ns=sched.start_ns + delta_ns,
                bar_ns=sched.bar_ns,
                beat_ns=sched.beat_ns,
                bars=sched.bars,
                beats_per_bar=sched.beats_per_bar,
                call_start_ns=sched.call_start_ns + delta_ns,
                response_start_ns=sched.response_start_ns + delta_ns,
                response_end_ns=sched.response_end_ns + delta_ns,
                cues=tuple((due + delta_ns, note, vel) for due, note, vel in sched.cues),
            )
        if self._mock_hits and self._mock_index < len(self._mock_hits):
            for idx in range(self._mock_index, len(self._mock_hits)):
                hit = self._mock_hits[idx]
                self._mock_hits[idx] = replace(hit, timestamp_ns=hit.timestamp_ns + delta_ns)
        if self._toast_until_ns > 0:
            self._toast_until_ns += delta_ns

    def _reschedule_remaining_cues(self, now_ns: int) -> None:
        if self.midi_out is None or self._schedule is None:
            return
        remaining = [cue for cue in self._schedule.cues if cue[0] >= now_ns]
        if remaining:
            self._cue_scheduler.schedule(remaining)

    def _advance_clock(self, now_ns: int | None = None) -> int:
        if self.engine.paused and self._paused_at_ns is not None:
            return self._paused_at_ns
        self._now_ns = int(now_ns) if now_ns is not None else self._clock_fn()
        return self._now_ns

    def _inject_mock(self, now_ns: int) -> None:
        while self._mock_index < len(self._mock_hits):
            hit = self._mock_hits[self._mock_index]
            if int(hit.timestamp_ns) > now_ns:
                break
            self._mock_index += 1
            if self.gestures and self.gesture_detector is not None:
                gesture = self.gesture_detector.feed(hit)
                if gesture is not None:
                    self._pending_gestures.append(gesture)
            self.engine.ingest(hit)

    def _drain_source(self, *, ingest: bool = True) -> None:
        source = self.source
        if source is None:
            return
        try:
            events = source.drain()
        except Exception:  # noqa: BLE001 - a dead source must not kill the UI
            return
        for event in events:
            if self.gestures and self.gesture_detector is not None:
                gesture = self.gesture_detector.feed(event)
                if gesture is not None:
                    self._pending_gestures.append(gesture)
            if ingest:
                self.engine.ingest(event)

    def _tick(self, now_ns: int | None = None) -> None:
        if self._finalized:
            return

        current_ns = self._advance_clock(now_ns)
        phase = self.engine.advance_phase(current_ns)

        if not self.engine.paused:
            self._drain_source(ingest=True)
            if self.mock_mode:
                self._inject_mock(current_ns)
        elif self.gestures:
            # While paused only the gesture detector sees incoming events so a
            # pad gesture can resume without polluting the engine's hit stats.
            self._drain_source(ingest=False)

        if phase == DrillPhase.EVALUATE and self._evaluated_cycle < self.engine.cycle_index:
            self._evaluated_cycle = self.engine.cycle_index
            _, progression = self.engine.evaluate_response()
            if progression is not None:
                self._toast = progression
                self._toast_until_ns = current_ns + TOAST_DURATION_NS
            self._start_cycle(current_ns)

        if self.gestures:
            self._poll_gestures(self._now_ns)
            self._dispatch_gestures()
            if self._finalized:
                return

        self._refresh_view()

    # -- rendering -------------------------------------------------------
    def _refresh_view(self) -> None:
        snapshot = self.engine.snapshot()
        self.last_snapshot = snapshot
        self._render(snapshot)

    def _active_slot(self, snapshot: DrillSnapshot) -> int | None:
        schedule = self._schedule
        if schedule is None:
            return None
        if self.engine.phase == DrillPhase.CALL:
            origin = schedule.call_start_ns
        elif self.engine.phase == DrillPhase.RESPONSE:
            origin = schedule.response_start_ns
        else:
            return None

        beat_ns = schedule.beat_ns or 1.0
        elapsed_beats = max(0.0, (self._now_ns - origin) / beat_ns)
        beats_per_bar = schedule.beats_per_bar or 4.0
        bar = min(schedule.bars - 1, int(elapsed_beats // beats_per_bar))
        local_step = int(
            (elapsed_beats % beats_per_bar) * snapshot.pattern.subdivisions_per_beat
        )
        slots_per_bar = max(
            1,
            int(round(beats_per_bar * snapshot.pattern.subdivisions_per_beat)),
        )
        local_step = max(0, min(slots_per_bar - 1, local_step))
        return bar * slots_per_bar + local_step

    def _stage_beat_index(
        self, snapshot: DrillSnapshot
    ) -> tuple[int | None, str | None]:
        """Compute the highlighted beat and call/response side for stage mode."""

        schedule = self._schedule
        if schedule is None or self.engine.paused or snapshot.paused:
            return None, None
        phase = self.engine.phase
        if phase == DrillPhase.COUNT_IN:
            origin = schedule.start_ns
            side: str | None = None
        elif phase == DrillPhase.CALL:
            origin = schedule.call_start_ns
            side = "call"
        elif phase == DrillPhase.RESPONSE:
            origin = schedule.response_start_ns
            side = "response"
        else:
            return None, None

        beat_ns = schedule.beat_ns or 1.0
        elapsed_beats = max(0.0, (self._now_ns - origin) / beat_ns)
        beats_per_bar = schedule.beats_per_bar or 4.0
        beats = max(1, int(round(beats_per_bar)))
        return int(elapsed_beats) % beats, side

    def _render(self, snapshot: DrillSnapshot) -> None:
        if self._banner is None:
            return

        if self.stage:
            if self._stage_view is not None:
                beat_index, side = self._stage_beat_index(snapshot)
                self._stage_view.update(
                    render_drill_stage(
                        snapshot,
                        streak_total=max(1, int(self.engine.config.promote_bars)),
                        beat_index=beat_index,
                        side=side,
                    )
                )
            return

        toast: Text | None = None
        if self._toast is not None and self._now_ns < self._toast_until_ns:
            toast = _toast_text(self._toast)

        self._banner.update(
            _drill_banner(
                snapshot,
                toast,
                streak_total=max(1, int(self.engine.config.promote_bars)),
            )
        )

        assert self._strip is not None
        assert self._timing is not None
        assert self._history is not None
        assert self._progression is not None

        self._strip.update(
            render_pattern_strip(snapshot.pattern, active_slot=self._active_slot(snapshot))
        )
        self._timing.update(_timing_panel(snapshot))
        self._history.update(_bar_history(snapshot.bar_results))

        if self.source_error:
            self._progression.update(
                Text(f"⚠ {self.source_error}", style="bold red")
            )
        elif toast is not None:
            self._progression.update(toast)
        elif self._last_gesture_text is not None:
            self._progression.update(
                Text(f"gesture: {self._last_gesture_text}", style="dim")
            )
        elif snapshot.last_progression is not None:
            self._progression.update(
                Text(f"last: {snapshot.last_progression.message}", style="dim")
            )
        else:
            self._progression.update(
                Text("Adaptive tempo ready · play tight bars to level up", style="dim")
            )

    # -- lifecycle -------------------------------------------------------
    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001 - timer may already be gone
                pass
        if self.source is not None:
            try:
                self.source.stop()
            except Exception:  # noqa: BLE001 - stopping must never raise
                pass
        try:
            self._cue_scheduler.stop()
        except Exception:  # noqa: BLE001 - stopping must never raise
            pass
        if self.midi_out is not None:
            try:
                self.midi_out.close()
            except Exception:  # noqa: BLE001 - closing must never raise
                pass
        try:
            summary, pad_stats, drill_bars = self.engine.finalize(store=self.store)
        except Exception as exc:  # noqa: BLE001 - keep the CLI recap working
            self.source_error = f"failed to finalize session: {exc}"
            return
        self.final_summary = summary
        self.final_pad_stats = list(pad_stats)
        self.final_drill_bars = list(drill_bars)

    def on_unmount(self) -> None:
        self._finalize()


__all__ = ["CLICK_NOTE", "DrillApp", "MonitorApp", "build_cycle_cues"]
