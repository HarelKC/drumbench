"""Pure Rich renderables for drum-bench's terminal surfaces.

Every public helper in this module is side-effect free: it accepts the
framework-independent dataclasses from :mod:`drum_bench.models` (or plain
sequences/dicts) and returns a Rich renderable.  Nothing here owns a
``Console``, so the output can be embedded in a Textual TUI, printed by the
Typer CLI, or captured in tests with ``Console(record=True)``.

The module deliberately avoids importing :mod:`drum_bench.ui.tui` or any
engine code; that keeps rendering importable (and testable) while the
interactive layer is still optional.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from drum_bench.analysis.calibration import LatencyCalibration
from drum_bench.analysis.dynamics import AccentTapSplit
from drum_bench.analysis.profile_learn import LearnedProfile
from drum_bench.analysis.records import RecordsReport
from drum_bench.analysis.report import (
    BIAS_MIN_HITS,
    BIAS_WINDOW_MS,
    MAX_RECURRING,
    DrillReport,
)
from drum_bench.charts.ascii_tab import label_for_target
from drum_bench.charts.model import Chart, beats_per_bar
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    DrillPattern,
    DynamicMetrics,
    HitEvent,
    KitProfile,
    MidiEvent,
    PadStats,
    PedalEvent,
    SessionSummary,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from drum_bench.engine.drill import DrillSnapshot
    from drum_bench.engine.ladder import LadderResult
    from drum_bench.engine.monitor import MonitorSnapshot

#: Unicode block ramp used by :func:`sparkline` (low -> high).
SPARK_BLOCKS = "▁▂▃▄▅▆▇█"

#: Filled / empty glyphs for horizontal usage bars.
USAGE_FILLED = "█"
USAGE_EMPTY = "░"

#: Velocity band thresholds (mirror :mod:`drum_bench.analysis.dynamics`).
GHOST_MAX = 35
SOFT_MAX = 90
BACKBEAT_MAX = 120

#: Timing gauge style bands in milliseconds.
TIMING_GREEN_MS = 15.0
TIMING_YELLOW_MS = 30.0

#: Severity ordering used when multiple offsets share a gauge column.
_SEVERITY = {"green": 0, "yellow": 1, "red": 2}


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _format_duration(seconds: float | None) -> str:
    """Render seconds as ``m:ss`` (or ``h:mm:ss``) for compact KPI cards."""

    if seconds is None:
        return "—"
    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _fmt(value: Any, spec: str = ".1f", *, suffix: str = "") -> str:
    """Format an optional number, returning an em dash when it is missing."""

    if value is None:
        return "—"
    try:
        return f"{float(value):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _accuracy_style(accuracy_pct: float) -> str:
    """Match the green/yellow/red bands used by the live bar table."""

    if accuracy_pct >= 90:
        return "green"
    if accuracy_pct >= 65:
        return "yellow"
    return "red"


def _downsample(values: Sequence[float], width: int) -> list[float]:
    """Average *values* into *width* buckets, preserving the overall shape."""

    count = len(values)
    if width <= 0:
        return []
    if width >= count:
        return [float(value) for value in values]

    buckets: list[float] = []
    for index in range(width):
        start = index * count // width
        end = max(start + 1, (index + 1) * count // width)
        bucket = values[start:end]
        buckets.append(sum(bucket) / len(bucket))
    return buckets


def _styled_sparkline(values: Sequence[float], width: int | None = None, style: str = "cyan") -> Text:
    """Sparkline as a colored :class:`Text` (convenience for reports)."""

    return Text(sparkline(values, width=width), style=style)


def _usage_bar(count: int, maximum: int, width: int = 12) -> Text:
    """A green proportional usage bar used by the pad heatmap."""

    width = max(1, int(width))
    ratio = 0.0 if maximum <= 0 else _clamp(count / maximum, 0.0, 1.0)
    filled = int(round(ratio * width))
    if count > 0:
        filled = max(1, filled)
    bar = Text()
    if filled:
        bar.append(USAGE_FILLED * filled, style="green")
    if filled < width:
        bar.append(USAGE_EMPTY * (width - filled), style="dim")
    return bar


def _pad_sequence(
    pad_stats: Mapping[str, PadStats] | Sequence[PadStats],
) -> list[PadStats]:
    if isinstance(pad_stats, Mapping):
        stats = list(pad_stats.values())
    else:
        stats = list(pad_stats)
    return sorted(stats, key=lambda item: (-item.hit_count, item.pad))


def _short_timestamp(value: str | None) -> str:
    """Best-effort ISO-8601 shortening for session tables."""

    if not value:
        return "—"
    try:
        moment = datetime.fromisoformat(str(value))
        return moment.strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        text = str(value)
        return text[:16] if len(text) > 16 else text


# ---------------------------------------------------------------------------
# Sparkline / gauges
# ---------------------------------------------------------------------------
def sparkline(values: Sequence[float], width: int | None = None) -> str:
    """Render a Unicode block sparkline for *values*.

    Args:
        values: Numeric series.  Empty input yields ``""``.
        width: Optional maximum number of columns.  Longer series are averaged
            into ``width`` buckets; shorter series are left untouched.

    Constant series collapse to a flat mid-level block (``▅``) rather than
    producing a division-by-zero or an arbitrary flat edge.
    """

    series = [float(value) for value in values]
    if not series:
        return ""
    if width is not None:
        if width <= 0:
            return ""
        if len(series) > width:
            series = _downsample(series, width)
    if not series:
        return ""

    low = min(series)
    high = max(series)
    if high == low:
        return SPARK_BLOCKS[len(SPARK_BLOCKS) // 2] * len(series)

    span = high - low
    top = len(SPARK_BLOCKS) - 1
    chars: list[str] = []
    for value in series:
        index = int(round((value - low) / span * top))
        chars.append(SPARK_BLOCKS[max(0, min(top, index))])
    return "".join(chars)


def velocity_bar(velocity: int, width: int = 16) -> Text:
    """Color-code one MIDI velocity into a filled horizontal bar.

    Bands match the dynamics analyzer:

    * ``< 35``   ghost note — dim cyan
    * ``35..89`` soft note — green
    * ``90..120`` backbeat — yellow
    * ``> 120``  accent — bold red
    """

    width = max(1, int(width))
    value = max(0, min(127, int(velocity)))
    if value < GHOST_MAX:
        style = "dim cyan"
    elif value < SOFT_MAX:
        style = "green"
    elif value <= BACKBEAT_MAX:
        style = "yellow"
    else:
        style = "bold red"

    filled = int(round(value / 127.0 * width))
    if value > 0:
        filled = max(1, filled)
    filled = max(0, min(width, filled))

    bar = Text()
    if filled:
        bar.append(USAGE_FILLED * filled, style=style)
    if filled < width:
        bar.append(USAGE_EMPTY * (width - filled), style="dim")
    return bar


def timing_gauge(
    deltas_ms: Sequence[float],
    width: int = 41,
    max_ms: float = 50.0,
) -> Text:
    """Plot recent early/late offsets on an early-vs-late scatter meter.

    Offsets are clamped to the gauge edges using *max_ms*.  Points within
    ±15 ms are green, ±30 ms yellow, and anything beyond that red.

    Returns a two-line :class:`Text`: a legend (``EARLY | 0ms | LATE``) and the
    meter itself (``●`` marks, ``┼`` zero line, ``·`` background).
    """

    width = max(3, int(width))
    half = width // 2
    limit = abs(float(max_ms)) or 50.0
    recent = [float(delta) for delta in deltas_ms][-width:]

    meter = ["·"] * width
    styles = ["dim"] * width
    ranks = [-1] * width
    meter[half] = "┼"
    styles[half] = "dim"

    for delta in recent:
        position = half + int(round(delta / limit * half))
        position = max(0, min(width - 1, position))
        magnitude = abs(delta)
        if magnitude <= TIMING_GREEN_MS:
            style = "green"
        elif magnitude <= TIMING_YELLOW_MS:
            style = "yellow"
        else:
            style = "red"
        rank = _SEVERITY[style]
        if rank >= ranks[position]:
            ranks[position] = rank
            meter[position] = "●"
            styles[position] = style

    legend = Text("<<< EARLY  |  0ms  |  LATE >>>", style="dim")
    gauge = Text()
    gauge.append_text(legend)
    gauge.append("\n")
    for char, style in zip(meter, styles):
        gauge.append(char, style=style)
    return gauge


def hihat_pedal_bar(cc4: int | None, width: int = 20) -> Text:
    """Render continuous hi-hat openness from a CC#4 value.

    For the Roland / GM convention ``0`` is fully open and ``127`` is fully
    closed, so the marker travels left -> right as the pedal closes.  ``None``
    renders a hollow marker in the middle and an em dash for the value.
    """

    width = max(1, int(width))
    if cc4 is None:
        position = width // 2
        marker = "○"
        marker_style = "dim"
        value_text = "—"
    else:
        value = max(0, min(127, int(cc4)))
        position = int(round(value / 127.0 * (width - 1)))
        marker = "●"
        marker_style = "cyan"
        value_text = str(value)

    bar = Text()
    bar.append("OPEN ", style="dim")
    bar.append("─" * position, style="dim")
    bar.append(marker, style=marker_style)
    bar.append("─" * (width - 1 - position), style="dim")
    bar.append(" CLOSED", style="dim")
    bar.append(f"  CC#4={value_text}", style="dim")
    return bar


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------
def _event_time(event: MidiEvent) -> str:
    return f"{float(event.session_time_s):8.3f}s"


def render_probe_event(event: MidiEvent) -> Text:
    """Render one live MIDI event as a crisp single line for ``probe``."""

    if not isinstance(event, (HitEvent, PedalEvent, ChokeEvent)):
        raise TypeError(f"unsupported MIDI event type: {type(event).__name__}")

    line = Text()
    line.append(_event_time(event), style="dim")

    if isinstance(event, HitEvent):
        line.append("  HIT   ", style="bold cyan")
        line.append(event.pad, style="bold")
        line.append(f" [{event.group}/{event.zone}]", style="dim")
        line.append(f" vel {event.velocity:>3} ", style="bold")
        line.append_text(velocity_bar(event.velocity))
        if event.hihat_cc4 is not None:
            line.append(f"  hh={event.hihat_cc4}", style="cyan")
        if event.position_cc is not None:
            line.append(f"  pos={event.position_cc}", style="magenta")
        return line

    if isinstance(event, PedalEvent):
        if event.control == 4:
            line.append("  PEDAL ", style="bold cyan")
            line.append("CC#4 ", style="dim")
            line.append_text(hihat_pedal_bar(event.value))
        else:
            # Other controllers are not pedal travel: show a neutral bar and the
            # raw value instead of the hi-hat's OPEN/CLOSED scale.
            line.append("  CTRL  ", style="bold blue")
            line.append(f"CC#{event.control} ", style="dim")
            line.append_text(_usage_bar(event.value, 127, width=12))
            line.append(f" {event.value}", style="bold")
        return line

    if isinstance(event, ChokeEvent):
        line.append("  CHOKE ", style="bold magenta")
        line.append(event.pad, style="bold")
        line.append(f" pressure {event.pressure}", style="magenta")
        return line

    raise TypeError(f"unsupported MIDI event type: {type(event).__name__}")


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------
def render_devices_table(
    input_ports: Sequence[str],
    output_ports: Sequence[str],
    detected_input: str | None = None,
    detected_output: str | None = None,
) -> Panel:
    """Render MIDI inputs/outputs, highlighting the auto-detected TD-25."""

    table = Table(
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("", width=2, no_wrap=True)
    table.add_column("Direction", width=9, no_wrap=True)
    table.add_column("Port", overflow="fold")
    table.add_column("Status", width=10, no_wrap=True)

    def add_row(port: str, direction: str, detected: bool) -> None:
        table.add_row(
            Text("▶" if detected else " ", style="green"),
            Text(direction, style="cyan"),
            Text(port, style="bold green" if detected else ""),
            Text("detected" if detected else "", style="green"),
        )

    for port in input_ports:
        add_row(str(port), "INPUT", str(port) == detected_input)
    for port in output_ports:
        add_row(str(port), "OUTPUT", str(port) == detected_output)

    if not input_ports and not output_ports:
        table.add_row(
            " ",
            Text("—", style="dim"),
            Text("No MIDI ports found", style="dim"),
            "",
        )

    return Panel(
        table,
        title="[bold]MIDI Devices[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Pad heatmap
# ---------------------------------------------------------------------------
def render_pad_heatmap(
    pad_stats: Mapping[str, PadStats] | Sequence[PadStats],
    total_hits: int | None = None,
) -> Table:
    """Render per-pad usage sorted by hit count (heatmap style)."""

    stats = _pad_sequence(pad_stats)
    total = total_hits if total_hits is not None else sum(item.hit_count for item in stats)
    maximum = max((item.hit_count for item in stats), default=0)

    table = Table(
        title="Pad Heatmap",
        box=box.SIMPLE_HEAD,
        expand=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Pad", style="bold", no_wrap=True, width=12)
    table.add_column("Group", style="dim", no_wrap=True, width=8)
    table.add_column("Hits", justify="right", width=5)
    table.add_column("% share", justify="right", width=7)
    table.add_column("Usage", no_wrap=True, width=11)
    table.add_column("Min", justify="right", width=4)
    table.add_column("Avg", justify="right", width=5)
    table.add_column("P90", justify="right", width=5)
    table.add_column("Max", justify="right", width=4)
    table.add_column("Velocity", no_wrap=True, width=8)

    for item in stats:
        share = 0.0 if total <= 0 else item.hit_count / total * 100.0
        table.add_row(
            item.pad,
            item.group,
            f"{item.hit_count:,}",
            f"{share:5.1f}%",
            _usage_bar(item.hit_count, maximum, width=10),
            str(item.vel_min),
            f"{item.vel_avg:.1f}",
            f"{item.vel_p90:.1f}",
            str(item.vel_max),
            _styled_sparkline(item.histogram, style="cyan"),
        )

    if not stats:
        table.caption = "No pad activity recorded"
    return table


# ---------------------------------------------------------------------------
# Session recap
# ---------------------------------------------------------------------------
def _kpi_grid(rows: Sequence[tuple[str, Text | str, str, Text | str]]) -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(justify="right", style="bold")
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(justify="right", style="bold")
    for left_label, left_value, right_label, right_value in rows:
        grid.add_row(left_label, left_value, right_label, right_value)
    return grid


def render_session_summary(
    summary: SessionSummary,
    pad_stats: Sequence[PadStats] = (),
    drill_bars: Sequence[DrillBarResult] = (),
) -> Panel:
    """Render an end-of-session recap card with KPIs, pads and drill bars."""

    ghost = (
        "—" if summary.ghost_ratio is None else f"{summary.ghost_ratio * 100:.1f}%"
    )
    # Free play has no sticking labels, so a hand balance only exists for drill
    # sessions; say so instead of printing a meaningless dash.
    hand = (
        _fmt(summary.hand_balance, ".2f")
        if summary.hand_balance is not None
        else Text("drill only", style="dim")
    )

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Duration",
            _format_duration(summary.duration_s),
            "Total hits",
            f"{summary.total_hits:,}",
        ),
        (
            "BPM start",
            _fmt(summary.bpm_start, ".0f"),
            "Peak BPM",
            Text(_fmt(summary.bpm_peak, ".0f"), style="green"),
        ),
        (
            "Mean jitter",
            _fmt(summary.mean_jitter_ms, ".1f", suffix=" ms"),
            "Ghost ratio",
            ghost,
        ),
        (
            "Hand balance",
            hand,
            "Fatigue onset",
            _format_duration(summary.fatigue_onset_s)
            if summary.fatigue_onset_s is not None
            else "—",
        ),
    ]

    header = Text()
    header.append(f"{summary.session_id}", style="bold")
    header.append(f"  ·  {summary.mode}", style="cyan")
    header.append(f"  ·  {summary.profile}", style="dim")
    header.append(
        f"\n{_short_timestamp(summary.started_at)} → {_short_timestamp(summary.ended_at)}",
        style="dim",
    )

    sections: list[Any] = [header, _kpi_grid(rows)]

    saved_pads = _pad_sequence(pad_stats)
    if saved_pads:
        pad_table = Table(
            title="Top Pads",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        pad_table.add_column("Pad", style="bold")
        pad_table.add_column("Group", style="dim")
        pad_table.add_column("Hits", justify="right")
        pad_table.add_column("% share", justify="right")
        for item in saved_pads[:5]:
            share = (
                0.0
                if summary.total_hits <= 0
                else item.hit_count / summary.total_hits * 100.0
            )
            pad_table.add_row(
                item.pad,
                item.group,
                f"{item.hit_count:,}",
                f"{share:5.1f}%",
            )
        sections.append(pad_table)

    if drill_bars:
        bar_table = Table(
            title="Drill Bars",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        bar_table.add_column("Bar", justify="right")
        bar_table.add_column("Accuracy", justify="right")
        bar_table.add_column("Hits", justify="right")
        bar_table.add_column("Mean Δ", justify="right")
        bar_table.add_column("Jitter", justify="right")
        bar_table.add_column("RMSE", justify="right")
        for bar in drill_bars:
            bar_table.add_row(
                str(bar.bar_index + 1),
                f"{bar.accuracy_pct:5.1f}%",
                f"{bar.matched_count}/{bar.expected_count}",
                f"{bar.mean_offset_ms:+.1f} ms",
                f"{bar.jitter_ms:.1f} ms",
                f"{bar.rmse_ms:.1f} ms",
            )
        sections.append(bar_table)

    if summary.notes:
        sections.append(Text(summary.notes, style="italic dim"))

    return Panel(
        Group(*sections),
        title="[bold]Session Recap[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Aggregate stats report
# ---------------------------------------------------------------------------
def render_stats_report(stats: dict, window_label: str = "7d") -> Group:
    """Render the dict returned by :meth:`SessionStore.aggregate_stats`."""

    session_count = int(stats.get("session_count") or 0)
    total_hits = int(stats.get("total_hits") or 0)
    total_duration = float(stats.get("total_duration_s") or 0.0)
    peak_bpm = stats.get("peak_bpm")
    avg_jitter = stats.get("avg_jitter_ms")
    avg_ghost = stats.get("avg_ghost_ratio")
    avg_hand = stats.get("avg_hand_balance")

    kpi_rows: list[tuple[str, Text | str, str, Text | str]] = [
        ("Sessions", str(session_count), "Total hits", f"{total_hits:,}"),
        (
            "Practice time",
            _format_duration(total_duration),
            "Peak BPM",
            Text(_fmt(peak_bpm, ".0f"), style="green"),
        ),
        (
            "Avg jitter",
            _fmt(avg_jitter, ".1f", suffix=" ms"),
            "Ghost ratio",
            "—" if avg_ghost is None else f"{float(avg_ghost) * 100:.1f}%",
        ),
        (
            "Hand balance",
            _fmt(avg_hand, ".2f"),
            "Window",
            window_label,
        ),
    ]
    summary_panel = Panel(
        _kpi_grid(kpi_rows),
        title="[bold]Practice Stats[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )

    jitter_trend = list(stats.get("jitter_trend") or [])
    bpm_trend = list(stats.get("bpm_trend") or [])
    trend_grid = Table.grid(padding=(0, 2))
    trend_grid.add_column(style="dim", no_wrap=True)
    trend_grid.add_column(no_wrap=True)
    trend_grid.add_column(style="dim", no_wrap=True)

    if jitter_trend:
        trend_grid.add_row(
            "Jitter (ms)",
            _styled_sparkline(jitter_trend, style="cyan"),
            f"{min(jitter_trend):.1f} → {max(jitter_trend):.1f}",
        )
    else:
        trend_grid.add_row("Jitter (ms)", Text("no data", style="dim"), "")
    if bpm_trend:
        trend_grid.add_row(
            "Peak BPM",
            _styled_sparkline(bpm_trend, style="green"),
            f"{min(bpm_trend):.0f} → {max(bpm_trend):.0f}",
        )
    else:
        trend_grid.add_row("Peak BPM", Text("no data", style="dim"), "")

    trends_panel = Panel(
        trend_grid,
        title="[bold]Trends[/bold]",
        border_style="blue",
        padding=(0, 1),
    )

    top_pads = list(stats.get("top_pads") or [])
    pads_table = Table(
        title="Top Pads",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    pads_table.add_column("Pad", style="bold")
    pads_table.add_column("Hits", justify="right")
    pads_table.add_column("% share", justify="right")
    for pad, hits in top_pads[:10]:
        share = 0.0 if total_hits <= 0 else int(hits) / total_hits * 100.0
        pads_table.add_row(str(pad), f"{int(hits):,}", f"{share:5.1f}%")
    if not top_pads:
        pads_table.caption = "No pad data in this window"

    sessions = list(stats.get("sessions") or [])
    sessions_table = Table(
        title="Recent Sessions",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    sessions_table.add_column("Started", style="dim", no_wrap=True)
    sessions_table.add_column("Mode", style="cyan")
    sessions_table.add_column("Duration", justify="right")
    sessions_table.add_column("Hits", justify="right")
    sessions_table.add_column("Jitter", justify="right")
    sessions_table.add_column("Peak BPM", justify="right")
    for session in sessions[:10]:
        sessions_table.add_row(
            _short_timestamp(session.started_at),
            session.mode,
            _format_duration(session.duration_s),
            f"{session.total_hits:,}",
            _fmt(session.mean_jitter_ms, ".1f", suffix=" ms"),
            _fmt(session.bpm_peak, ".0f"),
        )
    if not sessions:
        sessions_table.caption = "No sessions recorded"

    return Group(
        summary_panel,
        trends_panel,
        pads_table,
        sessions_table,
    )


# ---------------------------------------------------------------------------
# Drill report
# ---------------------------------------------------------------------------
def _bar_bias(mean_offset_ms: float, matched: int) -> str:
    """Classify a bar's mean offset the same way per-pad bias is classified."""

    if mean_offset_ms >= BIAS_WINDOW_MS:
        return "late"
    if mean_offset_ms <= -BIAS_WINDOW_MS:
        return "early"
    if matched >= BIAS_MIN_HITS:
        return "centred"
    return "unknown"


def render_drill_report(report: DrillReport, summary: SessionSummary) -> Group:
    """Render a per-session drill report with per-bar, per-pad and recurring errors."""

    if not report.bars:
        return Group(
            Text("No drill bars were recorded for this session.", style="dim")
        )

    patterns: list[str] = []
    for bar in report.bars:
        if bar.pattern_name not in patterns:
            patterns.append(bar.pattern_name)

    header = Text()
    header.append(report.session_id, style="bold")
    header.append(f"  ·  {summary.mode}", style="cyan")
    header.append(f"  ·  {', '.join(patterns)}", style="dim")
    header.append(
        f"\n{_short_timestamp(summary.started_at)} → "
        f"{_short_timestamp(summary.ended_at)}",
        style="dim",
    )

    accuracy = Text(
        f"{report.overall_accuracy_pct:.1f}%",
        style=_accuracy_style(report.overall_accuracy_pct),
    )
    kpi_rows: list[tuple[str, Text | str, str, Text | str]] = [
        ("Overall accuracy", accuracy, "Expected hits", f"{report.expected_count:,}"),
        ("Matched", f"{report.matched_count:,}", "Tight", f"{report.tight_count:,}"),
        ("Good", f"{report.good_count:,}", "Miss", f"{report.miss_count:,}"),
        ("Extra", f"{report.extra_count:,}", "Mean offset", _fmt(report.mean_offset_ms, "+.1f", suffix=" ms")),
        (
            "Jitter",
            _fmt(report.jitter_ms, ".1f", suffix=" ms"),
            "Early / late",
            f"{report.early_count} / {report.late_count}",
        ),
    ]
    summary_panel = Panel(
        Group(header, _kpi_grid(kpi_rows)),
        title="[bold]Drill Report[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )

    bar_table = Table(
        title="Per-Bar Errors",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    bar_table.add_column("Bar", justify="right")
    bar_table.add_column("BPM", justify="right")
    bar_table.add_column("Accuracy", justify="right")
    bar_table.add_column("Hits", justify="right")
    bar_table.add_column("Miss", justify="right")
    bar_table.add_column("Extra", justify="right")
    bar_table.add_column("Mean Δ", justify="right")
    bar_table.add_column("Jitter", justify="right")
    bar_table.add_column("Bias")
    for bar in report.bars:
        bar_table.add_row(
            str(bar.bar_index + 1),
            f"{bar.bpm:.0f}",
            Text(f"{bar.accuracy_pct:5.1f}%", style=_accuracy_style(bar.accuracy_pct)),
            f"{bar.matched_count}/{bar.expected_count}",
            str(bar.miss_count),
            str(bar.extra_count),
            f"{bar.mean_offset_ms:+.1f} ms",
            f"{bar.jitter_ms:.1f} ms",
            _bar_bias(bar.mean_offset_ms, bar.matched_count),
        )

    pad_table = Table(
        title="Per-Pad Errors",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    pad_table.add_column("Pad", style="bold")
    pad_table.add_column("Group", style="dim")
    pad_table.add_column("Expected", justify="right")
    pad_table.add_column("Matched", justify="right")
    pad_table.add_column("Miss", justify="right")
    pad_table.add_column("Mean Δ", justify="right")
    pad_table.add_column("Mean |Δ|", justify="right")
    pad_table.add_column("Bias")
    for pad in report.pad_errors:
        pad_table.add_row(
            pad.pad,
            pad.group,
            str(pad.expected),
            str(pad.matched),
            str(pad.miss),
            _fmt(pad.mean_delta_ms, "+.1f", suffix=" ms"),
            _fmt(pad.mean_abs_delta_ms, ".1f", suffix=" ms"),
            pad.bias,
        )
    if not report.pad_errors:
        pad_table.caption = "No per-pad stroke data recorded"

    if report.recurring:
        findings = Text()
        for index, error in enumerate(report.recurring[:MAX_RECURRING]):
            if index:
                findings.append("\n")
            findings.append("• ", style="yellow")
            findings.append(error.label, style="bold")
            findings.append(f" — {error.detail}")
        recurring_panel = Panel(
            findings,
            title="[bold]Recurring Errors[/bold]",
            border_style="yellow",
            padding=(0, 1),
        )
    else:
        recurring_panel = Panel(
            Text("No recurring error pattern found", style="dim"),
            title="[bold]Recurring Errors[/bold]",
            border_style="dim",
            padding=(0, 1),
        )

    return Group(summary_panel, bar_table, pad_table, recurring_panel)


# ---------------------------------------------------------------------------
# Personal bests
# ---------------------------------------------------------------------------
def render_records_report(
    report: RecordsReport, window_label: str = "all time"
) -> Group:
    """Render personal bests, clean-bar streaks and practice-day streaks."""

    footer = Text(
        f"{report.session_count} sessions · "
        f"{report.drill_session_count} drill sessions · window: {window_label}",
        style="dim",
    )

    has_history = (
        report.best_session_accuracy is not None
        or report.highest_clean_bpm is not None
        or report.longest_clean_streak.bars > 0
        or report.longest_practice_day_streak.days > 0
    )
    if not has_history:
        return Group(
            Text("no personal bests recorded yet", style="dim"),
            footer,
        )

    rows: list[tuple[str, str, str, str, str]] = []

    if report.best_session_accuracy is not None:
        best = report.best_session_accuracy
        rows.append(
            (
                best.label,
                f"{best.value:.1f}{best.unit}",
                best.session_id[:8],
                _short_timestamp(best.started_at),
                best.detail,
            )
        )
    else:
        rows.append(("Best session accuracy", "—", "—", "—", "no drill bars yet"))

    if report.highest_clean_bpm is not None:
        best = report.highest_clean_bpm
        rows.append(
            (
                best.label,
                f"{best.value:.0f} {best.unit}",
                best.session_id[:8],
                _short_timestamp(best.started_at),
                best.detail,
            )
        )
    else:
        rows.append(("Highest clean BPM", "—", "—", "—", "no clean bars yet"))

    clean_streaks = (
        ("Longest clean-bar streak", report.longest_clean_streak, "longest run"),
        ("Current clean-bar streak", report.current_clean_streak, "trailing run"),
    )
    for label, streak, detail in clean_streaks:
        unit = "bar" if streak.bars == 1 else "bars"
        rows.append(
            (
                label,
                f"{streak.bars} {unit}",
                (streak.session_id[:8] if streak.session_id else "—"),
                _short_timestamp(streak.started_at),
                detail,
            )
        )

    day_streaks = (
        ("Longest practice-day streak", report.longest_practice_day_streak),
        ("Current practice-day streak", report.current_practice_day_streak),
    )
    for label, streak in day_streaks:
        when = (
            f"{streak.start_date} → {streak.end_date}"
            if streak.start_date and streak.end_date
            else "—"
        )
        rows.append(
            (
                label,
                f"{streak.days} {'day' if streak.days == 1 else 'days'}",
                "—",
                when,
                "consecutive practice days",
            )
        )

    table = Table(
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Record", style="bold", no_wrap=True)
    table.add_column("Value", justify="right", no_wrap=True)
    table.add_column("Session", style="dim", no_wrap=True)
    table.add_column("When", style="dim", no_wrap=True)
    table.add_column("Detail", style="dim")
    for record, value, session, when, detail in rows:
        table.add_row(record, value, session, when, detail)

    sections: list[Any] = [
        Panel(
            table,
            title="[bold]Personal Bests[/bold]",
            border_style="cyan",
            padding=(0, 1),
        )
    ]

    if report.per_pattern_best_bpm:
        pattern_table = Table(
            title="Best Clean BPM by Pattern",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        pattern_table.add_column("Pattern", style="bold")
        pattern_table.add_column("BPM", justify="right")
        for name, bpm in report.per_pattern_best_bpm:
            pattern_table.add_row(name, f"{bpm:.0f}")
        sections.append(pattern_table)

    sections.append(footer)
    return Group(*sections)


# ---------------------------------------------------------------------------
# Tempo ladder
# ---------------------------------------------------------------------------
_STOP_REASON_LABELS = {
    "first_rung_failed": "first rung failed",
    "failed_rung": "failed rung",
    "max_bpm": "reached max BPM",
    "safety_limit": "stopped at rung limit",
}


def _stop_reason_label(reason: str) -> str:
    """Humanize a ladder stop reason for display."""

    return _STOP_REASON_LABELS.get(reason, str(reason).replace("_", " "))


def render_ladder_report(result: LadderResult) -> Group:
    """Render a tempo-ladder summary and per-rung timing table."""

    if result.max_clean_bpm is None:
        max_clean: Text = Text("none", style="red dim")
    else:
        max_clean = Text(f"{result.max_clean_bpm:.0f} BPM", style="bold green")

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        ("Pattern", result.pattern_name, "Start", f"{result.start_bpm:.0f} BPM"),
        (
            "Step",
            f"{result.step_bpm:.0f} BPM",
            "Max",
            f"{result.max_bpm:.0f} BPM",
        ),
        (
            "Clean threshold",
            f"{result.clean_accuracy:.0f}%",
            "Rungs",
            str(len(result.rungs)),
        ),
        (
            "Max clean BPM",
            max_clean,
            "Stopped",
            _stop_reason_label(result.stopped_reason),
        ),
    ]
    summary_panel = Panel(
        _kpi_grid(rows),
        title="[bold]Tempo Ladder[/bold]",
        subtitle=(
            f"{result.pattern_name} · {result.start_bpm:.0f} → "
            f"{result.max_bpm:.0f} BPM"
        ),
        border_style="cyan",
        padding=(0, 1),
    )

    if not result.rungs:
        return Group(
            summary_panel,
            Text("No rungs were completed.", style="dim"),
        )

    table = Table(
        title="Rungs",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Rung", justify="right")
    table.add_column("BPM", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Mean Δ", justify="right")
    table.add_column("Mean |Δ|", justify="right")
    table.add_column("Jitter", justify="right")
    table.add_column("Clean")

    for index, rung in enumerate(result.rungs, start=1):
        table.add_row(
            str(index),
            f"{rung.bpm:.0f}",
            Text(
                f"{rung.accuracy_pct:5.1f}%",
                style=_accuracy_style(rung.accuracy_pct),
            ),
            _fmt(rung.mean_offset_ms, "+.1f", suffix=" ms"),
            _fmt(rung.mean_abs_offset_ms, ".1f", suffix=" ms"),
            _fmt(rung.jitter_ms, ".1f", suffix=" ms"),
            Text(
                "✓" if rung.clean else "✗",
                style="bold green" if rung.clean else "bold red",
            ),
        )

    return Group(summary_panel, table)


# ---------------------------------------------------------------------------
# Drill pattern strip
# ---------------------------------------------------------------------------
def _primary_step(steps: Sequence[Any]) -> Any:
    """Pick the hand step to display for one grid column."""

    hands = [step for step in steps if step.sticking in {"R", "L"}]
    if hands:
        return hands[-1]
    non_kick = [step for step in steps if step.target_group != "kick"]
    if non_kick:
        return non_kick[-1]
    return steps[0]


def render_pattern_strip(
    pattern: DrillPattern,
    active_slot: int | None = None,
) -> Panel:
    """Render a compact sticking/accent grid for a drill pattern.

    Each column is one subdivision.  The three visual rows per bar are
    accents (``>``), sticking (``R``/``L``/``F``), and beat markers (``|`` on
    beats, ``·`` elsewhere).  ``active_slot`` is an optional global column
    index (``bar * slots_per_bar + subdivision``) highlighted with ``^``.
    """

    denominator = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
    beats_per_bar = pattern.time_sig_num * (4.0 / denominator)
    subdivisions = max(1, int(pattern.subdivisions_per_beat))
    slots_per_bar = max(1, int(round(beats_per_bar * subdivisions)))
    bars = max(1, int(pattern.bars))
    total_slots = slots_per_bar * bars

    by_slot: dict[int, list[Any]] = {}
    for step in pattern.steps:
        bar = int(step.bar_offset_beats // beats_per_bar)
        bar = max(0, min(bars - 1, bar))
        local = int(step.subdivision_index) % slots_per_bar
        by_slot.setdefault(bar * slots_per_bar + local, []).append(step)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", justify="right", no_wrap=True)
    grid.add_column(no_wrap=True)

    for bar in range(bars):
        accents: list[str] = []
        sticking: list[str] = []
        markers: list[str] = []
        playhead: list[str] = []
        for local in range(slots_per_bar):
            slot = bar * slots_per_bar + local
            steps = by_slot.get(slot, [])
            if steps:
                primary = _primary_step(steps)
                display_steps = [
                    step for step in steps if step.target_group != "kick"
                ] or steps
                accents.append(">" if any(step.accent for step in display_steps) else " ")
                symbol = str(primary.sticking or "?").strip().upper()
                sticking.append(symbol[:1] if symbol else "·")
            else:
                accents.append(" ")
                sticking.append("·")
            markers.append("|" if local % subdivisions == 0 else "·")
            playhead.append("^" if active_slot == slot else " ")

        block = Text()
        block.append("".join(accents), style="bold yellow")
        block.append("\n")
        block.append("".join(sticking), style="bold")
        block.append("\n")
        block.append("".join(markers), style="dim")
        block.append("\n")
        block.append("".join(playhead), style="bold green")
        grid.add_row(f"{bar + 1}", block)

    legend = Text()
    legend.append(">", style="bold yellow")
    legend.append(" accent   ", style="dim")
    legend.append("R/L", style="bold")
    legend.append(" sticking   ", style="dim")
    legend.append("|", style="dim")
    legend.append(" beat", style="dim")

    signature = f"{pattern.time_sig_num}/{pattern.time_sig_den}"
    subtitle = (
        f"level {pattern.level} · {bars} bar{'s' if bars != 1 else ''} · "
        f"{signature} · {subdivisions}/beat · {total_slots} slots"
    )
    if pattern.description:
        subtitle = f"{pattern.description}  ·  {subtitle}"

    return Panel(
        Group(grid, legend),
        title=f"[bold]Drill Pattern · {pattern.name}[/bold]",
        subtitle=subtitle,
        border_style="magenta",
        padding=(0, 1),
    )


def _chart_lane_label(target_group: str, target_pad: str) -> str:
    """Best-effort short lane label for an arbitrary chart target."""

    try:
        return label_for_target(target_group, target_pad)
    except ValueError:
        return (target_group or target_pad or "?").upper()[:6]


def render_chart(chart: Chart) -> Group:
    """Render a practice chart as a metadata panel plus per-bar lane grids.

    Each bar row shows the number of events and a multi-line layout with one
    line per drum lane (canonical ASCII label, group name and subdivision
    grid where ``-`` is rest, ``o`` normal, ``X`` accent and ``g`` ghost).
    """

    event_total = len(chart.events)
    tempo_text = "—" if chart.tempo_bpm is None else f"{chart.tempo_bpm:g} BPM"
    page_text = "—" if chart.page is None else str(chart.page)
    header = Text()
    header.append(chart.name, style="bold")
    if chart.id:
        header.append(f"  ·  {chart.id}", style="dim")
    if chart.source:
        header.append(f"  ·  {chart.source}", style="cyan")

    kpi_rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Time signature",
            f"{chart.time_sig_num}/{chart.time_sig_den}",
            "Bars",
            str(chart.bars),
        ),
        (
            "Subdivisions",
            f"{chart.subdivisions_per_beat}/beat",
            "Events",
            f"{event_total:,}",
        ),
        ("Tempo", tempo_text, "Source", chart.source or "—"),
        ("Book", chart.book or "—", "Page", page_text),
    ]
    sections: list[Any] = [header, _kpi_grid(kpi_rows)]
    if chart.description:
        sections.append(Text(chart.description, style="italic"))
    if chart.tags:
        tags = Text()
        tags.append("Tags  ", style="dim")
        tags.append(", ".join(chart.tags), style="cyan")
        sections.append(tags)
    if chart.notes:
        sections.append(Text(chart.notes, style="dim"))

    summary_panel = Panel(
        Group(*sections),
        title="[bold]Practice Chart[/bold]",
        subtitle=(
            f"{chart.name} · {chart.time_sig_num}/{chart.time_sig_den} · "
            f"{chart.bars} bar{'s' if chart.bars != 1 else ''} · "
            f"{event_total} event{'s' if event_total != 1 else ''}"
        ),
        border_style="cyan",
        padding=(0, 1),
    )

    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    subdivisions = max(1, int(chart.subdivisions_per_beat))
    columns = max(1, int(round(bar_beats * subdivisions)))
    lane_order = ("HH", "OH", "HF", "RD", "CC", "SD", "CS", "HT", "MT", "FT", "BD")

    table = Table(
        title="Bar Grid",
        box=box.SIMPLE_HEAD,
        expand=False,
        min_width=28,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Bar", justify="right", no_wrap=True)
    table.add_column("Hits", justify="right", no_wrap=True)
    table.add_column("Layout", no_wrap=True)

    for bar in range(int(chart.bars)):
        bar_events = [event for event in chart.events if event.bar == bar]
        bar_events.sort(
            key=lambda event: (
                float(event.beat_offset),
                event.target_group,
                event.target_pad,
            )
        )
        if not bar_events:
            table.add_row(str(bar + 1), "0", Text("—", style="dim"))
            continue

        lanes: dict[tuple[str, str], list[str]] = {}
        for event in bar_events:
            label = _chart_lane_label(event.target_group, event.target_pad)
            key = (label, event.target_group)
            cells = lanes.setdefault(key, ["-"] * columns)
            column = int(round(float(event.beat_offset) * subdivisions))
            column = max(0, min(columns - 1, column))
            token = "X" if event.accent else "g" if event.ghost else "o"
            current = cells[column]
            if token == "X":
                cells[column] = "X"
            elif token == "g" and current not in {"X"}:
                cells[column] = "g"
            elif current == "-":
                cells[column] = token

        def lane_sort_key(item: tuple[tuple[str, str], list[str]]) -> tuple[int, str]:
            label, group = item[0]
            rank = lane_order.index(label) if label in lane_order else len(lane_order)
            return (rank, group)

        layout = Text()
        for index, ((label, group), cells) in enumerate(
            sorted(lanes.items(), key=lane_sort_key)
        ):
            if index:
                layout.append("\n")
            layout.append(f"{label:<3}", style="bold cyan")
            layout.append(f"{group:<9}", style="dim")
            grid_text = "".join(cells)
            style = (
                "bold yellow"
                if "X" in grid_text
                else "cyan"
                if "g" in grid_text
                else ""
            )
            layout.append(grid_text, style=style)
        table.add_row(str(bar + 1), str(len(bar_events)), layout)

    if event_total == 0:
        table.caption = "No events in this chart"

    return Group(summary_panel, table)


def render_chart_import(
    chart: Chart,
    warnings: Sequence[str] = (),
    *,
    saved: bool = False,
    saved_id: str | None = None,
) -> Group:
    """Render an imported chart's metadata, warnings and bar grid."""

    event_total = len(chart.events)
    tempo_text = "—" if chart.tempo_bpm is None else f"{chart.tempo_bpm:g} BPM"
    saved_text = saved_id if saved and saved_id else ("not saved" if not saved else "—")
    header = Text()
    header.append(chart.name, style="bold")
    if chart.source:
        header.append(f"  ·  {chart.source}", style="cyan")
    if chart.source_path:
        header.append(f"  ·  {chart.source_path}", style="dim")

    kpi_rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Source",
            chart.source or "—",
            "Bars",
            str(chart.bars),
        ),
        (
            "Time signature",
            f"{chart.time_sig_num}/{chart.time_sig_den}",
            "Events",
            f"{event_total:,}",
        ),
        (
            "Tempo",
            tempo_text,
            "Subdivisions",
            f"{chart.subdivisions_per_beat}/beat",
        ),
        (
            "Saved",
            saved_text,
            "Book / page",
            (
                f"{chart.book} p.{chart.page}"
                if chart.book and chart.page is not None
                else chart.book
                if chart.book
                else f"p.{chart.page}"
                if chart.page is not None
                else "—"
            ),
        ),
    ]

    sections: list[Any] = [header, _kpi_grid(kpi_rows)]
    warning_list = [str(item) for item in warnings if str(item).strip()]
    if warning_list:
        warning_text = Text()
        warning_text.append(
            f"Warnings ({len(warning_list)})", style="bold yellow"
        )
        for item in warning_list:
            warning_text.append(f"\n• {item}", style="yellow")
        sections.append(warning_text)
    else:
        sections.append(Text("No import warnings", style="green"))

    panel = Panel(
        Group(*sections),
        title="[bold]Chart Import[/bold]",
        subtitle=(
            f"{chart.name} · {chart.time_sig_num}/{chart.time_sig_den} · "
            f"{chart.bars} bar{'s' if chart.bars != 1 else ''} · "
            f"{event_total} event{'s' if event_total != 1 else ''}"
        ),
        border_style="green" if saved else "cyan",
        padding=(0, 1),
    )
    return Group(panel, render_chart(chart))


def render_health_report(summary: SessionSummary, health: Any) -> Panel:
    """Render a kit-health report (retriggers, phantom pads, pedal travel)."""

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Session",
            summary.session_id[:12],
            "Total hits",
            f"{health.total_hits or summary.total_hits:,}",
        ),
        (
            "Raw events",
            "recorded" if health.has_raw_events else "not recorded",
            "Retrigger pads",
            f"{len(health.retriggers):,}",
        ),
        (
            "Phantom pads",
            f"{len(health.phantoms):,}",
            "Pedal samples",
            f"{health.pedal.samples:,}" if health.pedal is not None else "—",
        ),
    ]

    sections: list[Any] = [_kpi_grid(rows)]

    if health.retriggers:
        table = Table(
            title="Pad retriggers",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        table.add_column("Pad", style="bold")
        table.add_column("Hits", justify="right")
        table.add_column("Doubles", justify="right", style="yellow")
        table.add_column("Share", justify="right")
        table.add_column("Median gap", justify="right")
        table.add_column("Median drop", justify="right")
        for finding in health.retriggers:
            table.add_row(
                finding.pad,
                f"{finding.pad_hits:,}",
                f"{finding.count:,}",
                f"{finding.share * 100:.1f}%",
                f"{finding.median_gap_ms:.0f} ms",
                f"-{finding.median_drop:.0f}",
            )
        sections.append(table)

    if health.phantoms:
        table = Table(
            title="Soft-only pads",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        table.add_column("Pad", style="bold")
        table.add_column("Group", style="dim")
        table.add_column("Hits", justify="right")
        table.add_column("Median velocity", justify="right")
        for finding in health.phantoms:
            table.add_row(
                finding.pad,
                finding.group,
                f"{finding.count:,}",
                f"{finding.median_velocity:.0f}",
            )
        sections.append(table)

    if health.pedal is not None:
        pedal = health.pedal
        body = Text()
        body.append("range ", style="dim")
        body.append(f"CC4 {pedal.value_min}..{pedal.value_max}")
        body.append("   occupied ", style="dim")
        body.append(f"{pedal.low_band}..{pedal.high_band}")
        body.append("   span ", style="dim")
        body.append(
            f"{pedal.span}",
            style="yellow" if pedal.barely_moves else "default",
        )
        if pedal.missing_top:
            body.append("   top of travel never reached", style="yellow")
        sections.append(Panel(body, title="[bold]Hi-hat pedal[/bold]", border_style="cyan"))

    if health.position is not None:
        position = health.position
        body = Text()
        body.append("samples ", style="dim")
        body.append(f"{position.samples:,}")
        body.append("   zones ", style="dim")
        body.append(
            f"{position.distinct_values} ({position.value_min}..{position.value_max})",
            style="yellow" if position.distinct_values <= 1 else "default",
        )
        body.append("   ordering ", style="dim")
        if position.samples:
            body.append(
                f"{position.leading} before / {position.lagging} after "
                f"(median {position.lead_median_ms:+.1f} ms)"
            )
        if position.usable:
            body.append("\nzone varies — usable as hand-position evidence")
        elif position.distinct_values <= 1:
            body.append("\nnever varies — check the TRS cable and Snare CC setting")
        sections.append(
            Panel(body, title="[bold]Snare strike position[/bold]", border_style="cyan")
        )

    if health.recommendations:
        advice = Text()
        for index, line in enumerate(health.recommendations):
            if index:
                advice.append("\n")
            advice.append("• ", style="yellow")
            advice.append(line)
        sections.append(
            Panel(advice, title="[bold]Fix these first[/bold]", border_style="yellow")
        )

    return Panel(
        Group(*sections),
        title=f"[bold]Kit Health · {summary.session_id[:8]}[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


def render_practice_plan(plan: Any) -> Panel:
    """Render a practice plan produced by :func:`build_practice_plan`."""

    sections: list[Any] = []

    if plan.focus:
        attention = Text()
        for index, line in enumerate(plan.focus):
            if index:
                attention.append("\n")
            attention.append("• ", style="cyan")
            attention.append(line)
        sections.append(
            Panel(attention, title="[bold]What stood out[/bold]", border_style="cyan")
        )

    if plan.steps:
        steps = Table(
            title="Prescribed drills",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        steps.add_column("#", style="dim", justify="right")
        steps.add_column("Command", style="bold")
        steps.add_column("Why", style="dim")
        for index, step in enumerate(plan.steps, start=1):
            steps.add_row(str(index), step.command, step.reason)
        sections.append(steps)

    if plan.hardware_notes:
        notes = Text()
        for index, line in enumerate(plan.hardware_notes):
            if index:
                notes.append("\n")
            notes.append("• ", style="yellow")
            notes.append(line)
        sections.append(
            Panel(notes, title="[bold]Before drilling[/bold]", border_style="yellow")
        )

    if not sections:
        sections.append(Text("nothing to work on — play more first", style="dim"))

    return Panel(
        Group(*sections),
        title="[bold]Practice Plan[/bold]",
        subtitle=f"session {plan.session_id[:8]}",
        border_style="magenta",
        padding=(0, 1),
    )


def render_comparison(report: Any, summary: SessionSummary, reference_name: str) -> Panel:
    """Render a take-versus-reference comparison."""

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Reference hits",
            f"{report.reference_count:,}",
            "Take hits",
            f"{report.take_count:,}",
        ),
        (
            "Matched",
            f"{report.matched:,}",
            "Accuracy",
            Text(f"{report.accuracy_pct:.1f}%", style="green" if report.accuracy_pct >= 85 else "yellow"),
        ),
        (
            "Missed",
            f"{report.missed:,}",
            "Extra",
            f"{report.extra:,}",
        ),
        (
            "Mean offset",
            _fmt(report.mean_offset_ms, "+.1f", suffix=" ms"),
            "Median offset",
            _fmt(report.median_offset_ms, "+.1f", suffix=" ms"),
        ),
        (
            "P95 |offset|",
            _fmt(report.p95_abs_offset_ms, ".1f", suffix=" ms"),
            "Wrong drum",
            f"{report.wrong_pad:,}",
        ),
        (
            "Velocity match",
            _fmt(report.velocity_correlation, ".2f"),
            "Session",
            summary.session_id[:8],
        ),
    ]
    sections: list[Any] = [_kpi_grid(rows)]

    if report.groups:
        table = Table(
            title="By instrument",
            box=box.SIMPLE_HEAD,
            expand=True,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        table.add_column("Group", style="bold")
        table.add_column("Matched", justify="right")
        table.add_column("Mean offset", justify="right")
        table.add_column("Median", justify="right")
        table.add_column("P95 |offset|", justify="right")
        table.add_column("Verdict", style="dim")
        for group, summary_group in sorted(
            report.groups.items(), key=lambda item: -item[1].matched
        ):
            if summary_group.mean_offset_ms > 8.0:
                verdict = "rushes/drags late"
            elif summary_group.mean_offset_ms < -8.0:
                verdict = "ahead of the part"
            else:
                verdict = "locked"
            table.add_row(
                group,
                f"{summary_group.matched:,}",
                f"{summary_group.mean_offset_ms:+.1f} ms",
                f"{summary_group.median_offset_ms:+.1f} ms",
                f"{summary_group.p95_abs_offset_ms:.1f} ms",
                verdict,
            )
        sections.append(table)

    return Panel(
        Group(*sections),
        title=f"[bold]Take vs {reference_name}[/bold]",
        subtitle=f"session {summary.session_id[:8]} · banded DTW alignment",
        border_style="cyan",
        padding=(0, 1),
    )


def render_sticking_report(
    summary: SessionSummary,
    inference: Any,
    by_pad: Sequence[Any],
    left_handed: bool = False,
    fitted: Any | None = None,
) -> Panel:
    """Render inferred hand usage per pad."""

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Session",
            summary.session_id[:8],
            "Handedness",
            "left" if left_handed else "right",
        ),
        (
            "Right strokes",
            f"{inference.hand_counts.get('R', 0):,}",
            "Left strokes",
            f"{inference.hand_counts.get('L', 0):,}",
        ),
        (
            "Foot strokes",
            f"{inference.hand_counts.get('F', 0):,}",
            "Left share",
            f"{inference.left_share * 100:.1f}%",
        ),
        (
            "Confidence",
            _fmt(inference.confidence, ".2f"),
            "Ambiguous",
            f"{len(inference.ambiguous):,}",
        ),
    ]

    sections: list[Any] = [_kpi_grid(rows)]

    if fitted is not None:
        provenance = Text()
        provenance.append("priors fitted from ", style="dim")
        provenance.append(f"{fitted.samples:,} labelled drill strokes")
        provenance.append(
            f"  ·  {len(fitted.pad_counts)} pad{'s' if len(fitted.pad_counts) != 1 else ''} seen  ·  "
            f"right-hand share {fitted.right_share:.0%}",
            style="dim",
        )
        details = fitted.describe(limit=6)
        if details:
            provenance.append("\n" + "\n".join(f"• {line}" for line in details))
        sections.append(
            Panel(provenance, title="[bold]Your own data[/bold]", border_style="cyan")
        )

    table = Table(
        title="Hand usage by pad",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Pad", style="bold")
    table.add_column("Strokes", justify="right")
    table.add_column("R", justify="right")
    table.add_column("L", justify="right")
    table.add_column("Foot", justify="right")
    table.add_column("Ambiguous", justify="right")
    table.add_column("Reads as")
    for item in by_pad[:14]:
        if item.foot and not (item.right or item.left):
            verdict = "foot only"
        elif item.ambiguous == item.strokes:
            verdict = Text("unknown (no evidence)", style="yellow")
        elif item.right >= item.left * 3 and item.right:
            verdict = "right hand"
        elif item.left >= item.right * 3 and item.left:
            verdict = "left hand"
        else:
            verdict = "both hands"
        table.add_row(
            item.pad,
            f"{item.strokes:,}",
            f"{item.right:,}",
            f"{item.left:,}",
            f"{item.foot:,}",
            f"{item.ambiguous:,}",
            verdict,
        )
    sections.append(table)

    caveat = Text()
    caveat.append("• ", style="dim")
    caveat.append(
        "Hands are inferred from kit layout, hand travel time and velocity, not "
        "observed. Repeated strokes on one pad (RRLL) are not identifiable from "
        "MIDI alone and are reported as ambiguous instead of guessed."
    )
    sections.append(Panel(caveat, title="[bold]How to read this[/bold]", border_style="dim"))

    return Panel(
        Group(*sections),
        title="[bold]Sticking inference[/bold]",
        subtitle=f"session {summary.session_id[:8]}",
        border_style="magenta",
        padding=(0, 1),
    )


def render_calibration_report(
    result: LatencyCalibration,
    profile_name: str,
    pad: str,
) -> Panel:
    """Render a latency-calibration result with samples and a recommendation."""

    confidence_style = {
        "high": "bold green",
        "medium": "yellow",
        "low": "yellow",
        "none": "red",
    }.get(result.confidence, "red")

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        ("Profile", profile_name, "Pad", pad),
        (
            "Matched samples",
            str(result.matched_count),
            "Tolerance",
            f"±{result.tolerance_ms:.1f} ms",
        ),
        (
            "Median",
            _fmt(result.median_delta_ms, "+.1f", suffix=" ms"),
            "Mean",
            _fmt(result.mean_delta_ms, "+.1f", suffix=" ms"),
        ),
        (
            "MAD",
            _fmt(result.mad_ms, ".1f", suffix=" ms"),
            "Confidence",
            Text(result.confidence, style=confidence_style),
        ),
        (
            "Recommended offset",
            _fmt(result.recommended_offset_ms, "+.1f", suffix=" ms"),
            "Samples",
            f"{len(result.samples):,}",
        ),
    ]
    sections: list[Any] = [_kpi_grid(rows)]

    if result.recommended_offset_ms is None:
        warning = Text()
        warning.append("insufficient data ", style="bold red")
        warning.append(
            f"— {result.matched_count} matched hit(s) within "
            f"±{result.tolerance_ms:.1f} ms. ",
            style="red",
        )
        warning.append(
            "Play steady single strokes on the pad with the clicks, try a "
            "slower --bpm, or record more --clicks. A stored offset is not "
            "changed.",
            style="dim",
        )
        sections.append(warning)
    else:
        recommendation = Text()
        recommendation.append("recommended ", style="dim")
        recommendation.append(
            f"{result.recommended_offset_ms:+.1f} ms", style="bold green"
        )
        recommendation.append(
            " — the listener subtracts this from raw hit timestamps.",
            style="dim",
        )
        recommendation.append(
            " Use --save to make it the default for monitor and drill.",
            style="dim",
        )
        sections.append(recommendation)

    if result.samples:
        samples_table = Table(
            title="Matched clicks",
            box=box.SIMPLE_HEAD,
            expand=False,
            show_edge=False,
            pad_edge=False,
            padding=(0, 1),
        )
        samples_table.add_column("Click #", justify="right")
        samples_table.add_column("Delta", justify="right")
        for index, sample in enumerate(result.samples[:8], start=1):
            samples_table.add_row(
                str(index),
                Text(f"{sample.delta_ms:+.1f} ms", style="cyan"),
            )
        if len(result.samples) > 8:
            samples_table.caption = f"showing 8 of {len(result.samples)} samples"
        sections.append(samples_table)

    return Panel(
        Group(*sections),
        title="[bold]Latency Calibration[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


def render_learned_profile(
    profile: KitProfile,
    source_session: str,
    path: Path,
    learned: LearnedProfile | None = None,
) -> Group:
    """Render a learned kit profile, optionally with its learning statistics.

    Persisted profiles only carry ``min_velocity``; the per-note hit counts and
    average velocities are session facts, so those columns fall back to ``—``
    unless the in-memory :class:`LearnedProfile` is supplied.
    """

    header = Text()
    header.append(profile.name, style="bold")
    header.append(f"  ·  session {source_session}", style="cyan")
    header.append(f"\n{path}", style="dim")

    device_text = ", ".join(profile.device_match) if profile.device_match else "—"
    cc_summary = Text()
    cc_summary.append("hi-hat CC#", style="dim")
    cc_summary.append(str(profile.hihat_cc))
    cc_summary.append(f" (max {profile.hihat_cc_max})", style="dim")
    cc_summary.append("   positional CC ", style="dim")
    cc_summary.append(
        "—" if profile.positional_cc is None else str(profile.positional_cc)
    )
    cc_summary.append("   choke aftertouch ", style="dim")
    cc_summary.append("on" if profile.choke_aftertouch else "off")
    cc_summary.append("   matches ", style="dim")
    cc_summary.append(device_text)

    stats_by_note = {} if learned is None else {note.note: note for note in learned.notes}

    table = Table(
        title="Notes",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Note", justify="right")
    table.add_column("Pad", style="bold")
    table.add_column("Group", style="dim")
    table.add_column("Zone", style="dim")
    table.add_column("Hits", justify="right")
    table.add_column("Avg vel", justify="right")
    table.add_column("Min vel", justify="right")
    for note, spec in sorted(profile.notes.items()):
        stats = stats_by_note.get(note)
        table.add_row(
            str(note),
            spec.pad,
            spec.group,
            spec.zone,
            "—" if stats is None else f"{stats.hits:,}",
            "—" if stats is None else f"{stats.vel_avg:.1f}",
            str(stats.min_velocity if stats is not None else spec.min_velocity),
        )

    note = Text(
        "min_velocity is only set when low outliers were clear: at least 8 hits "
        "and a hit below half the 10th percentile. Otherwise 0 keeps every hit.",
        style="dim",
    )

    return Group(
        Panel(
            Group(header, cc_summary, table, note),
            title="[bold]Learned Kit Profile[/bold]",
            border_style="cyan",
            padding=(0, 1),
        )
    )


def render_dynamics_report(
    summary: SessionSummary,
    metrics: DynamicMetrics,
    splits: Mapping[str, AccentTapSplit],
) -> Group:
    """Render snare dynamics plus per-pad accent/tap separation."""

    rows: list[tuple[str, Text | str, str, Text | str]] = [
        (
            "Snare hits",
            f"{metrics.snare_hits:,}",
            "Ghost ratio",
            f"{metrics.ghost_ratio * 100:.1f}%",
        ),
        (
            "Ghost / soft",
            f"{metrics.ghost_hits:,} / {metrics.soft_hits:,}",
            "Backbeat / accent",
            f"{metrics.backbeat_hits:,} / {metrics.accent_hits:,}",
        ),
        (
            "Dynamic spread",
            _fmt(metrics.dynamic_spread, ".1f"),
            "Stroke symmetry",
            _fmt(metrics.stroke_symmetry, ".2f"),
        ),
        (
            "Alternating runs",
            f"{metrics.alternating_runs:,}",
            "Alternating strokes",
            f"{metrics.alternating_strokes:,}",
        ),
    ]
    summary_panel = Panel(
        _kpi_grid(rows),
        title="[bold]Dynamics[/bold]",
        subtitle=f"session {summary.session_id}",
        border_style="cyan",
        padding=(0, 1),
    )

    bands = Text()
    bands.append("calibrated bands  ", style="dim")
    bands.append(f"ghost <{metrics.ghost_threshold}")
    bands.append(f"   soft <{metrics.backbeat_min}", style="green")
    bands.append(
        f"   backbeat {metrics.backbeat_min}–{metrics.backbeat_max}", style="yellow"
    )
    bands.append(f"   accent >{metrics.backbeat_max}", style="bold red")

    pads = Text()
    pads.append("pads  ", style="dim")
    pads.append(", ".join(sorted(splits)) if splits else "—", style="cyan")

    table = Table(
        title="Accent / Tap Separation",
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Pad", style="bold")
    table.add_column("Hits", justify="right")
    table.add_column("Split vel", justify="right")
    table.add_column("Accents", justify="right")
    table.add_column("Taps", justify="right")
    table.add_column("Accent avg", justify="right")
    table.add_column("Tap avg", justify="right")
    table.add_column("Ratio", justify="right")
    table.add_column("Bimodal")

    for pad, split in sorted(splits.items()):
        hits = split.accent_count + split.tap_count
        if split.bimodal and split.threshold is not None:
            table.add_row(
                pad,
                f"{hits:,}",
                str(split.threshold),
                f"{split.accent_count:,}",
                f"{split.tap_count:,}",
                _fmt(split.accent_avg, ".1f"),
                _fmt(split.tap_avg, ".1f"),
                _fmt(split.ratio, ".2f"),
                Text("yes", style="green"),
            )
        else:
            table.add_row(
                pad,
                f"{hits:,}",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
                Text("no", style="dim"),
                style="dim",
            )

    if not splits:
        table.caption = Text("no per-pad hits to separate", style="dim")

    return Group(summary_panel, bands, pads, table)


# ---------------------------------------------------------------------------
# Stage mode (distraction-free, minimal chrome)
# ---------------------------------------------------------------------------
_STAGE_PHASE_LABELS = {
    "idle": "READY",
    "count_in": "COUNT IN",
    "call": "LISTEN",
    "response": "PLAY",
    "evaluate": "SCORING",
    "paused": "PAUSED",
    "finished": "DONE",
}

_STAGE_PHASE_STYLES = {
    "READY": "dim",
    "COUNT IN": "bold black on cyan",
    "LISTEN": "bold black on yellow",
    "PLAY": "bold black on green",
    "SCORING": "bold black on magenta",
    "PAUSED": "bold white on blue",
    "DONE": "bold black on white",
}


def _big_text(value: str, style: str) -> Text:
    """A prominent single-line figure for stage mode.

    Terminal fonts have a fixed height, so "large" means bold, saturated
    colour and generous spacing rather than multi-line ASCII art.
    """

    return Text(value, style=style)


def render_drill_stage(
    snapshot: DrillSnapshot,
    *,
    streak_total: int = 4,
    beat_index: int | None = None,
    side: str | None = None,
) -> Group:
    """Render the minimal, distraction-free drill stage view.

    The layout is a single plain :class:`~rich.console.Group` (no tables or
    nested panels) sized comfortably for an 80x24 terminal: giant BPM figure,
    pattern name, level, phase badge, last-bar accuracy, streak indicator and
    one beat dot per beat in the bar.
    """

    phase_value = str(getattr(snapshot.phase, "value", snapshot.phase))
    paused = bool(getattr(snapshot, "paused", False)) or phase_value == "paused"
    if paused:
        phase_label = "PAUSED"
    elif phase_value in {"call", "response"} and side == "call":
        phase_label = "LISTEN"
    elif phase_value in {"call", "response"} and side == "response":
        phase_label = "PLAY"
    else:
        phase_label = _STAGE_PHASE_LABELS.get(phase_value, phase_value.upper())
    phase_style = _STAGE_PHASE_STYLES.get(phase_label, "bold")

    bpm_line = _big_text(f"{snapshot.bpm:.0f}", "bold green")
    bpm_line.append("  BPM", style="dim")

    pattern_line = Text(snapshot.pattern.name, style="bold magenta")

    meta_line = Text()
    meta_line.append(f"Level {snapshot.level}", style="bold cyan")
    meta_line.append("  ·  ", style="dim")
    meta_line.append(
        f"Streak {snapshot.streak_good_bars}/{max(1, int(streak_total))}",
        style="bold yellow",
    )

    badge_line = Text()
    badge_line.append(f" {phase_label} ", style=phase_style)
    if snapshot.click_muted:
        badge_line.append("  MUTED", style="bold yellow")

    accuracy_line = Text()
    accuracy_line.append("Accuracy  ", style="dim")
    last_bar = snapshot.last_bar_result
    if last_bar is None:
        accuracy_line.append_text(_big_text("—", "bold dim"))
    else:
        accuracy_line.append_text(
            _big_text(
                f"{last_bar.accuracy_pct:.1f}%",
                f"bold {_accuracy_style(last_bar.accuracy_pct)}",
            )
        )

    pattern = snapshot.pattern
    denominator = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
    beats = max(1, int(round(pattern.time_sig_num * (4.0 / denominator))))
    highlight = None if beat_index is None else int(beat_index) % beats
    dots = Text()
    dots.append("Beat  ", style="dim")
    for index in range(beats):
        if index:
            dots.append(" ", style="dim")
        if index == highlight:
            dots.append("●", style="bold green")
        else:
            dots.append("○", style="dim")

    return Group(
        Text(""),
        bpm_line,
        Text(""),
        pattern_line,
        meta_line,
        Text(""),
        badge_line,
        accuracy_line,
        dots,
    )


def render_monitor_stage(
    snapshot: MonitorSnapshot,
    *,
    paused: bool = False,
) -> Group:
    """Render the minimal, distraction-free free-play monitor stage view."""

    elapsed_line = _big_text(_format_duration(snapshot.elapsed_s), "bold cyan")
    elapsed_line.append("  ELAPSED", style="dim")

    hits_line = Text()
    hits_line.append("Hits  ", style="dim")
    hits_line.append_text(_big_text(f"{snapshot.total_hits:,}", "bold white"))

    bpm_line = Text()
    bpm_line.append("Tempo  ", style="dim")
    bpm_line.append_text(
        _big_text(
            "—" if snapshot.estimated_bpm is None else f"{snapshot.estimated_bpm:.0f}",
            "bold green",
        )
    )
    bpm_line.append("  BPM", style="dim")

    recent = snapshot.recent_hits
    last_hit = recent[-1] if recent else None
    last_line = Text()
    last_line.append("Last hit  ", style="dim")
    if last_hit is None:
        last_line.append_text(_big_text("—", "bold dim"))
    else:
        last_line.append_text(
            _big_text(f"{last_hit.pad}  vel {last_hit.velocity}", "bold")
        )

    badge_line = Text()
    if paused:
        badge_line.append(" PAUSED ", style="bold black on yellow")
    else:
        badge_line.append("● LIVE", style="bold green")

    return Group(
        Text(""),
        elapsed_line,
        Text(""),
        hits_line,
        bpm_line,
        Text(""),
        last_line,
        badge_line,
    )


__all__ = [
    "SPARK_BLOCKS",
    "hihat_pedal_bar",
    "render_calibration_report",
    "render_chart_import",
    "render_comparison",
    "render_devices_table",
    "render_drill_report",
    "render_drill_stage",
    "render_dynamics_report",
    "render_health_report",
    "render_ladder_report",
    "render_learned_profile",
    "render_monitor_stage",
    "render_pad_heatmap",
    "render_pattern_strip",
    "render_practice_plan",
    "render_probe_event",
    "render_records_report",
    "render_session_summary",
    "render_stats_report",
    "render_sticking_report",
    "sparkline",
    "timing_gauge",
    "velocity_bar",
]
