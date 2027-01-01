"""Tests for the pure Rich static renderers in :mod:`drum_bench.ui.render`."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from drum_bench.midi.generator import generate_pattern
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    HitEvent,
    PadStats,
    PedalEvent,
    SessionSummary,
)
from drum_bench.ui import (
    hihat_pedal_bar,
    render_devices_table,
    render_pad_heatmap,
    render_pattern_strip,
    render_probe_event,
    render_session_summary,
    render_stats_report,
    sparkline,
    timing_gauge,
    velocity_bar,
)
from drum_bench.ui.render import SPARK_BLOCKS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def render_plain(renderable: object) -> str:
    """Render *renderable* to plain text with a recording console."""

    console = Console(record=True, width=100)
    console.print(renderable)
    return console.export_text(clear=False)


def render_styled(renderable: object) -> str:
    """Render *renderable* with ANSI style codes preserved."""

    console = Console(record=True, width=100)
    console.print(renderable)
    return console.export_text(clear=False, styles=True)


def span_styles(text: Text) -> set[str]:
    return {str(span.style) for span in text.spans}


def make_summary(**overrides: object) -> SessionSummary:
    started = overrides.pop(
        "started_at", datetime(2026, 2, 1, 18, 30, tzinfo=timezone.utc)
    )
    duration = float(overrides.pop("duration_s", 3725.0))
    values: dict[str, object] = {
        "session_id": "session-render",
        "mode": "monitor",
        "profile": "roland_default",
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=duration)).isoformat(),
        "duration_s": duration,
        "total_hits": 1234,
        "bpm_start": 90.0,
        "bpm_peak": 128.0,
        "mean_jitter_ms": 12.5,
        "ghost_ratio": 0.15,
        "hand_balance": 0.55,
        "fatigue_onset_s": 420.0,
        "notes": "felt strong",
    }
    values.update(overrides)
    return SessionSummary(**values)  # type: ignore[arg-type]


def make_pad(
    pad: str,
    hits: int,
    group: str | None = None,
    histogram: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> PadStats:
    return PadStats(
        pad=pad,
        group=group or pad.split("_")[0],
        hit_count=hits,
        vel_min=20,
        vel_avg=88.25,
        vel_p10=40.0,
        vel_p90=115.5,
        vel_max=127,
        histogram=histogram,
    )


def make_drill_bar(bar_index: int = 0) -> DrillBarResult:
    return DrillBarResult(
        bar_index=bar_index,
        pattern_name="single_stroke",
        bpm=100.0,
        level=2,
        expected_count=16,
        matched_count=15,
        tight_count=9,
        good_count=6,
        miss_count=1,
        extra_count=0,
        accuracy_pct=93.75,
        mean_offset_ms=-2.5,
        jitter_ms=8.75,
        rmse_ms=11.25,
        hand_balance_ratio=0.5,
        left_offset_ms=-1.5,
        right_offset_ms=3.0,
    )


# ---------------------------------------------------------------------------
# Sparklines
# ---------------------------------------------------------------------------
def test_sparkline_empty_returns_empty_string() -> None:
    assert sparkline([]) == ""
    assert sparkline([], width=20) == ""


def test_sparkline_single_value_uses_a_block() -> None:
    result = sparkline([42.0])
    assert len(result) == 1
    assert result in SPARK_BLOCKS


def test_sparkline_constant_series_is_flat() -> None:
    result = sparkline([5, 5, 5, 5])
    assert result == "▅" * 4


def test_sparkline_ascending_and_descending_cover_the_ramp() -> None:
    assert sparkline(range(8)) == SPARK_BLOCKS
    assert sparkline(range(7, -1, -1)) == SPARK_BLOCKS[::-1]


def test_sparkline_downsamples_to_width() -> None:
    result = sparkline(list(range(100)), width=10)
    assert len(result) == 10
    assert all(char in SPARK_BLOCKS for char in result)
    # The averaged buckets still trend upward.
    assert result[0] == "▁"
    assert result[-1] == "█"


def test_sparkline_non_positive_width_is_empty() -> None:
    assert sparkline([1, 2, 3], width=0) == ""
    assert sparkline([1, 2, 3], width=-5) == ""


def test_sparkline_shorter_than_width_is_left_alone() -> None:
    assert sparkline([1, 2, 3], width=10) == "▁▅█"


# ---------------------------------------------------------------------------
# Velocity bar
# ---------------------------------------------------------------------------
def test_velocity_bar_full_and_empty() -> None:
    full = velocity_bar(127, width=16)
    assert full.plain == "█" * 16
    assert "bold red" in span_styles(full)

    empty = velocity_bar(0, width=16)
    assert empty.plain == "░" * 16


@pytest.mark.parametrize(
    ("velocity", "expected_style"),
    [
        (1, "dim cyan"),
        (34, "dim cyan"),
        (35, "green"),
        (89, "green"),
        (90, "yellow"),
        (120, "yellow"),
        (121, "bold red"),
        (127, "bold red"),
    ],
)
def test_velocity_bar_color_bands(velocity: int, expected_style: str) -> None:
    bar = velocity_bar(velocity)
    assert expected_style in span_styles(bar)


def test_velocity_bar_is_proportional() -> None:
    bar = velocity_bar(64, width=16)
    assert bar.plain.count("█") == round(64 / 127 * 16)
    assert len(bar.plain) == 16


def test_velocity_bar_never_fully_vanishes_for_a_real_hit() -> None:
    bar = velocity_bar(1, width=32)
    assert bar.plain.count("█") == 1


def test_velocity_bar_clamps_velocity_and_width() -> None:
    assert velocity_bar(999, width=4).plain == "████"
    assert velocity_bar(-10, width=4).plain == "░░░░"
    assert len(velocity_bar(64, width=0).plain) == 1


# ---------------------------------------------------------------------------
# Timing gauge
# ---------------------------------------------------------------------------
def test_timing_gauge_empty_shows_zero_line() -> None:
    gauge = timing_gauge([])
    lines = gauge.plain.splitlines()
    assert len(lines) == 2
    assert "EARLY" in lines[0]
    assert "0ms" in lines[0]
    assert "LATE" in lines[0]
    assert len(lines[1]) == 41
    assert "┼" in lines[1]
    assert "●" not in lines[1]


@pytest.mark.parametrize(
    ("delta", "expected_style"),
    [(0.0, "green"), (15.0, "green"), (16.0, "yellow"), (30.0, "yellow"), (31.0, "red")],
)
def test_timing_gauge_color_bands(delta: float, expected_style: str) -> None:
    assert expected_style in span_styles(timing_gauge([delta]))


def test_timing_gauge_clamps_to_edges() -> None:
    late = timing_gauge([10_000.0], width=21).plain.splitlines()[1]
    early = timing_gauge([-10_000.0], width=21).plain.splitlines()[1]
    assert late[-1] == "●"
    assert early[0] == "●"
    assert len(late) == 21


def test_timing_gauge_marks_zero() -> None:
    meter = timing_gauge([0.0], width=41).plain.splitlines()[1]
    assert meter[20] == "●"


def test_timing_gauge_handles_tiny_width_and_zero_max() -> None:
    gauge = timing_gauge([10.0], width=0, max_ms=0)
    meter = gauge.plain.splitlines()[1]
    assert len(meter) == 3
    assert "●" in meter


# ---------------------------------------------------------------------------
# Hi-hat pedal bar
# ---------------------------------------------------------------------------
def test_hihat_pedal_bar_open_and_closed_positions() -> None:
    opened = hihat_pedal_bar(0, width=20).plain
    closed = hihat_pedal_bar(127, width=20).plain

    assert opened.startswith("OPEN ●")
    assert closed.endswith("● CLOSED  CC#4=127")
    assert "CC#4=0" in opened


def test_hihat_pedal_bar_midpoint_and_none() -> None:
    middle = hihat_pedal_bar(64, width=20).plain
    assert middle.count("─") == 19
    assert middle.index("●") > middle.index("OPEN")

    unknown = hihat_pedal_bar(None, width=20).plain
    assert "○" in unknown
    assert "CC#4=—" in unknown


def test_hihat_pedal_bar_clamps_values() -> None:
    assert hihat_pedal_bar(999).plain.endswith("CC#4=127")
    assert hihat_pedal_bar(-5).plain.startswith("OPEN ●")


# ---------------------------------------------------------------------------
# Probe events
# ---------------------------------------------------------------------------
def make_hit(velocity: int = 104) -> HitEvent:
    return HitEvent(
        timestamp_ns=1_000_000_000,
        session_time_s=1.25,
        note=38,
        velocity=velocity,
        pad="snare_head",
        group="snare",
        zone="head",
        hihat_cc4=70,
        position_cc=64,
    )


def test_render_probe_event_hit() -> None:
    line = render_probe_event(make_hit())
    plain = line.plain

    assert "1.250s" in plain
    assert "HIT" in plain
    assert "snare_head" in plain
    assert "snare/head" in plain
    assert "vel 104" in plain
    assert "hh=70" in plain
    assert "pos=64" in plain
    assert "█" in plain
    assert "bold cyan" in span_styles(line)


def test_render_probe_event_pedal() -> None:
    line = render_probe_event(
        PedalEvent(timestamp_ns=1, session_time_s=2.0, control=4, value=72)
    )
    assert "PEDAL" in line.plain
    assert "CC#4" in line.plain
    assert "OPEN" in line.plain
    assert "CLOSED" in line.plain


def test_render_probe_event_choke() -> None:
    line = render_probe_event(
        ChokeEvent(
            timestamp_ns=1,
            session_time_s=3.0,
            note=49,
            pad="crash1_bow",
            pressure=55,
        )
    )
    assert "CHOKE" in line.plain
    assert "crash1_bow" in line.plain
    assert "pressure 55" in line.plain


def test_render_probe_event_rejects_unknown_event() -> None:
    with pytest.raises(TypeError):
        render_probe_event(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Device table
# ---------------------------------------------------------------------------
def test_render_devices_table_highlights_detected_ports() -> None:
    panel = render_devices_table(
        ["TD-25 MIDI", "Other Input"],
        ["TD-25 OUT"],
        detected_input="TD-25 MIDI",
        detected_output="TD-25 OUT",
    )
    plain = render_plain(panel)

    assert isinstance(panel, Panel)
    assert "MIDI Devices" in plain
    assert "INPUT" in plain
    assert "OUTPUT" in plain
    assert "TD-25 MIDI" in plain
    assert "Other Input" in plain
    assert "TD-25 OUT" in plain
    assert plain.count("detected") == 2
    assert "▶" in plain


def test_render_devices_table_empty() -> None:
    plain = render_plain(render_devices_table([], []))
    assert "No MIDI ports found" in plain


def test_render_devices_table_is_colorized() -> None:
    styled = render_styled(render_devices_table(["TD-25 MIDI"], [], "TD-25 MIDI"))
    assert "\x1b[" in styled


# ---------------------------------------------------------------------------
# Pad heatmap
# ---------------------------------------------------------------------------
def test_render_pad_heatmap_sorts_by_hits_and_computes_shares() -> None:
    stats = {
        "snare_head": make_pad("snare_head", 50),
        "kick": make_pad("kick", 100),
        "hihat_closed": make_pad("hihat_closed", 25),
    }
    table = render_pad_heatmap(stats)

    assert isinstance(table, Table)
    plain = render_plain(table)

    assert plain.index("kick") < plain.index("snare_head") < plain.index("hihat_closed")
    assert "57.1%" in plain  # 100 / 175
    assert "28.6%" in plain  # 50 / 175
    assert "14.3%" in plain  # 25 / 175
    assert "Velocity" in plain
    assert "██" in plain  # usage bars
    assert all(char in plain for char in "▁▂▃▄▅▆▇█")


def test_render_pad_heatmap_accepts_sequence_and_total_override() -> None:
    stats = [make_pad("kick", 100), make_pad("snare_head", 100)]
    plain = render_plain(render_pad_heatmap(stats, total_hits=1000))
    assert "10.0%" in plain


def test_render_pad_heatmap_empty_state() -> None:
    plain = render_plain(render_pad_heatmap([]))
    assert "Pad Heatmap" in plain
    assert "No pad activity recorded" in plain


# ---------------------------------------------------------------------------
# Session summary
# ---------------------------------------------------------------------------
def test_render_session_summary_with_pads_and_drill_bars() -> None:
    summary = make_summary()
    pads = [make_pad("kick", 800), make_pad("snare_head", 400)]
    bars = [make_drill_bar(0), make_drill_bar(1)]

    plain = render_plain(render_session_summary(summary, pads, bars))

    assert "Session Recap" in plain
    assert "session-render" in plain
    assert "monitor" in plain
    assert "roland_default" in plain
    assert "1:02:05" in plain  # 3725 seconds
    assert "1,234" in plain
    assert "128" in plain
    assert "12.5 ms" in plain
    assert "15.0%" in plain  # ghost ratio
    assert "0.55" in plain
    assert "7:00" in plain  # fatigue onset
    assert "Top Pads" in plain
    assert plain.index("kick") < plain.index("snare_head")
    assert "Drill Bars" in plain
    assert "93.8%" in plain
    assert "15/16" in plain
    assert "felt strong" in plain


def test_render_session_summary_missing_values() -> None:
    summary = make_summary(
        bpm_start=None,
        bpm_peak=None,
        mean_jitter_ms=None,
        ghost_ratio=None,
        hand_balance=None,
        fatigue_onset_s=None,
        notes="",
    )
    plain = render_plain(render_session_summary(summary))

    assert "—" in plain
    assert "Top Pads" not in plain
    assert "Drill Bars" not in plain


def test_render_session_summary_is_a_panel() -> None:
    assert isinstance(render_session_summary(make_summary()), Panel)


# ---------------------------------------------------------------------------
# Aggregate stats report
# ---------------------------------------------------------------------------
def make_stats() -> dict:
    recent = make_summary(session_id="newest", total_hits=400)
    older = make_summary(
        session_id="older",
        started_at=datetime(2026, 1, 20, 9, 0, tzinfo=timezone.utc),
        total_hits=600,
    )
    return {
        "session_count": 2,
        "total_hits": 1000,
        "total_duration_s": 240.0,
        "peak_bpm": 128.0,
        "avg_jitter_ms": 9.5,
        "avg_ghost_ratio": 0.12,
        "avg_hand_balance": 0.52,
        "jitter_trend": [12.0, 9.0, 8.0],
        "bpm_trend": [90.0, 110.0, 128.0],
        "sessions": [recent, older],
        "top_pads": [("kick", 600), ("snare_head", 400)],
    }


def test_render_stats_report_shows_kpis_trends_and_sessions() -> None:
    report = render_stats_report(make_stats(), window_label="30d")
    plain = render_plain(report)

    assert isinstance(report, Group)
    assert "Practice Stats" in plain
    assert "30d" in plain
    assert "Sessions" in plain
    assert "1,000" in plain
    assert "4:00" in plain  # total duration
    assert "128" in plain
    assert "9.5 ms" in plain
    assert "12.0%" in plain
    assert "Trends" in plain
    assert "Jitter (ms)" in plain
    assert "Peak BPM" in plain
    assert "8.0 → 12.0" in plain
    assert "90 → 128" in plain
    assert "Top Pads" in plain
    assert "60.0%" in plain  # 600 / 1000
    assert "Recent Sessions" in plain
    assert "newest" not in plain  # session ids are not columns
    assert "2026-02-01" in plain
    assert "2026-01-20" in plain
    assert any(char in plain for char in SPARK_BLOCKS)


def test_render_stats_report_empty_state() -> None:
    empty = {
        "session_count": 0,
        "total_hits": 0,
        "total_duration_s": 0.0,
        "peak_bpm": None,
        "avg_jitter_ms": None,
        "avg_ghost_ratio": None,
        "avg_hand_balance": None,
        "jitter_trend": [],
        "bpm_trend": [],
        "sessions": [],
        "top_pads": [],
    }
    plain = render_plain(render_stats_report(empty))

    assert "Practice Stats" in plain
    assert "no data" in plain
    assert "No pad data in this window" in plain
    assert "No sessions recorded" in plain


# ---------------------------------------------------------------------------
# Pattern strip
# ---------------------------------------------------------------------------
def test_render_pattern_strip_formats_sticking_and_accents() -> None:
    pattern = generate_pattern("single_stroke", bars=2, level=1)
    panel = render_pattern_strip(pattern)
    plain = render_plain(panel)

    assert isinstance(panel, Panel)
    assert "single_stroke" in plain
    assert "RLRLRLRLRLRLRLRL" in plain
    assert ">" in plain
    assert "|" in plain
    assert "accent" in plain
    assert "sticking" in plain


def test_render_pattern_strip_active_slot_playhead() -> None:
    pattern = generate_pattern("single_stroke", bars=1, level=1)

    idle = render_plain(render_pattern_strip(pattern))
    active = render_plain(render_pattern_strip(pattern, active_slot=0))

    assert "^" not in idle
    assert "^" in active


def test_render_pattern_strip_includes_kick_markers() -> None:
    pattern = generate_pattern("polyrhythm_5_4", bars=1, level=1)
    plain = render_plain(render_pattern_strip(pattern))

    assert "F" in plain  # kick sticking
    assert "R" in plain


# ---------------------------------------------------------------------------
# Package exports / lazy TUI
# ---------------------------------------------------------------------------
def test_ui_package_reexports_renderers() -> None:
    import drum_bench.ui as ui
    import drum_bench.ui.render as render_module

    assert ui.sparkline is render_module.sparkline
    assert ui.render_session_summary is render_module.render_session_summary
    assert "hihat_pedal_bar" in ui.__all__


def test_ui_package_unknown_attribute_raises() -> None:
    import drum_bench.ui as ui

    with pytest.raises(AttributeError):
        ui.not_a_real_export  # noqa: B018
