"""Terminal user-interface helpers for drum-bench.

The static Rich renderers live in :mod:`drum_bench.ui.render` and are
re-exported here.  The interactive Textual apps (:mod:`drum_bench.ui.tui`) are
loaded lazily via :pep:`562` module ``__getattr__`` so that importing
``drum_bench.ui`` stays cheap and keeps working even when the interactive
dependencies are unavailable (for example in a stripped-down install).
"""

from __future__ import annotations

import importlib
from typing import Any

from drum_bench.ui.render import (
    SPARK_BLOCKS,
    hihat_pedal_bar,
    render_calibration_report,
    render_chart,
    render_chart_import,
    render_devices_table,
    render_drill_report,
    render_drill_stage,
    render_dynamics_report,
    render_ladder_report,
    render_learned_profile,
    render_monitor_stage,
    render_pad_heatmap,
    render_pattern_strip,
    render_probe_event,
    render_records_report,
    render_session_summary,
    render_stats_report,
    sparkline,
    timing_gauge,
    velocity_bar,
)

__all__ = [
    "SPARK_BLOCKS",
    "DrillApp",
    "MonitorApp",
    "hihat_pedal_bar",
    "render_calibration_report",
    "render_chart",
    "render_chart_import",
    "render_devices_table",
    "render_drill_report",
    "render_drill_stage",
    "render_dynamics_report",
    "render_ladder_report",
    "render_learned_profile",
    "render_monitor_stage",
    "render_pad_heatmap",
    "render_pattern_strip",
    "render_probe_event",
    "render_records_report",
    "render_session_summary",
    "render_stats_report",
    "sparkline",
    "timing_gauge",
    "tui",
    "velocity_bar",
]

_LAZY_ATTRS = frozenset({"DrillApp", "MonitorApp", "tui"})


def __getattr__(name: str) -> Any:
    """Lazily import the Textual apps only when they are actually requested."""

    if name in _LAZY_ATTRS:
        module = importlib.import_module("drum_bench.ui.tui")
        if name == "tui":
            value: Any = module
        else:
            value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_ATTRS})
