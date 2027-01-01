"""Session engines that drive live monitor and drill practice.

The engines sit between the MIDI layer (:mod:`drum_bench.midi`) and the
persistence layer (:mod:`drum_bench.db`).  They are framework independent so
the Textual UI, the CLI and the tests can all drive them the same way.
"""

from __future__ import annotations

from drum_bench.engine.drill import (
    DrillConfig,
    DrillEngine,
    DrillPhase,
    DrillSnapshot,
    ProgressionEvent,
)
from drum_bench.engine.ladder import (
    LadderResult,
    LadderRung,
    next_bpm,
    summarize_ladder,
)
from drum_bench.engine.monitor import MonitorEngine, MonitorSnapshot

__all__ = [
    "DrillConfig",
    "DrillEngine",
    "DrillPhase",
    "DrillSnapshot",
    "LadderResult",
    "LadderRung",
    "MonitorEngine",
    "MonitorSnapshot",
    "ProgressionEvent",
    "next_bpm",
    "summarize_ladder",
]
