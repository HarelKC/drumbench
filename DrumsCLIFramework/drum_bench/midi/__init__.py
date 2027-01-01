"""MIDI ingestion, scheduling and simulation helpers for drum-bench."""

from __future__ import annotations

from drum_bench.midi.clock import (
    CLICK_NOTE,
    HybridClock,
    HybridCueScheduler,
    MidiOutputSender,
    build_cycle_cues,
    compute_step_timestamps_ns,
)
from drum_bench.midi.gestures import (
    DEFAULT_GESTURES,
    Gesture,
    GestureAction,
    GestureDetector,
    GestureEvent,
)
from drum_bench.midi.generator import (
    PATTERN_NAMES,
    build_grid_slots,
    generate_pattern,
    list_patterns,
)
from drum_bench.midi.listener import (
    MidiListener,
    MidiParser,
    detect_port,
    list_input_ports,
    list_output_ports,
    mido_msg_to_frame,
)
from drum_bench.midi.mock import (
    MockDrummerConfig,
    MockMidiSource,
    generate_drill_response,
    generate_monitor_stream,
)

__all__ = [
    "CLICK_NOTE",
    "DEFAULT_GESTURES",
    "PATTERN_NAMES",
    "Gesture",
    "GestureAction",
    "GestureDetector",
    "GestureEvent",
    "HybridClock",
    "HybridCueScheduler",
    "MidiListener",
    "MidiOutputSender",
    "MidiParser",
    "MockDrummerConfig",
    "MockMidiSource",
    "build_cycle_cues",
    "build_grid_slots",
    "compute_step_timestamps_ns",
    "detect_port",
    "generate_drill_response",
    "generate_monitor_stream",
    "generate_pattern",
    "list_input_ports",
    "list_output_ports",
    "list_patterns",
    "mido_msg_to_frame",
]
