//! MIDI ingress, scheduling and best-effort MIDI output for drum-bench.
//!
//! This crate ports the Python `drum_bench.midi.listener` and
//! `drum_bench.midi.clock` modules. It contains no hardware assumptions: the
//! parser, port selection, click-cue builder, clock and scheduler are all
//! unit-testable with fake backends.

pub mod clock;
pub mod listener;

pub use clock::{
    build_cycle_cues, compute_step_timestamps_ns, monotonic_ns, Cue, HybridClock,
    HybridClockHandle, HybridCueScheduler, MidiNoteSender, MidiOutputPort, MidiOutputSender,
    MutedFn, StepCallback, CLICK_NOTE, MAX_STALE_CUE_NS, SPIN_THRESHOLD_NS,
};
pub use listener::{
    detect_port, list_input_ports, list_output_ports, raw_midi_to_frame, MidiInputBackend,
    MidiListener, MidiParser, MidirInputBackend, RawMidiCallback, POSITIONAL_GROUPS,
};

// Re-export the core models that this crate's public API consumes or returns.
pub use drum_bench_core::models::{
    ChokeEvent, ClickPattern, GridSlot, HitEvent, KitProfile, MidiEvent, PadSpec, PatternStep,
    PedalEvent, RawMidiFrame, DEFAULT_MIDI_CHANNEL,
};
