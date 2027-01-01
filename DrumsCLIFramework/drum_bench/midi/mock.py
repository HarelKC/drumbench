"""Deterministic mock drummer for drills, monitor tests and offline analysis.

The mock source implements the same consumer interface as
:class:`~drum_bench.midi.listener.MidiListener` so drill/monitor code can swap
between real hardware and simulation without changes.
"""

from __future__ import annotations

import math
import queue
import random
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from drum_bench.models import (
    ChokeEvent,
    GridSlot,
    HitEvent,
    KitProfile,
    MidiEvent,
    PedalEvent,
)

MOCK_PORT_NAME = "Mock TD-25"

_STYLES = ("rock", "funk", "rudiment")

#: Pad preference lists used when resolving semantic pads to profile notes.
_PAD_PREFERENCES: dict[str, tuple[str, ...]] = {
    "kick": ("kick",),
    "snare": ("snare_head", "snare_rim", "snare"),
    "hihat": (
        "hihat_closed_bow",
        "hihat_closed",
        "hihat_open_bow",
        "hihat_open",
        "hihat_pedal",
    ),
    "ride": ("ride_bow", "ride_bell", "ride_edge"),
    "crash1": ("crash1_bow", "crash1_edge"),
    "tom1": ("tom1_head", "tom1_rim"),
    "tom2": ("tom2_head", "tom2_rim"),
}

_HIHAT_ZONE_CC = {
    "closed_bow": 110,
    "closed_edge": 105,
    "closed": 110,
    "pedal": 127,
    "open_bow": 25,
    "open_edge": 20,
    "open": 25,
    "half": 70,
}


@dataclass(frozen=True, slots=True)
class MockDrummerConfig:
    """Tunable realism knobs for :class:`MockMidiSource`."""

    bpm: float = 110.0
    jitter_ms: float = 8.0
    bias_ms: float = 0.0
    left_hand_factor: float = 0.88
    ghost_prob: float = 0.25
    fatigue_after_s: float | None = None
    fatigue_rate: float = 0.0
    seed: int = 42
    realtime: bool = True


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _beat_s(config: MockDrummerConfig) -> float:
    if config.bpm <= 0:
        raise ValueError(f"bpm must be positive, got {config.bpm!r}")
    return 60.0 / float(config.bpm)


def _bar_s(config: MockDrummerConfig) -> float:
    return 4.0 * _beat_s(config)


def _fatigue_scale(elapsed_s: float, config: MockDrummerConfig) -> float:
    """Velocity multiplier (1.0 = fresh) after ``fatigue_after_s``."""
    if config.fatigue_after_s is None or config.fatigue_rate <= 0:
        return 1.0
    over = float(elapsed_s) - float(config.fatigue_after_s)
    if over <= 0:
        return 1.0
    return max(0.45, 1.0 - float(config.fatigue_rate) * over)


def _jitter_scale(elapsed_s: float, config: MockDrummerConfig) -> float:
    """Jitter multiplier that grows with fatigue."""
    if config.fatigue_after_s is None or config.fatigue_rate <= 0:
        return 1.0
    over = max(0.0, float(elapsed_s) - float(config.fatigue_after_s))
    return min(3.0, 1.0 + float(config.fatigue_rate) * over)


def _jitter_ms(rng: random.Random, config: MockDrummerConfig, elapsed_s: float) -> float:
    if config.jitter_ms <= 0:
        return 0.0
    return rng.gauss(0.0, float(config.jitter_ms) * _jitter_scale(elapsed_s, config))


def _hit_velocity(
    rng: random.Random,
    config: MockDrummerConfig,
    base: float,
    elapsed_s: float,
    *,
    accent: bool = False,
    ghost: bool = False,
    left: bool = False,
) -> int:
    velocity = float(base)
    if accent:
        velocity = max(velocity, 108.0)
    if ghost:
        velocity = min(velocity, 38.0)
    if left:
        velocity *= float(config.left_hand_factor)
    velocity *= _fatigue_scale(elapsed_s, config)
    velocity += rng.uniform(-5.0, 5.0)
    return int(max(1, min(127, round(velocity))))


def _zone_for_pad(pad: str) -> str:
    for zone in (
        "open_bow",
        "open_edge",
        "closed_bow",
        "closed_edge",
        "head",
        "rim",
        "xstick",
        "bow",
        "edge",
        "bell",
        "closed",
        "open",
        "pedal",
    ):
        if pad.endswith(f"_{zone}") or pad == zone:
            return zone
    return "head"


def _hihat_cc_for(group: str, pad: str) -> int | None:
    if group != "hihat":
        return None
    for zone, value in _HIHAT_ZONE_CC.items():
        if pad.endswith(f"_{zone}") or pad == f"hihat_{zone}":
            return value
    return 90


def _note_for(profile: KitProfile, group: str, pad: str | None = None) -> int | None:
    """Resolve a semantic pad (or group) to a profile MIDI note."""
    preferences: list[str] = []
    if pad:
        preferences.append(pad)
    preferences.extend(_PAD_PREFERENCES.get(group, ()))

    for preferred in preferences:
        for note, spec in profile.notes.items():
            if spec.pad == preferred:
                return int(note)
    for note, spec in profile.notes.items():
        if spec.group == group:
            return int(note)
    return None


def _make_hit(
    profile: KitProfile,
    rng: random.Random,
    config: MockDrummerConfig,
    group: str,
    pad: str,
    planned_s: float,
    base_velocity: float,
    *,
    accent: bool = False,
    ghost: bool = False,
    sticking: str = "R",
) -> HitEvent | None:
    note = _note_for(profile, group, pad)
    if note is None:
        return None

    elapsed_s = max(0.0, planned_s)
    timestamp_s = planned_s + (float(config.bias_ms) + _jitter_ms(rng, config, elapsed_s)) / 1000.0
    timestamp_s = max(0.0, timestamp_s)
    velocity = _hit_velocity(
        rng,
        config,
        base_velocity,
        elapsed_s,
        accent=accent,
        ghost=ghost,
        left=sticking.upper().startswith("L"),
    )
    spec = profile.lookup_note(note)
    return HitEvent(
        timestamp_ns=int(round(timestamp_s * 1_000_000_000)),
        session_time_s=timestamp_s,
        note=note,
        velocity=velocity,
        pad=spec.pad,
        group=spec.group,
        zone=spec.zone,
        hihat_cc4=_hihat_cc_for(spec.group, spec.pad),
        position_cc=64 if spec.group in {"snare", "ride"} else None,
    )


def _pedal_value(bar_index: int, beat_offset: float) -> int:
    """A smooth but deterministic CC#4 sweep (0 = open, 127 = closed)."""
    phase = 2.0 * math.pi * (bar_index * 0.5 + beat_offset / 8.0)
    return int(max(0, min(127, round((math.sin(phase) + 1.0) * 63.5))))


def _bar_events(
    profile: KitProfile,
    config: MockDrummerConfig,
    rng: random.Random,
    bar_index: int,
    bar_start_s: float,
) -> list[MidiEvent]:
    """Generate one bar of realistic hits, pedal moves and occasional chokes."""
    beat_s = _beat_s(config)
    style = _STYLES[bar_index % len(_STYLES)]
    events: list[MidiEvent] = []

    def add(
        group: str,
        pad: str,
        offset_beats: float,
        base_velocity: float,
        *,
        accent: bool = False,
        ghost: bool = False,
        sticking: str = "R",
    ) -> None:
        hit = _make_hit(
            profile,
            rng,
            config,
            group,
            pad,
            bar_start_s + offset_beats * beat_s,
            base_velocity,
            accent=accent,
            ghost=ghost,
            sticking=sticking,
        )
        if hit is not None:
            events.append(hit)

    if style == "rock":
        for index in range(8):
            offset = index * 0.5
            add(
                "hihat",
                "hihat_closed",
                offset,
                72,
                accent=offset.is_integer(),
                sticking="R" if index % 2 == 0 else "L",
            )
        add("kick", "kick", 0.0, 104)
        add("kick", "kick", 2.0, 100)
        add("snare", "snare_head", 1.0, 100, accent=True)
        add("snare", "snare_head", 3.0, 100, accent=True, sticking="L")
        if rng.random() < config.ghost_prob:
            add("snare", "snare_head", 1.75, 34, ghost=True, sticking="L")
        if rng.random() < config.ghost_prob:
            add("snare", "snare_head", 3.75, 32, ghost=True)

    elif style == "funk":
        for index in range(16):
            if rng.random() < 0.12:
                continue
            offset = index / 4.0
            add(
                "hihat",
                "hihat_closed",
                offset,
                64,
                accent=offset.is_integer(),
                sticking="R" if index % 2 == 0 else "L",
            )
        for offset in (0.0, 0.75, 1.5, 2.5, 3.25):
            add("kick", "kick", offset, 98)
        add("snare", "snare_head", 1.0, 102, accent=True)
        add("snare", "snare_head", 3.0, 102, accent=True, sticking="L")
        for offset, sticking in ((0.25, "R"), (1.75, "L"), (2.25, "R"), (3.75, "L")):
            if rng.random() < config.ghost_prob:
                add("snare", "snare_head", offset, 34, ghost=True, sticking=sticking)

    else:  # rudiment
        for index in range(16):
            accent = index % 4 == 0
            ghost = not accent and index % 2 == 1 and rng.random() < config.ghost_prob * 0.5
            add(
                "snare",
                "snare_head",
                index / 4.0,
                30 if ghost else 82,
                accent=accent,
                ghost=ghost,
                sticking="R" if index % 2 == 0 else "L",
            )
        add("kick", "kick", 0.0, 96)
        add("kick", "kick", 2.0, 96)

    # Hi-hat pedal sweeps, one per beat.
    for beat in range(4):
        value = _pedal_value(bar_index, float(beat))
        planned_s = bar_start_s + beat * beat_s
        events.append(
            PedalEvent(
                timestamp_ns=int(round(planned_s * 1_000_000_000)),
                session_time_s=planned_s,
                control=profile.hihat_cc,
                value=value,
            )
        )

    # Every third bar contains a crash + choke gesture to exercise choke logic.
    if bar_index % 3 == 1:
        add("crash1", "crash1_bow", 0.25, 104, accent=True)
        crash_note = _note_for(profile, "crash1", "crash1_bow")
        if crash_note is not None:
            planned_s = bar_start_s + 0.75 * beat_s
            events.append(
                ChokeEvent(
                    timestamp_ns=int(round(planned_s * 1_000_000_000)),
                    session_time_s=planned_s,
                    note=crash_note,
                    pad="crash1_bow",
                    pressure=64,
                )
            )

    events.sort(key=lambda event: event.session_time_s)
    return events


# ---------------------------------------------------------------------------
# Pure offline generators (usable without a source instance)
# ---------------------------------------------------------------------------


def generate_drill_response(
    slots: list[GridSlot],
    profile: KitProfile,
    config: MockDrummerConfig,
    miss_prob: float = 0.0,
    extra_prob: float = 0.0,
) -> list[HitEvent]:
    """Simulate a drummer answering drill *slots*.

    Fully deterministic for a given ``config.seed``.  ``miss_prob`` drops
    expected hits, ``extra_prob`` injects additional (wrong-time/extra) hits.
    """
    if not 0.0 <= miss_prob <= 1.0:
        raise ValueError(f"miss_prob must be between 0 and 1, got {miss_prob!r}")
    if not 0.0 <= extra_prob <= 1.0:
        raise ValueError(f"extra_prob must be between 0 and 1, got {extra_prob!r}")
    if not slots:
        return []

    _beat_s(config)  # validate tempo
    rng = random.Random(config.seed)
    origin_ns = int(slots[0].expected_ns)
    bias_ns = int(round(float(config.bias_ms) * 1_000_000))
    hits: list[HitEvent] = []

    def add_hit(
        timestamp_ns: int,
        group: str,
        pad: str,
        note: int,
        base_velocity: float,
        elapsed_s: float,
        sticking: str,
        accent: bool,
        ghost: bool = False,
    ) -> None:
        timestamp_ns = max(0, timestamp_ns)
        hits.append(
            HitEvent(
                timestamp_ns=timestamp_ns,
                session_time_s=(timestamp_ns - origin_ns) / 1_000_000_000.0,
                note=note,
                velocity=_hit_velocity(
                    rng,
                    config,
                    base_velocity,
                    elapsed_s,
                    accent=accent,
                    ghost=ghost,
                    left=sticking.upper().startswith("L"),
                ),
                pad=pad,
                group=group,
                zone=_zone_for_pad(pad),
                hihat_cc4=_hihat_cc_for(group, pad),
                position_cc=64 if group in {"snare", "ride"} else None,
            )
        )

    for slot in slots:
        step = slot.step
        elapsed_s = max(0.0, (int(slot.expected_ns) - origin_ns) / 1_000_000_000.0)
        if rng.random() < miss_prob:
            continue

        timestamp_ns = (
            int(slot.expected_ns)
            + bias_ns
            + int(round(_jitter_ms(rng, config, elapsed_s) * 1_000_000))
        )
        resolved_note = _note_for(profile, step.target_group, step.target_pad)
        if resolved_note is not None:
            resolved_spec = profile.lookup_note(resolved_note)
            hit_note = resolved_note
            hit_group = resolved_spec.group
            hit_pad = resolved_spec.pad
        else:
            hit_note = step.midi_note
            hit_group = step.target_group
            hit_pad = step.target_pad
        add_hit(
            timestamp_ns,
            hit_group,
            hit_pad,
            hit_note,
            step.cue_velocity,
            elapsed_s,
            step.sticking,
            step.accent,
        )

        if extra_prob > 0.0 and rng.random() < extra_prob:
            if step.target_group == "snare":
                extra_group, extra_pad = "tom1", "tom1_head"
            else:
                extra_group, extra_pad = "snare", "snare_head"
            extra_note = _note_for(profile, extra_group, extra_pad)
            if extra_note is not None:
                extra_ns = (
                    int(slot.expected_ns)
                    + bias_ns
                    + int(round(_jitter_ms(rng, config, elapsed_s) * 1_000_000))
                )
                add_hit(
                    extra_ns,
                    extra_group,
                    extra_pad,
                    extra_note,
                    44.0,
                    elapsed_s,
                    "R" if extra_group == "tom1" else "L",
                    False,
                )

    hits.sort(key=lambda hit: hit.timestamp_ns)
    return hits


def generate_monitor_stream(
    profile: KitProfile,
    duration_s: float,
    config: MockDrummerConfig,
) -> list[MidiEvent]:
    """Build a deterministic offline stream of hits, pedal CCs and chokes."""
    if duration_s < 0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s!r}")
    bar_s = _bar_s(config)
    if duration_s == 0:
        return []

    rng = random.Random(config.seed)
    bar_count = max(1, int(math.ceil(duration_s / bar_s)))
    events: list[MidiEvent] = []
    for bar_index in range(bar_count):
        events.extend(_bar_events(profile, config, rng, bar_index, bar_index * bar_s))

    clipped = [
        event for event in events if 0.0 <= event.session_time_s <= float(duration_s)
    ]
    clipped.sort(key=lambda event: event.session_time_s)
    return clipped


# ---------------------------------------------------------------------------
# Live mock source
# ---------------------------------------------------------------------------


class MockMidiSource:
    """A live, background-thread mock of :class:`MidiListener`.

    The source produces realistic rock/funk/rudiment :class:`HitEvent`,
    :class:`PedalEvent` and :class:`ChokeEvent` objects.  With
    ``config.realtime = False`` events are emitted as fast as possible, which
    keeps tests fast while preserving the wall-clock schedule.
    """

    port_name: str = MOCK_PORT_NAME

    def __init__(
        self,
        profile: KitProfile,
        config: MockDrummerConfig | None = None,
        queue_maxsize: int = 4096,
    ) -> None:
        self.profile = profile
        self.config = config or MockDrummerConfig()
        _beat_s(self.config)  # validate tempo eagerly
        self._queue: queue.Queue[MidiEvent] = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._rng = random.Random(self.config.seed)
        self._section_bars = 4
        self.dropped_frames = 0

    # -- state -----------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "MockMidiSource":
        if self._running:
            return self
        self._stop_event.clear()
        self._rng = random.Random(self.config.seed)
        self._clear_queue()
        self._running = True
        self._thread = threading.Thread(
            target=self._run,
            name="drum-bench-mock-midi",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        self._running = False

    def __enter__(self) -> "MockMidiSource":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- producer --------------------------------------------------------
    def _clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _put(self, event: MidiEvent) -> None:
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped_frames += 1

    def _wait_until(self, target_ns: int) -> bool:
        while not self._stop_event.is_set():
            remaining_ns = target_ns - time.perf_counter_ns()
            if remaining_ns <= 0:
                return True
            if self._stop_event.wait(min(0.05, remaining_ns / 1_000_000_000.0)):
                return False
        return False

    def _run(self) -> None:
        try:
            start_ns = time.perf_counter_ns()
            next_start_s = 0.0
            bar_counter = 0
            bar_s = _bar_s(self.config)
            while not self._stop_event.is_set():
                section: list[MidiEvent] = []
                for bar in range(self._section_bars):
                    section.extend(
                        _bar_events(
                            self.profile,
                            self.config,
                            self._rng,
                            bar_counter,
                            next_start_s + bar * bar_s,
                        )
                    )
                    bar_counter += 1
                next_start_s += self._section_bars * bar_s
                section.sort(key=lambda event: event.session_time_s)

                for event in section:
                    if self._stop_event.is_set():
                        return
                    if self.config.realtime:
                        target_ns = start_ns + int(
                            round(event.session_time_s * 1_000_000_000)
                        )
                        if not self._wait_until(target_ns):
                            return
                    self._put(
                        replace(
                            event,
                            timestamp_ns=start_ns
                            + int(round(event.session_time_s * 1_000_000_000)),
                        )
                    )

                if not self.config.realtime and self._stop_event.wait(0.01):
                    return
        finally:
            self._running = False

    # -- consumer interface ---------------------------------------------
    def poll(self, timeout: float = 0.01) -> MidiEvent | None:
        try:
            return self._queue.get(timeout=max(0.0, float(timeout)))
        except queue.Empty:
            return None

    def drain(self) -> list[MidiEvent]:
        events: list[MidiEvent] = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                return events

    # -- offline generators (convenience wrappers) -----------------------
    @staticmethod
    def generate_drill_response(
        slots: list[GridSlot],
        profile: KitProfile,
        config: MockDrummerConfig,
        miss_prob: float = 0.0,
        extra_prob: float = 0.0,
    ) -> list[HitEvent]:
        return generate_drill_response(slots, profile, config, miss_prob, extra_prob)

    @staticmethod
    def generate_monitor_stream(
        profile: KitProfile,
        duration_s: float,
        config: MockDrummerConfig,
    ) -> list[MidiEvent]:
        return generate_monitor_stream(profile, duration_s, config)
