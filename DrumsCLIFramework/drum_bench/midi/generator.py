"""Built-in drill pattern generators and grid construction."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace

from drum_bench.models import DrillPattern, GridSlot, PatternStep

# Standard General MIDI / Roland-default note numbers used by the presets.
NOTE_KICK = 36
NOTE_SNARE = 38
NOTE_HIHAT_CLOSED = 42
NOTE_HIHAT_PEDAL = 44
NOTE_HIHAT_OPEN = 46
NOTE_RIDE = 51
NOTE_CRASH = 49
NOTE_TOM1 = 48

VEL_ACCENT = 112
VEL_NORMAL = 76
VEL_GHOST = 32
VEL_KICK = 104

TIME_SIG_NUM = 4
TIME_SIG_DEN = 4
BEATS_PER_BAR = TIME_SIG_NUM * (4.0 / TIME_SIG_DEN)

BUILDER = Callable[[int, random.Random], list[PatternStep]]


def _step(
    offset_beats: float,
    subdivisions_per_beat: int,
    group: str,
    pad: str,
    sticking: str,
    accent: bool,
    note: int,
    velocity: int,
) -> PatternStep:
    return PatternStep(
        bar_offset_beats=float(offset_beats),
        subdivision_index=int(round(offset_beats * subdivisions_per_beat)),
        target_group=group,
        target_pad=pad,
        sticking=sticking,
        accent=bool(accent),
        midi_note=int(note),
        cue_velocity=int(max(1, min(127, velocity))),
    )


def _snare_step(
    index: int,
    sticking: str,
    accent: bool,
    subdivisions_per_beat: int,
    velocity: int | None = None,
) -> PatternStep:
    return _step(
        index / subdivisions_per_beat,
        subdivisions_per_beat,
        "snare",
        "snare_head",
        sticking,
        accent,
        NOTE_SNARE,
        velocity if velocity is not None else (VEL_ACCENT if accent else VEL_NORMAL),
    )


def _kick_step(offset_beats: float, subdivisions_per_beat: int) -> PatternStep:
    return _step(
        offset_beats,
        subdivisions_per_beat,
        "kick",
        "kick",
        "F",
        True,
        NOTE_KICK,
        VEL_KICK,
    )


# ---------------------------------------------------------------------------
# Preset builders.  Each returns one bar worth of steps with
# ``bar_offset_beats`` relative to its own bar; ``generate_pattern`` repeats the
# builder per bar and offsets the steps into absolute pattern time.
# ---------------------------------------------------------------------------

_SINGLE_SUBDIVISIONS = 4
_DOUBLE_SUBDIVISIONS = 4
_PARADIDDLE_SUBDIVISIONS = 4


def _singles_accents(index: int, level: int) -> bool:
    if level >= 2:
        # Displace the backbeat accents by one sixteenth on beats 2 and 4.
        return index in (0, 5, 8, 13)
    return index % 4 == 0


def _build_single_stroke(level: int, rng: random.Random) -> list[PatternStep]:
    steps: list[PatternStep] = []
    for index in range(16):
        accent = _singles_accents(index, level)
        if level >= 3 and index in (0, 8):
            steps.append(_kick_step(index / 4, _SINGLE_SUBDIVISIONS))
        steps.append(
            _snare_step(
                index,
                "R" if index % 2 == 0 else "L",
                accent,
                _SINGLE_SUBDIVISIONS,
            )
        )
    return steps


def _build_double_stroke(level: int, rng: random.Random) -> list[PatternStep]:
    steps: list[PatternStep] = []
    for index in range(16):
        accent = _singles_accents(index, level)
        if level >= 3 and index in (0, 8):
            steps.append(_kick_step(index / 4, _DOUBLE_SUBDIVISIONS))
        steps.append(
            _snare_step(
                index,
                "R" if index % 4 in (0, 1) else "L",
                accent,
                _DOUBLE_SUBDIVISIONS,
            )
        )
    return steps


_PARADIDDLE_STICKING = "RLRRLRLL"


def _paradiddle_target(
    index: int,
    accent: bool,
    level: int,
) -> tuple[str, str, int]:
    """Return ``(group, pad, note)`` for one paradiddle subdivision."""
    if accent and level >= 4:
        # Higher levels orchestrate accents around the kit.
        if index % 16 < 8:
            return "crash1", "crash1_bow", NOTE_CRASH
        return "tom1", "tom1_head", NOTE_TOM1
    return "snare", "snare_head", NOTE_SNARE


def _build_paradiddle(level: int, rng: random.Random) -> list[PatternStep]:
    steps: list[PatternStep] = []
    if level <= 1:
        accent_indices = {0, 8}
    elif level == 2:
        accent_indices = {1, 9}
    elif level == 3:
        accent_indices = {2, 10}
    elif level == 4:
        accent_indices = {3, 11}
    else:
        accent_indices = {0, 5, 10, 15}

    for index in range(16):
        accent = index in accent_indices
        sticking = _PARADIDDLE_STICKING[index % 8]
        if level >= 3 and index in (0, 8):
            steps.append(_kick_step(index / 4, _PARADIDDLE_SUBDIVISIONS))
        group, pad, note = _paradiddle_target(index, accent, level)
        steps.append(
            _step(
                index / 4,
                _PARADIDDLE_SUBDIVISIONS,
                group,
                pad,
                sticking,
                accent,
                note,
                VEL_ACCENT if accent else VEL_NORMAL,
            )
        )
    return steps


_DIDDLE_STICKING = "RLRRLL"
_DIDDLE_SUBDIVISIONS = 6


def _build_paradiddle_diddle(level: int, rng: random.Random) -> list[PatternStep]:
    """Four complete 6-note RLRRLL groupings (sextuplets) per 4/4 bar."""
    steps: list[PatternStep] = []
    for index in range(24):
        in_group = index % 6
        accent = in_group == 0 or (level >= 2 and in_group == 3)
        if level >= 3 and index in (0, 12):
            steps.append(_kick_step(index / _DIDDLE_SUBDIVISIONS, _DIDDLE_SUBDIVISIONS))
        if accent and level >= 4:
            if index < 12:
                group, pad, note = "crash1", "crash1_bow", NOTE_CRASH
            else:
                group, pad, note = "tom1", "tom1_head", NOTE_TOM1
        else:
            group, pad, note = "snare", "snare_head", NOTE_SNARE
        steps.append(
            _step(
                index / _DIDDLE_SUBDIVISIONS,
                _DIDDLE_SUBDIVISIONS,
                group,
                pad,
                _DIDDLE_STICKING[in_group],
                accent,
                note,
                VEL_ACCENT if accent else VEL_NORMAL,
            )
        )
    return steps


_POLY_3_2_SUBDIVISIONS = 6


def _build_polyrhythm_3_2(level: int, rng: random.Random) -> list[PatternStep]:
    """Three ride pulses against two kick/snare pulses, repeated twice per bar."""
    steps: list[PatternStep] = []
    cycle_beats = 2.0
    accent_pulse = 0 if level < 3 else 1
    for cycle in range(2):
        cycle_start = cycle * cycle_beats
        for pulse in range(3):
            offset = cycle_start + pulse * (cycle_beats / 3.0)
            accent = pulse == accent_pulse
            steps.append(
                _step(
                    offset,
                    _POLY_3_2_SUBDIVISIONS,
                    "ride",
                    "ride_bow",
                    "R",
                    accent,
                    NOTE_RIDE,
                    VEL_ACCENT if accent else VEL_NORMAL,
                )
            )
        steps.append(
            _step(
                cycle_start,
                _POLY_3_2_SUBDIVISIONS,
                "kick",
                "kick",
                "F",
                True,
                NOTE_KICK,
                VEL_KICK,
            )
        )
        steps.append(
            _step(
                cycle_start + 1.0,
                _POLY_3_2_SUBDIVISIONS,
                "snare",
                "snare_head",
                "L",
                True,
                NOTE_SNARE,
                VEL_ACCENT,
            )
        )
        if level >= 2:
            steps.append(
                _step(
                    cycle_start + 1.0,
                    _POLY_3_2_SUBDIVISIONS,
                    "hihat",
                    "hihat_pedal",
                    "F",
                    False,
                    NOTE_HIHAT_PEDAL,
                    72,
                )
            )
        if level >= 3:
            steps.append(
                _step(
                    cycle_start + 1.5,
                    _POLY_3_2_SUBDIVISIONS,
                    "kick",
                    "kick",
                    "F",
                    False,
                    NOTE_KICK,
                    86,
                )
            )
        if level >= 4:
            steps.append(
                _step(
                    cycle_start + 0.5,
                    _POLY_3_2_SUBDIVISIONS,
                    "snare",
                    "snare_head",
                    "L",
                    False,
                    NOTE_SNARE,
                    VEL_GHOST,
                )
            )
    steps.sort(key=lambda step: (step.bar_offset_beats, step.target_group))
    return steps


_POLY_5_4_SUBDIVISIONS = 5


def _build_polyrhythm_5_4(level: int, rng: random.Random) -> list[PatternStep]:
    """Five ride pulses against four kick/snare pulses across one 4/4 bar."""
    steps: list[PatternStep] = []
    ride_accents = {0} if level < 3 else {0, 2}
    for pulse in range(5):
        offset = pulse * (4.0 / 5.0)
        accent = pulse in ride_accents
        steps.append(
            _step(
                offset,
                _POLY_5_4_SUBDIVISIONS,
                "ride",
                "ride_bow",
                "R",
                accent,
                NOTE_RIDE,
                VEL_ACCENT if accent else VEL_NORMAL,
            )
        )
    for beat in range(4):
        if beat % 2 == 0:
            steps.append(
                _step(
                    float(beat),
                    _POLY_5_4_SUBDIVISIONS,
                    "kick",
                    "kick",
                    "F",
                    beat == 0,
                    NOTE_KICK,
                    VEL_KICK,
                )
            )
        else:
            steps.append(
                _step(
                    float(beat),
                    _POLY_5_4_SUBDIVISIONS,
                    "snare",
                    "snare_head",
                    "L",
                    True,
                    NOTE_SNARE,
                    VEL_ACCENT,
                )
            )
            if level >= 2:
                steps.append(
                    _step(
                        float(beat),
                        _POLY_5_4_SUBDIVISIONS,
                        "hihat",
                        "hihat_pedal",
                        "F",
                        False,
                        NOTE_HIHAT_PEDAL,
                        72,
                    )
                )
    if level >= 3:
        steps.append(
            _step(
                2.5,
                _POLY_5_4_SUBDIVISIONS,
                "kick",
                "kick",
                "F",
                False,
                NOTE_KICK,
                86,
            )
        )
    if level >= 4:
        steps.append(
            _step(
                3.5,
                _POLY_5_4_SUBDIVISIONS,
                "snare",
                "snare_head",
                "L",
                False,
                NOTE_SNARE,
                VEL_GHOST,
            )
        )
    steps.sort(key=lambda step: (step.bar_offset_beats, step.target_group))
    return steps


_SYNCOPATED_SUBDIVISIONS = 4
_SYNCOPATED_KICK_CANDIDATES = (2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)


def _build_syncopated_groove(level: int, rng: random.Random) -> list[PatternStep]:
    """Procedural 16th-note groove whose off-beat density scales with *level*."""
    level = max(1, min(5, int(level)))
    steps: list[PatternStep] = []

    backbeats = {4, 12}
    downbeats = {0, 8}

    # Hi-hat: eighths at low levels, sixteenths from level 3 upward.
    hihat_indices = range(0, 16, 1 if level >= 3 else 2)
    for index in hihat_indices:
        accent = index % 4 == 0
        steps.append(
            _step(
                index / 4,
                _SYNCOPATED_SUBDIVISIONS,
                "hihat",
                "hihat_closed",
                "R" if index % 2 == 0 else "L",
                accent,
                NOTE_HIHAT_CLOSED,
                88 if accent else 64,
            )
        )

    for index in sorted(downbeats):
        steps.append(_kick_step(index / 4, _SYNCOPATED_SUBDIVISIONS))

    syncopated = rng.sample(_SYNCOPATED_KICK_CANDIDATES, k=min(level, len(_SYNCOPATED_KICK_CANDIDATES)))
    for index in sorted(syncopated):
        steps.append(
            _step(
                index / 4,
                _SYNCOPATED_SUBDIVISIONS,
                "kick",
                "kick",
                "F",
                False,
                NOTE_KICK,
                82,
            )
        )

    for index in sorted(backbeats):
        steps.append(
            _snare_step(index, "R" if index == 4 else "L", True, _SYNCOPATED_SUBDIVISIONS)
        )

    if level >= 3:
        ghost_candidates = [index for index in range(1, 16, 2) if index not in backbeats]
        ghost_count = min(level - 2, len(ghost_candidates))
        for index in sorted(rng.sample(ghost_candidates, k=ghost_count)):
            steps.append(
                _snare_step(
                    index,
                    "R" if index % 4 == 1 else "L",
                    False,
                    _SYNCOPATED_SUBDIVISIONS,
                    velocity=VEL_GHOST,
                )
            )

    steps.sort(key=lambda step: (step.bar_offset_beats, step.target_group))
    return steps


#: Ordered pattern library: ``name -> (description, subdivisions, builder)``.
_PATTERNS: dict[str, tuple[str, int, BUILDER]] = {
    "single_stroke": (
        "16th-note RLRL single strokes with beat accents",
        _SINGLE_SUBDIVISIONS,
        _build_single_stroke,
    ),
    "double_stroke": (
        "16th-note RRLL double strokes with beat accents",
        _DOUBLE_SUBDIVISIONS,
        _build_double_stroke,
    ),
    "paradiddle": (
        "16th-note RLRRLRLL paradiddles with shifting accents",
        _PARADIDDLE_SUBDIVISIONS,
        _build_paradiddle,
    ),
    "paradiddle_diddle": (
        "6-note RLRRLL paradiddle-diddle groupings",
        _DIDDLE_SUBDIVISIONS,
        _build_paradiddle_diddle,
    ),
    "polyrhythm_3_2": (
        "3-over-2 polyrhythm: ride triplet against kick/snare duplet",
        _POLY_3_2_SUBDIVISIONS,
        _build_polyrhythm_3_2,
    ),
    "polyrhythm_5_4": (
        "5-over-4 polyrhythm: five ride pulses against four kick/snare pulses",
        _POLY_5_4_SUBDIVISIONS,
        _build_polyrhythm_5_4,
    ),
    "syncopated_groove": (
        "Procedural syncopated kick/snare/hi-hat groove scaling with level",
        _SYNCOPATED_SUBDIVISIONS,
        _build_syncopated_groove,
    ),
}

#: Stable public ordering of the built-in presets.
PATTERN_NAMES: tuple[str, ...] = tuple(_PATTERNS)


def list_patterns() -> list[str]:
    """Return the names of all built-in drill patterns."""
    return list(PATTERN_NAMES)


def generate_pattern(
    name: str,
    bars: int = 4,
    level: int = 1,
    seed: int | None = None,
) -> DrillPattern:
    """Build a :class:`DrillPattern` for one of the built-in presets.

    Args:
        name: One of :func:`list_patterns`.
        bars: Number of bars the drill should span (>= 1).
        level: Difficulty level (>= 1); meaning varies per preset.
        seed: Optional RNG seed for procedural presets.  With a seed the
            ``syncopated_groove`` preset is fully deterministic.

    Raises:
        ValueError: for unknown pattern names or invalid arguments.
    """
    if name not in _PATTERNS:
        available = ", ".join(PATTERN_NAMES)
        raise ValueError(f"unknown pattern {name!r}; available patterns: {available}")
    try:
        bars = int(bars)
        level = int(level)
    except (TypeError, ValueError) as exc:
        raise ValueError("bars and level must be integers") from exc
    if bars < 1:
        raise ValueError(f"bars must be >= 1, got {bars}")
    if level < 1:
        raise ValueError(f"level must be >= 1, got {level}")

    description, subdivisions, builder = _PATTERNS[name]
    rng = random.Random(seed)
    steps: list[PatternStep] = []
    for bar in range(bars):
        bar_steps = builder(level, rng)
        if bar:
            offset = bar * BEATS_PER_BAR
            bar_steps = [
                replace(step, bar_offset_beats=step.bar_offset_beats + offset)
                for step in bar_steps
            ]
        steps.extend(bar_steps)

    return DrillPattern(
        name=name,
        description=description,
        time_sig_num=TIME_SIG_NUM,
        time_sig_den=TIME_SIG_DEN,
        subdivisions_per_beat=subdivisions,
        bars=bars,
        level=level,
        steps=tuple(steps),
    )


def build_grid_slots(
    pattern: DrillPattern,
    start_ns: int,
    bpm: float,
    start_bar_index: int = 0,
) -> list[GridSlot]:
    """Convert a pattern's steps into absolute nanosecond grid slots.

    ``PatternStep.bar_offset_beats`` is absolute pattern time (bar 0 starts at
    0 beats), so every slot is placed at
    ``start_ns + bar_offset_beats * (60e9 / bpm)``.

    Args:
        pattern: Pattern produced by :func:`generate_pattern`.
        start_ns: Absolute timestamp of the first downbeat.
        bpm: Tempo in quarter-note beats per minute.
        start_bar_index: Bar number to assign to the first generated bar.

    Raises:
        ValueError: if *bpm* is not positive or *start_bar_index* is negative.
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm!r}")
    if start_bar_index < 0:
        raise ValueError(f"start_bar_index must be non-negative, got {start_bar_index}")

    time_sig_den = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
    beats_per_bar = pattern.time_sig_num * (4.0 / time_sig_den)
    beat_ns = 60_000_000_000.0 / float(bpm)

    slots: list[GridSlot] = []
    for slot_index, step in enumerate(pattern.steps):
        bar_offset = int(step.bar_offset_beats // beats_per_bar)
        slots.append(
            GridSlot(
                slot_index=slot_index,
                bar_index=start_bar_index + bar_offset,
                expected_ns=int(start_ns)
                + int(round(step.bar_offset_beats * beat_ns)),
                step=step,
            )
        )
    return slots
