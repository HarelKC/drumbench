"""Shared, framework-independent data models for drum-bench."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

HIHAT_CC_MIN = 0
HIHAT_CC_MAX = 127

TIMING_TIGHT = "tight"
TIMING_GOOD = "good"
TIMING_LOOSE = "loose"
TIMING_MISS = "miss"
TIMING_EXTRA = "extra"

TIMING_CLASSIFICATIONS = frozenset(
    {TIMING_TIGHT, TIMING_GOOD, TIMING_LOOSE, TIMING_MISS, TIMING_EXTRA}
)

DEFAULT_MIDI_CHANNEL = 9


@dataclass(frozen=True, slots=True)
class PadSpec:
    """A single pad/zone on a kit, as mapped by a profile.

    ``min_velocity`` is the noise floor for this pad: hits quieter than it are
    dropped at parse time instead of polluting dynamics and ghost counts.
    ``0`` keeps every hit.  It exists because crosstalk and bleed show up as
    very quiet events on pads that are otherwise played hard.
    """

    pad: str
    group: str
    zone: str
    min_velocity: int = 0

    @property
    def accepts(self) -> int:
        """Lowest velocity this pad accepts (inclusive)."""
        return max(0, int(self.min_velocity))


@dataclass(frozen=True)
class KitProfile:
    """A drum module note map used to translate MIDI into semantic pads."""

    name: str
    description: str
    device_match: tuple[str, ...]
    hihat_cc: int
    hihat_invert: bool
    positional_cc: int | None
    choke_aftertouch: bool
    notes: dict[int, PadSpec]
    #: Highest CC value the hi-hat pedal actually reports.  The TD-25 caps it
    #: at 90 rather than 127, so comparing against a hardcoded 127 produces a
    #: false "pedal never opens" warning on every session.
    hihat_cc_max: int = 127

    def lookup_note(self, note: int) -> PadSpec:
        """Return the mapped pad for *note*, or a synthetic unmapped spec."""
        spec = self.notes.get(note)
        if spec is not None:
            return spec
        return PadSpec(pad=f"note_{note}", group="unmapped", zone="unknown")

    def normalize_hihat_cc(self, value: int) -> int:
        """Normalize a hi-hat CC value to 0..127, honoring ``hihat_invert``."""
        normalized = HIHAT_CC_MAX - value if self.hihat_invert else value
        return max(HIHAT_CC_MIN, min(HIHAT_CC_MAX, normalized))


@dataclass(frozen=True, slots=True)
class RawMidiFrame:
    """A raw MIDI message captured from the input port."""

    timestamp_ns: int
    msg_type: str
    note: int | None = None
    velocity: int | None = None
    control: int | None = None
    value: int | None = None
    channel: int = DEFAULT_MIDI_CHANNEL


@dataclass(frozen=True, slots=True)
class HitEvent:
    """A note-on translated into a semantic pad hit."""

    timestamp_ns: int
    session_time_s: float
    note: int
    velocity: int
    pad: str
    group: str
    zone: str
    hihat_cc4: int | None = None
    position_cc: int | None = None


@dataclass(frozen=True, slots=True)
class PedalEvent:
    """A continuous-controller (hi-hat pedal, position) event."""

    timestamp_ns: int
    session_time_s: float
    control: int
    value: int


@dataclass(frozen=True, slots=True)
class ChokeEvent:
    """A cymbal/pad choke gesture."""

    timestamp_ns: int
    session_time_s: float
    note: int
    pad: str
    pressure: int


MidiEvent: TypeAlias = HitEvent | PedalEvent | ChokeEvent


@dataclass(frozen=True)
class PadStats:
    """Aggregated velocity statistics for one pad."""

    pad: str
    group: str
    hit_count: int
    vel_min: int
    vel_avg: float
    vel_p10: float
    vel_p90: float
    vel_max: int
    histogram: tuple[int, ...]


@dataclass(frozen=True)
class DynamicMetrics:
    """Snare/limb dynamics derived from a session window."""

    snare_hits: int
    ghost_hits: int
    soft_hits: int
    backbeat_hits: int
    accent_hits: int
    ghost_ratio: float
    dynamic_spread: float
    hand_balance_ratio: float | None
    left_avg_vel: float | None
    right_avg_vel: float | None
    alternating_runs: int = 0
    #: Trailing-stroke velocity divided by leading-stroke velocity within
    #: detected single-pad runs.  Not hand assignment; only "is the second
    #: stroke of a pair softer than the first".
    stroke_symmetry: float | None = None
    #: Number of strokes that took part in detected alternating runs.
    alternating_strokes: int = 0
    #: Velocity boundaries actually used for the ghost/soft/backbeat/accent
    #: bands, after per-kit calibration.
    ghost_threshold: int = 35
    backbeat_min: int = 90
    backbeat_max: int = 120


@dataclass(frozen=True)
class FatigueAlert:
    """A single fatigue warning emitted for one limb group."""

    timestamp_s: float
    group: str
    velocity_drop_pct: float
    jitter_increase_pct: float
    message: str


@dataclass(frozen=True)
class FatigueGroupState:
    """Current vs. baseline state for one limb group."""

    group: str
    baseline_vel: float | None
    baseline_jitter_ms: float | None
    current_vel: float
    current_jitter_ms: float
    velocity_drop_pct: float
    jitter_increase_pct: float
    fatigued: bool


@dataclass(frozen=True)
class FatigueSnapshot:
    """Full fatigue picture at a point in time."""

    baseline_ready: bool
    group_states: dict[str, FatigueGroupState]
    alerts: list[FatigueAlert]


@dataclass(frozen=True, slots=True)
class PatternStep:
    """One step in a drill pattern."""

    bar_offset_beats: float
    subdivision_index: int
    target_group: str
    target_pad: str
    sticking: str
    accent: bool
    midi_note: int
    cue_velocity: int


@dataclass(frozen=True)
class DrillPattern:
    """A practice pattern definition."""

    name: str
    description: str
    time_sig_num: int
    time_sig_den: int
    subdivisions_per_beat: int
    bars: int
    level: int
    steps: tuple[PatternStep, ...]


@dataclass(frozen=True, slots=True)
class ClickPattern:
    """A configurable metronome click pattern for drill cycles.

    ``beats`` lists the zero-based beats inside a bar that receive a click;
    ``subdivisions_per_beat`` adds evenly spaced sub-clicks between them.
    ``click_bars`` and ``gap_bars`` define a repeating cycle: the first
    ``click_bars`` bars are clicked and the following ``gap_bars`` bars stay
    silent (gap-click practice).  The velocities are deliberately musical: the
    first beat of an active bar is accented, other beats are normal, and
    sub-beat clicks are quieter still.

    The default pattern (all four beats, one click per beat, no gaps) matches
    the classic drill metronome exactly.
    """

    beats: tuple[int, ...] = (0, 1, 2, 3)
    subdivisions_per_beat: int = 1
    click_bars: int = 1
    gap_bars: int = 0
    accent_velocity: int = 104
    normal_velocity: int = 72
    subdivision_velocity: int = 60
    click_note: int = 37

    def __post_init__(self) -> None:
        if not isinstance(self.subdivisions_per_beat, int) or not (
            1 <= self.subdivisions_per_beat <= 8
        ):
            raise ValueError(
                "click subdivisions_per_beat must be an integer between 1 and 8, "
                f"got {self.subdivisions_per_beat!r}"
            )
        if not isinstance(self.click_bars, int) or self.click_bars < 1:
            raise ValueError(
                f"click_bars must be an integer >= 1, got {self.click_bars!r}"
            )
        if not isinstance(self.gap_bars, int) or self.gap_bars < 0:
            raise ValueError(
                f"gap_bars must be an integer >= 0, got {self.gap_bars!r}"
            )
        for beat in self.beats:
            if isinstance(beat, bool) or not isinstance(beat, int) or beat < 0:
                raise ValueError(
                    "click beats must be non-negative integers, "
                    f"got {beat!r}"
                )
        for name in ("accent_velocity", "normal_velocity", "subdivision_velocity"):
            value = getattr(self, name)
            if not isinstance(value, int) or not 1 <= value <= 127:
                raise ValueError(
                    f"click {name} must be an integer between 1 and 127, got {value!r}"
                )
        if not isinstance(self.click_note, int) or not 0 <= self.click_note <= 127:
            raise ValueError(
                "click_note must be an integer between 0 and 127, "
                f"got {self.click_note!r}"
            )

    def bar_is_active(self, bar_index: int) -> bool:
        """Return whether *bar_index* (zero-based, phase-local) gets clicks.

        With no gap bars every bar is active.  Otherwise the cycle restarts at
        bar 0, so callers can restart the pattern at each drill phase by
        passing phase-local bar indices.
        """

        if self.gap_bars == 0:
            return True
        cycle = self.click_bars + self.gap_bars
        return (int(bar_index) % cycle) < self.click_bars


@dataclass(frozen=True, slots=True)
class GridSlot:
    """An expected hit position on the drill timing grid."""

    slot_index: int
    bar_index: int
    expected_ns: int
    step: PatternStep


@dataclass(frozen=True, slots=True)
class TimingHitResult:
    """Matching result of one grid slot against actual hits."""

    slot: GridSlot | None
    hit: HitEvent | None
    delta_ms: float | None
    classification: str


@dataclass(frozen=True)
class DrillBarResult:
    """Per-bar timing/dynamics summary for a drill run."""

    bar_index: int
    pattern_name: str
    bpm: float
    level: int
    expected_count: int
    matched_count: int
    tight_count: int
    good_count: int
    miss_count: int
    extra_count: int
    accuracy_pct: float
    mean_offset_ms: float
    jitter_ms: float
    rmse_ms: float
    hand_balance_ratio: float | None
    left_offset_ms: float | None
    right_offset_ms: float | None


@dataclass(frozen=True)
class DrillHitRecord:
    """One ground-truth-labelled stroke from a drill bar.

    Drill patterns already know which hand should play each stroke, so every
    scored slot is a free training example for sticking inference.  ``pad`` and
    ``velocity`` are ``None`` when the stroke was missed.
    """

    session_id: str
    bar_index: int
    slot_index: int
    pattern_name: str
    expected_sticking: str
    target_pad: str
    target_group: str
    pad: str | None
    delta_ms: float | None
    velocity: int | None
    classification: str
    #: Expected beat offset of the scored slot within the drilled pattern.
    expected_offset_beats: float | None = None


@dataclass(frozen=True)
class SessionSummary:
    """Persisted summary of a completed practice session."""

    session_id: str
    mode: str
    profile: str
    started_at: str
    ended_at: str
    duration_s: float
    total_hits: int
    bpm_start: float | None = None
    bpm_peak: float | None = None
    mean_jitter_ms: float | None = None
    ghost_ratio: float | None = None
    hand_balance: float | None = None
    fatigue_onset_s: float | None = None
    notes: str = ""
    #: Chart identifier when the session drilled a stored chart.
    chart_id: str | None = None
    #: Free-form handoff note for the next practice session.
    next_step: str = ""
