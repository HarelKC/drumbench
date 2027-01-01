"""Assemble page detections into a drum chart and MusicXML.

Heuristic overview
------------------
* Notehead class + vertical staff position (in half-space steps from the top
  staff line: top line = 0, bottom line = 8) selects a drum voice.  Anchors
  match the synthetic generator and standard drum-notation placement, mapped
  onto the ``roland_default`` kit profile groups/pads (kick, snare_head,
  hihat_closed_bow, hihat_open_bow, ride_bow, ride_bell, crash1_bow, toms...).
* Detections are assigned to a system/staff by vertical proximity and to a bar
  by x coordinate between detected barlines.
* X within each bar is linearly mapped to quarter-note beats and snapped to a
  configurable grid (default 1/12 beat: supports quarters, eighths, sixteenths
  and triplets).
* For the first bar of a system, clef/time-signature detections at the left
  are excluded from the note-position span so beat 0 starts near the first
  playable column.
* Accents near a notehead mark the closest event as accented.  Optional ghost
  detection marks normal noteheads significantly smaller than their peers.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# DrumsCLIFramework is imported read-only from the repository.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_FRAMEWORK_ROOT = _REPO_ROOT / "DrumsCLIFramework"
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

# Avoid importing drum_bench.charts.__init__ (it eagerly imports the MIDI
# importer, which needs the optional ``mido`` package).  Register a lightweight
# package stub pointing at the real directory so submodules load directly.
if "drum_bench.charts" not in sys.modules:
    import types as _types

    _charts_dir = _FRAMEWORK_ROOT / "drum_bench" / "charts"
    if _charts_dir.is_dir():
        _charts_pkg = _types.ModuleType("drum_bench.charts")
        _charts_pkg.__path__ = [str(_charts_dir)]
        sys.modules["drum_bench.charts"] = _charts_pkg

try:
    from drum_bench.charts.model import Chart, ChartEvent, beats_per_bar
    from drum_bench.charts.musicxml import emit_musicxml
    from drum_bench.profiles import load_profile
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "DrumsCLIFramework/drum_bench could not be imported; expected it at "
        f"{_FRAMEWORK_ROOT}"
    ) from exc

try:  # newer framework versions may expose this alias
    from drum_bench.profiles import load_builtin_profile as _load_profile  # type: ignore
except ImportError:  # pragma: no cover - current local framework
    _load_profile = load_profile

try:
    from . import auto_symbols, notation, repeats as repeat_geometry
    from .infer import Detection
    from .layout import Bar, PageLayout, Staff, System
    from .notation import RepeatMark, Score, ScoreEvent, ScoreRest, TupletInfo
except ImportError:  # pragma: no cover
    import auto_symbols  # type: ignore
    import notation  # type: ignore
    import repeats as repeat_geometry  # type: ignore
    from infer import Detection  # type: ignore
    from layout import Bar, PageLayout, Staff, System  # type: ignore
    from notation import RepeatMark, Score, ScoreEvent, ScoreRest, TupletInfo  # type: ignore


NOTEHEAD_CLASSES = frozenset(
    {
        "notehead_normal_filled",
        "notehead_normal_open",
        "notehead_x",
        "notehead_circle_x",
        "notehead_diamond",
        "notehead_triangle",
    }
)
CLEF_TIME_CLASSES = frozenset({"percussion_clef", "time_sig_digit"})


@dataclass(frozen=True)
class VoiceSpec:
    """Target pad/group and MIDI note for one mapped drum voice."""

    group: str
    pad: str
    midi_note: int
    sticking: str = "R"


#: Anchor rules keyed by notehead class.  Each entry is ``(staff_position,
#: VoiceSpec)``; the nearest anchor in half-space steps wins.  Positions follow
#: real printed drum notation: top staff line = 0, middle line = 4, bottom
#: line = 8 (each staff space is 2 steps).
#:
#: Calibrated against the Rosanna reference page:
#: - x noteheads sit in the space above the top line (position ~-1): closed
#:   hi-hat.  Crash is placed higher (above-staff ledger area, -2.5) and ride
#:   near the top line (0.0), so clean hi-hat notation does not become crash.
#: - normal noteheads in the middle staff (position ~3) are snare hits; the
#:   bottom space (position ~7) is kick.  Toms occupy higher positions (0..2)
#:   so unmatched normal notes near the middle stay snare and bottom notes
#:   stay kick unless a real upper tom note is present.
DEFAULT_VOICE_MAP: dict[str, list[tuple[float, VoiceSpec]]] = {
    "notehead_normal_filled": [
        (3.0, VoiceSpec("snare", "snare_head", 38, "R")),
        (7.0, VoiceSpec("kick", "kick", 36, "F")),
        (0.0, VoiceSpec("tom1", "tom1_head", 48, "R")),
        (1.0, VoiceSpec("tom2", "tom2_head", 45, "R")),
        (2.0, VoiceSpec("tom3", "tom3_head", 43, "R")),
    ],
    "notehead_normal_open": [
        (3.0, VoiceSpec("snare", "snare_head", 38, "R")),
        (7.0, VoiceSpec("kick", "kick", 36, "F")),
        (0.0, VoiceSpec("tom1", "tom1_head", 48, "R")),
        (1.0, VoiceSpec("tom2", "tom2_head", 45, "R")),
        (2.0, VoiceSpec("tom3", "tom3_head", 43, "R")),
    ],
    "notehead_x": [
        (-1.0, VoiceSpec("hihat", "hihat_closed_bow", 42, "R")),
        (0.0, VoiceSpec("ride", "ride_bow", 51, "R")),
        (-2.5, VoiceSpec("crash1", "crash1_bow", 49, "R")),
        (5.0, VoiceSpec("snare", "snare_xstick", 37, "R")),
    ],
    "notehead_circle_x": [
        (-1.0, VoiceSpec("hihat", "hihat_open_bow", 46, "R")),
    ],
    "notehead_diamond": [
        (-1.0, VoiceSpec("ride", "ride_bell", 53, "R")),
    ],
    # Triangle/cowbell has no dedicated note in roland_default; use the
    # snare rim as a configurable placeholder pad.
    "notehead_triangle": [
        (1.0, VoiceSpec("snare", "snare_rim", 40, "R")),
    ],
}

SINGLE_LINE_VOICE_MAP: dict[str, VoiceSpec] = {
    "notehead_normal_filled": VoiceSpec("snare", "snare_head", 38, "R"),
    "notehead_normal_open": VoiceSpec("snare", "snare_head", 38, "R"),
    "notehead_x": VoiceSpec("hihat", "hihat_closed_bow", 42, "R"),
    "notehead_circle_x": VoiceSpec("hihat", "hihat_open_bow", 46, "R"),
    "notehead_diamond": VoiceSpec("ride", "ride_bell", 53, "R"),
    "notehead_triangle": VoiceSpec("snare", "snare_rim", 40, "R"),
}


@dataclass
class AssemblyResult:
    chart: Chart
    events: tuple[ChartEvent, ...]
    event_records: tuple[dict[str, Any], ...]
    counts: dict[str, int]
    warnings: tuple[str, ...] = ()
    detection_assignments: tuple[dict[str, Any], ...] = ()
    score: Score | None = None
    rhythm_summary: dict[str, Any] = field(default_factory=dict)
    repeat_markers: tuple[RepeatMark, ...] = ()
    corrections_summary: dict[str, Any] | None = None


def load_kit_profile(profile_name: str = "roland_default") -> Any:
    """Load a built-in kit profile via DrumsCLIFramework."""

    return _load_profile(profile_name)


def load_voice_map_file(path: str | Path) -> dict[str, list[tuple[float, VoiceSpec]]]:
    """Load a JSON voice-map override.

    Format: ``{class_name: [{"position": 3.0, "group": "snare",
    "pad": "snare_head", "midi": 38, "sticking": "R"}, ...]}``.  A top-level
    ``{"voice_map": {...}}`` wrapper is also accepted; classes omitted from
    the override fall back to :data:`DEFAULT_VOICE_MAP`.
    """

    import json

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("voice_map"), dict):
        raw = raw["voice_map"]
    if not isinstance(raw, dict):
        raise ValueError("voice map JSON must be an object keyed by notehead class")
    merged: dict[str, list[tuple[float, VoiceSpec]]] = {
        cls: list(anchors) for cls, anchors in DEFAULT_VOICE_MAP.items()
    }
    for class_name, entries in raw.items():
        if class_name not in NOTEHEAD_CLASSES:
            raise ValueError(f"unknown notehead class in voice map: {class_name!r}")
        anchors: list[tuple[float, VoiceSpec]] = []
        if not isinstance(entries, list):
            raise ValueError(f"anchors for {class_name!r} must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(
                    f"each anchor for {class_name!r} must be an object"
                )
            position = float(entry["position"])
            spec = VoiceSpec(
                group=str(entry["group"]),
                pad=str(entry["pad"]),
                midi_note=int(entry["midi"]),
                sticking=str(entry.get("sticking", "R")),
            )
            anchors.append((position, spec))
        if anchors:
            merged[class_name] = anchors
    return merged


def validate_voice_map(
    voice_map: Mapping[str, Sequence[tuple[float, VoiceSpec]]] | None,
    profile: Any,
) -> dict[str, list[tuple[float, VoiceSpec]]]:
    """Return a validated copy of *voice_map* against *profile*."""

    source = voice_map if voice_map is not None else DEFAULT_VOICE_MAP
    validated: dict[str, list[tuple[float, VoiceSpec]]] = {}
    for class_name, anchors in source.items():
        if class_name not in NOTEHEAD_CLASSES:
            raise ValueError(f"unknown notehead class in voice map: {class_name!r}")
        entries: list[tuple[float, VoiceSpec]] = []
        for position, spec in anchors:
            if not isinstance(spec, VoiceSpec):
                raise ValueError(
                    f"voice map entries must be VoiceSpec, got {type(spec).__name__}"
                )
            mapped = profile.lookup_note(int(spec.midi_note))
            if mapped.group == "unmapped":
                raise ValueError(
                    f"MIDI note {spec.midi_note} ({spec.pad}) is not in profile "
                    f"{profile.name!r}"
                )
            if mapped.group != spec.group or mapped.pad != spec.pad:
                raise ValueError(
                    f"voice {spec.pad!r} (group {spec.group!r}, note {spec.midi_note}) "
                    f"does not match profile {profile.name!r}: "
                    f"{mapped.group}/{mapped.pad}"
                )
            entries.append((float(position), spec))
        if entries:
            validated[class_name] = entries
    return validated


def map_notehead(
    class_name: str,
    staff_position: float,
    voice_map: Mapping[str, Sequence[tuple[float, VoiceSpec]]] | None = None,
) -> VoiceSpec | None:
    """Map a notehead class + staff position (half-spaces from top line)."""

    mapping = voice_map if voice_map is not None else DEFAULT_VOICE_MAP
    anchors = mapping.get(class_name)
    if not anchors:
        return None
    best_spec: VoiceSpec | None = None
    best_distance = float("inf")
    for position, spec in anchors:
        distance = abs(float(staff_position) - float(position))
        if distance < best_distance - 1e-9:
            best_distance = distance
            best_spec = spec
    return best_spec


@dataclass(frozen=True)
class BeatGrid:
    """Affine mapping from x pixels inside a bar to quantized beat offsets.

    ``origin_x`` is the x coordinate of beat 0, ``step_px`` is the pixel width
    of one grid subdivision (``1 / grid_per_beat`` beat), and ``scale`` is the
    fitted grid step relative to the nominal ``(bar_width / units_per_bar)``.
    A linear barline-to-barline grid has ``origin_x == bar_x0`` and
    ``scale == 1.0``.
    """

    bar_x0: float
    bar_x1: float
    bar_beats: float
    grid_per_beat: int
    origin_x: float
    step_px: float
    left_pad_px: float = 0.0
    scale: float = 1.0
    rms_error_beats: float = 0.0
    calibrated: bool = False

    @property
    def units_per_bar(self) -> float:
        return float(self.bar_beats) * int(self.grid_per_beat)

    def snapped_beat_offset(self, cx: float) -> float:
        if self.step_px <= 0.0 or self.grid_per_beat <= 0 or self.bar_beats <= 0:
            return 0.0
        raw_units = (float(cx) - float(self.origin_x)) / float(self.step_px)
        snapped_units = int(round(raw_units))
        max_units = int(round(self.bar_beats * self.grid_per_beat)) - 1
        snapped_units = max(0, min(max(0, max_units), snapped_units))
        snapped = float(snapped_units) / float(self.grid_per_beat)
        if snapped >= self.bar_beats - 1e-9:
            snapped = max(0.0, self.bar_beats - 1.0 / float(self.grid_per_beat))
        return round(float(snapped), 6)


def linear_beat_grid(
    bar_x0: float,
    bar_x1: float,
    bar_beats: float,
    grid_per_beat: int = 12,
) -> BeatGrid:
    """Fallback barline-to-barline linear grid with no calibration."""

    units = max(1.0, float(bar_beats) * int(grid_per_beat))
    step = (float(bar_x1) - float(bar_x0)) / units if bar_x1 > bar_x0 else 0.0
    return BeatGrid(
        bar_x0=float(bar_x0),
        bar_x1=float(bar_x1),
        bar_beats=float(bar_beats),
        grid_per_beat=int(grid_per_beat),
        origin_x=float(bar_x0),
        step_px=float(step),
        left_pad_px=0.0,
        scale=1.0,
        calibrated=False,
    )


def _is_canonical_grid_unit(unit: int, grid_per_beat: int) -> bool:
    """Whether a 1/grid_per_beat position lies on a common note subdivision."""

    if unit % grid_per_beat == 0:
        return True
    for divisor in (2, 4, 3):
        if grid_per_beat % divisor == 0 and unit % (grid_per_beat // divisor) == 0:
            return True
    return False


def fit_beat_grid(
    onset_xs: Sequence[float],
    *,
    bar_x0: float,
    bar_x1: float,
    bar_beats: float,
    grid_per_beat: int = 12,
    space: float = 1.0,
    min_onset_columns: int = 4,
    min_scale: float = 0.88,
    max_scale: float = 1.08,
    max_rms_beats: float = 0.045,
) -> BeatGrid | None:
    """Fit a padded/phase-scaled grid to detected onsets in one bar.

    Printed engraving leaves a horizontal inset between barlines and the first
    musical onset and its time axis can be slightly compressed/stretched.  The
    fit searches grid scale ``s`` and left phase ``p`` (in nominal grid units)
    so that onset columns land near integer grid subdivisions, preferring
    common binary/triplet subdivisions to resolve the 1-unit phase ambiguity.
    Returns ``None`` for sparse bars (fewer than ``min_onset_columns`` distinct
    onset columns) or poor fits so callers can fall back to the linear
    barline grid.
    """

    if bar_x1 <= bar_x0 or bar_beats <= 0 or grid_per_beat <= 0:
        return None
    units_per_bar = float(bar_beats) * int(grid_per_beat)
    max_unit = int(round(units_per_bar)) - 1
    if max_unit < 0:
        return None
    xs = sorted(float(x) for x in onset_xs if math.isfinite(float(x)))
    if not xs:
        return None
    width = float(bar_x1) - float(bar_x0)
    nominal_step = width / units_per_bar
    if nominal_step <= 0.0:
        return None

    # Group chord/duplicate noteheads into onset columns before fitting.
    cluster_tol = max(1.0, 0.75 * nominal_step, 0.45 * float(space))
    clusters: list[list[float]] = []
    for x in xs:
        if clusters and x - clusters[-1][-1] <= cluster_tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    if len(clusters) < int(min_onset_columns):
        return None
    centers = [float(np.mean(group)) for group in clusters]
    us = np.asarray(
        [(x - float(bar_x0)) / nominal_step for x in centers], dtype=np.float64
    )
    if len(us) < 2:
        return None

    # Coarse deterministic search over scale and phase.
    scales = np.arange(float(min_scale), float(max_scale) + 1e-9, 0.004)
    phases = np.arange(-0.25, max(8.01, units_per_bar * 0.25), 0.08)
    best: tuple[float, float, float] | None = None
    for scale in scales:
        for phase in phases:
            ks = np.rint((us - phase) / scale).astype(np.int64)
            if ks.min() < 0 or ks.max() > max_unit:
                continue
            residual = (us - (phase + ks * scale)) / float(grid_per_beat)
            cost = float(np.mean(residual * residual))
            noncanonical = float(
                np.mean(
                    [
                        0.0 if _is_canonical_grid_unit(int(k), grid_per_beat) else 1.0
                        for k in ks
                    ]
                )
            )
            cost += 0.004 * noncanonical + 0.001 * (float(scale) - 1.0) ** 2
            if best is None or cost < best[0]:
                best = (cost, float(phase), float(scale))
    if best is None:
        return None
    _cost, phase, scale = best

    # Refine with a few assignment / least-squares iterations.
    for _ in range(8):
        ks = np.rint((us - phase) / scale).astype(np.int64)
        if ks.min() < 0 or ks.max() > max_unit or len(set(ks.tolist())) < 2:
            break
        design = np.vstack([np.ones_like(ks, dtype=np.float64), ks.astype(np.float64)]).T
        try:
            solution, *_ = np.linalg.lstsq(design, us, rcond=None)
        except np.linalg.LinAlgError:
            break
        new_phase = float(solution[0])
        new_scale = float(solution[1])
        if not (min_scale <= new_scale <= max_scale) or new_phase < -0.25:
            break
        converged = (
            abs(new_phase - phase) < 1e-7 and abs(new_scale - scale) < 1e-9
        )
        phase, scale = new_phase, new_scale
        if converged:
            break

    ks = np.rint((us - phase) / scale).astype(np.int64)
    if ks.min() < 0 or ks.max() > max_unit:
        return None
    residual = (us - (phase + ks * scale)) / float(grid_per_beat)
    rms = float(np.sqrt(np.mean(residual * residual)))
    if not math.isfinite(rms) or rms > float(max_rms_beats):
        return None
    origin_x = float(bar_x0) + phase * nominal_step
    return BeatGrid(
        bar_x0=float(bar_x0),
        bar_x1=float(bar_x1),
        bar_beats=float(bar_beats),
        grid_per_beat=int(grid_per_beat),
        origin_x=origin_x,
        step_px=float(nominal_step * scale),
        left_pad_px=float(phase * nominal_step),
        scale=float(scale),
        rms_error_beats=rms,
        calibrated=True,
    )


def quantize_beat_offset(
    cx: float,
    bar_x0: float,
    bar_x1: float,
    bar_beats: float,
    *,
    grid_per_beat: int = 12,
) -> float:
    """Map an absolute x coordinate inside a bar to a quantized beat offset."""

    if bar_x1 <= bar_x0 or bar_beats <= 0:
        return 0.0
    if grid_per_beat <= 0:
        raise ValueError("grid_per_beat must be positive")
    fraction = (float(cx) - float(bar_x0)) / (float(bar_x1) - float(bar_x0))
    fraction = max(0.0, min(1.0, fraction))
    raw = fraction * float(bar_beats)
    grid = 1.0 / float(grid_per_beat)
    snapped = round(raw / grid) * grid
    # ChartEvent requires 0 <= offset < bar_beats.
    if snapped >= bar_beats - 1e-9:
        snapped = max(0.0, bar_beats - grid)
    return round(float(snapped), 6)


_DOT_FACTORS = ((0, 1.0), (1, 1.5), (2, 1.75))
_NOTE_VALUE_CANDIDATES: list[tuple[float, bool]] = sorted(
    {
        (round(base * mult, 9), False)
        for base, _type_name in notation.NOTE_TYPES
        for _dots, mult in _DOT_FACTORS
    }
    | {
        (round(base * mult * 2.0 / 3.0, 9), True)
        for base, _type_name in notation.NOTE_TYPES
        for _dots, mult in _DOT_FACTORS
    },
    key=lambda item: -item[0],
)


def _choose_notatable_duration(
    duration_beats: float, grid_per_beat: int
) -> tuple[float, bool]:
    """Pick the longest standard note value not exceeding ``duration_beats``.

    Values on the local beat grid are preferred; the returned flag says
    whether the value needs a 3:2 triplet time-modification.  The caller
    emits rests for the unconsumed remainder, so percussion hits never need
    ties for compound gaps.
    """

    gap = float(duration_beats)
    if gap <= 0.0:
        return 0.0, False
    grid = max(1, int(grid_per_beat))
    aligned: list[tuple[float, bool]] = []
    unaligned: list[tuple[float, bool]] = []
    for value, is_triplet in _NOTE_VALUE_CANDIDATES:
        if value > gap + 1e-6:
            continue
        scaled = value * grid
        if abs(scaled - round(scaled)) <= 1e-6:
            aligned.append((float(value), bool(is_triplet)))
        else:
            unaligned.append((float(value), bool(is_triplet)))
    pool = aligned or unaligned
    if not pool:
        return gap, False
    # Candidates are sorted descending; on equal values prefer plain values.
    pool.sort(key=lambda item: (-item[0], item[1]))
    return pool[0]


def _normalize_rhythm_notation(
    rhythm: dict[str, Any], grid_per_beat: int, next_group_id: int
) -> int:
    """Ensure every inferred attack duration maps to a standard note value.

    Exact triplet-grid durations (1/3, 2/3, ... beats) gain 3:2 tuplet
    metadata, grouped into balanced partial-tuplet runs when they were not
    already part of a complete 3-onset triplet.  Remaining compound gaps
    (e.g. 5/12 or 7/12 beat) are shortened to the longest grid-aligned
    standard value; the emitter fills the leftover gap with typed rests.
    """

    units: list[int] = list(rhythm["units"])
    durations: dict[int, float] = rhythm["durations"]
    existing_triplets: dict[int, tuple[int, str]] = rhythm["triplets"]
    tuplets: dict[int, tuple[int, str]] = dict(existing_triplets)
    partial_units: list[int] = []
    for unit in units:
        if unit in existing_triplets:
            continue
        duration = float(durations[unit])
        type_name, _dots = notation.describe_notated_duration(duration, None)
        if type_name is not None:
            continue
        triplet_probe = TupletInfo(3, 2, "middle")
        triplet_type, _dots = notation.describe_notated_duration(
            duration, triplet_probe
        )
        if triplet_type is not None:
            partial_units.append(unit)
            continue
        new_duration, is_triplet = _choose_notatable_duration(
            duration, grid_per_beat
        )
        if new_duration > 0.0:
            durations[unit] = round(float(new_duration), 9)
        if is_triplet:
            partial_units.append(unit)
        else:
            # Confirm the chosen plain value is now typed.
            fallback_type, _ = notation.describe_notated_duration(
                float(durations[unit]), None
            )
            if fallback_type is None:
                duration = float(durations[unit])
                durations[unit] = max(
                    1e-9,
                    min(duration, 1.0 / float(max(1, grid_per_beat))),
                )
    if partial_units:
        runs: list[list[int]] = []
        for unit in sorted(partial_units):
            if runs:
                prev = runs[-1][-1]
                prev_span = float(durations[prev]) * float(grid_per_beat)
                if abs(float(unit - prev) - max(1.0, prev_span)) <= 1.01:
                    runs[-1].append(unit)
                    continue
            runs.append([unit])
        for run in runs:
            group_id = int(next_group_id)
            next_group_id += 1
            if len(run) == 1:
                positions = ["start-stop"]
            else:
                positions = (
                    ["start"]
                    + ["middle"] * max(0, len(run) - 2)
                    + ["stop"]
                )
            for unit, position in zip(run, positions):
                tuplets[unit] = (group_id, position)
    rhythm["tuplets"] = tuplets
    return next_group_id


def staff_position_for_point(staff: Staff, x: float, y: float) -> float:
    """Return vertical staff position in half-space steps (top line = 0)."""

    if staff.is_single_line:
        # Single-line percussion: approximate middle of an imaginary staff.
        return 4.0
    top_y = staff.top_y_at(x)
    space = max(1e-6, float(staff.space))
    return float((float(y) - top_y) / (space * 0.5))


def _assign_system(layout: PageLayout, x: float, y: float) -> System | None:
    if not layout.systems:
        return None
    best_system: System | None = None
    best_distance = float("inf")
    for system in layout.systems:
        top = system.top_y_at(x)
        bottom = system.bottom_y_at(x)
        space = max(1.0, system.space)
        # Prefer a system whose vertical band contains the notehead.
        if top - 1.2 * space <= y <= bottom + 1.2 * space:
            return system
        distance = 0.0
        if y < top:
            distance = top - y
        elif y > bottom:
            distance = y - bottom
        if distance < best_distance:
            best_distance = distance
            best_system = system
    if best_system is None:
        return None
    max_dist = max(3.0 * max(1.0, best_system.space), 40.0)
    if best_distance > max_dist:
        return None
    return best_system


def _assign_staff(system: System, x: float, y: float) -> Staff | None:
    best: Staff | None = None
    best_distance = float("inf")
    for staff in system.staves:
        top = staff.top_y_at(x)
        bottom = staff.bottom_y_at(x)
        distance = 0.0
        if y < top:
            distance = top - y
        elif y > bottom:
            distance = y - bottom
        if distance < best_distance:
            best_distance = distance
            best = staff
    return best


def _assign_bar(system: System, x: float) -> Bar | None:
    if not system.bars:
        return None
    bars = list(system.bars)
    for bar in bars:
        if bar.x0 <= x < bar.x1:
            return bar
    if x < bars[0].x0:
        if bars[0].x0 - x <= max(30.0, system.space * 2.0):
            return bars[0]
        return None
    if x >= bars[-1].x1:
        if x - bars[-1].x1 <= max(30.0, system.space * 2.0):
            return bars[-1]
        return None
    # Tiny gap between bars (rounding); nearest.
    return min(bars, key=lambda b: min(abs(x - b.x0), abs(x - b.x1)))


def _detection_working_box(
    layout: PageLayout, detection: Detection
) -> tuple[float, float, float, float]:
    if abs(layout.deskew_angle_deg) < 1e-9:
        return detection.x1, detection.y1, detection.x2, detection.y2
    return layout.to_working_box(detection.box)


def _detection_notehead(class_name: str) -> str:
    if class_name in {"notehead_x", "notehead_circle_x"}:
        return "x"
    if class_name == "notehead_diamond":
        return "diamond"
    if class_name == "notehead_triangle":
        return "triangle"
    return "normal"


def _normalize_repeat_markers(
    markers: (
        Mapping[int, str | Sequence[str]]
        | Sequence[tuple[int, str]]
        | Sequence[RepeatMark]
        | None
    ),
    bars_count: int,
) -> list[RepeatMark]:
    """Normalize explicit repeat-marker injection to :class:`RepeatMark`."""

    if markers is None:
        return []
    out: list[RepeatMark] = []
    if isinstance(markers, Mapping):
        for raw_bar, raw_dirs in markers.items():
            bar = int(raw_bar)
            if isinstance(raw_dirs, str):
                directions = [raw_dirs]
            else:
                directions = [str(d) for d in raw_dirs]
            for direction in directions:
                text = direction.strip().lower()
                if text in {"both", "forward_backward", "forward+backward"}:
                    out.append(RepeatMark(bar, "forward", None))
                    out.append(RepeatMark(bar, "backward", None))
                else:
                    out.append(RepeatMark(bar, text, None))
    else:
        for item in markers:
            if isinstance(item, RepeatMark):
                out.append(item)
                continue
            try:
                raw_bar, direction = item  # type: ignore[misc]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "repeat_markers sequence entries must be RepeatMark or "
                    f"(bar, direction) pairs, got {item!r}"
                ) from exc
            out.append(RepeatMark(int(raw_bar), str(direction), None))
    for mark in out:
        if not 0 <= mark.bar < bars_count:
            raise ValueError(
                f"repeat marker bar {mark.bar} out of range 0..{bars_count - 1}"
            )
    return out


def _repeat_markers_from_detections(
    layout: PageLayout,
    working_dets: Sequence[dict[str, Any]],
    bars_count: int,
    *,
    classify_directions: bool = True,
) -> tuple[list[RepeatMark], list[dict[str, Any]], list[str]]:
    """Map ``repeat_barline`` detections to bar-level repeat markers.

    Direction is classified geometrically from the page pixels (dot side of
    the double barline).  Forward markers attach to the bar whose start is at
    the sign; backward markers attach to the bar whose end is at the sign; a
    double repeat produces both.  When geometry is uncertain the legacy
    left-25%-of-bar heuristic is used with a warning; detections that look
    like intra-bar false positives (no double barline pair and far from any bar
    edge) are ignored with a warning.
    """

    marks: dict[tuple[int, str], RepeatMark] = {}
    diagnostics: list[dict[str, Any]] = []
    warnings: list[str] = []
    for item in working_dets:
        det: Detection = item["detection"]
        if det.class_name != "repeat_barline":
            continue
        cx = float(item["cx"])
        cy = float(item["cy"])
        system = _assign_system(layout, cx, cy)
        if system is None or not system.bars:
            continue
        best_bar: Bar | None = None
        best_distance = float("inf")
        for bar in system.bars:
            if bar.x0 - 1e-6 <= cx <= bar.x1 + 1e-6:
                best_bar = bar
                best_distance = 0.0
                break
            dist = min(abs(cx - bar.x0), abs(cx - bar.x1))
            if dist < best_distance:
                best_distance = dist
                best_bar = bar
        if best_bar is None or not 0 <= best_bar.bar_index < bars_count:
            continue
        width = max(1.0, float(best_bar.width))
        ratio = (cx - float(best_bar.x0)) / width
        if classify_directions:
            classified = repeat_geometry.classify_repeat_direction(
                layout,
                box=item["box"],
                system=system,
                staff=(
                    system.staves[0] if getattr(system, "staves", None) else None
                ),
                working_coords=True,
            )
        else:
            classified = repeat_geometry.RepeatDirectionDetection(
                "unknown", 0.0, "geometric classification disabled"
            )
        barline_x = (
            float(classified.barline_x)
            if classified.barline_x is not None
            else cx
        )
        edge_distances = [
            abs(barline_x - float(bar.x0)) for bar in system.bars
        ] + [abs(barline_x - float(bar.x1)) for bar in system.bars]
        nearest_edge = min(edge_distances) if edge_distances else 0.0
        space = max(1.0, float(system.space))
        edge_tol = max(3.0 * space, 0.12 * width)
        record: dict[str, Any] = {
            "box": [round(float(v), 2) for v in item["box"]],
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "printed_bar": int(best_bar.bar_index),
            "bar_ratio": round(float(ratio), 3),
            "nearest_edge_distance": round(float(nearest_edge), 2),
            **classified.to_dict(),
        }
        assigned: list[str] = []
        if classified.direction in {"forward", "backward", "both"} and (
            classified.confidence >= 0.50
        ):
            if classified.direction in {"forward", "both"}:
                target = min(
                    system.bars, key=lambda bar: abs(float(bar.x0) - barline_x)
                )
                if 0 <= target.bar_index < bars_count:
                    key = (int(target.bar_index), "forward")
                    marks.setdefault(
                        key,
                        RepeatMark(int(target.bar_index), "forward", None),
                    )
                    assigned.append(f"printed bar {target.bar_index} forward")
            if classified.direction in {"backward", "both"}:
                target = min(
                    system.bars, key=lambda bar: abs(float(bar.x1) - barline_x)
                )
                if 0 <= target.bar_index < bars_count:
                    key = (int(target.bar_index), "backward")
                    marks.setdefault(
                        key,
                        RepeatMark(int(target.bar_index), "backward", None),
                    )
                    assigned.append(f"printed bar {target.bar_index} backward")
        elif nearest_edge <= edge_tol:
            heuristic_dir = "forward" if ratio <= 0.25 else "backward"
            key = (int(best_bar.bar_index), heuristic_dir)
            marks.setdefault(
                key,
                RepeatMark(int(best_bar.bar_index), heuristic_dir, None),
            )
            assigned.append(f"printed bar {best_bar.bar_index} {heuristic_dir}")
            warnings.append(
                f"repeat_barline near printed bar {best_bar.bar_index} could not "
                f"be classified geometrically ({classified.reason}); using "
                f"heuristic {heuristic_dir}"
            )
        else:
            warnings.append(
                f"ignored intra-bar repeat_barline detection in printed bar "
                f"{best_bar.bar_index} (ratio {ratio:.2f}, {classified.reason})"
            )
        record["assigned"] = assigned
        diagnostics.append(record)
    return [marks[key] for key in sorted(marks)], diagnostics, warnings


def _beam_triplet_override(
    clusters: Sequence[Sequence[dict[str, Any]]],
    *,
    working_dets: Sequence[dict[str, Any]],
    system: System,
    bar: Bar,
    staff: Staff,
    space: float,
    eff_bar_beats: float,
    grid: BeatGrid,
) -> dict[int, float]:
    """Recover exact triplet-group beats from reliable beam spans.

    Some printed bars mix beamed triplet groups with longer notes whose
    engraving spacing is not proportional; a global affine fit then shifts
    every onset by a non-triplet amount.  When the cleaned beam detections
    above the noteheads identify two or more consecutive, evenly spaced
    3-onset groups at the start of the bar and the remaining onsets fill the
    remaining whole beats one-per-beat, snap those groups to exact
    1/3-beat spacing.  Returns an empty mapping unless the current grid
    mapping fails the triplet test, so already-good bars are untouched.
    """

    n_clusters = len(clusters)
    if n_clusters < 6 or eff_bar_beats < 2.0:
        return {}
    centers = [
        float(np.mean([c["raw_cx"] for c in cluster]))
        for cluster in clusters
    ]
    tops = [
        float(min(c["box"][1] for c in cluster))
        for cluster in clusters
    ]
    found_groups: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    for item in working_dets:
        det = item["detection"]
        if det.class_name != "beam":
            continue
        bx1, by1, bx2, by2 = (float(v) for v in item["box"])
        bcx = (bx1 + bx2) * 0.5
        bcy = (by1 + by2) * 0.5
        if not (bar.x0 - 0.5 * space <= bcx <= bar.x1 + 0.5 * space):
            continue
        if not (
            staff.top_y_at(bcx) - 4.5 * space
            <= bcy
            <= staff.bottom_y_at(bcx) + 2.5 * space
        ):
            continue
        span_pad = 0.8 * space
        idxs = [
            idx
            for idx, cx in enumerate(centers)
            if bx1 - span_pad <= cx <= bx2 + span_pad
        ]
        if len(idxs) != 3:
            continue
        if idxs != [idxs[0], idxs[0] + 1, idxs[0] + 2]:
            continue
        # A real beam sits above the noteheads it connects (stems up).  Beam
        # fragments detected inside the staff are ignored.
        if by2 > min(tops[i] for i in idxs) + 0.25 * space:
            continue
        gaps = [
            centers[idxs[1]] - centers[idxs[0]],
            centers[idxs[2]] - centers[idxs[1]],
        ]
        if gaps[0] <= 0.0 or gaps[1] <= 0.0:
            continue
        if max(gaps) / min(gaps) > 1.35:
            continue
        key = (idxs[0], idxs[1], idxs[2])
        height = by2 - by1
        existing = found_groups.get(key)
        if existing is None or height > existing[3]:
            found_groups[key] = (bx1, bx2, by1, height)

    groups = sorted(found_groups, key=lambda g: g[0])
    if not groups:
        return {}
    chain: list[tuple[int, int, int]] = []
    expected_start = 0
    for group in groups:
        if group[0] != expected_start:
            continue
        chain.append(group)
        expected_start = group[2] + 1
    if len(chain) < 2 or not chain or chain[0][0] != 0:
        return {}
    covered = 3 * len(chain)
    remaining = n_clusters - covered
    remaining_beats = float(eff_bar_beats) - float(len(chain))
    if remaining < 0 or remaining_beats <= 0.0:
        return {}
    if remaining > 0 and abs(remaining_beats - float(remaining)) > 1e-6:
        return {}

    # If the existing grid already maps every beam group to exact 1/3-beat
    # spacing, there is nothing to fix.
    current_ok = True
    for group in chain:
        offsets = [
            grid.snapped_beat_offset(centers[idx]) for idx in group
        ]
        if not (
            abs((offsets[1] - offsets[0]) - 1.0 / 3.0) <= 0.045
            and abs((offsets[2] - offsets[1]) - 1.0 / 3.0) <= 0.045
        ):
            current_ok = False
            break
    if current_ok:
        return {}

    override: dict[int, float] = {}
    for group_index, group in enumerate(chain):
        base_beat = float(group_index)
        for pos, cluster_index in enumerate(group):
            override[cluster_index] = round(base_beat + float(pos) / 3.0, 9)
    if remaining:
        for k in range(remaining):
            override[covered + k] = round(
                float(len(chain)) + float(k), 9
            )
    return override


def assemble_page(
    layout: PageLayout,
    detections: Sequence[Detection],
    *,
    name: str = "",
    book: str = "",
    page: int | None = None,
    source_path: str = "",
    time_sig: tuple[int, int] = (4, 4),
    grid_per_beat: int = 12,
    voice_map: Mapping[str, Sequence[tuple[float, VoiceSpec]]] | None = None,
    profile_name: str = "roland_default",
    adjust_first_bar_for_clef_time: bool = True,
    accent_matching: bool = True,
    ghost_area_ratio: float | None = None,
    event_duration_beats: float | None = None,
    filter_spurious_noteheads: bool = True,
    notehead_min_position: float = -3.5,
    notehead_max_position: float = 9.5,
    repeat_markers: (
        Mapping[int, str | Sequence[str]]
        | Sequence[tuple[int, str]]
        | Sequence[RepeatMark]
        | None
    ) = None,
    multi_rest_counts: Mapping[int, int] | None = None,
    detect_multi_rests: bool = True,
    auto_pickup: bool = True,
    pickup_beats: float | None = None,
    detect_repeat_signs: bool = True,
    classify_repeat_directions: bool = True,
) -> AssemblyResult:
    """Assemble detections on a page layout into a :class:`Chart` + rich score.

    Rhythm inference approximates printed durations: onsets are quantized on
    the ``grid_per_beat`` grid (default 12, representing triplets and 16ths)
    and each event lasts from its onset to the next onset in the bar (clamped
    to the bar end and at least one grid unit).  Detected 1/3-beat triplet runs
    get tuplet metadata and 1/3-beat durations.  All drum hits are emitted in
    one kit voice, with simultaneous hits forming chords; this avoids overlap
    while preserving the global triplet grid.  ``event_duration_beats`` can be
    supplied to force a legacy fixed duration, and ``repeat_markers`` injects
    explicit forward/backward bar markers for tests or corrections.
    Repeat-barline directions are classified geometrically from the printed
    dot side when ``classify_repeat_directions`` is enabled (the default) and
    printed bar boundaries are also scanned for missed forward/backward signs
    when ``detect_repeat_signs`` is enabled (the default).
    """

    num, den = int(time_sig[0]), int(time_sig[1])
    if num <= 0 or den <= 0:
        raise ValueError(f"invalid time signature {time_sig!r}")
    if grid_per_beat <= 0:
        raise ValueError("grid_per_beat must be positive")
    profile = load_kit_profile(profile_name)
    resolved_voice_map = validate_voice_map(voice_map, profile)
    bar_beats = beats_per_bar(num, den)
    warnings: list[str] = []

    # Convert all detections to working coordinates once.
    working_dets: list[dict[str, Any]] = []
    for det in detections:
        wx1, wy1, wx2, wy2 = _detection_working_box(layout, det)
        working_dets.append(
            {
                "detection": det,
                "box": (wx1, wy1, wx2, wy2),
                "cx": (wx1 + wx2) * 0.5,
                "cy": (wy1 + wy2) * 0.5,
                "width": max(0.0, wx2 - wx1),
                "height": max(0.0, wy2 - wy1),
            }
        )

    # Precompute first-bar effective content starts from clef/time signatures.
    first_bar_content_start: dict[tuple[int, int], float] = {}
    if adjust_first_bar_for_clef_time:
        for system in layout.systems:
            if not system.bars:
                continue
            first_bar = system.bars[0]
            special = [
                d
                for d in working_dets
                if d["detection"].class_name in CLEF_TIME_CLASSES
                and first_bar.x0 - 1.0 <= d["cx"] <= first_bar.x1 + 1.0
                and system.top_y_at(d["cx"]) - 2.5 * system.space
                <= d["cy"]
                <= system.bottom_y_at(d["cx"]) + 2.5 * system.space
            ]
            if not special:
                continue
            right_edge = max(d["box"][2] for d in special)
            bar_width = max(1.0, first_bar.x1 - first_bar.x0)
            if (
                right_edge > first_bar.x0 + 0.015 * bar_width
                and right_edge < first_bar.x1 - 0.10 * bar_width
            ):
                first_bar_content_start[(system.index, first_bar.bar_index)] = min(
                    first_bar.x1 - 0.05 * bar_width,
                    right_edge + 0.5 * max(1.0, system.space),
                )

    # Track notehead candidates with working geometry for accent matching.
    candidates: list[dict[str, Any]] = []
    rejected_spurious = 0
    for item in working_dets:
        det: Detection = item["detection"]
        if det.class_name not in NOTEHEAD_CLASSES:
            continue
        system = _assign_system(layout, item["cx"], item["cy"])
        if system is None:
            continue
        staff = _assign_staff(system, item["cx"], item["cy"])
        if staff is None:
            continue
        bar = _assign_bar(system, item["cx"])
        if bar is None:
            continue
        if staff.is_single_line:
            spec = SINGLE_LINE_VOICE_MAP.get(det.class_name)
            pos = 4.0
        else:
            pos = staff_position_for_point(staff, item["cx"], item["cy"])
            if filter_spurious_noteheads and not (
                notehead_min_position <= pos <= notehead_max_position
            ):
                rejected_spurious += 1
                continue
            spec = map_notehead(det.class_name, pos, resolved_voice_map)
        if spec is None:
            continue
        candidates.append(
            {
                **item,
                "system": system,
                "staff": staff,
                "bar": bar,
                "staff_position": pos,
                "voice": spec,
                "raw_cx": float(item["cx"]),
                "beat_offset": 0.0,
                "accent": False,
                "ghost": False,
            }
        )

    # Drop multi-measure-rest dots, tiny spurious glyph fragments and printed
    # text/rest digits misdetected as noteheads.  A relative area test keeps
    # genuinely small (e.g. ghost) notes in normal music while rejecting dots
    # that are far smaller than the staff's real notehead glyphs.
    if filter_spurious_noteheads and candidates:
        by_system: dict[int, list[dict[str, Any]]] = {}
        for cand in candidates:
            by_system.setdefault(int(cand["system"].index), []).append(cand)
        kept_candidates: list[dict[str, Any]] = []
        for group in by_system.values():
            space = max(1.0, float(group[0]["system"].space))
            areas = np.asarray(
                [max(0.0, c["width"]) * max(0.0, c["height"]) for c in group],
                dtype=np.float64,
            )
            positive = areas[areas > 0.0]
            median_area = float(np.median(positive)) if positive.size else 0.0
            abs_area_limit = 0.22 * space * space
            abs_size_limit = 0.48 * space
            for cand, area in zip(group, areas.tolist()):
                max_dim = max(float(cand["width"]), float(cand["height"]))
                tiny_abs = area < abs_area_limit and max_dim < abs_size_limit
                tiny_rel = median_area > 0.0 and area < 0.40 * median_area
                huge_abs = area > 2.2 * space * space
                tiny_low_conf = (
                    area < 0.55 * space * space
                    and float(cand["detection"].confidence) < 0.45
                )
                # Geometrically verified open-hat recoveries already passed
                # exact ring/cross size/aspect checks; their wide glyph box
                # can exceed the generic huge-fragment area cutoff.
                verified_geometric = str(
                    getattr(cand["detection"], "source", "model")
                ).startswith("geometric_open_hat_")
                if not verified_geometric and (
                    tiny_abs or tiny_rel or huge_abs or tiny_low_conf
                ):
                    rejected_spurious += 1
                    continue
                kept_candidates.append(cand)
        candidates = kept_candidates

    # Suppress overlapping cross-class detections of the same printed glyph
    # (e.g. a normal notehead also detected as open/X); genuine drum chords
    # are vertically separated by at least about a staff space.
    if filter_spurious_noteheads and candidates:
        by_bar_raw: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for cand in candidates:
            key = (int(cand["system"].index), int(cand["bar"].bar_index))
            by_bar_raw.setdefault(key, []).append(cand)
        deduped_glyphs: list[dict[str, Any]] = []
        for group in by_bar_raw.values():
            group.sort(
                key=lambda c: (-float(c["detection"].confidence), -float(c["area"]))
                if "area" in c
                else (-float(c["detection"].confidence), -(c["width"] * c["height"]))
            )
            space = max(1.0, float(group[0]["system"].space))
            kept_group: list[dict[str, Any]] = []
            for cand in group:
                duplicate = False
                bx1, by1, bx2, by2 = cand["box"]
                area_a = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
                for prev in kept_group:
                    dx = abs(float(cand["raw_cx"]) - float(prev["raw_cx"]))
                    dy = abs(float(cand["cy"]) - float(prev["cy"]))
                    if dx > 0.45 * space or dy > 0.45 * space:
                        continue
                    px1, py1, px2, py2 = prev["box"]
                    iw = max(0.0, min(bx2, px2) - max(bx1, px1))
                    ih = max(0.0, min(by2, py2) - max(by1, py1))
                    inter = iw * ih
                    area_b = max(px2 - px1, 0.0) * max(py2 - py1, 0.0)
                    min_area = min(area_a, area_b)
                    if min_area > 0.0 and inter / min_area >= 0.5:
                        duplicate = True
                        break
                if duplicate:
                    rejected_spurious += 1
                    continue
                kept_group.append(cand)
                deduped_glyphs.append(cand)
        candidates = deduped_glyphs

    # Page-level structure: short pickup first bar and printed multi-measure
    # rest bars (expanded into several full-bar-rest measures).
    pickup_candidate = auto_symbols.detect_pickup_bar(
        layout,
        enabled=bool(auto_pickup),
        beats=float(pickup_beats) if pickup_beats is not None else None,
        bar_beats=float(bar_beats),
    )
    pickup_active = False
    pickup_bar_index: int | None = None
    pickup_reason = pickup_candidate.reason
    pickup_onset_columns = 0
    if pickup_candidate.detected and pickup_candidate.bar_index is not None:
        pickup_bar_index_candidate = int(pickup_candidate.bar_index)
        pickup_system = next(
            (
                sys_
                for sys_ in layout.systems
                if any(int(b.bar_index) == pickup_bar_index_candidate for b in sys_.bars)
            ),
            layout.systems[0] if layout.systems else None,
        )
        pspace = max(1.0, float(pickup_system.space)) if pickup_system is not None else 20.0
        pxs = sorted(
            float(c["raw_cx"])
            for c in candidates
            if int(c["bar"].bar_index) == pickup_bar_index_candidate
        )
        cluster_tol = max(1.0, 0.5 * pspace)
        cluster_centers: list[float] = []
        for x in pxs:
            if not cluster_centers or x - cluster_centers[-1] > cluster_tol:
                cluster_centers.append(x)
            else:
                cluster_centers[-1] = 0.5 * (cluster_centers[-1] + x)
        pickup_onset_columns = len(cluster_centers)
        if pickup_beats is not None or pickup_onset_columns >= 1:
            pickup_active = True
            pickup_bar_index = pickup_bar_index_candidate
        else:
            pickup_reason = (
                "short first bar has no detected onset columns to map into "
                "a pickup measure"
            )

    printed_bar_indices = [int(bar.bar_index) for bar in layout.bars]
    candidate_bar_set = {int(c["bar"].bar_index) for c in candidates}
    printed_empty_bars = [
        bar_index
        for bar_index in printed_bar_indices
        if bar_index not in candidate_bar_set
    ]
    multi_rest_detections: dict[int, Any] = {}
    override_map = (
        {int(k): int(v) for k, v in multi_rest_counts.items()}
        if multi_rest_counts is not None
        else {}
    )
    if detect_multi_rests:
        multi_rest_detections, mr_warnings = auto_symbols.detect_multi_rests(
            layout,
            printed_empty_bars,
            overrides=override_map or None,
        )
        warnings.extend(mr_warnings)
    elif override_map:
        override_bars = [
            bar_index
            for bar_index in printed_empty_bars
            if bar_index in override_map
        ]
        multi_rest_detections, mr_warnings = auto_symbols.detect_multi_rests(
            layout,
            override_bars,
            overrides=override_map,
        )
        warnings.extend(mr_warnings)
    for raw_bar in override_map:
        if raw_bar not in printed_bar_indices:
            warnings.append(
                f"multi-rest override for unknown printed bar {raw_bar} ignored"
            )
        elif raw_bar not in printed_empty_bars:
            warnings.append(
                f"multi-rest override for printed bar {raw_bar} ignored because "
                "notehead events were detected in that bar"
            )

    printed_to_final: dict[int, int] = {}
    final_to_printed: list[int] = []
    expansion_counts: dict[int, int] = {}
    multi_rest_final_bars: dict[int, list[int]] = {}
    next_final = 0
    for printed_bar in printed_bar_indices:
        if pickup_active and printed_bar == pickup_bar_index:
            printed_to_final[printed_bar] = next_final
            expansion_counts[printed_bar] = 1
            final_to_printed.append(printed_bar)
            next_final += 1
            continue
        detection = multi_rest_detections.get(printed_bar)
        count = (
            int(detection.count)
            if detection is not None
            and detection.count is not None
            and int(detection.count) >= 2
            else 1
        )
        expansion_counts[printed_bar] = count
        printed_to_final[printed_bar] = next_final
        if count >= 2:
            multi_rest_final_bars[printed_bar] = list(
                range(next_final, next_final + count)
            )
        for _ in range(count):
            final_to_printed.append(printed_bar)
        next_final += count
    bars_count = max(1, next_final)

    def _final_bar_for(printed_bar: int) -> int:
        return int(printed_to_final.get(int(printed_bar), int(printed_bar)))

    def _effective_beats_for(printed_bar: int) -> float:
        if pickup_active and int(printed_bar) == pickup_bar_index:
            return float(pickup_candidate.beats)
        return float(bar_beats)

    # Calibrate the beat grid per bar from onset columns, then snap whole
    # chord columns together so chord noteheads cannot split across grid slots.
    assignments: list[dict[str, Any]] = []
    calibrated_grids: list[tuple[BeatGrid, float]] = []
    beam_override_bars: list[int] = []
    candidates_by_bar: dict[int, list[dict[str, Any]]] = {}
    for cand in candidates:
        candidates_by_bar.setdefault(int(cand["bar"].bar_index), []).append(cand)
    for bar_cands in candidates_by_bar.values():
        system = bar_cands[0]["system"]
        bar = bar_cands[0]["bar"]
        printed_bar = int(bar.bar_index)
        eff_bar_beats = _effective_beats_for(printed_bar)
        eff_x0 = first_bar_content_start.get(
            (system.index, bar.bar_index), bar.x0
        )
        eff_x1 = bar.x1
        space = max(1.0, float(system.space))
        grid = fit_beat_grid(
            [c["raw_cx"] for c in bar_cands],
            bar_x0=eff_x0,
            bar_x1=eff_x1,
            bar_beats=eff_bar_beats,
            grid_per_beat=grid_per_beat,
            space=space,
        )
        if grid is None:
            grid = linear_beat_grid(
                eff_x0, eff_x1, eff_bar_beats, grid_per_beat
            )
        else:
            calibrated_grids.append((grid, space))
        cluster_tol = max(1.0, 0.78 * float(grid.step_px), 0.45 * space)
        ordered = sorted(bar_cands, key=lambda c: c["raw_cx"])
        clusters: list[list[dict[str, Any]]] = []
        for cand in ordered:
            if clusters and cand["raw_cx"] - clusters[-1][-1]["raw_cx"] <= cluster_tol:
                clusters[-1].append(cand)
            else:
                clusters.append([cand])
        beam_overrides = (
            {}
            if (pickup_active and printed_bar == pickup_bar_index)
            else _beam_triplet_override(
                clusters,
                working_dets=working_dets,
                system=system,
                bar=bar,
                staff=bar_cands[0]["staff"],
                space=space,
                eff_bar_beats=eff_bar_beats,
                grid=grid,
            )
        )
        if beam_overrides:
            beam_override_bars.append(printed_bar)
        pickup_bar_mode = bool(
            pickup_active and printed_bar == pickup_bar_index
        )
        pickup_offsets: list[float] = []
        if pickup_bar_mode and clusters:
            centers = [
                float(np.mean([c["raw_cx"] for c in cluster]))
                for cluster in clusters
            ]
            n_clusters = len(centers)
            step = 1.0 / float(grid_per_beat)
            if n_clusters == 1:
                pickup_offsets = [0.0]
            else:
                gaps = [
                    centers[idx + 1] - centers[idx]
                    for idx in range(n_clusters - 1)
                ]
                mean_gap = float(np.mean(gaps)) if gaps else 0.0
                evenly_spaced = bool(
                    mean_gap > 0.0
                    and all(
                        gap > 0.0 and abs(gap - mean_gap) <= 0.18 * mean_gap
                        for gap in gaps
                    )
                )
                if evenly_spaced:
                    # Even pickup figures divide the pickup duration evenly;
                    # e.g. three notes in a 1-beat pickup become triplet
                    # eighths at 0, 1/3, 2/3, while 2 notes in 1 beat become
                    # two eighths at 0 and 1/2.
                    raw_offsets = [
                        float(idx) * eff_bar_beats / float(n_clusters)
                        for idx in range(n_clusters)
                    ]
                else:
                    span = max(1.0, float(bar.x1) - float(eff_x0))
                    raw_offsets = [
                        ((cx - float(eff_x0)) / span) * float(eff_bar_beats)
                        for cx in centers
                    ]
                    raw_offsets[0] = 0.0
                snapped = []
                for raw in raw_offsets:
                    offset = round(raw / step) * step
                    offset = max(0.0, min(float(eff_bar_beats) - step, offset))
                    if snapped and offset <= snapped[-1] + 1e-9:
                        offset = min(
                            float(eff_bar_beats) - step, snapped[-1] + step
                        )
                    snapped.append(round(offset, 9))
                pickup_offsets = snapped
        for cluster_index, cluster in enumerate(clusters):
            center = float(np.mean([c["raw_cx"] for c in cluster]))
            if cluster_index in beam_overrides:
                beat_offset = float(beam_overrides[cluster_index])
            elif pickup_bar_mode and cluster_index < len(pickup_offsets):
                beat_offset = float(pickup_offsets[cluster_index])
            elif len(cluster) == 1:
                beat_offset = grid.snapped_beat_offset(cluster[0]["raw_cx"])
            else:
                # Chord noteheads can be horizontally offset by a few pixels.
                # Pick the grid slot supported by the greatest confidence
                # mass, breaking ties toward the mean cluster position.
                weights: dict[float, float] = {}
                for cand in cluster:
                    beat = grid.snapped_beat_offset(cand["raw_cx"])
                    weights[beat] = weights.get(beat, 0.0) + max(
                        0.0, float(cand["detection"].confidence)
                    )
                if not weights:
                    beat_offset = grid.snapped_beat_offset(center)
                else:
                    best_weight = max(weights.values())
                    tied = [
                        beat for beat, weight in weights.items()
                        if abs(weight - best_weight) <= 1e-9
                    ]
                    beat_offset = min(
                        tied, key=lambda beat: abs(beat - grid.snapped_beat_offset(center))
                    )
            for cand in cluster:
                cand["beat_offset"] = beat_offset
    assignments = [
        {
            "detection": cand["detection"],
            "system_index": cand["system"].index,
            "bar_index": cand["bar"].bar_index,
            "beat_offset": float(cand["beat_offset"]),
            "staff_position": round(float(cand["staff_position"]), 3),
            "group": cand["voice"].group,
            "pad": cand["voice"].pad,
            "midi_note": cand["voice"].midi_note,
        }
        for cand in candidates
    ]

    # Optional ghost heuristic for small normal noteheads.
    if ghost_area_ratio is not None and candidates:
        normal_candidates = [
            c
            for c in candidates
            if c["detection"].class_name.startswith("notehead_normal")
        ]
        if normal_candidates:
            areas = np.array(
                [c["width"] * c["height"] for c in normal_candidates],
                dtype=np.float64,
            )
            median_area = float(np.median(areas))
            if median_area > 0:
                for c in normal_candidates:
                    area = c["width"] * c["height"]
                    if area < float(ghost_area_ratio) * median_area:
                        c["ghost"] = True

    # Mark events nearest to accent symbols.  Accent detections are noisy on
    # real pages (digits, dynamics, or fragments of X/circle noteheads can
    # fire as ``accent``); reject candidates that overlap another non-accent
    # detection (notehead/stem/beam/repeat etc.) and otherwise match the
    # nearest onset-like candidate conservatively.
    accent_summary: dict[str, int] = {
        "detections": 0,
        "matched_onsets": 0,
        "rejected_overlap": 0,
    }
    if accent_matching and candidates:
        accent_dets = [
            d for d in working_dets if d["detection"].class_name == "accent"
        ]
        accent_summary["detections"] = len(accent_dets)
        other_dets = [
            d
            for d in working_dets
            if d["detection"].class_name != "accent"
        ]
        matched_keys: set[tuple[int, int]] = set()
        for accent in accent_dets:
            ax1, ay1, ax2, ay2 = accent["box"]
            accent_area = max(1.0, float(accent["width"]) * float(accent["height"]))
            overlaps_other = False
            for other in other_dets:
                ox1, oy1, ox2, oy2 = other["box"]
                inter = max(0.0, min(ax2, ox2) - max(ax1, ox1)) * max(
                    0.0, min(ay2, oy2) - max(ay1, oy1)
                )
                if inter / accent_area >= 0.12:
                    overlaps_other = True
                    break
            if overlaps_other:
                accent_summary["rejected_overlap"] += 1
                continue
            best_cand = None
            best_score = float("inf")
            for cand in candidates:
                system = cand["system"]
                space = max(1.0, system.space)
                dx = abs(accent["cx"] - cand["cx"])
                dy = accent["cy"] - cand["cy"]
                # Accents sit above/near a notehead within a few staff spaces.
                if dx > 1.5 * space or abs(dy) > 3.5 * space:
                    continue
                score = dx + 0.35 * abs(dy)
                if score < best_score:
                    best_score = score
                    best_cand = cand
            if best_cand is not None:
                best_cand["accent"] = True
                matched_keys.add(
                    (
                        int(best_cand["bar"].bar_index),
                        int(round(float(best_cand["beat_offset"]) * grid_per_beat)),
                    )
                )
        accent_summary["matched_onsets"] = len(matched_keys)

    # Sort and deduplicate simultaneous identical voices.
    candidates.sort(
        key=lambda c: (
            c["bar"].bar_index,
            float(c["beat_offset"]),
            c["voice"].group,
            c["voice"].pad,
            -float(c["detection"].confidence),
        )
    )
    deduped: list[dict[str, Any]] = []
    seen_event_keys: dict[tuple[int, float, str, str], int] = {}
    duplicate_count = 0
    for cand in candidates:
        key = (
            cand["bar"].bar_index,
            round(float(cand["beat_offset"]), 5),
            cand["voice"].group,
            cand["voice"].pad,
        )
        if key in seen_event_keys:
            duplicate_count += 1
            existing = deduped[seen_event_keys[key]]
            # Preserve accent/ghost flags if the duplicate had them.
            existing["accent"] = bool(existing["accent"] or cand["accent"])
            existing["ghost"] = bool(existing["ghost"] or cand["ghost"])
            continue
        seen_event_keys[key] = len(deduped)
        deduped.append(cand)

    step = 1.0 / float(grid_per_beat)
    triplet_step = 1.0 / 3.0
    triplet_tolerance = max(0.01, min(0.04, 0.5 * step))
    triplet_step_units = float(grid_per_beat) / 3.0

    candidates_by_bar: dict[int, list[dict[str, Any]]] = {}
    for cand in deduped:
        candidates_by_bar.setdefault(int(cand["bar"].bar_index), []).append(cand)

    # Infer per-bar durations and triplet groups on the quantized grid.  Work
    # in integer grid units so repeated interval lengths produce identical
    # float durations (no 0.083333 vs 0.083334 rounding splits).
    rhythm_by_bar: dict[int, dict[str, Any]] = {}
    next_triplet_group_id = 0
    for bar_index in sorted(candidates_by_bar):
        bar_cands = candidates_by_bar[bar_index]
        eff_bar_beats = _effective_beats_for(int(bar_index))
        units_set = {
            int(round(float(c["beat_offset"]) * grid_per_beat))
            for c in bar_cands
        }
        units = sorted(units_set)
        triplet_map: dict[int, tuple[int, str]] = {}
        idx = 0
        while idx + 2 < len(units):
            u0, u1, u2 = units[idx], units[idx + 1], units[idx + 2]
            d1 = float(u1 - u0)
            d2 = float(u2 - u1)
            if (
                abs(d1 - triplet_step_units) <= triplet_tolerance * grid_per_beat
                and abs(d2 - triplet_step_units)
                <= triplet_tolerance * grid_per_beat
            ):
                group_id = next_triplet_group_id
                next_triplet_group_id += 1
                triplet_map[u0] = (group_id, "start")
                triplet_map[u1] = (group_id, "middle")
                triplet_map[u2] = (group_id, "stop")
                idx += 3
            else:
                idx += 1

        duration_by_units: dict[int, float] = {}
        for idx, unit in enumerate(units):
            offset = float(unit) / float(grid_per_beat)
            if unit in triplet_map:
                duration = triplet_step
            elif event_duration_beats is not None:
                duration = float(event_duration_beats)
            else:
                if idx + 1 < len(units):
                    delta_units = units[idx + 1] - unit
                    duration = float(delta_units) / float(grid_per_beat)
                else:
                    duration = float(eff_bar_beats) - offset
            if not math.isfinite(duration) or duration <= 0.0:
                duration = step
            max_duration = max(step, float(eff_bar_beats) - offset)
            duration = max(step, min(duration, max_duration))
            duration_by_units[unit] = round(float(duration), 9)

        rhythm_by_bar[bar_index] = {
            "units": units,
            "triplets": triplet_map,
            "durations": duration_by_units,
            "triplet_count": len({v[0] for v in triplet_map.values()}),
        }
        next_triplet_group_id = _normalize_rhythm_notation(
            rhythm_by_bar[bar_index], grid_per_beat, next_triplet_group_id
        )

    events: list[ChartEvent] = []
    event_records: list[dict[str, Any]] = []
    score_events: list[ScoreEvent] = []
    seen_onsets: set[tuple[int, int]] = set()
    for bar_index in sorted(candidates_by_bar):
        rhythm = rhythm_by_bar[bar_index]
        for cand in candidates_by_bar[bar_index]:
            spec: VoiceSpec = cand["voice"]
            bar: Bar = cand["bar"]
            final_bar = _final_bar_for(int(bar.bar_index))
            unit_key = int(round(float(cand["beat_offset"]) * grid_per_beat))
            duration = float(rhythm["durations"][unit_key])
            triplet = rhythm.get("tuplets", rhythm["triplets"]).get(unit_key)
            tuplet_info: TupletInfo | None = None
            if triplet is not None:
                group_id, position = triplet
                tuplet_info = TupletInfo(
                    actual_notes=3,
                    normal_notes=2,
                    position=position,
                    group_id=group_id,
                )
            onset_key = (int(final_bar), unit_key)
            is_chord = onset_key in seen_onsets
            seen_onsets.add(onset_key)
            notehead = _detection_notehead(cand["detection"].class_name)
            notated_type, dots = notation.describe_notated_duration(
                duration, tuplet_info
            )

            # Keep durations within bar bounds; chart only checks beat_offset.
            event = ChartEvent(
                bar=int(final_bar),
                beat_offset=float(cand["beat_offset"]),
                target_group=spec.group,
                target_pad=spec.pad,
                sticking=spec.sticking,
                accent=bool(cand["accent"]),
                ghost=bool(cand["ghost"]),
                midi_note=int(spec.midi_note),
                velocity=None,
                duration_beats=duration,
            )
            events.append(event)
            record: dict[str, Any] = {
                "bar": int(final_bar),
                "printed_bar": int(bar.bar_index),
                "beat_offset": float(cand["beat_offset"]),
                "group": spec.group,
                "pad": spec.pad,
                "midi_note": int(spec.midi_note),
                "sticking": spec.sticking,
                "accent": bool(cand["accent"]),
                "ghost": bool(cand["ghost"]),
                "class_name": cand["detection"].class_name,
                "confidence": round(float(cand["detection"].confidence), 6),
                "staff_position": round(float(cand["staff_position"]), 3),
                "system_index": int(cand["system"].index),
                "box": [round(float(v), 2) for v in cand["box"]],
                "duration_beats": round(duration, 6),
                "voice": 1,
                "chord": bool(is_chord),
                "notehead": notation.resolve_notehead(spec.group, notehead),
                "note_type": notated_type,
                "dots": int(dots),
                "tuplet_group": (
                    None if tuplet_info is None else int(tuplet_info.group_id or 0)
                ),
                "tuplet_position": (
                    None if tuplet_info is None else tuplet_info.position
                ),
                "tuplet_actual_notes": (
                    None if tuplet_info is None else int(tuplet_info.actual_notes)
                ),
                "tuplet_normal_notes": (
                    None if tuplet_info is None else int(tuplet_info.normal_notes)
                ),
            }
            event_records.append(record)
            score_events.append(
                ScoreEvent(
                    bar=int(final_bar),
                    beat_offset=float(cand["beat_offset"]),
                    duration_beats=duration,
                    target_group=spec.group,
                    target_pad=spec.pad,
                    midi_note=int(spec.midi_note),
                    sticking=spec.sticking,
                    accent=bool(cand["accent"]),
                    ghost=bool(cand["ghost"]),
                    notehead=notehead,
                    voice=1,
                    chord=bool(is_chord),
                    tuplet=tuplet_info,
                )
            )

    printed_repeat_bars_count = max(1, len(layout.bars))
    detected_repeats_printed, repeat_diagnostics, repeat_warnings = (
        _repeat_markers_from_detections(
            layout,
            working_dets,
            printed_repeat_bars_count,
            classify_directions=bool(classify_repeat_directions),
        )
    )
    warnings.extend(repeat_warnings)
    scanned_repeat_marks: list[RepeatMark] = []
    scanned_repeat_records: list[dict[str, Any]] = []
    if detect_repeat_signs:
        scanned_signs = repeat_geometry.detect_repeat_signs(layout)
        scanned_repeat_records = [sign.to_dict() for sign in scanned_signs]
        for sign in scanned_signs:
            if 0 <= int(sign.bar_index) < printed_repeat_bars_count:
                if sign.direction in {"forward", "both"}:
                    scanned_repeat_marks.append(
                        RepeatMark(int(sign.bar_index), "forward", None)
                    )
                if sign.direction in {"backward", "both"}:
                    scanned_repeat_marks.append(
                        RepeatMark(int(sign.bar_index), "backward", None)
                    )
    printed_repeat_marks = list(detected_repeats_printed) + scanned_repeat_marks
    detected_repeats = [
        RepeatMark(
            _final_bar_for(int(mark.bar)),
            mark.direction,
            mark.times,
        )
        for mark in printed_repeat_marks
        if 0 <= _final_bar_for(int(mark.bar)) < bars_count
    ]
    explicit_repeats = _normalize_repeat_markers(repeat_markers, bars_count)
    repeat_map: dict[tuple[int, str], RepeatMark] = {}
    for mark in list(detected_repeats) + list(explicit_repeats):
        if not 0 <= int(mark.bar) < bars_count:
            raise ValueError(
                f"repeat marker bar {mark.bar} out of range 0..{bars_count - 1}"
            )
        repeat_map[(mark.bar, mark.direction)] = mark
    repeats = tuple(repeat_map[key] for key in sorted(repeat_map))

    duration_counts: Counter[str] = Counter()
    note_type_counts: Counter[str] = Counter()
    events_per_bar = {bar: 0 for bar in range(bars_count)}
    triplet_ids: set[int] = set()
    triplet_event_count = 0
    for record in event_records:
        dur = float(record["duration_beats"])
        duration_key = f"{dur:.6f}".rstrip("0").rstrip(".") or "0"
        duration_counts[duration_key] += 1
        note_type = record.get("note_type") or "unknown"
        if record.get("tuplet_group") is not None:
            note_type_counts[f"{note_type} (tuplet)"] += 1
            triplet_ids.add(int(record["tuplet_group"]))
            triplet_event_count += 1
        else:
            note_type_counts[str(note_type)] += 1
        if 0 <= int(record["bar"]) < bars_count:
            events_per_bar[int(record["bar"])] += 1
    rest_detections = Counter(
        det.class_name
        for det in detections
        if det.class_name.startswith("rest_")
    )
    empty_bars = [b for b in range(bars_count) if events_per_bar[b] == 0]
    score_pickup_beats = float(pickup_candidate.beats) if pickup_active else 0.0
    pickup_final_bar = (
        printed_to_final.get(int(pickup_bar_index))
        if pickup_active and pickup_bar_index is not None
        else None
    )
    score_rests: list[ScoreRest] = []
    for final_bar in empty_bars:
        limit_beats = (
            score_pickup_beats
            if pickup_active and pickup_final_bar == final_bar
            else float(bar_beats)
        )
        score_rests.append(
            ScoreRest(
                bar=int(final_bar),
                beat_offset=0.0,
                duration_beats=float(limit_beats),
                voice=1,
                whole_measure=True,
            )
        )
    multi_rest_summary: list[dict[str, Any]] = []
    for printed_bar in sorted(multi_rest_final_bars):
        final_bars = multi_rest_final_bars[printed_bar]
        detection = multi_rest_detections.get(printed_bar)
        multi_rest_summary.append(
            {
                "printed_bar": int(printed_bar),
                "count": int(len(final_bars)),
                "final_bars": [int(b) for b in final_bars],
                "confidence": (
                    round(float(detection.confidence), 4)
                    if detection is not None
                    else None
                ),
                "source": detection.source if detection is not None else "ocr",
                "symbol_verified": (
                    bool(detection.symbol_verified)
                    if detection is not None
                    else False
                ),
            }
        )
    pickup_has_tuplet = bool(
        pickup_active
        and pickup_final_bar is not None
        and any(
            int(record["bar"]) == int(pickup_final_bar)
            and record.get("tuplet_group") is not None
            for record in event_records
        )
    )
    pickup_summary: dict[str, Any] = {
        "detected": bool(pickup_active),
        "printed_bar": pickup_bar_index if pickup_active else None,
        "final_bar": pickup_final_bar if pickup_active else None,
        "beats": round(score_pickup_beats, 6),
        "width": round(float(pickup_candidate.width), 2),
        "reference_width": round(float(pickup_candidate.reference_width), 2),
        "width_ratio": round(float(pickup_candidate.width_ratio), 4),
        "onset_columns": int(pickup_onset_columns),
        "triplet": pickup_has_tuplet,
        "implicit_measure": bool(pickup_active),
        "reason": pickup_reason if not pickup_active else pickup_candidate.reason,
    }
    rhythm_summary: dict[str, Any] = {
        "grid_per_beat": int(grid_per_beat),
        "bar_beats": float(bar_beats),
        "voice_count": 1,
        "duration_distribution": {
            key: int(duration_counts[key])
            for key in sorted(duration_counts, key=lambda item: float(item))
        },
        "note_type_distribution": {
            key: int(note_type_counts[key]) for key in sorted(note_type_counts)
        },
        "triplet_groups": len(triplet_ids),
        "triplet_events": int(triplet_event_count),
        "events_per_bar": {
            str(bar): int(events_per_bar[bar]) for bar in range(bars_count)
        },
        "empty_bars": [int(bar) for bar in empty_bars],
        "empty_bar_count": len(empty_bars),
        "full_bar_rest_bars": [int(bar) for bar in empty_bars],
        "printed_bars": len(printed_bar_indices),
        "expanded_bars": int(bars_count),
        "printed_empty_bars": [int(b) for b in printed_empty_bars],
        "printed_to_final_bar": {
            str(int(k)): int(v) for k, v in sorted(printed_to_final.items())
        },
        "multi_rest_bars": multi_rest_summary,
        "multi_rest_detections": [
            multi_rest_detections[key].to_dict()
            for key in sorted(multi_rest_detections)
        ],
        "pickup": pickup_summary,
        "rest_detections": {
            key: int(value) for key, value in sorted(rest_detections.items())
        },
        "repeat_markers": [mark.to_dict() for mark in repeats],
        "repeat_forward_bars": [
            int(mark.bar) for mark in repeats if mark.direction == "forward"
        ],
        "repeat_backward_bars": [
            int(mark.bar) for mark in repeats if mark.direction == "backward"
        ],
        "repeat_marker_count": len(repeats),
        "repeat_classifications": repeat_diagnostics,
        "repeat_boundary_scan": scanned_repeat_records,
        "accent_matching": accent_summary,
        "events_per_bar_min": min(events_per_bar.values()) if events_per_bar else 0,
        "events_per_bar_max": max(events_per_bar.values()) if events_per_bar else 0,
        "beam_triplet_override_bars": [int(b) for b in beam_override_bars],
        "grid_calibration": {
            "event_bars": len(candidates_by_bar),
            "calibrated_bars": len(calibrated_grids),
            "median_scale": (
                round(float(np.median([g.scale for g, _ in calibrated_grids])), 4)
                if calibrated_grids
                else None
            ),
            "median_left_padding_spaces": (
                round(
                    float(
                        np.median(
                            [g.left_pad_px / space for g, space in calibrated_grids]
                        )
                    ),
                    3,
                )
                if calibrated_grids
                else None
            ),
        },
    }

    chart_name = (name or "").strip() or "Scanned drum page"
    chart = Chart(
        name=chart_name,
        description="Assembled from printed drum-notation OMR detections",
        time_sig_num=num,
        time_sig_den=den,
        bars=bars_count,
        subdivisions_per_beat=int(grid_per_beat),
        events=tuple(events),
        tempo_bpm=None,
        book=str(book or ""),
        page=page,
        source="omr",
        source_path=str(source_path) if source_path else None,
        tags=("omr", "scanned"),
        notes=(
            f"systems={len(layout.systems)} printed_bars={len(printed_bar_indices)} "
            f"measures={bars_count} events={len(events)} "
            f"multi_rest_bars={len(multi_rest_summary)} "
            f"pickup={pickup_active} triplets={len(triplet_ids)} "
            f"repeats={len(repeats)}"
        ),
    )

    score = Score(
        name=chart_name,
        description="Assembled from printed drum-notation OMR detections",
        time_sig_num=num,
        time_sig_den=den,
        bars=bars_count,
        pickup_beats=float(score_pickup_beats),
        subdivisions_per_beat=int(grid_per_beat),
        events=tuple(score_events),
        rests=tuple(score_rests),
        repeats=repeats,
        tempo_bpm=None,
        book=str(book or ""),
        page=page,
        source_path=str(source_path) if source_path else None,
        tags=("omr", "scanned"),
        notes=(
            f"grid={grid_per_beat} events={len(events)} "
            f"printed_bars={len(printed_bar_indices)} measures={bars_count} "
            f"pickup_beats={score_pickup_beats:g} "
            f"multi_rest_bars={len(multi_rest_summary)} "
            f"triplets={len(triplet_ids)} full_bar_rests={len(empty_bars)} "
            f"repeats={len(repeats)}"
        ),
    )

    counts = {
        "detections": len(detections),
        "notehead_detections": len(candidates),
        "events": len(events),
        "duplicate_events_removed": duplicate_count,
        "systems": len(layout.systems),
        "bars": bars_count,
        "printed_bars": len(printed_bar_indices),
        "expanded_bars": int(bars_count),
        "multi_rest_bars": int(len(multi_rest_summary)),
        "pickup_bars": int(1 if pickup_active else 0),
        "triplet_groups": int(len(triplet_ids)),
        "triplet_events": int(triplet_event_count),
        "empty_bars": int(len(empty_bars)),
        "full_bar_rests": int(len(score_rests)),
        "repeat_markers": int(len(repeats)),
    }
    if duplicate_count:
        warnings.append(
            f"deduplicated {duplicate_count} simultaneous duplicate voice event(s)"
        )
    if rejected_spurious:
        warnings.append(
            f"filtered {rejected_spurious} spurious notehead detection(s) "
            "(out-of-staff or implausible size)"
        )
    return AssemblyResult(
        chart=chart,
        events=tuple(events),
        event_records=tuple(event_records),
        counts=counts,
        warnings=tuple(warnings),
        detection_assignments=tuple(assignments),
        score=score,
        rhythm_summary=rhythm_summary,
        repeat_markers=repeats,
    )


def score_from_chart(chart: Chart) -> Score:
    """Convert a DrumsCLIFramework :class:`Chart` into a rich :class:`Score`."""

    chart.validate()
    bar_beats = notation.beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    step = 1.0 / float(chart.subdivisions_per_beat)
    sorted_events = sorted(
        chart.events,
        key=lambda event: (
            int(event.bar),
            float(event.beat_offset),
            int(event.midi_note),
            event.target_group,
            event.target_pad,
        ),
    )
    events: list[ScoreEvent] = []
    seen_onsets: set[tuple[int, float]] = set()
    for event in sorted_events:
        offset = round(float(event.beat_offset), 6)
        offset = max(0.0, min(bar_beats - step, offset))
        duration = float(event.duration_beats)
        if not math.isfinite(duration) or duration <= 0.0:
            duration = step
        duration = max(step, min(duration, bar_beats - offset))
        key = (int(event.bar), offset)
        is_chord = key in seen_onsets
        seen_onsets.add(key)
        events.append(
            ScoreEvent(
                bar=int(event.bar),
                beat_offset=offset,
                duration_beats=round(float(duration), 6),
                target_group=event.target_group,
                target_pad=event.target_pad,
                midi_note=int(event.midi_note),
                sticking=event.sticking,
                accent=bool(event.accent),
                ghost=bool(event.ghost),
                notehead=None,
                voice=1,
                chord=bool(is_chord),
                tuplet=None,
            )
        )
    return Score(
        name=chart.name or "Drum score",
        description=chart.description,
        time_sig_num=int(chart.time_sig_num),
        time_sig_den=int(chart.time_sig_den),
        bars=int(chart.bars),
        subdivisions_per_beat=int(chart.subdivisions_per_beat),
        events=tuple(events),
        rests=(),
        repeats=(),
        tempo_bpm=chart.tempo_bpm,
        book=chart.book,
        page=chart.page,
        source_path=chart.source_path,
        tags=chart.tags,
        notes=chart.notes,
    )


def render_musicxml(
    chart: Chart | Score,
    *,
    profile_name: str = "roland_default",
) -> str:
    """Emit rich MusicXML 4.0 for a :class:`Chart` or :class:`Score`."""

    del profile_name
    if isinstance(chart, Score):
        score = chart
    elif isinstance(chart, Chart):
        score = score_from_chart(chart)
    else:
        raise TypeError(
            f"render_musicxml expects Chart or Score, got {type(chart).__name__}"
        )
    return notation.emit_musicxml(score)


__all__ = [
    "AssemblyResult",
    "BeatGrid",
    "DEFAULT_VOICE_MAP",
    "NOTEHEAD_CLASSES",
    "RepeatMark",
    "SINGLE_LINE_VOICE_MAP",
    "Score",
    "ScoreEvent",
    "ScoreRest",
    "TupletInfo",
    "VoiceSpec",
    "assemble_page",
    "fit_beat_grid",
    "linear_beat_grid",
    "load_kit_profile",
    "load_voice_map_file",
    "map_notehead",
    "quantize_beat_offset",
    "render_musicxml",
    "score_from_chart",
    "staff_position_for_point",
    "validate_voice_map",
]
