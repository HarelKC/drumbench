"""Rich drum score/notation model and standalone MusicXML 4.0 emitter.

This module is intentionally independent from the drill-engine chart model and
from the optional MIDI dependencies of DrumsCLIFramework.  It represents the
extra notation information that a scanned drum page can carry beyond a plain
list of hits:

* explicit durations (note type/dots derived where possible),
* tuplets (``<time-modification>`` + ``<notations><tuplet .../>``),
* explicit rests / full-bar rests for empty measures,
* forward/backward repeat barlines,
* notehead shapes (``x`` for cymbals/hats), ghost parentheses, accents and
  sticking lyrics,
* multiple voices and chords for simultaneous drum hits.

The emitter writes a valid ``score-partwise`` MusicXML 4.0 document and the
framework's parser can read it back (rests are skipped, chords share onsets,
durations are read from ``<duration>/<divisions>``).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

_XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8"?>'
_VALID_STICKING = frozenset({"R", "L", "F"})
_VALID_TUPLET_POSITIONS = frozenset({"start", "middle", "stop", "start-stop"})
_VALID_REPEAT_DIRECTIONS = frozenset({"forward", "backward"})
_ACCENT_TAGS = frozenset({"accent", "strong-accent", "marcato"})

#: Standard note types keyed by duration in quarter-note beats (no dots).
NOTE_TYPES: tuple[tuple[float, str], ...] = (
    (4.0, "whole"),
    (2.0, "half"),
    (1.0, "quarter"),
    (0.5, "eighth"),
    (0.25, "16th"),
    (0.125, "32nd"),
    (0.0625, "64th"),
)
_DOT_MULTIPLIERS: tuple[tuple[int, float], ...] = ((0, 1.0), (1, 1.5), (2, 1.75))


def beats_per_bar(time_sig_num: int, time_sig_den: int) -> float:
    """Quarter-note beats in one bar (shared musical rule with the framework)."""

    if int(time_sig_num) <= 0 or int(time_sig_den) <= 0:
        raise ValueError("time signature values must be positive")
    return float(time_sig_num) * (4.0 / float(time_sig_den))


def _finite_number(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class TupletInfo:
    """Tuplet ratio and grouping metadata attached to a note/rest."""

    actual_notes: int = 3
    normal_notes: int = 2
    position: str = "middle"
    group_id: int | None = None

    def __post_init__(self) -> None:
        _require_int("tuplet actual_notes", self.actual_notes, minimum=1)
        _require_int("tuplet normal_notes", self.normal_notes, minimum=1)
        pos = str(self.position).strip().lower()
        if pos not in _VALID_TUPLET_POSITIONS:
            raise ValueError(
                f"tuplet position must be one of {sorted(_VALID_TUPLET_POSITIONS)}, "
                f"got {self.position!r}"
            )
        object.__setattr__(self, "position", pos)
        if self.group_id is not None:
            _require_int("tuplet group_id", self.group_id, minimum=0)

    @property
    def has_start(self) -> bool:
        return "start" in self.position

    @property
    def has_stop(self) -> bool:
        return "stop" in self.position

    @property
    def scale(self) -> float:
        """Ratio ``notated duration -> actual duration``."""

        return float(self.normal_notes) / float(self.actual_notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actual_notes": int(self.actual_notes),
            "normal_notes": int(self.normal_notes),
            "position": self.position,
            "group_id": None if self.group_id is None else int(self.group_id),
        }


@dataclass(frozen=True)
class ScoreEvent:
    """One drum hit in a rich score (bar/beat anchored)."""

    bar: int
    beat_offset: float
    duration_beats: float
    target_group: str
    target_pad: str
    midi_note: int
    sticking: str = "R"
    accent: bool = False
    ghost: bool = False
    notehead: str | None = None
    voice: int = 1
    chord: bool = False
    tuplet: TupletInfo | None = None

    def __post_init__(self) -> None:
        _require_int("event bar", self.bar, minimum=0)
        offset = _finite_number("event beat_offset", self.beat_offset)
        if offset < 0.0:
            raise ValueError(f"event beat_offset must be >= 0, got {self.beat_offset!r}")
        duration = _finite_number("event duration_beats", self.duration_beats)
        if duration <= 0.0:
            raise ValueError(
                f"event duration_beats must be > 0, got {self.duration_beats!r}"
            )
        if not isinstance(self.target_group, str) or not self.target_group.strip():
            raise ValueError("event target_group must be a non-empty string")
        if not isinstance(self.target_pad, str) or not self.target_pad.strip():
            raise ValueError("event target_pad must be a non-empty string")
        _require_int("event midi_note", self.midi_note, minimum=0)
        if int(self.midi_note) > 127:
            raise ValueError(f"event midi_note must be <= 127, got {self.midi_note!r}")
        sticking = str(self.sticking or "R").strip().upper()
        if sticking not in _VALID_STICKING:
            raise ValueError(
                f"event sticking must be one of 'R', 'L' or 'F', got {self.sticking!r}"
            )
        object.__setattr__(self, "sticking", sticking)
        _require_int("event voice", self.voice, minimum=1)
        if self.notehead is not None and not isinstance(self.notehead, str):
            raise ValueError("event notehead must be a string or None")
        if self.tuplet is not None and not isinstance(self.tuplet, TupletInfo):
            raise ValueError("event tuplet must be TupletInfo or None")

    def to_dict(self) -> dict[str, Any]:
        type_name, dots = describe_notated_duration(
            float(self.duration_beats), self.tuplet
        )
        payload: dict[str, Any] = {
            "bar": int(self.bar),
            "beat_offset": round(float(self.beat_offset), 6),
            "duration_beats": round(float(self.duration_beats), 6),
            "target_group": self.target_group,
            "target_pad": self.target_pad,
            "midi_note": int(self.midi_note),
            "sticking": self.sticking,
            "accent": bool(self.accent),
            "ghost": bool(self.ghost),
            "notehead": resolve_notehead(self.target_group, self.notehead),
            "voice": int(self.voice),
            "chord": bool(self.chord),
            "note_type": type_name,
            "dots": int(dots),
            "tuplet": None if self.tuplet is None else self.tuplet.to_dict(),
        }
        return payload


@dataclass(frozen=True)
class ScoreRest:
    """Explicit rest in a rich score.

    ``whole_measure=True`` (with a zero beat offset and full-bar duration)
    emits a MusicXML measure rest (``<rest measure="yes"/>``).
    """

    bar: int
    beat_offset: float
    duration_beats: float
    voice: int = 1
    whole_measure: bool = False

    def __post_init__(self) -> None:
        _require_int("rest bar", self.bar, minimum=0)
        offset = _finite_number("rest beat_offset", self.beat_offset)
        if offset < 0.0:
            raise ValueError(f"rest beat_offset must be >= 0, got {self.beat_offset!r}")
        duration = _finite_number("rest duration_beats", self.duration_beats)
        if duration <= 0.0:
            raise ValueError(
                f"rest duration_beats must be > 0, got {self.duration_beats!r}"
            )
        _require_int("rest voice", self.voice, minimum=1)

    def to_dict(self) -> dict[str, Any]:
        type_name, dots = describe_notated_duration(float(self.duration_beats), None)
        return {
            "bar": int(self.bar),
            "beat_offset": round(float(self.beat_offset), 6),
            "duration_beats": round(float(self.duration_beats), 6),
            "voice": int(self.voice),
            "whole_measure": bool(self.whole_measure),
            "note_type": type_name,
            "dots": int(dots),
        }


@dataclass(frozen=True)
class RepeatMark:
    """Bar-level repeat marker.

    A ``forward`` mark is written as a left barline on its bar (the repeated
    section starts there); a ``backward`` mark is written as a right barline
    on its bar (the repeated section ends there).
    """

    bar: int
    direction: str
    times: int | None = None

    def __post_init__(self) -> None:
        _require_int("repeat bar", self.bar, minimum=0)
        direction = str(self.direction).strip().lower()
        if direction not in _VALID_REPEAT_DIRECTIONS:
            raise ValueError(
                "repeat direction must be 'forward' or 'backward', "
                f"got {self.direction!r}"
            )
        object.__setattr__(self, "direction", direction)
        if self.times is not None:
            _require_int("repeat times", self.times, minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar": int(self.bar),
            "direction": self.direction,
            "times": None if self.times is None else int(self.times),
        }


@dataclass(frozen=True)
class Score:
    """Rich drum score: metadata, events/rests and repeat markers."""

    name: str = "Drum score"
    description: str = ""
    time_sig_num: int = 4
    time_sig_den: int = 4
    bars: int = 1
    pickup_beats: float = 0.0
    subdivisions_per_beat: int = 12
    events: tuple[ScoreEvent, ...] = ()
    rests: tuple[ScoreRest, ...] = ()
    repeats: tuple[RepeatMark, ...] = ()
    tempo_bpm: float | None = None
    book: str = ""
    page: int | None = None
    source_path: str | None = None
    tags: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValueError(f"score name must be a string, got {self.name!r}")
        _require_int("score time_sig_num", self.time_sig_num, minimum=1)
        _require_int("score time_sig_den", self.time_sig_den, minimum=1)
        _require_int("score bars", self.bars, minimum=1)
        pickup = _finite_number("score pickup_beats", self.pickup_beats)
        if pickup < 0.0:
            raise ValueError(
                f"score pickup_beats must be >= 0, got {self.pickup_beats!r}"
            )
        if pickup > 0.0 and pickup > beats_per_bar(self.time_sig_num, self.time_sig_den) + 1e-6:
            raise ValueError(
                f"score pickup_beats {pickup} exceeds bar length "
                f"{beats_per_bar(self.time_sig_num, self.time_sig_den)}"
            )
        object.__setattr__(self, "pickup_beats", float(pickup))
        _require_int(
            "score subdivisions_per_beat", self.subdivisions_per_beat, minimum=1
        )
        for field_name in ("events", "rests", "repeats", "tags"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                    object.__setattr__(self, field_name, tuple(value))
                else:
                    raise ValueError(
                        f"score {field_name} must be a sequence, got "
                        f"{type(value).__name__}"
                    )
        if self.page is not None:
            _require_int("score page", self.page, minimum=0)
        if self.tempo_bpm is not None:
            tempo = _finite_number("score tempo_bpm", self.tempo_bpm)
            if tempo <= 0:
                raise ValueError(
                    f"score tempo_bpm must be > 0, got {self.tempo_bpm!r}"
                )
        self.validate()

    @property
    def bar_beats(self) -> float:
        return beats_per_bar(self.time_sig_num, self.time_sig_den)

    def validate(self) -> None:
        bar_beats = self.bar_beats

        def _bar_limit(bar_index: int) -> float:
            if int(bar_index) == 0 and float(self.pickup_beats) > 0.0:
                return float(self.pickup_beats)
            return bar_beats

        for index, event in enumerate(self.events):
            if not isinstance(event, ScoreEvent):
                raise ValueError(
                    f"score event {index} must be ScoreEvent, "
                    f"got {type(event).__name__}"
                )
            if not 0 <= event.bar < self.bars:
                raise ValueError(
                    f"score event {index} bar {event.bar} out of range "
                    f"0..{self.bars - 1}"
                )
            limit = _bar_limit(int(event.bar))
            if float(event.beat_offset) >= limit - 1e-9:
                raise ValueError(
                    f"score event {index} beat_offset {event.beat_offset} "
                    f"is outside bar ({limit} beats)"
                )
            if float(event.beat_offset) + float(event.duration_beats) > limit + 1e-3:
                raise ValueError(
                    f"score event {index} extends past bar end "
                    f"({event.beat_offset} + {event.duration_beats} > {limit})"
                )
        for index, rest in enumerate(self.rests):
            if not isinstance(rest, ScoreRest):
                raise ValueError(
                    f"score rest {index} must be ScoreRest, "
                    f"got {type(rest).__name__}"
                )
            if not 0 <= rest.bar < self.bars:
                raise ValueError(
                    f"score rest {index} bar {rest.bar} out of range "
                    f"0..{self.bars - 1}"
                )
            limit = _bar_limit(int(rest.bar))
            if float(rest.beat_offset) >= limit - 1e-9:
                raise ValueError(
                    f"score rest {index} beat_offset {rest.beat_offset} is "
                    f"outside bar ({limit} beats)"
                )
            if float(rest.beat_offset) + float(rest.duration_beats) > limit + 1e-3:
                raise ValueError(
                    f"score rest {index} extends past bar end "
                    f"({rest.beat_offset} + {rest.duration_beats} > {limit})"
                )
        for index, repeat in enumerate(self.repeats):
            if not isinstance(repeat, RepeatMark):
                raise ValueError(
                    f"score repeat {index} must be RepeatMark, "
                    f"got {type(repeat).__name__}"
                )
            if not 0 <= repeat.bar < self.bars:
                raise ValueError(
                    f"score repeat {index} bar {repeat.bar} out of range "
                    f"0..{self.bars - 1}"
                )

    def events_for_bar(self, bar: int) -> tuple[ScoreEvent, ...]:
        return tuple(event for event in self.events if int(event.bar) == int(bar))

    def rests_for_bar(self, bar: int) -> tuple[ScoreRest, ...]:
        return tuple(rest for rest in self.rests if int(rest.bar) == int(bar))

    def repeats_for_bar(self, bar: int) -> tuple[RepeatMark, ...]:
        return tuple(r for r in self.repeats if int(r.bar) == int(bar))

    def to_dict(self) -> dict[str, Any]:
        measures: list[dict[str, Any]] = []
        has_pickup = float(self.pickup_beats) > 0.0
        for bar in range(self.bars):
            if has_pickup:
                number = 0 if bar == 0 else bar
                implicit = bar == 0
            else:
                number = bar + 1
                implicit = False
            measures.append(
                {
                    "bar": bar,
                    "number": int(number),
                    "implicit": bool(implicit),
                    "events": [e.to_dict() for e in self.events_for_bar(bar)],
                    "rests": [r.to_dict() for r in self.rests_for_bar(bar)],
                    "repeats": [r.to_dict() for r in self.repeats_for_bar(bar)],
                }
            )
        return {
            "name": self.name,
            "description": self.description,
            "time_sig_num": int(self.time_sig_num),
            "time_sig_den": int(self.time_sig_den),
            "bars": int(self.bars),
            "bar_beats": self.bar_beats,
            "pickup_beats": float(self.pickup_beats),
            "subdivisions_per_beat": int(self.subdivisions_per_beat),
            "tempo_bpm": self.tempo_bpm,
            "book": self.book,
            "page": self.page,
            "source_path": self.source_path,
            "tags": list(self.tags),
            "notes": self.notes,
            "events": [e.to_dict() for e in self.events],
            "rests": [r.to_dict() for r in self.rests],
            "repeats": [r.to_dict() for r in self.repeats],
            "measures": measures,
        }


# ---------------------------------------------------------------------------
# Musical helpers
# ---------------------------------------------------------------------------
def _is_cymbal_group(group: str) -> bool:
    lowered = (group or "").strip().lower()
    return (
        "hat" in lowered
        or "cymbal" in lowered
        or "ride" in lowered
        or lowered.startswith("crash")
        or lowered == "splash"
        or lowered == "china"
    )


def resolve_notehead(
    target_group: str, explicit: str | None = None
) -> str:
    """Return the MusicXML notehead text for an event."""

    if explicit:
        return str(explicit)
    if _is_cymbal_group(target_group):
        return "x"
    return "normal"


def notated_duration_beats(
    duration_beats: float, tuplet: TupletInfo | None = None
) -> float:
    """Return the written (pre-tuplet) duration in quarter-note beats."""

    value = float(duration_beats)
    if tuplet is not None:
        value = value * float(tuplet.actual_notes) / float(tuplet.normal_notes)
    return value


def describe_notated_duration(
    duration_beats: float, tuplet: TupletInfo | None = None
) -> tuple[str | None, int]:
    """Map a duration to ``(note_type, dots)`` when it is exact."""

    notated = notated_duration_beats(duration_beats, tuplet)
    best: tuple[str | None, int] | None = None
    for base_beats, type_name in NOTE_TYPES:
        for dots, multiplier in _DOT_MULTIPLIERS:
            candidate = base_beats * multiplier
            if abs(notated - candidate) <= max(1e-6, abs(candidate) * 1e-4):
                # Prefer the simplest value (fewest dots) and avoid selecting
                # a shorter type accidentally; base list is already descending.
                if best is None:
                    best = (type_name, dots)
    if best is not None:
        return best
    return None, 0


def _fraction(value: float) -> Fraction:
    return Fraction(float(value)).limit_denominator(192)


def choose_divisions(score: Score) -> int:
    """Pick integer MusicXML divisions that represent every value exactly."""

    base = max(1, int(score.subdivisions_per_beat))
    lcm = base
    for value in [score.bar_beats]:
        denom = _fraction(value).denominator
        lcm = _lcm(lcm, denom)
    for item in list(score.events) + list(score.rests):
        for value in (float(item.beat_offset), float(item.duration_beats)):
            denom = _fraction(value).denominator
            if denom <= 384:
                lcm = _lcm(lcm, denom)
    # Keep divisions practical; the common default (12) already encodes
    # triplets and 16ths exactly.
    if lcm > 960:
        return base
    return max(1, lcm)


def _lcm(a: int, b: int) -> int:
    if a <= 0 or b <= 0:
        return max(1, a, b)
    return abs(a * b) // math.gcd(a, b)


def _display_position(group: str) -> tuple[str, str]:
    lowered = (group or "").strip().lower()
    if lowered == "kick":
        return "F", "4"
    if lowered == "snare":
        return "C", "5"
    if lowered == "hihat":
        return "G", "5"
    if lowered == "ride":
        return "F", "5"
    if lowered.startswith("crash"):
        return "A", "5"
    if lowered == "tom1":
        return "D", "5"
    if lowered == "tom2":
        return "E", "5"
    if lowered == "tom3":
        return "B", "4"
    return "C", "5"


def _instrument_label(group: str, pad: str) -> str:
    label = (pad or group or "Percussion").replace("_", " ").strip()
    return label.title() if label else "Percussion"


def _sub(
    parent: ET.Element,
    tag: str,
    text: str | None = None,
    attrib: Mapping[str, str] | None = None,
) -> ET.Element:
    elem = ET.SubElement(parent, tag, dict(attrib or {}))
    if text is not None:
        elem.text = str(text)
    return elem


# ---------------------------------------------------------------------------
# Emitter
# ---------------------------------------------------------------------------
@dataclass
class _NoteGroup:
    onset_div: int
    events: tuple[ScoreEvent, ...]
    original_duration_div: int


@dataclass
class _ExplicitRest:
    onset_div: int
    duration_div: int
    access_rest: ScoreRest


def _candidate_rest_values(divisions: int) -> list[tuple[int, str, int, TupletInfo | None]]:
    """Candidate ``(div, type, dots, time_modification)`` rest units."""

    candidates: list[tuple[int, str, int, TupletInfo | None]] = []
    for base_beats, type_name in NOTE_TYPES:
        for dots, dot_mult in _DOT_MULTIPLIERS:
            standard_div = base_beats * dot_mult * divisions
            if standard_div >= 1.0 and abs(standard_div - round(standard_div)) < 1e-6:
                candidates.append((int(round(standard_div)), type_name, dots, None))
            # Triplet subdivision of the same written value (3 in the time of 2).
            # The written value itself need not be an integer number of
            # divisions when the triplet duration is (e.g. a 32nd-note triplet
            # at 12 divisions/beat is exactly one division).
            triplet_div = standard_div * 2.0 / 3.0
            if triplet_div >= 1.0 and abs(triplet_div - round(triplet_div)) < 1e-6:
                candidates.append(
                    (
                        int(round(triplet_div)),
                        type_name,
                        dots,
                        TupletInfo(3, 2, "middle"),
                    )
                )
    # Remove duplicate division values, keeping the largest written type/simplest
    # dot choice; stable sort makes this deterministic.
    unique: dict[int, tuple[int, str, int, TupletInfo | None]] = {}
    for value, type_name, dots, tuplet in sorted(
        candidates,
        key=lambda item: (
            -item[0],
            0 if item[3] is None else 1,
            item[2],
        ),
    ):
        unique.setdefault(value, (value, type_name, dots, tuplet))
    return [unique[key] for key in sorted(unique, reverse=True)]


def _split_rest_divs(
    duration_div: int, divisions: int
) -> list[tuple[int, str | None, int, TupletInfo | None]]:
    """Split a rest duration into representable written values."""

    remaining = int(duration_div)
    if remaining <= 0:
        return []
    candidates = _candidate_rest_values(divisions)
    parts: list[tuple[int, str | None, int, TupletInfo | None]] = []
    while remaining > 0:
        chosen = None
        for value, type_name, dots, tuplet in candidates:
            if value <= remaining:
                chosen = (value, type_name, dots, tuplet)
                break
        if chosen is None:
            parts.append((remaining, None, 0, None))
            break
        parts.append(chosen)
        remaining -= chosen[0]
    return parts


def _duration_div(value_beats: float, divisions: int) -> int:
    return max(1, int(round(float(value_beats) * divisions)))


def _onset_div(value_beats: float, divisions: int) -> int:
    return max(0, int(round(float(value_beats) * divisions)))


def _emit_rest(
    measure: ET.Element,
    *,
    duration_div: int,
    voice: int,
    divisions: int,
    whole_measure: bool = False,
    type_name: str | None = None,
    dots: int = 0,
    tuplet: TupletInfo | None = None,
) -> None:
    note = _sub(measure, "note")
    rest_attrib = {"measure": "yes"} if whole_measure else {}
    _sub(note, "rest", attrib=rest_attrib)
    _sub(note, "duration", str(int(duration_div)))
    _sub(note, "voice", str(int(voice)))
    if whole_measure:
        # A measure rest's duration is the full bar; omit <type> so it never
        # disagrees with non-4/4 measure lengths.
        return
    if type_name is None:
        type_name, dots = describe_notated_duration(
            float(duration_div) / float(divisions), tuplet
        )
    if type_name:
        _sub(note, "type", type_name)
        for _ in range(max(0, int(dots))):
            _sub(note, "dot")
    if tuplet is not None:
        tm = _sub(note, "time-modification")
        _sub(tm, "actual-notes", str(int(tuplet.actual_notes)))
        _sub(tm, "normal-notes", str(int(tuplet.normal_notes)))


def _emit_gap_rests(
    measure: ET.Element,
    *,
    start_div: int,
    end_div: int,
    voice: int,
    divisions: int,
) -> None:
    gap = int(end_div) - int(start_div)
    if gap <= 0:
        return
    for value, type_name, dots, tuplet in _split_rest_divs(gap, divisions):
        _emit_rest(
            measure,
            duration_div=value,
            voice=voice,
            divisions=divisions,
            type_name=type_name,
            dots=dots,
            tuplet=tuplet,
        )


def _duration_parts(
    duration_div: int, divisions: int, tuplet: TupletInfo | None
) -> list[tuple[int, str | None, int, TupletInfo | None]]:
    """Decompose a duration into typed standard note/rest values.

    A single representable value is returned unchanged (so ordinary notes
    keep their exact tuplet/dot metadata).  Compound durations are split
    greedily into standard binary/dotted values or triplet values; for notes
    the emitter ties the pieces, and for rests they are sequential.
    """

    duration_div = int(duration_div)
    if duration_div <= 0:
        return []
    type_name, dots = describe_notated_duration(
        float(duration_div) / float(divisions), tuplet
    )
    if type_name is not None:
        return [(duration_div, type_name, int(dots), tuplet)]
    parts = _split_rest_divs(duration_div, divisions)
    result: list[tuple[int, str | None, int, TupletInfo | None]] = []
    for value, part_type, part_dots, part_tuplet in parts:
        if part_type is None:
            part_type, part_dots = describe_notated_duration(
                float(value) / float(divisions), part_tuplet
            )
        result.append((int(value), part_type, int(part_dots), part_tuplet))
    return result


def _emit_note_group(
    measure: ET.Element,
    *,
    group: _NoteGroup,
    duration_div: int,
    voice: int,
    instrument_ids: Mapping[tuple[str, str, int], str],
    divisions: int,
) -> None:
    parts = _duration_parts(
        duration_div, divisions, group.events[0].tuplet if group.events else None
    )
    if not parts:
        return
    split = len(parts) > 1
    for part_index, (part_div, part_type, part_dots, part_tuplet) in enumerate(parts):
        is_first_part = part_index == 0
        is_last_part = part_index == len(parts) - 1
        for index, event in enumerate(group.events):
            note = _sub(measure, "note")
            if index > 0:
                _sub(note, "chord")
            unpitched = _sub(note, "unpitched")
            step, octave = _display_position(event.target_group)
            _sub(unpitched, "display-step", step)
            _sub(unpitched, "display-octave", octave)
            _sub(note, "duration", str(int(part_div)))
            if split:
                if not is_first_part:
                    _sub(note, "tie", attrib={"type": "stop"})
                if not is_last_part:
                    _sub(note, "tie", attrib={"type": "start"})
            inst_id = instrument_ids[
                (event.target_group, event.target_pad, int(event.midi_note))
            ]
            _sub(note, "instrument", attrib={"id": inst_id})
            _sub(note, "voice", str(int(voice)))

            if split:
                type_name, dots = part_type, part_dots
                tuplet = part_tuplet
            elif event.tuplet is not None:
                tuplet = event.tuplet
                type_name, dots = describe_notated_duration(
                    float(part_div) / float(divisions), tuplet
                )
            else:
                # A compound event may decompose into a single typed value
                # (e.g. 1/3 beat -> triplet eighth); keep that tuplet metadata.
                type_name, dots = part_type, part_dots
                tuplet = part_tuplet
            if type_name is not None:
                _sub(note, "type", type_name)
                for _ in range(max(0, int(dots))):
                    _sub(note, "dot")
            if tuplet is not None:
                tm = _sub(note, "time-modification")
                _sub(tm, "actual-notes", str(int(tuplet.actual_notes)))
                _sub(tm, "normal-notes", str(int(tuplet.normal_notes)))

            notehead_attrs: dict[str, str] = {}
            if event.ghost:
                notehead_attrs["parentheses"] = "yes"
            _sub(
                note,
                "notehead",
                resolve_notehead(event.target_group, event.notehead),
                attrib=notehead_attrs,
            )

            notations = None
            if split:
                notations = _sub(note, "notations")
                if not is_first_part:
                    _sub(notations, "tied", attrib={"type": "stop"})
                if not is_last_part:
                    _sub(notations, "tied", attrib={"type": "start"})
            if (
                index == 0
                and tuplet is not None
                and (tuplet.has_start or tuplet.has_stop)
            ):
                if notations is None:
                    notations = _sub(note, "notations")
                if tuplet.has_start:
                    _sub(notations, "tuplet", attrib={"type": "start"})
                if tuplet.has_stop:
                    _sub(notations, "tuplet", attrib={"type": "stop"})
            if event.accent and is_first_part:
                if notations is None:
                    notations = _sub(note, "notations")
                articulations = _sub(notations, "articulations")
                _sub(articulations, "accent")
            if event.sticking and is_first_part:
                lyric = _sub(note, "lyric", attrib={"number": "1"})
                _sub(lyric, "syllabic", "single")
                _sub(lyric, "text", event.sticking)


def emit_musicxml(score: Score) -> str:
    """Serialize *score* to a standalone MusicXML 4.0 document."""

    if not isinstance(score, Score):
        raise TypeError(f"expected Score, got {type(score).__name__}")
    score.validate()
    bar_beats = score.bar_beats
    divisions = choose_divisions(score)
    bar_div_float = bar_beats * divisions
    bar_div = int(round(bar_div_float))
    if abs(bar_div_float - bar_div) > 1e-4:
        # Should not happen after choose_divisions, but keep the document valid
        # by falling back to the score's base grid.
        divisions = max(1, int(score.subdivisions_per_beat))
        bar_div = int(round(bar_beats * divisions))

    unique_targets = sorted(
        {
            (e.target_group, e.target_pad, int(e.midi_note))
            for e in score.events
        },
        key=lambda key: (key[2], key[0], key[1]),
    )
    instrument_ids: dict[tuple[str, str, int], str] = {
        target: f"P1-I{index}" for index, target in enumerate(unique_targets, start=1)
    }

    root = ET.Element("score-partwise", {"version": "4.0"})
    if score.name:
        work = _sub(root, "work")
        _sub(work, "work-title", score.name)
    if score.book:
        identification = _sub(root, "identification")
        _sub(identification, "source", score.book)

    part_list = _sub(root, "part-list")
    score_part = _sub(part_list, "score-part", attrib={"id": "P1"})
    _sub(score_part, "part-name", "Drums")
    for (group, pad, _midi), inst_id in instrument_ids.items():
        score_inst = _sub(score_part, "score-instrument", attrib={"id": inst_id})
        _sub(score_inst, "instrument-name", _instrument_label(group, pad))
    for (group, pad, midi_note), inst_id in instrument_ids.items():
        del group, pad
        midi_inst = _sub(score_part, "midi-instrument", attrib={"id": inst_id})
        _sub(midi_inst, "midi-channel", "10")
        _sub(midi_inst, "midi-program", "1")
        _sub(midi_inst, "midi-unpitched", str(int(midi_note) + 1))

    part = _sub(root, "part", attrib={"id": "P1"})

    repeats_by_bar: dict[int, list[RepeatMark]] = {}
    for repeat in score.repeats:
        repeats_by_bar.setdefault(int(repeat.bar), []).append(repeat)

    has_pickup = float(score.pickup_beats) > 0.0
    for bar in range(int(score.bars)):
        is_pickup_measure = bool(has_pickup and bar == 0)
        if has_pickup:
            measure_number = "0" if bar == 0 else str(bar)
        else:
            measure_number = str(bar + 1)
        measure_attrib = {"number": measure_number}
        if is_pickup_measure:
            measure_attrib["implicit"] = "yes"
        measure = _sub(part, "measure", attrib=measure_attrib)
        measure_bar_div = (
            max(1, int(round(float(score.pickup_beats) * divisions)))
            if is_pickup_measure
            else bar_div
        )
        if is_pickup_measure:
            measure_bar_div = min(measure_bar_div, bar_div)
        if bar == 0:
            attributes = _sub(measure, "attributes")
            _sub(attributes, "divisions", str(divisions))
            time_elem = _sub(attributes, "time")
            _sub(time_elem, "beats", str(int(score.time_sig_num)))
            _sub(time_elem, "beat-type", str(int(score.time_sig_den)))
            clef = _sub(attributes, "clef")
            _sub(clef, "sign", "percussion")
            if score.tempo_bpm is not None:
                direction = _sub(measure, "direction", attrib={"placement": "above"})
                direction_type = _sub(direction, "direction-type")
                _sub(direction_type, "words", f"tempo {float(score.tempo_bpm):g}")
                _sub(direction, "sound", attrib={"tempo": f"{float(score.tempo_bpm):g}"})

        # Forward repeat sign is a left barline on its starting measure.
        for repeat in repeats_by_bar.get(bar, ()):
            if repeat.direction == "forward":
                barline = _sub(measure, "barline", attrib={"location": "left"})
                _sub(barline, "bar-style", "heavy-light")
                _sub(barline, "repeat", attrib={"direction": "forward"})

        bar_events = list(score.events_for_bar(bar))
        bar_rests = list(score.rests_for_bar(bar))

        if not bar_events and not bar_rests:
            # Full-bar rest for empty/multi-rest measures.
            _emit_rest(
                measure,
                duration_div=measure_bar_div,
                voice=1,
                divisions=divisions,
                whole_measure=True,
            )
        else:
            # Group events by voice.  Events without an explicit distinct voice
            # live in voice 1; simultaneous events become chord notes.
            events_by_voice: dict[int, list[ScoreEvent]] = {}
            for event in bar_events:
                events_by_voice.setdefault(int(event.voice), []).append(event)
            rests_by_voice: dict[int, list[ScoreRest]] = {}
            for rest in bar_rests:
                rests_by_voice.setdefault(int(rest.voice), []).append(rest)

            if not events_by_voice and rests_by_voice:
                # Only explicit rests in this bar: create explicit rest voices.
                events_by_voice = {voice: [] for voice in rests_by_voice}

            voice_keys = sorted(events_by_voice)
            # If a rest references a voice with no events in this bar, include
            # it too so the explicit rest is not lost.
            for voice in sorted(rests_by_voice):
                if voice not in events_by_voice:
                    events_by_voice[voice] = []
                    voice_keys.append(voice)
            voice_keys = sorted(set(voice_keys))

            for voice_pos, voice in enumerate(voice_keys):
                voice_events = events_by_voice.get(voice, [])
                voice_rests = rests_by_voice.get(voice, [])

                # Build quantized note onset groups (same onset = chord).
                grouped: dict[int, list[ScoreEvent]] = {}
                for event_index, event in enumerate(voice_events):
                    onset_div = _onset_div(float(event.beat_offset), divisions)
                    onset_div = max(0, min(measure_bar_div - 1, onset_div))
                    grouped.setdefault(onset_div, []).append(event)
                # Preserve original event order within chords.
                note_groups: list[_NoteGroup] = []
                for onset_div in sorted(grouped):
                    events = tuple(grouped[onset_div])
                    original_duration_div = _duration_div(
                        float(events[0].duration_beats), divisions
                    )
                    note_groups.append(
                        _NoteGroup(onset_div, events, original_duration_div)
                    )

                # Explicit rest items (avoid double-adding if whole rest only).
                explicit_rests: list[_ExplicitRest] = []
                for rest in sorted(
                    voice_rests,
                    key=lambda r: (float(r.beat_offset), float(r.duration_beats)),
                ):
                    if rest.whole_measure:
                        onset_div = 0
                        duration_div = measure_bar_div
                    else:
                        onset_div = _onset_div(float(rest.beat_offset), divisions)
                        onset_div = max(0, min(measure_bar_div - 1, onset_div))
                        duration_div = _duration_div(
                            float(rest.duration_beats), divisions
                        )
                    duration_div = max(1, min(duration_div, measure_bar_div - onset_div))
                    explicit_rests.append(
                        _ExplicitRest(onset_div, duration_div, rest)
                    )

                note_onsets = [g.onset_div for g in note_groups]
                rest_onsets = [r.onset_div for r in explicit_rests]

                # Clip note durations to the next distinct onset in the same
                # voice or an explicit rest start, never past the bar end.
                boundaries = sorted(set(note_onsets + rest_onsets + [measure_bar_div]))
                next_boundary: dict[int, int] = {}
                for idx, boundary in enumerate(boundaries):
                    next_boundary[boundary] = (
                        boundaries[idx + 1] if idx + 1 < len(boundaries) else measure_bar_div
                    )

                # Merge items by onset; rests before notes if they coincide.
                items: list[tuple[int, int, Any]] = []
                for group in note_groups:
                    items.append((group.onset_div, 0, group))
                for rest_item in explicit_rests:
                    items.append((rest_item.onset_div, 1, rest_item))
                items.sort(key=lambda item: (item[0], item[1]))

                cursor_div = 0
                for onset_div, kind, item in items:
                    if kind == 0:  # note group
                        group = item
                        onset_div = group.onset_div
                        if onset_div > cursor_div:
                            _emit_gap_rests(
                                measure,
                                start_div=cursor_div,
                                end_div=onset_div,
                                voice=voice,
                                divisions=divisions,
                            )
                        if onset_div < cursor_div:
                            # Overlaps a previous item (should be rare with
                            # valid scores); skip duplicate late start.
                            continue
                        limit = min(
                            next_boundary.get(onset_div, measure_bar_div), measure_bar_div
                        )
                        duration_div = max(
                            1,
                            min(
                                group.original_duration_div,
                                max(1, limit - onset_div),
                                measure_bar_div - onset_div,
                            ),
                        )
                        _emit_note_group(
                            measure,
                            group=group,
                            duration_div=duration_div,
                            voice=voice,
                            instrument_ids=instrument_ids,
                            divisions=divisions,
                        )
                        cursor_div = onset_div + duration_div
                    else:  # explicit rest
                        rest_item = item
                        onset_div = rest_item.onset_div
                        if onset_div > cursor_div:
                            _emit_gap_rests(
                                measure,
                                start_div=cursor_div,
                                end_div=onset_div,
                                voice=voice,
                                divisions=divisions,
                            )
                        if onset_div < cursor_div:
                            # Skip an explicit rest that overlaps emitted notes.
                            continue
                        duration_div = min(
                            rest_item.duration_div, measure_bar_div - onset_div
                        )
                        if duration_div <= 0:
                            continue
                        if rest_item.access_rest.whole_measure or (
                            onset_div == 0 and duration_div >= measure_bar_div
                        ):
                            _emit_rest(
                                measure,
                                duration_div=measure_bar_div,
                                voice=voice,
                                divisions=divisions,
                                whole_measure=True,
                            )
                            cursor_div = measure_bar_div
                        else:
                            _emit_gap_rests(
                                measure,
                                start_div=onset_div,
                                end_div=onset_div + duration_div,
                                voice=voice,
                                divisions=divisions,
                            )
                            cursor_div = onset_div + duration_div

                if cursor_div < measure_bar_div:
                    _emit_gap_rests(
                        measure,
                        start_div=cursor_div,
                        end_div=measure_bar_div,
                        voice=voice,
                        divisions=divisions,
                    )
                elif cursor_div > measure_bar_div:
                    cursor_div = measure_bar_div

                if voice_pos < len(voice_keys) - 1:
                    backup = _sub(measure, "backup")
                    _sub(backup, "duration", str(measure_bar_div))

        # Backward repeat sign is a right barline on its ending measure.
        for repeat in repeats_by_bar.get(bar, ()):
            if repeat.direction == "backward":
                barline = _sub(measure, "barline", attrib={"location": "right"})
                _sub(barline, "bar-style", "light-heavy")
                repeat_attrib = {"direction": "backward"}
                if repeat.times is not None:
                    repeat_attrib["times"] = str(int(repeat.times))
                _sub(barline, "repeat", attrib=repeat_attrib)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode").replace(" />", "/>")
    return f"{_XML_DECLARATION}\n{xml_body}\n"


# Alias with a descriptive name for callers.
emit_score_musicxml = emit_musicxml


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------
def _local(tag: Any) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in list(elem):
        if _local(child.tag) == name:
            return child
    return None


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    child = _child(elem, name)
    if child is None or child.text is None:
        return default
    return child.text.strip()


def validate_musicxml(
    xml_text_or_root: str | ET.Element,
) -> list[str]:
    """Validate the emitted structure and measure durations.

    Returns a list of error strings (empty means valid).  Checks include root
    tag/version, first-measure attributes/divisions/time/percussion clef,
    instrument references, positive durations, per-measure/per-voice duration
    sums matching the bar length, and tuplet start/stop balance.
    """

    errors: list[str] = []
    if isinstance(xml_text_or_root, ET.Element):
        root = xml_text_or_root
    else:
        try:
            root = ET.fromstring(str(xml_text_or_root))
        except ET.ParseError as exc:
            return [f"XML parse error: {exc}"]
    if _local(root.tag) != "score-partwise":
        return [f"root tag is {_local(root.tag)!r}, expected 'score-partwise'"]
    version = (root.attrib.get("version") or "").strip()
    if not version.startswith("4"):
        errors.append(f"expected MusicXML version 4.x, got {version!r}")

    part_list = _child(root, "part-list")
    instrument_ids: set[str] = set()
    if part_list is None:
        errors.append("missing <part-list>")
    else:
        for score_part in list(part_list):
            if _local(score_part.tag) != "score-part":
                continue
            for elem in list(score_part):
                if _local(elem.tag) == "score-instrument":
                    inst_id = (elem.attrib.get("id") or "").strip()
                    if inst_id:
                        instrument_ids.add(inst_id)
                    else:
                        errors.append("score-instrument missing id")

    part = _child(root, "part")
    if part is None:
        errors.append("missing <part>")
        return errors
    measures = [child for child in list(part) if _local(child.tag) == "measure"]
    if not measures:
        errors.append("part has no measures")
        return errors

    divisions: int | None = None
    time_sig: tuple[int, int] | None = None
    tuplet_starts = 0
    tuplet_stops = 0
    tie_starts = 0
    tie_stops = 0
    note_type_beats = {name: beats for beats, name in NOTE_TYPES}
    dot_multipliers = {int(dots): float(mult) for dots, mult in _DOT_MULTIPLIERS}

    has_pickup = False
    for measure_index, measure in enumerate(measures):
        number = (measure.attrib.get("number") or "").strip()
        implicit_attr = (measure.attrib.get("implicit") or "").strip().lower()
        if measure_index == 0 and (number == "0" or implicit_attr == "yes"):
            has_pickup = True
            expected_number = "0"
            pickup_measure = True
        else:
            expected_number = (
                str(measure_index) if has_pickup else str(measure_index + 1)
            )
            pickup_measure = False
        if number != expected_number:
            errors.append(
                f"measure {measure_index + 1} has number attribute {number!r} "
                f"(expected {expected_number!r})"
            )
        for child in list(measure):
            tag = _local(child.tag)
            if tag == "attributes":
                div_text = _child_text(child, "divisions")
                if div_text:
                    try:
                        parsed = int(div_text)
                    except ValueError:
                        errors.append(
                            f"measure {measure_index + 1}: invalid divisions {div_text!r}"
                        )
                    else:
                        if parsed <= 0:
                            errors.append(
                                f"measure {measure_index + 1}: divisions must be > 0"
                            )
                        else:
                            divisions = parsed
                time_elem = _child(child, "time")
                if time_elem is not None:
                    try:
                        beats = int(_child_text(time_elem, "beats"))
                        beat_type = int(_child_text(time_elem, "beat-type"))
                        time_sig = (beats, beat_type)
                    except ValueError:
                        errors.append(
                            f"measure {measure_index + 1}: invalid time signature"
                        )
                clef = _child(child, "clef")
                if measure_index == 0 and clef is not None:
                    if _child_text(clef, "sign") != "percussion":
                        errors.append("measure 1 clef sign is not 'percussion'")
        if measure_index == 0:
            if divisions is None:
                errors.append("measure 1 missing divisions")
            if time_sig is None:
                errors.append("measure 1 missing time signature")
            if _child(measure, "attributes") is None or _child(
                _child(measure, "attributes"), "clef"
            ) is None:
                errors.append("measure 1 missing clef")

        if divisions is None or time_sig is None:
            continue
        bar_div = int(round(beats_per_bar(*time_sig) * divisions))

        cursor = 0
        max_pos = 0
        voice_totals: dict[str, int] = {}
        for child in list(measure):
            tag = _local(child.tag)
            if tag == "backup":
                try:
                    amount = int(_child_text(child, "duration"))
                except ValueError:
                    amount = 0
                cursor -= amount
            elif tag == "forward":
                try:
                    amount = int(_child_text(child, "duration"))
                except ValueError:
                    amount = 0
                cursor += amount
                max_pos = max(max_pos, cursor)
            elif tag == "note":
                is_chord = _child(child, "chord") is not None
                try:
                    duration_text = _child_text(child, "duration")
                    duration = int(duration_text) if duration_text else 0
                except ValueError:
                    duration = 0
                    errors.append(
                        f"measure {measure_index + 1}: invalid note duration"
                    )
                if duration <= 0:
                    errors.append(
                        f"measure {measure_index + 1}: non-positive note duration"
                    )
                rest_elem = _child(child, "rest")
                is_measure_rest = bool(
                    rest_elem is not None
                    and (rest_elem.attrib.get("measure") or "").strip().lower()
                    == "yes"
                )
                type_text = _child_text(child, "type")
                if not type_text:
                    if not is_measure_rest:
                        errors.append(
                            f"measure {measure_index + 1}: note missing <type>"
                        )
                elif type_text not in note_type_beats:
                    errors.append(
                        f"measure {measure_index + 1}: unknown note type "
                        f"{type_text!r}"
                    )
                elif divisions > 0 and not is_measure_rest and duration > 0:
                    dot_count = sum(
                        1 for elem in list(child) if _local(elem.tag) == "dot"
                    )
                    if dot_count not in dot_multipliers:
                        errors.append(
                            f"measure {measure_index + 1}: unsupported dot count "
                            f"{dot_count} on {type_text!r}"
                        )
                    else:
                        actual_notes = 1.0
                        normal_notes = 1.0
                        tm_elem = _child(child, "time-modification")
                        if tm_elem is not None:
                            try:
                                actual_notes = float(
                                    _child_text(tm_elem, "actual-notes") or "1"
                                )
                                normal_notes = float(
                                    _child_text(tm_elem, "normal-notes") or "1"
                                )
                            except ValueError:
                                errors.append(
                                    f"measure {measure_index + 1}: invalid "
                                    "time-modification"
                                )
                                actual_notes = normal_notes = 1.0
                        if actual_notes <= 0.0 or normal_notes <= 0.0:
                            errors.append(
                                f"measure {measure_index + 1}: non-positive "
                                "time-modification"
                            )
                        else:
                            expected_written = (
                                note_type_beats[type_text]
                                * dot_multipliers[dot_count]
                                * float(divisions)
                            )
                            expected_actual = expected_written * (
                                normal_notes / actual_notes
                            )
                            if abs(expected_actual - float(duration)) > 1e-3:
                                errors.append(
                                    f"measure {measure_index + 1}: duration "
                                    f"{duration} disagrees with type {type_text!r}"
                                    f"/{dot_count} dot(s)/time-modification "
                                    f"(expected {expected_actual:g})"
                                )
                for elem in list(child):
                    if _local(elem.tag) != "tie":
                        continue
                    tie_kind = (elem.attrib.get("type") or "").strip().lower()
                    if tie_kind == "start":
                        tie_starts += 1
                    elif tie_kind == "stop":
                        tie_stops += 1
                    else:
                        errors.append(
                            f"measure {measure_index + 1}: invalid tie type "
                            f"{tie_kind!r}"
                        )
                voice = _child_text(child, "voice") or "1"
                if is_chord:
                    if cursor < 0:
                        errors.append(
                            f"measure {measure_index + 1}: negative cursor"
                        )
                else:
                    voice_totals[voice] = voice_totals.get(voice, 0) + duration
                    cursor += duration
                    max_pos = max(max_pos, cursor)
                    if cursor > bar_div:
                        errors.append(
                            f"measure {measure_index + 1} voice {voice}: "
                            f"cursor {cursor} exceeds bar duration {bar_div}"
                        )
                instrument = _child(child, "instrument")
                if instrument is not None:
                    inst_id = (instrument.attrib.get("id") or "").strip()
                    if instrument_ids and inst_id not in instrument_ids:
                        errors.append(
                            f"measure {measure_index + 1}: unknown instrument {inst_id!r}"
                        )
                notations = _child(child, "notations")
                if notations is not None:
                    for elem in notations.iter():
                        if _local(elem.tag) != "tuplet":
                            continue
                        kind = (elem.attrib.get("type") or "").strip().lower()
                        if kind == "start":
                            tuplet_starts += 1
                        elif kind == "stop":
                            tuplet_stops += 1
        if voice_totals:
            totals = list(voice_totals.values())
            if pickup_measure:
                if any(total <= 0 or total > bar_div for total in totals):
                    errors.append(
                        f"measure {measure_index + 1} pickup: invalid duration sum "
                        f"{totals} (bar {bar_div})"
                    )
                elif len(set(totals)) > 1:
                    errors.append(
                        f"measure {measure_index + 1} pickup: inconsistent voice "
                        f"duration sums {totals}"
                    )
            else:
                for voice, total in voice_totals.items():
                    if total != bar_div:
                        errors.append(
                            f"measure {measure_index + 1} voice {voice}: "
                            f"duration sum {total} != bar {bar_div}"
                        )
        expected_max = (
            max(voice_totals.values()) if pickup_measure and voice_totals else bar_div
        )
        if max_pos != expected_max:
            errors.append(
                f"measure {measure_index + 1}: cursor max {max_pos} != bar {expected_max}"
            )
    if tuplet_starts != tuplet_stops:
        errors.append(
            f"unbalanced tuplets: {tuplet_starts} start(s) vs {tuplet_stops} stop(s)"
        )
    if tie_starts != tie_stops:
        errors.append(
            f"unbalanced ties: {tie_starts} start(s) vs {tie_stops} stop(s)"
        )
    return errors


__all__ = [
    "NOTE_TYPES",
    "RepeatMark",
    "Score",
    "ScoreEvent",
    "ScoreRest",
    "TupletInfo",
    "beats_per_bar",
    "choose_divisions",
    "describe_notated_duration",
    "emit_musicxml",
    "emit_score_musicxml",
    "notated_duration_beats",
    "resolve_notehead",
    "validate_musicxml",
]
