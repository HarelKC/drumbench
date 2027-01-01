"""Canonical, framework-independent chart model.

A :class:`Chart` is an ordered grid of musical events anchored to bars and
quarter-note beats inside each bar.  The model is deliberately independent of
MIDI files, MusicXML or ASCII tab syntax so any importer can target the same
representation and the drill engine can compile it to a
:class:`~drum_bench.models.DrillPattern`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

#: Cue velocities shared with :mod:`drum_bench.midi.generator` (duplicated here
#: to keep the chart model free of MIDI/engine imports).
VEL_ACCENT = 112
VEL_NORMAL = 76
VEL_GHOST = 32

_VALID_STICKING = frozenset({"R", "L", "F"})
_MAX_SUBDIVISIONS = 96


def _require_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate an integer field and return it (rejecting bools/floats)."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return value


def beats_per_bar(time_sig_num: int, time_sig_den: int) -> float:
    """Return quarter-note beats per bar, matching the drill engine rules."""

    return float(time_sig_num) * (4.0 / float(time_sig_den))


def slugify_chart_id(name: str) -> str:
    """Turn a chart name into a stable, URL-friendly identifier.

    Lowercases the name, keeps only ASCII letters/digits, collapses every other
    run to a single hyphen, strips leading/trailing hyphens and caps the result
    at 64 characters.  An empty or symbol-only name falls back to ``"chart"``.
    """

    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")
    if not slug:
        return "chart"
    slug = slug[:64].rstrip("-")
    return slug or "chart"


@dataclass(frozen=True)
class ChartEvent:
    """One drum hit placed inside a bar of a :class:`Chart`."""

    bar: int
    beat_offset: float
    target_group: str
    target_pad: str
    sticking: str = "R"
    accent: bool = False
    ghost: bool = False
    midi_note: int = 38
    velocity: int | None = None
    duration_beats: float = 0.25

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise :class:`ValueError` when a field is out of range."""

        _require_int("event bar", self.bar, minimum=0)
        if (
            isinstance(self.beat_offset, bool)
            or not isinstance(self.beat_offset, (int, float))
            or not math.isfinite(float(self.beat_offset))
            or float(self.beat_offset) < 0.0
        ):
            raise ValueError(
                "event beat_offset must be a finite number >= 0, "
                f"got {self.beat_offset!r}"
            )
        if not isinstance(self.target_group, str) or not self.target_group.strip():
            raise ValueError(
                f"event target_group must be a non-empty string, got {self.target_group!r}"
            )
        if not isinstance(self.target_pad, str) or not self.target_pad.strip():
            raise ValueError(
                f"event target_pad must be a non-empty string, got {self.target_pad!r}"
            )
        if not isinstance(self.sticking, str) or self.sticking not in _VALID_STICKING:
            raise ValueError(
                f"event sticking must be one of 'R', 'L' or 'F', got {self.sticking!r}"
            )
        _require_int("event midi_note", self.midi_note, minimum=0, maximum=127)
        if self.velocity is not None:
            _require_int("event velocity", self.velocity, minimum=1, maximum=127)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary for this event."""

        return {
            "bar": int(self.bar),
            "beat_offset": float(self.beat_offset),
            "target_group": self.target_group,
            "target_pad": self.target_pad,
            "sticking": self.sticking,
            "accent": bool(self.accent),
            "ghost": bool(self.ghost),
            "midi_note": int(self.midi_note),
            "velocity": None if self.velocity is None else int(self.velocity),
            "duration_beats": float(self.duration_beats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChartEvent":
        """Build a validated event from a mapping produced by :meth:`to_dict`."""

        if not isinstance(data, Mapping):
            raise ValueError(f"chart event must be an object, got {type(data).__name__}")
        if "bar" not in data or "beat_offset" not in data:
            raise ValueError("chart event requires 'bar' and 'beat_offset'")
        if "target_group" not in data or "target_pad" not in data:
            raise ValueError("chart event requires 'target_group' and 'target_pad'")
        return cls(
            bar=data["bar"],
            beat_offset=data["beat_offset"],
            target_group=data["target_group"],
            target_pad=data["target_pad"],
            sticking=data.get("sticking", "R"),
            accent=bool(data.get("accent", False)),
            ghost=bool(data.get("ghost", False)),
            midi_note=data.get("midi_note", 38),
            velocity=data.get("velocity"),
            duration_beats=data.get("duration_beats", 0.25),
        )


@dataclass(frozen=True)
class Chart:
    """Canonical drum chart: metadata plus bar/beat-anchored events."""

    name: str
    description: str = ""
    time_sig_num: int = 4
    time_sig_den: int = 4
    bars: int = 1
    subdivisions_per_beat: int = 4
    events: tuple[ChartEvent, ...] = ()
    tempo_bpm: float | None = None
    book: str = ""
    page: int | None = None
    source: str = ""
    source_path: str | None = None
    tags: tuple[str, ...] = ()
    notes: str = ""
    id: str = ""

    def __post_init__(self) -> None:
        # Accept lists for the two tuple fields so callers can hand-build
        # charts without remembering to wrap them.
        if not isinstance(self.events, tuple):
            if isinstance(self.events, Sequence) and not isinstance(
                self.events, (str, bytes)
            ):
                object.__setattr__(self, "events", tuple(self.events))
            else:
                raise ValueError(
                    f"chart events must be a sequence of ChartEvent, got {type(self.events).__name__}"
                )
        if not isinstance(self.tags, tuple):
            if isinstance(self.tags, Sequence) and not isinstance(
                self.tags, (str, bytes)
            ):
                object.__setattr__(self, "tags", tuple(str(tag) for tag in self.tags))
            else:
                raise ValueError(
                    f"chart tags must be a sequence of strings, got {type(self.tags).__name__}"
                )
        self.validate()

    def validate(self) -> None:
        """Validate metadata and every event; raise :class:`ValueError` clearly."""

        if not isinstance(self.name, str):
            raise ValueError(f"chart name must be a string, got {self.name!r}")
        if not isinstance(self.description, str):
            raise ValueError(
                f"chart description must be a string, got {self.description!r}"
            )
        _require_int("chart time_sig_num", self.time_sig_num, minimum=1)
        _require_int("chart time_sig_den", self.time_sig_den, minimum=1)
        _require_int("chart bars", self.bars, minimum=1)
        _require_int(
            "chart subdivisions_per_beat",
            self.subdivisions_per_beat,
            minimum=1,
            maximum=_MAX_SUBDIVISIONS,
        )
        if self.page is not None:
            _require_int("chart page", self.page, minimum=0)
        if self.tempo_bpm is not None:
            if (
                isinstance(self.tempo_bpm, bool)
                or not isinstance(self.tempo_bpm, (int, float))
                or not math.isfinite(float(self.tempo_bpm))
                or float(self.tempo_bpm) <= 0.0
            ):
                raise ValueError(
                    f"chart tempo_bpm must be a positive finite number, got {self.tempo_bpm!r}"
                )

        bar_beats = beats_per_bar(self.time_sig_num, self.time_sig_den)
        for index, event in enumerate(self.events):
            if not isinstance(event, ChartEvent):
                raise ValueError(
                    f"chart event {index} must be a ChartEvent, got {type(event).__name__}"
                )
            event.validate()
            if event.bar < 0 or event.bar >= self.bars:
                raise ValueError(
                    f"chart event {index} bar {event.bar} is out of range "
                    f"0..{self.bars - 1}"
                )
            if event.beat_offset < 0.0 or event.beat_offset >= bar_beats:
                raise ValueError(
                    f"chart event {index} beat_offset {event.beat_offset!r} is out of "
                    f"bar range 0 <= offset < {bar_beats:g}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation of the chart."""

        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "time_sig_num": int(self.time_sig_num),
            "time_sig_den": int(self.time_sig_den),
            "bars": int(self.bars),
            "subdivisions_per_beat": int(self.subdivisions_per_beat),
            "events": [event.to_dict() for event in self.events],
            "tempo_bpm": None if self.tempo_bpm is None else float(self.tempo_bpm),
            "book": self.book,
            "page": None if self.page is None else int(self.page),
            "source": self.source,
            "source_path": self.source_path,
            "tags": list(self.tags),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Chart":
        """Build a validated chart from :meth:`to_dict`-style JSON data."""

        if not isinstance(data, Mapping):
            raise ValueError(f"chart data must be an object, got {type(data).__name__}")
        if "name" not in data:
            raise ValueError("chart data missing required field 'name'")

        raw_events = data.get("events", ())
        if raw_events is None:
            raw_events = ()
        if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
            raise ValueError(
                f"chart events must be a list of objects, got {type(raw_events).__name__}"
            )
        events: list[ChartEvent] = []
        for item in raw_events:
            if isinstance(item, ChartEvent):
                events.append(item)
            elif isinstance(item, Mapping):
                events.append(ChartEvent.from_dict(item))
            else:
                raise ValueError(
                    "chart events must contain objects, "
                    f"got {type(item).__name__}"
                )

        raw_tags = data.get("tags", ())
        if raw_tags is None:
            raw_tags = ()
        if isinstance(raw_tags, (str, bytes)) or not isinstance(raw_tags, Sequence):
            raise ValueError(
                f"chart tags must be a list of strings, got {type(raw_tags).__name__}"
            )

        known = {field.name for field in fields(cls)}
        payload: dict[str, Any] = {
            "name": data["name"],
            "events": tuple(events),
            "tags": tuple(str(tag) for tag in raw_tags),
        }
        for key in known - {"name", "events", "tags"}:
            if key in data:
                payload[key] = data[key]
        return cls(**payload)


def derive_event_velocity(event: ChartEvent) -> int:
    """Return the cue velocity for *event*.

    An explicit ``velocity`` wins; otherwise accents map to 112, ghosts to 32
    and normal strokes to 76, matching the built-in drill generator.
    """

    if event.velocity is not None:
        return int(event.velocity)
    if event.accent:
        return VEL_ACCENT
    if event.ghost:
        return VEL_GHOST
    return VEL_NORMAL


__all__ = [
    "Chart",
    "ChartEvent",
    "VEL_ACCENT",
    "VEL_GHOST",
    "VEL_NORMAL",
    "beats_per_bar",
    "derive_event_velocity",
    "slugify_chart_id",
]
