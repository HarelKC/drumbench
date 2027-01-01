"""Structured manual corrections/overrides for OMR scan results.

The corrections file is a small JSON object (schema version 1)::

    {
      "schema_version": 1,
      "description": "optional free text",
      "events": [
        {"bar": 0, "beat_offset": 0.0, "duration_beats": 0.5,
         "group": "hihat", "pad": "hihat_closed_bow", "midi_note": 42,
         "sticking": "R", "accent": false, "ghost": false,
         "voice": 1, "notehead": "x"}
      ],
      "operations": [
        {"op": "update",
         "match": {"bar": 0, "beat_offset": 0.0, "pad": "hihat_closed_bow",
                   "tolerance": 0.001},
         "set": {"pad": "ride_bow", "group": "ride", "midi_note": 51}},
        {"op": "add", "event": {"bar": 1, "beat_offset": 2.0,
                                "group": "kick", "pad": "kick"}},
        {"op": "remove",
         "match": {"bar": 0, "beat_offset": 1.0, "group": "snare"}}
      ],
      "repeat_markers": [
        {"bar": 5, "direction": "forward", "times": null}
      ],
      "pickup_beats": 1.0
    }

Semantics
---------
* ``events`` (alias ``replace_events``) is a full replacement list.  When
  absent, the existing events are kept (and then ``operations`` apply).
* ``operations`` (alias ``ops``) optionally performs granular ``update``,
  ``add`` and ``remove`` edits after the optional full replacement.
* ``repeat_markers`` (alias ``repeats``) replaces all repeat markers when
  present; an empty list clears them.
* ``pickup_beats`` overrides the pickup-measure length (0 disables pickup).
* ``duration_beats`` is optional on replacement/added events: when omitted the
  duration is inferred from the gap to the next onset in the same voice/bar
  (clamped to the bar/pickup end), normalized to a typed standard or triplet
  value.  Explicit durations are preserved and clamped at the next onset or
  bar end; gaps left in a measure are filled with deterministic typed rests by
  the Score/MusicXML emitter.
* Unknown keys and invalid values raise ``ValueError`` with a clear path.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assemble import (
    AssemblyResult,
    DEFAULT_VOICE_MAP,
    _choose_notatable_duration,
    load_kit_profile,
    score_from_chart,
)
from .notation import (
    RepeatMark,
    Score,
    ScoreEvent,
    ScoreRest,
    TupletInfo,
    beats_per_bar,
    describe_notated_duration,
    resolve_notehead,
)

SCHEMA_VERSION = 1
DEFAULT_MATCH_TOLERANCE = 1e-4

_EVENT_FIELDS = frozenset(
    {
        "bar",
        "beat_offset",
        "duration_beats",
        "group",
        "pad",
        "midi_note",
        "sticking",
        "accent",
        "ghost",
        "voice",
        "notehead",
    }
)
_REQUIRED_EVENT_FIELDS = ("bar", "beat_offset", "group", "pad")
_MATCH_FIELDS = frozenset({"bar", "beat_offset", "group", "pad", "voice", "tolerance"})
_REPEAT_FIELDS = frozenset({"bar", "direction", "times"})
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "description",
        "comment",
        "events",
        "replace_events",
        "operations",
        "ops",
        "repeats",
        "repeat_markers",
        "pickup_beats",
    }
)


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------
def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"{context}: expected a JSON object, got {type(value).__name__}"
        )
    return value


def _reject_unknown(value: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(
            f"{context}: unknown field(s) {unknown}; allowed: {sorted(allowed)}"
        )


def _require_int(
    value: Any, context: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context}: expected an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{context}: must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{context}: must be <= {maximum}, got {value!r}")
    return int(value)


def _require_number(
    value: Any, context: str, *, minimum: float | None = None, exclusive_min: bool = False
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{context}: expected a finite number, got {value!r}")
    number = float(value)
    if minimum is not None:
        if exclusive_min and number <= minimum:
            raise ValueError(f"{context}: must be > {minimum:g}, got {value!r}")
        if not exclusive_min and number < minimum:
            raise ValueError(f"{context}: must be >= {minimum:g}, got {value!r}")
    return number


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{context}: expected true/false, got {value!r}")
    return value


def _normalize_event(
    raw: Any, *, partial: bool, context: str
) -> dict[str, Any]:
    data = _require_mapping(raw, context)
    _reject_unknown(data, _EVENT_FIELDS, context)
    if not partial:
        missing = [field for field in _REQUIRED_EVENT_FIELDS if field not in data]
        if missing:
            raise ValueError(f"{context}: missing required field(s) {missing}")
    elif not data:
        raise ValueError(f"{context}: update 'set' must not be empty")
    out: dict[str, Any] = {}
    for key, value in data.items():
        where = f"{context}.{key}"
        if key == "bar":
            out[key] = _require_int(value, where, minimum=0)
        elif key == "beat_offset":
            out[key] = _require_number(value, where, minimum=0.0)
        elif key == "duration_beats":
            out[key] = _require_number(
                value, where, minimum=0.0, exclusive_min=True
            )
        elif key in {"group", "pad"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{where}: expected a non-empty string, got {value!r}"
                )
            out[key] = value.strip()
        elif key == "midi_note":
            out[key] = _require_int(value, where, minimum=0, maximum=127)
        elif key == "sticking":
            if not isinstance(value, str):
                raise ValueError(f"{where}: expected a string, got {value!r}")
            sticking = value.strip().upper()
            if sticking not in {"R", "L", "F"}:
                raise ValueError(
                    f"{where}: must be one of 'R', 'L' or 'F', got {value!r}"
                )
            out[key] = sticking
        elif key in {"accent", "ghost"}:
            out[key] = _require_bool(value, where)
        elif key == "voice":
            out[key] = _require_int(value, where, minimum=1)
        elif key == "notehead":
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"{where}: expected a non-empty string or null, got {value!r}"
                )
            out[key] = value.strip() if isinstance(value, str) else None
    return out


def _normalize_match(raw: Any, context: str, op_tolerance: float | None) -> dict[str, Any]:
    data = _require_mapping(raw, context)
    _reject_unknown(data, _MATCH_FIELDS, context)
    missing = [field for field in ("bar", "beat_offset") if field not in data]
    if missing:
        raise ValueError(f"{context}: missing required field(s) {missing}")
    if "group" not in data and "pad" not in data:
        raise ValueError(
            f"{context}: must include 'pad' and/or 'group' to identify the event"
        )
    out: dict[str, Any] = {
        "bar": _require_int(data["bar"], f"{context}.bar", minimum=0),
        "beat_offset": _require_number(
            data["beat_offset"], f"{context}.beat_offset", minimum=0.0
        ),
    }
    for key in ("group", "pad"):
        if key in data:
            if not isinstance(data[key], str) or not data[key].strip():
                raise ValueError(
                    f"{context}.{key}: expected a non-empty string, got {data[key]!r}"
                )
            out[key] = data[key].strip()
    if "voice" in data:
        out["voice"] = _require_int(data["voice"], f"{context}.voice", minimum=1)
    tolerance = op_tolerance
    if "tolerance" in data:
        tolerance = _require_number(
            data["tolerance"], f"{context}.tolerance", minimum=0.0
        )
    out["tolerance"] = (
        DEFAULT_MATCH_TOLERANCE if tolerance is None else float(tolerance)
    )
    return out


def _normalize_operation(raw: Any, index: int) -> dict[str, Any]:
    context = f"corrections.operations[{index}]"
    data = _require_mapping(raw, context)
    _reject_unknown(
        data, frozenset({"op", "match", "set", "event", "tolerance"}), context
    )
    if "op" not in data or not isinstance(data["op"], str):
        raise ValueError(f"{context}: missing string field 'op'")
    op = data["op"].strip().lower()
    op_tolerance: float | None = None
    if "tolerance" in data:
        op_tolerance = _require_number(
            data["tolerance"], f"{context}.tolerance", minimum=0.0
        )
    if op not in {"update", "add", "remove"}:
        raise ValueError(
            f"{context}: unknown op {op!r}; expected 'update', 'add' or 'remove'"
        )
    if op == "add":
        if "event" not in data:
            raise ValueError(f"{context}: 'add' requires 'event'")
        if "match" in data or "set" in data:
            raise ValueError(f"{context}: 'add' accepts only 'event'")
        return {
            "op": "add",
            "event": _normalize_event(
                data["event"], partial=False, context=f"{context}.event"
            ),
        }
    if "match" not in data:
        raise ValueError(f"{context}: {op!r} requires 'match'")
    match = _normalize_match(
        data["match"], f"{context}.match", op_tolerance
    )
    if op == "remove":
        if "set" in data or "event" in data:
            raise ValueError(f"{context}: 'remove' accepts only 'match'")
        return {"op": "remove", "match": match}
    if "set" not in data:
        raise ValueError(f"{context}: 'update' requires 'set'")
    if "event" in data:
        raise ValueError(f"{context}: 'update' accepts 'match' and 'set'")
    return {
        "op": "update",
        "match": match,
        "set": _normalize_event(
            data["set"], partial=True, context=f"{context}.set"
        ),
    }


def _normalize_repeat(raw: Any, index: int) -> dict[str, Any]:
    context = f"corrections.repeat_markers[{index}]"
    data = _require_mapping(raw, context)
    _reject_unknown(data, _REPEAT_FIELDS, context)
    if "bar" not in data or "direction" not in data:
        raise ValueError(f"{context}: missing required 'bar' and/or 'direction'")
    bar = _require_int(data["bar"], f"{context}.bar", minimum=0)
    direction = data["direction"]
    if not isinstance(direction, str):
        raise ValueError(
            f"{context}.direction: expected a string, got {direction!r}"
        )
    direction = direction.strip().lower()
    if direction not in {"forward", "backward"}:
        raise ValueError(
            f"{context}.direction: must be 'forward' or 'backward', got {direction!r}"
        )
    times = data.get("times")
    if times is not None:
        times = _require_int(times, f"{context}.times", minimum=1)
    # Validate through RepeatMark as well.
    RepeatMark(bar, direction, times)
    return {"bar": bar, "direction": direction, "times": times}


def validate_corrections(raw: Any) -> dict[str, Any]:
    """Validate a corrections mapping and return a normalized copy.

    Raises ``ValueError`` with a path-qualified message on unknown keys or
    invalid types/values.  Bar/section range checks against a specific score
    are performed by :func:`apply_corrections`.
    """

    data = _require_mapping(raw, "corrections")
    _reject_unknown(data, _TOP_LEVEL_KEYS, "corrections")
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    if "schema_version" in data:
        version = _require_int(data["schema_version"], "corrections.schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"corrections.schema_version: unsupported version {version}; "
                f"expected {SCHEMA_VERSION}"
            )
        out["schema_version"] = version
    for key in ("description", "comment"):
        if key in data:
            if not isinstance(data[key], str):
                raise ValueError(
                    f"corrections.{key}: expected a string, got {data[key]!r}"
                )
            if key == "description":
                out["description"] = data[key]

    if "events" in data and "replace_events" in data:
        raise ValueError(
            "corrections: use only one of 'events' or 'replace_events'"
        )
    raw_events = data.get("events", data.get("replace_events"))
    if "events" in data or "replace_events" in data:
        if not isinstance(raw_events, Sequence) or isinstance(
            raw_events, (str, bytes)
        ):
            raise ValueError("corrections.events: expected a list of event objects")
        out["events"] = [
            _normalize_event(item, partial=False, context=f"corrections.events[{index}]")
            for index, item in enumerate(raw_events)
        ]

    if "operations" in data and "ops" in data:
        raise ValueError("corrections: use only one of 'operations' or 'ops'")
    raw_ops = data.get("operations", data.get("ops"))
    if "operations" in data or "ops" in data:
        if not isinstance(raw_ops, Sequence) or isinstance(raw_ops, (str, bytes)):
            raise ValueError("corrections.operations: expected a list of operation objects")
        out["operations"] = [
            _normalize_operation(item, index) for index, item in enumerate(raw_ops)
        ]

    if "repeats" in data and "repeat_markers" in data:
        raise ValueError(
            "corrections: use only one of 'repeats' or 'repeat_markers'"
        )
    raw_repeats = data.get("repeats", data.get("repeat_markers"))
    if "repeats" in data or "repeat_markers" in data:
        if not isinstance(raw_repeats, Sequence) or isinstance(
            raw_repeats, (str, bytes)
        ):
            raise ValueError(
                "corrections.repeat_markers: expected a list of marker objects"
            )
        repeats = [
            _normalize_repeat(item, index)
            for index, item in enumerate(raw_repeats)
        ]
        seen: set[tuple[int, str]] = set()
        for item in repeats:
            key = (int(item["bar"]), str(item["direction"]))
            if key in seen:
                raise ValueError(
                    f"corrections.repeat_markers: duplicate marker {key}"
                )
            seen.add(key)
        out["repeat_markers"] = repeats

    if "pickup_beats" in data:
        out["pickup_beats"] = _require_number(
            data["pickup_beats"], "corrections.pickup_beats", minimum=0.0
        )
    return out


def load_corrections(path: str | Path) -> dict[str, Any]:
    """Load and validate a corrections JSON file."""

    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"corrections file not found: {file_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid corrections JSON in {file_path}: {exc}"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not read corrections file {file_path}: {exc}") from exc
    return validate_corrections(raw)


# ---------------------------------------------------------------------------
# Working event representation and rebuild
# ---------------------------------------------------------------------------
@dataclass
class _WorkingEvent:
    bar: int
    beat_offset: float
    duration_beats: float | None
    group: str
    pad: str
    midi_note: int | None = None
    sticking: str = "R"
    accent: bool = False
    ghost: bool = False
    voice: int = 1
    notehead: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _meta_key(bar: int, offset: float, group: str, pad: str, voice: int) -> tuple[Any, ...]:
    return (int(bar), round(float(offset), 4), str(group), str(pad), int(voice))


def _record_meta(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: copy.deepcopy(record.get(key))
        for key in (
            "printed_bar",
            "class_name",
            "confidence",
            "staff_position",
            "system_index",
            "box",
        )
    }


def _event_from_mapping(
    data: Mapping[str, Any], *, meta: dict[str, Any] | None = None
) -> _WorkingEvent:
    return _WorkingEvent(
        bar=int(data["bar"]),
        beat_offset=float(data["beat_offset"]),
        duration_beats=(
            None
            if data.get("duration_beats") is None
            else float(data["duration_beats"])
        ),
        group=str(data["group"]),
        pad=str(data["pad"]),
        midi_note=(
            None if data.get("midi_note") is None else int(data["midi_note"])
        ),
        sticking=str(data.get("sticking", "R")).upper(),
        accent=bool(data.get("accent", False)),
        ghost=bool(data.get("ghost", False)),
        voice=int(data.get("voice", 1)),
        notehead=data.get("notehead"),
        meta=dict(meta or {}),
    )


def _build_voice_lookup(profile: Any, original_events: Sequence[ScoreEvent]) -> dict[tuple[str, str], int]:
    lookup: dict[tuple[str, str], int] = {}
    for anchors in DEFAULT_VOICE_MAP.values():
        for _position, spec in anchors:
            mapped = profile.lookup_note(int(spec.midi_note))
            if mapped.group == spec.group and mapped.pad == spec.pad:
                lookup.setdefault((spec.group, spec.pad), int(spec.midi_note))
    for event in original_events:
        mapped = profile.lookup_note(int(event.midi_note))
        if mapped.group == event.target_group and mapped.pad == event.target_pad:
            lookup.setdefault((event.target_group, event.target_pad), int(event.midi_note))
    return lookup


def _resolve_voice(
    event: _WorkingEvent,
    profile: Any,
    lookup: Mapping[tuple[str, str], int],
    context: str,
) -> int:
    group = event.group.strip()
    pad = event.pad.strip()
    if not group or not pad:
        raise ValueError(f"{context}: group and pad must be non-empty")
    midi = event.midi_note
    if midi is None:
        key = (group, pad)
        if key not in lookup:
            raise ValueError(
                f"{context}: midi_note is required for unknown voice {group}/{pad} "
                f"in profile {profile.name!r}"
            )
        midi = int(lookup[key])
    mapped = profile.lookup_note(int(midi))
    if mapped.group == "unmapped":
        raise ValueError(
            f"{context}: MIDI note {midi} is not in profile {profile.name!r}"
        )
    if mapped.group != group or mapped.pad != pad:
        raise ValueError(
            f"{context}: voice {group}/{pad} does not match profile "
            f"{profile.name!r} for MIDI note {midi} "
            f"(maps to {mapped.group}/{mapped.pad})"
        )
    event.group = group
    event.pad = pad
    event.midi_note = int(midi)
    return int(midi)


def _has_notated_type(duration: float, tuplet: TupletInfo | None = None) -> bool:
    type_name, _dots = describe_notated_duration(float(duration), tuplet)
    return type_name is not None


def _typed_explicit_duration(duration: float, context: str) -> bool:
    """Validate explicit duration; return True when it needs triplet notation."""

    if _has_notated_type(duration, None):
        return False
    if _has_notated_type(duration, TupletInfo(3, 2, "middle")):
        return True
    raise ValueError(
        f"{context}: duration_beats {duration!r} is not a representable standard "
        "or triplet note value"
    )


def _typed_derived_duration(
    gap: float, grid_per_beat: int
) -> tuple[float, bool]:
    if _has_notated_type(gap, None):
        return float(gap), False
    if _has_notated_type(gap, TupletInfo(3, 2, "middle")):
        return float(gap), True
    value, is_triplet = _choose_notatable_duration(gap, grid_per_beat)
    if value <= 0.0:
        value = max(1.0 / float(max(1, grid_per_beat)), 1e-9)
        is_triplet = False
    # Confirm the chosen value is typed; fall back to the smallest grid step.
    if _has_notated_type(value, None):
        return float(value), False
    if _has_notated_type(value, TupletInfo(3, 2, "middle")):
        return float(value), True
    step = 1.0 / float(max(1, grid_per_beat))
    return float(step), False


def _match_one(
    events: Sequence[_WorkingEvent], match: Mapping[str, Any], context: str
) -> tuple[int, _WorkingEvent]:
    tolerance = float(match.get("tolerance", DEFAULT_MATCH_TOLERANCE))
    candidates: list[tuple[int, _WorkingEvent]] = []
    for index, event in enumerate(events):
        if int(event.bar) != int(match["bar"]):
            continue
        if abs(float(event.beat_offset) - float(match["beat_offset"])) > tolerance + 1e-9:
            continue
        if "group" in match and event.group != match["group"]:
            continue
        if "pad" in match and event.pad != match["pad"]:
            continue
        if "voice" in match and int(event.voice) != int(match["voice"]):
            continue
        candidates.append((index, event))
    if not candidates:
        raise ValueError(f"{context}: no event matches {dict(match)}")
    if len(candidates) > 1:
        raise ValueError(
            f"{context}: match is ambiguous ({len(candidates)} events match "
            f"{dict(match)}); add group/pad/voice or tighten tolerance"
        )
    return candidates[0]


def _assign_tuplets(
    bar_onsets: list[dict[str, Any]],
    grid_per_beat: int,
    next_group_id: int,
) -> int:
    """Assign deterministic tuplet positions/group ids to triplet onsets."""

    if not bar_onsets:
        return next_group_id
    step = 1.0 / float(grid_per_beat)
    triplet_step_units = float(grid_per_beat) / 3.0
    tolerance_units = max(0.01, min(0.04, 0.5 * step)) * float(grid_per_beat)
    assigned: dict[int, tuple[int, str]] = {}
    ordered = sorted(bar_onsets, key=lambda item: item["offset"])
    index = 0
    while index + 2 < len(ordered):
        a, b, c = ordered[index], ordered[index + 1], ordered[index + 2]
        if not (a["triplet"] and b["triplet"] and c["triplet"]):
            index += 1
            continue
        d1 = (float(b["offset"]) - float(a["offset"])) * float(grid_per_beat)
        d2 = (float(c["offset"]) - float(b["offset"])) * float(grid_per_beat)
        if (
            abs(d1 - triplet_step_units) <= tolerance_units
            and abs(d2 - triplet_step_units) <= tolerance_units
        ):
            group_id = next_group_id
            next_group_id += 1
            assigned[id(a)] = (group_id, "start")
            assigned[id(b)] = (group_id, "middle")
            assigned[id(c)] = (group_id, "stop")
            a["done"] = b["done"] = c["done"] = True
            index += 3
        else:
            index += 1
    # Remaining partial runs of triplet-required onsets.
    run: list[dict[str, Any]] = []
    def _flush() -> None:
        nonlocal next_group_id
        if not run:
            return
        group_id = next_group_id
        next_group_id += 1
        if len(run) == 1:
            positions = ["start-stop"]
        else:
            positions = ["start"] + ["middle"] * (len(run) - 2) + ["stop"]
        for item, position in zip(run, positions):
            assigned[id(item)] = (group_id, position)
        run.clear()

    for item in ordered:
        if item.get("done"):
            _flush()
            continue
        if not item["triplet"]:
            _flush()
            continue
        run.append(item)
    _flush()
    for item in ordered:
        item["tuplet"] = assigned.get(id(item))
    return next_group_id


def _build_score(
    base: Score,
    working: list[_WorkingEvent],
    *,
    profile: Any,
    lookup: Mapping[tuple[str, str], int],
    repeats: Sequence[RepeatMark],
    pickup_beats: float,
    source_label: str,
) -> tuple[Score, list[ScoreEvent], list[int], list[str], list[_WorkingEvent]]:
    bar_beats = beats_per_bar(base.time_sig_num, base.time_sig_den)
    bars = int(base.bars)
    if pickup_beats > bar_beats + 1e-9:
        raise ValueError(
            f"corrections.pickup_beats: {pickup_beats:g} exceeds bar length "
            f"{bar_beats:g}"
        )

    def _limit(bar: int) -> float:
        if int(bar) == 0 and pickup_beats > 0.0:
            return float(pickup_beats)
        return float(bar_beats)

    warnings: list[str] = []
    resolved: list[_WorkingEvent] = []
    for index, event in enumerate(working):
        context = f"corrections event[{index}]"
        if not 0 <= int(event.bar) < bars:
            raise ValueError(
                f"{context}: bar {event.bar} out of range 0..{bars - 1}"
            )
        limit = _limit(int(event.bar))
        if event.beat_offset < 0.0 or event.beat_offset >= limit - 1e-9:
            raise ValueError(
                f"{context}: beat_offset {event.beat_offset:g} is outside bar "
                f"{event.bar} ({limit:g} beats)"
            )
        _resolve_voice(event, profile, lookup, context)
        if event.sticking not in {"R", "L", "F"}:
            raise ValueError(f"{context}: invalid sticking {event.sticking!r}")
        if event.voice < 1:
            raise ValueError(f"{context}: voice must be >= 1")
        if event.duration_beats is not None:
            if event.duration_beats <= 0.0 or not math.isfinite(event.duration_beats):
                raise ValueError(
                    f"{context}: duration_beats must be positive, got "
                    f"{event.duration_beats!r}"
                )
            if event.beat_offset + event.duration_beats > limit + 1e-3:
                raise ValueError(
                    f"{context}: duration_beats {event.duration_beats:g} extends "
                    f"past bar {event.bar} end ({limit:g} beats)"
                )
            _typed_explicit_duration(event.duration_beats, context)
        resolved.append(copy.copy(event))

    # Reject exact duplicate hits.
    seen_duplicates: set[tuple[Any, ...]] = set()
    for event in resolved:
        key = _meta_key(
            event.bar, event.beat_offset, event.group, event.pad, event.voice
        )
        if key in seen_duplicates:
            raise ValueError(
                f"corrections: duplicate event at bar {event.bar} offset "
                f"{event.beat_offset:g} for {event.group}/{event.pad} voice {event.voice}"
            )
        seen_duplicates.add(key)

    grid = int(base.subdivisions_per_beat)
    step = 1.0 / float(max(1, grid))
    # Group onset positions per (bar, voice) and compute effective durations.
    groups: dict[tuple[int, int], dict[float, list[_WorkingEvent]]] = {}
    for event in resolved:
        key = (int(event.bar), int(event.voice))
        groups.setdefault(key, {}).setdefault(round(float(event.beat_offset), 9), []).append(event)

    next_group_id = 0
    onset_infos_by_bar_voice: dict[tuple[int, int], list[dict[str, Any]]] = {}
    onset_durations: dict[tuple[int, int, float], tuple[float, bool]] = {}
    for (bar, voice), by_offset in sorted(groups.items()):
        offsets = sorted(by_offset)
        limit = _limit(bar)
        infos: list[dict[str, Any]] = []
        for index, offset in enumerate(offsets):
            events_at = by_offset[offset]
            next_offset = offsets[index + 1] if index + 1 < len(offsets) else limit
            gap = max(step, float(next_offset) - float(offset))
            explicit_values: list[float] = []
            for event in events_at:
                if event.duration_beats is not None:
                    explicit_values.append(float(event.duration_beats))
            if explicit_values:
                if any(
                    abs(value - explicit_values[0]) > 1e-6
                    for value in explicit_values[1:]
                ):
                    raise ValueError(
                        f"corrections: simultaneous chord events at bar {bar} "
                        f"offset {offset:g} have conflicting duration_beats"
                    )
                duration = explicit_values[0]
                is_triplet = _typed_explicit_duration(duration, f"bar {bar} offset {offset:g}")
                if duration > gap + 1e-6:
                    warnings.append(
                        f"correction: bar {bar} offset {offset:g} duration "
                        f"{duration:g} clamped to next onset ({gap:g})"
                    )
                duration = min(duration, gap)
            else:
                duration, is_triplet = _typed_derived_duration(gap, grid)
                duration = min(float(duration), gap)
            duration = round(max(float(duration), 1e-9), 9)
            if _has_notated_type(duration, None):
                is_triplet = False
            elif _has_notated_type(duration, TupletInfo(3, 2, "middle")):
                is_triplet = True
            else:
                # Re-normalize after clamping if rounding broke the type.
                duration, is_triplet = _typed_derived_duration(duration, grid)
            offset_key = round(float(offset), 9)
            onset_durations[(bar, voice, offset_key)] = (duration, is_triplet)
            infos.append(
                {
                    "offset": float(offset),
                    "triplet": bool(is_triplet),
                    "duration": float(duration),
                    "done": False,
                }
            )
        onset_infos_by_bar_voice[(bar, voice)] = infos

    # Assign tuplet groups in bar/voice order.
    for key in sorted(onset_infos_by_bar_voice):
        infos = onset_infos_by_bar_voice[key]
        next_group_id = _assign_tuplets(infos, grid, next_group_id)
        for info in infos:
            offset_key = round(float(info["offset"]), 9)
            duration, _ = onset_durations[(key[0], key[1], offset_key)]
            onset_durations[(key[0], key[1], offset_key)] = (
                duration,
                bool(info["tuplet"] is not None),
            )
            onset_infos_by_bar_voice[key] = infos

    tuplet_lookup: dict[tuple[int, int, float], tuple[int, str] | None] = {}
    for (bar, voice), infos in onset_infos_by_bar_voice.items():
        for info in infos:
            tuplet_lookup[(bar, voice, round(float(info["offset"]), 9))] = info.get(
                "tuplet"
            )

    # Build ScoreEvents in deterministic order.
    sorted_events = sorted(
        resolved,
        key=lambda ev: (
            int(ev.bar),
            int(ev.voice),
            float(ev.beat_offset),
            ev.group,
            ev.pad,
            int(ev.midi_note or 0),
            ev.sticking,
        ),
    )
    score_events: list[ScoreEvent] = []
    seen_onsets: set[tuple[int, int, float]] = set()
    for event in sorted_events:
        offset_key = round(float(event.beat_offset), 9)
        duration, _is_triplet = onset_durations[
            (int(event.bar), int(event.voice), offset_key)
        ]
        tuplet_pair = tuplet_lookup.get(
            (int(event.bar), int(event.voice), offset_key)
        )
        tuplet = None
        if tuplet_pair is not None:
            group_id, position = tuplet_pair
            tuplet = TupletInfo(3, 2, position, group_id=group_id)
        onset_key = (int(event.bar), int(event.voice), offset_key)
        is_chord = onset_key in seen_onsets
        seen_onsets.add(onset_key)
        score_events.append(
            ScoreEvent(
                bar=int(event.bar),
                beat_offset=round(float(event.beat_offset), 6),
                duration_beats=round(float(duration), 6),
                target_group=event.group,
                target_pad=event.pad,
                midi_note=int(event.midi_note or 0),
                sticking=event.sticking,
                accent=bool(event.accent),
                ghost=bool(event.ghost),
                notehead=event.notehead,
                voice=int(event.voice),
                chord=bool(is_chord),
                tuplet=tuplet,
            )
        )

    # Explicit whole-measure rests for empty measures (matches assembly).
    bars_with_events = {int(ev.bar) for ev in score_events}
    rests: list[ScoreRest] = []
    empty_bars: list[int] = []
    for bar in range(bars):
        if bar not in bars_with_events:
            empty_bars.append(bar)
            rests.append(
                ScoreRest(
                    bar=int(bar),
                    beat_offset=0.0,
                    duration_beats=float(_limit(bar)),
                    voice=1,
                    whole_measure=True,
                )
            )
    repeat_tuple = tuple(repeats)
    notes_tail = (
        f" corrections={source_label} events={len(score_events)} "
        f"measures={bars} repeats={len(repeat_tuple)}"
    )
    score = Score(
        name=base.name,
        description=base.description,
        time_sig_num=int(base.time_sig_num),
        time_sig_den=int(base.time_sig_den),
        bars=int(base.bars),
        pickup_beats=float(pickup_beats),
        subdivisions_per_beat=int(base.subdivisions_per_beat),
        events=tuple(score_events),
        rests=tuple(rests),
        repeats=repeat_tuple,
        tempo_bpm=base.tempo_bpm,
        book=base.book,
        page=base.page,
        source_path=base.source_path,
        tags=base.tags,
        notes=(base.notes + notes_tail).strip(),
    )

    # Build event records with preserved metadata where possible.
    reverse_printed: dict[int, int] = {}
    return score, score_events, empty_bars, warnings, resolved  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Summary / rhythm summary / records
# ---------------------------------------------------------------------------
def _reverse_printed_map(rhythm: Mapping[str, Any]) -> dict[int, int]:
    out: dict[int, int] = {}
    raw = rhythm.get("printed_to_final_bar") or {}
    if isinstance(raw, Mapping):
        for printed, final in raw.items():
            try:
                out.setdefault(int(final), int(printed))
            except (TypeError, ValueError):
                continue
    return out


def _build_event_records(
    score_events: Sequence[ScoreEvent],
    resolved: Sequence[_WorkingEvent],
    rhythm: Mapping[str, Any],
) -> list[dict[str, Any]]:
    reverse_printed = _reverse_printed_map(rhythm)
    # Align sorted resolved events with score events (both sorted same order).
    ordered = sorted(
        resolved,
        key=lambda ev: (
            int(ev.bar),
            int(ev.voice),
            float(ev.beat_offset),
            ev.group,
            ev.pad,
            int(ev.midi_note or 0),
            ev.sticking,
        ),
    )
    records: list[dict[str, Any]] = []
    for event, meta_event in zip(score_events, ordered):
        meta = meta_event.meta
        type_name, dots = describe_notated_duration(
            float(event.duration_beats), event.tuplet
        )
        tuplet = event.tuplet
        printed_bar = meta.get("printed_bar")
        if printed_bar is None:
            printed_bar = reverse_printed.get(int(event.bar), int(event.bar))
        records.append(
            {
                "bar": int(event.bar),
                "printed_bar": int(printed_bar),
                "beat_offset": round(float(event.beat_offset), 6),
                "group": event.target_group,
                "pad": event.target_pad,
                "midi_note": int(event.midi_note),
                "sticking": event.sticking,
                "accent": bool(event.accent),
                "ghost": bool(event.ghost),
                "class_name": meta.get("class_name") or "",
                "confidence": (
                    1.0 if meta.get("confidence") is None else meta.get("confidence")
                ),
                "staff_position": (
                    0.0
                    if meta.get("staff_position") is None
                    else meta.get("staff_position")
                ),
                "system_index": (
                    0 if meta.get("system_index") is None else meta.get("system_index")
                ),
                "box": meta.get("box") if meta.get("box") is not None else [],
                "duration_beats": round(float(event.duration_beats), 6),
                "voice": int(event.voice),
                "chord": bool(event.chord),
                "notehead": resolve_notehead(event.target_group, event.notehead),
                "note_type": type_name,
                "dots": int(dots),
                "tuplet_group": (
                    None if tuplet is None else int(tuplet.group_id or 0)
                ),
                "tuplet_position": None if tuplet is None else tuplet.position,
                "tuplet_actual_notes": (
                    None if tuplet is None else int(tuplet.actual_notes)
                ),
                "tuplet_normal_notes": (
                    None if tuplet is None else int(tuplet.normal_notes)
                ),
            }
        )
    return records


def _update_rhythm_summary(
    original: Mapping[str, Any],
    score: Score,
    records: Sequence[Mapping[str, Any]],
    repeats: Sequence[RepeatMark],
    *,
    pickup_overridden: bool,
    pickup_final_bar: int | None,
) -> dict[str, Any]:
    rhythm = copy.deepcopy(dict(original or {}))
    duration_counts: dict[str, int] = {}
    note_type_counts: dict[str, int] = {}
    events_per_bar = {str(bar): 0 for bar in range(int(score.bars))}
    triplet_groups: set[int] = set()
    triplet_events = 0
    for event in score.events:
        key = f"{float(event.duration_beats):.6f}".rstrip("0").rstrip(".") or "0"
        duration_counts[key] = duration_counts.get(key, 0) + 1
        type_name, _dots = describe_notated_duration(
            float(event.duration_beats), event.tuplet
        )
        type_key = type_name or "unknown"
        if event.tuplet is not None:
            note_type_counts[f"{type_key} (tuplet)"] = (
                note_type_counts.get(f"{type_key} (tuplet)", 0) + 1
            )
            triplet_groups.add(int(event.tuplet.group_id or 0))
            triplet_events += 1
        else:
            note_type_counts[type_key] = note_type_counts.get(type_key, 0) + 1
        events_per_bar[str(int(event.bar))] = (
            events_per_bar.get(str(int(event.bar)), 0) + 1
        )
    empty_bars = [bar for bar, count in events_per_bar.items() if count == 0]
    rhythm.update(
        {
            "grid_per_beat": int(score.subdivisions_per_beat),
            "bar_beats": float(score.bar_beats),
            "voice_count": len({int(e.voice) for e in score.events}) or 1,
            "duration_distribution": {
                key: int(duration_counts[key])
                for key in sorted(duration_counts, key=lambda item: float(item))
            },
            "note_type_distribution": {
                key: int(note_type_counts[key])
                for key in sorted(note_type_counts)
            },
            "triplet_groups": len(triplet_groups),
            "triplet_events": int(triplet_events),
            "events_per_bar": events_per_bar,
            "empty_bars": [int(bar) for bar in empty_bars],
            "empty_bar_count": len(empty_bars),
            "full_bar_rest_bars": [int(bar) for bar in empty_bars],
            "expanded_bars": int(score.bars),
            "repeat_markers": [mark.to_dict() for mark in repeats],
            "repeat_forward_bars": [
                int(mark.bar) for mark in repeats if mark.direction == "forward"
            ],
            "repeat_backward_bars": [
                int(mark.bar) for mark in repeats if mark.direction == "backward"
            ],
            "repeat_marker_count": len(repeats),
            "events_per_bar_min": min(events_per_bar.values()) if events_per_bar else 0,
            "events_per_bar_max": max(events_per_bar.values()) if events_per_bar else 0,
        }
    )
    rhythm.setdefault("printed_bars", int(score.bars))
    rhythm.setdefault("printed_empty_bars", [])
    pickup = dict(rhythm.get("pickup") or {})
    if pickup_overridden:
        if score.pickup_beats > 0.0:
            pickup["detected"] = True
            pickup.setdefault("printed_bar", 0)
            pickup.setdefault("final_bar", 0)
            pickup.setdefault("implicit_measure", True)
        else:
            pickup["detected"] = False
            pickup["printed_bar"] = None
            pickup["final_bar"] = None
            pickup["implicit_measure"] = False
        pickup["beats"] = round(float(score.pickup_beats), 6)
    if pickup.get("final_bar") is not None:
        pickup_bar = int(pickup["final_bar"])
        pickup["triplet"] = any(
            event.tuplet is not None and int(event.bar) == pickup_bar
            for event in score.events
        )
    if pickup or pickup_overridden:
        rhythm["pickup"] = pickup
    return rhythm


# ---------------------------------------------------------------------------
# Public apply / template APIs
# ---------------------------------------------------------------------------
def _target_score(target: Any) -> tuple[Score, Any]:
    if isinstance(target, AssemblyResult):
        score = target.score if target.score is not None else score_from_chart(target.chart)
        return score, target
    if isinstance(target, Score):
        return target, None
    if hasattr(target, "events") and hasattr(target, "bars") and not isinstance(
        target, Score
    ):
        try:
            from drum_bench.charts.model import Chart
        except Exception:  # pragma: no cover
            Chart = None  # type: ignore
        if Chart is not None and isinstance(target, Chart):
            return score_from_chart(target), target
    raise TypeError(
        "apply_corrections expects an AssemblyResult, Score or Chart, got "
        f"{type(target).__name__}"
    )


def apply_corrections(
    target: Any,
    corrections: Any,
    *,
    profile_name: str = "roland_default",
    source: str | None = None,
) -> Any:
    """Apply a corrections JSON mapping/file to an AssemblyResult, Score or Chart.

    Returns the same kind of object rebuilt with corrected events, rests,
    repeats, durations/tuplets and (for AssemblyResult) Chart + event records +
    rhythm summary.  The original object is never mutated.
    """

    if isinstance(corrections, (str, Path)):
        source = str(corrections)
        doc = load_corrections(corrections)
    else:
        doc = validate_corrections(corrections)

    base_score, original_target = _target_score(target)
    profile = load_kit_profile(profile_name)
    lookup = _build_voice_lookup(profile, base_score.events)

    # Metadata keyed from existing event records (AssemblyResult) or fallback.
    meta_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    if isinstance(target, AssemblyResult) and target.event_records:
        for record in target.event_records:
            key = _meta_key(
                int(record.get("bar", 0)),
                float(record.get("beat_offset", 0.0)),
                str(record.get("group", "")),
                str(record.get("pad", "")),
                int(record.get("voice", 1) or 1),
            )
            meta_by_key.setdefault(key, _record_meta(record))

    # Existing events as working events (explicit durations preserved).
    working: list[_WorkingEvent] = []
    for event in base_score.events:
        key = _meta_key(
            event.bar, event.beat_offset, event.target_group, event.target_pad, event.voice
        )
        working.append(
            _WorkingEvent(
                bar=int(event.bar),
                beat_offset=float(event.beat_offset),
                duration_beats=float(event.duration_beats),
                group=event.target_group,
                pad=event.target_pad,
                midi_note=int(event.midi_note),
                sticking=event.sticking,
                accent=bool(event.accent),
                ghost=bool(event.ghost),
                voice=int(event.voice),
                notehead=event.notehead,
                meta=copy.deepcopy(meta_by_key.get(key, {})),
            )
        )
    before_snapshot = [
        (
            _meta_key(ev.bar, ev.beat_offset, ev.group, ev.pad, ev.voice),
            round(float(ev.duration_beats or 0.0), 4),
            ev.sticking,
            bool(ev.accent),
            bool(ev.ghost),
        )
        for ev in working
    ]
    events_before = len(working)

    if "events" in doc:
        working = []
        for data in doc["events"]:
            key = _meta_key(
                data["bar"],
                data["beat_offset"],
                data["group"],
                data["pad"],
                int(data.get("voice", 1)),
            )
            # Atlas normalize midi/profiles during rebuild; inherit metadata.
            working.append(
                _event_from_mapping(data, meta=copy.deepcopy(meta_by_key.get(key, {})))
            )

    op_counts = {"add": 0, "update": 0, "remove": 0}
    for index, operation in enumerate(doc.get("operations", ())):
        context = f"corrections.operations[{index}]"
        op = operation["op"]
        if op == "add":
            working.append(_event_from_mapping(operation["event"]))
            op_counts["add"] += 1
        else:
            event_index, existing = _match_one(working, operation["match"], context)
            if op == "remove":
                working.pop(event_index)
                op_counts["remove"] += 1
            elif op == "update":
                changes = operation["set"]
                if "bar" in changes:
                    existing.bar = int(changes["bar"])
                if "beat_offset" in changes:
                    existing.beat_offset = float(changes["beat_offset"])
                if "duration_beats" in changes:
                    existing.duration_beats = float(changes["duration_beats"])
                if "group" in changes:
                    existing.group = changes["group"]
                if "pad" in changes:
                    existing.pad = changes["pad"]
                if "midi_note" in changes:
                    existing.midi_note = int(changes["midi_note"])
                elif "group" in changes or "pad" in changes:
                    # Re-resolve midi for a new voice unless explicitly given.
                    existing.midi_note = None
                for key in ("sticking", "accent", "ghost", "voice", "notehead"):
                    if key in changes:
                        setattr(existing, key, changes[key])
                op_counts["update"] += 1

    # Repeats and pickup.
    if "repeat_markers" in doc:
        repeats = tuple(
            RepeatMark(item["bar"], item["direction"], item["times"])
            for item in doc["repeat_markers"]
        )
    else:
        repeats = tuple(base_score.repeats)
    if "pickup_beats" in doc:
        pickup_beats = float(doc["pickup_beats"])
    else:
        pickup_beats = float(base_score.pickup_beats)
    pickup_overridden = "pickup_beats" in doc

    source_label = source or "inline"
    built = _build_score(
        base_score,
        working,
        profile=profile,
        lookup=lookup,
        repeats=repeats,
        pickup_beats=pickup_beats,
        source_label=source_label,
    )
    score, _score_events, _empty_bars, warnings, resolved = built

    # Summary/diff.
    after_snapshot = [
        (
            _meta_key(ev.bar, ev.beat_offset, ev.group, ev.pad, ev.voice),
            round(float(ev.duration_beats or 0.0), 4),
            ev.sticking,
            bool(ev.accent),
            bool(ev.ghost),
        )
        for ev in resolved
    ]
    before_keys = {item[0] for item in before_snapshot}
    after_keys = {item[0] for item in after_snapshot}
    before_map = {item[0]: item[1:] for item in before_snapshot}
    after_map = {item[0]: item[1:] for item in after_snapshot}
    if "events" in doc:
        events_added = len(after_keys - before_keys)
        events_removed = len(before_keys - after_keys)
        events_modified = sum(
            1
            for key in (before_keys & after_keys)
            if before_map[key] != after_map[key]
        )
    else:
        events_added = int(op_counts["add"])
        events_removed = int(op_counts["remove"])
        events_modified = int(op_counts["update"])
    summary = {
        "applied": True,
        "source": source,
        "schema_version": int(doc.get("schema_version", SCHEMA_VERSION)),
        "full_event_replacement": "events" in doc,
        "operations": {
            "total": len(doc.get("operations", ())),
            **op_counts,
        },
        "events_before": int(events_before),
        "events_after": len(score.events),
        "events_added": int(events_added),
        "events_removed": int(events_removed),
        "events_modified": int(events_modified),
        "repeats_overridden": "repeat_markers" in doc,
        "repeat_markers_before": len(base_score.repeats),
        "repeat_markers_after": len(score.repeats),
        "repeats_changed": tuple(
            (r.bar, r.direction, r.times) for r in base_score.repeats
        )
        != tuple((r.bar, r.direction, r.times) for r in score.repeats),
        "pickup_beats_overridden": bool(pickup_overridden),
        "pickup_beats_before": float(base_score.pickup_beats),
        "pickup_beats_after": float(score.pickup_beats),
        "pickup_beats_changed": abs(float(base_score.pickup_beats) - float(score.pickup_beats)) > 1e-9,
        "warnings": list(warnings),
    }

    if isinstance(target, Score):
        return score

    # Chart model detection for Chart targets.
    if not isinstance(target, AssemblyResult):
        try:
            from drum_bench.charts.model import Chart, ChartEvent as _ChartEvent
        except Exception as exc:  # pragma: no cover
            raise TypeError(f"unsupported correction target {type(target).__name__}") from exc
        chart_events = tuple(
            _ChartEvent(
                bar=int(event.bar),
                beat_offset=float(event.beat_offset),
                target_group=event.target_group,
                target_pad=event.target_pad,
                sticking=event.sticking,
                accent=bool(event.accent),
                ghost=bool(event.ghost),
                midi_note=int(event.midi_note),
                velocity=None,
                duration_beats=float(event.duration_beats),
            )
            for event in score.events
        )
        return Chart(
            id=getattr(target, "id", ""),
            name=getattr(target, "name", score.name),
            description=getattr(target, "description", score.description),
            time_sig_num=int(score.time_sig_num),
            time_sig_den=int(score.time_sig_den),
            bars=int(score.bars),
            subdivisions_per_beat=int(score.subdivisions_per_beat),
            events=chart_events,
            tempo_bpm=score.tempo_bpm,
            book=score.book,
            page=score.page,
            source=getattr(target, "source", "omr"),
            source_path=score.source_path,
            tags=score.tags,
            notes=score.notes,
        )

    # AssemblyResult rebuild.
    from drum_bench.charts.model import Chart, ChartEvent as _ChartEvent

    old_chart = target.chart
    chart_events = tuple(
        _ChartEvent(
            bar=int(event.bar),
            beat_offset=float(event.beat_offset),
            target_group=event.target_group,
            target_pad=event.target_pad,
            sticking=event.sticking,
            accent=bool(event.accent),
            ghost=bool(event.ghost),
            midi_note=int(event.midi_note),
            velocity=None,
            duration_beats=float(event.duration_beats),
        )
        for event in score.events
    )
    chart = Chart(
        id=getattr(old_chart, "id", ""),
        name=old_chart.name,
        description=old_chart.description,
        time_sig_num=int(score.time_sig_num),
        time_sig_den=int(score.time_sig_den),
        bars=int(score.bars),
        subdivisions_per_beat=int(score.subdivisions_per_beat),
        events=chart_events,
        tempo_bpm=score.tempo_bpm,
        book=old_chart.book,
        page=old_chart.page,
        source=getattr(old_chart, "source", "omr"),
        source_path=old_chart.source_path,
        tags=old_chart.tags,
        notes=old_chart.notes,
    )
    old_rhythm = dict(target.rhythm_summary or {})
    records = _build_event_records(score.events, resolved, old_rhythm)
    rhythm = _update_rhythm_summary(
        old_rhythm,
        score,
        records,
        score.repeats,
        pickup_overridden=pickup_overridden,
        pickup_final_bar=(
            int(rhythm_pickup.get("final_bar"))
            if isinstance((rhythm_pickup := (old_rhythm.get("pickup") or {})), Mapping)
            and rhythm_pickup.get("final_bar") is not None
            else None
        ),
    )
    counts = dict(target.counts or {})
    counts.update(
        {
            "events": len(score.events),
            "bars": int(score.bars),
            "expanded_bars": int(score.bars),
            "empty_bars": len(score.rests),
            "full_bar_rests": len(score.rests),
            "triplet_groups": int(rhythm.get("triplet_groups", 0)),
            "triplet_events": int(rhythm.get("triplet_events", 0)),
            "repeat_markers": len(score.repeats),
            "pickup_bars": int(1 if score.pickup_beats > 0 else 0),
        }
    )
    new_warnings = tuple(target.warnings or ()) + tuple(warnings)
    result = AssemblyResult(
        chart=chart,
        events=chart_events,
        event_records=tuple(records),
        counts=counts,
        warnings=new_warnings,
        detection_assignments=target.detection_assignments,
        score=score,
        rhythm_summary=rhythm,
        repeat_markers=score.repeats,
        corrections_summary=summary,
    )
    return result


def build_corrections_template(target: Any) -> dict[str, Any]:
    """Build a ready-to-edit corrections JSON template for *target*."""

    score, _original = _target_score(target)
    events = []
    for event in score.events:
        events.append(
            {
                "bar": int(event.bar),
                "beat_offset": round(float(event.beat_offset), 6),
                "duration_beats": round(float(event.duration_beats), 6),
                "group": event.target_group,
                "pad": event.target_pad,
                "midi_note": int(event.midi_note),
                "sticking": event.sticking,
                "accent": bool(event.accent),
                "ghost": bool(event.ghost),
                "voice": int(event.voice),
                "notehead": resolve_notehead(event.target_group, event.notehead),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "OMR corrections template. Edit 'events' for a full replacement, "
            "or keep 'events' and add granular 'operations' (update/add/remove), "
            "'repeat_markers' and/or 'pickup_beats', then re-run scan_page "
            "with --corrections PATH."
        ),
        "events": events,
        "operations": [],
        "repeat_markers": [mark.to_dict() for mark in score.repeats],
        "pickup_beats": round(float(score.pickup_beats), 6),
    }


def write_corrections_template(path: str | Path, target: Any) -> Path:
    """Write a corrections template JSON file and return its path."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_corrections_template(target)
    file_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return file_path


__all__ = [
    "SCHEMA_VERSION",
    "apply_corrections",
    "build_corrections_template",
    "load_corrections",
    "validate_corrections",
    "write_corrections_template",
]
