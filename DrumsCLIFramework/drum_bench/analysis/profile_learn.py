"""Infer a kit profile from a recorded raw MIDI session.

The learned profile is intentionally conservative: notes are mapped from what
was actually played, unknown notes get a ``note_<number>`` pad identity, and a
pad's ``min_velocity`` noise floor is only raised when the session clearly
contains low outliers.  Pedal controllers are inferred by frequency so a
profile can be written for a module that has no built-in map.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from drum_bench.analysis.dynamics import percentile
from drum_bench.models import HitEvent, KitProfile, MidiEvent, PadSpec, PedalEvent

#: Hits required before a pad's noise floor may be raised.
_NOISE_FLOOR_MIN_HITS = 8

#: Only raise the floor when the quietest hit is below this share of p10.
_NOISE_FLOOR_OUTLIER_RATIO = 0.5

#: The inferred floor is ``p10 * this``, capped to a clearly-quiet band.
_NOISE_FLOOR_P10_RATIO = 0.4
_NOISE_FLOOR_MAX = 12


@dataclass(frozen=True)
class LearnedNote:
    """Velocity statistics for one MIDI note in the recorded session."""

    note: int
    pad: str
    group: str
    zone: str
    hits: int
    vel_min: int
    vel_p10: float
    vel_avg: float
    vel_max: int
    min_velocity: int


@dataclass(frozen=True)
class LearnedProfile:
    """A kit profile inferred from one session, plus provenance statistics."""

    name: str
    description: str
    device_match: tuple[str, ...]
    hihat_cc: int
    hihat_cc_max: int
    hihat_invert: bool
    positional_cc: int | None
    choke_aftertouch: bool
    notes: tuple[LearnedNote, ...]
    #: ``(control, event count)`` pairs sorted by count desc then control.
    controls: tuple[tuple[int, int], ...]


def _most_frequent(
    counts: dict[int, int],
    *,
    exclude: int | None = None,
    minimum: int = 1,
) -> int | None:
    """Return the most frequent control, ties broken toward the lower number."""

    candidates = [
        (control, count)
        for control, count in counts.items()
        if control != exclude and count >= minimum
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (-item[1], item[0]))[0]


def _learned_note(
    note: int,
    velocities: Sequence[int],
    spec: PadSpec | None,
) -> LearnedNote:
    values = [int(value) for value in velocities]
    hits = len(values)
    vel_min = min(values)
    vel_p10 = float(percentile(values, 10.0))
    vel_avg = sum(values) / hits
    vel_max = max(values)

    min_velocity = 0
    if (
        hits >= _NOISE_FLOOR_MIN_HITS
        and vel_p10 > 0.0
        and vel_min < vel_p10 * _NOISE_FLOOR_OUTLIER_RATIO
    ):
        min_velocity = max(
            1,
            min(_NOISE_FLOOR_MAX, int(round(vel_p10 * _NOISE_FLOOR_P10_RATIO))),
        )

    if spec is None:
        pad = group = f"note_{note}"
        zone = "unknown"
    else:
        pad, group, zone = spec.pad, spec.group, spec.zone

    return LearnedNote(
        note=note,
        pad=pad,
        group=group,
        zone=zone,
        hits=hits,
        vel_min=vel_min,
        vel_p10=vel_p10,
        vel_avg=vel_avg,
        vel_max=vel_max,
        min_velocity=min_velocity,
    )


def learn_profile(
    events: Sequence[MidiEvent],
    *,
    name: str,
    base_profile: KitProfile | None = None,
    min_hits: int = 1,
) -> LearnedProfile:
    """Infer a :class:`LearnedProfile` from recorded raw events.

    Velocity percentiles use linear interpolation (the same convention as
    :func:`drum_bench.analysis.dynamics.percentile`).

    Args:
        events: Raw session events (hits, pedal moves and chokes).
        name: Profile name; must not be blank.
        base_profile: Optional existing profile used for pad names and
            controller settings.  Unknown notes still become ``note_<n>``.
        min_hits: Drop notes played fewer than this many times.

    Raises:
        ValueError: if *name* is blank, *min_hits* is below 1, or no note
            survives filtering.
    """

    cleaned_name = str(name or "").strip()
    if not cleaned_name:
        raise ValueError("profile name must not be blank")
    if isinstance(min_hits, bool) or not isinstance(min_hits, int):
        raise ValueError(f"min_hits must be an integer >= 1, got {min_hits!r}")
    if min_hits < 1:
        raise ValueError(f"min_hits must be >= 1, got {min_hits!r}")

    velocities_by_note: dict[int, list[int]] = {}
    pedal_events: list[PedalEvent] = []
    for event in events:
        if isinstance(event, HitEvent):
            velocities_by_note.setdefault(int(event.note), []).append(int(event.velocity))
        elif isinstance(event, PedalEvent):
            pedal_events.append(event)

    notes: list[LearnedNote] = []
    for note in sorted(velocities_by_note):
        velocities = velocities_by_note[note]
        if len(velocities) < min_hits:
            continue
        spec = base_profile.notes.get(note) if base_profile is not None else None
        notes.append(_learned_note(note, velocities, spec))

    if not notes:
        raise ValueError(
            "no notes survived profile learning; record more hits or lower --min-hits"
        )

    control_counts: dict[int, int] = {}
    for event in pedal_events:
        control = int(event.control)
        control_counts[control] = control_counts.get(control, 0) + 1

    controls = tuple(
        sorted(control_counts.items(), key=lambda item: (-item[1], item[0]))
    )

    if base_profile is not None:
        hihat_cc = base_profile.hihat_cc
        hihat_cc_max = base_profile.hihat_cc_max
        positional_cc = base_profile.positional_cc
        hihat_invert = base_profile.hihat_invert
        choke_aftertouch = base_profile.choke_aftertouch
        device_match = base_profile.device_match
    else:
        inferred_hihat = _most_frequent(control_counts)
        hihat_cc = 4 if inferred_hihat is None else inferred_hihat

        hihat_values = [
            int(event.value) for event in pedal_events if int(event.control) == hihat_cc
        ]
        hihat_cc_max = (
            max(1, min(127, max(hihat_values))) if hihat_values else 127
        )
        positional_cc = _most_frequent(control_counts, exclude=hihat_cc, minimum=2)
        hihat_invert = False
        choke_aftertouch = True
        device_match = (cleaned_name,)

    return LearnedProfile(
        name=cleaned_name,
        description="Learned from recorded session data.",
        device_match=tuple(device_match),
        hihat_cc=int(hihat_cc),
        hihat_cc_max=int(hihat_cc_max),
        hihat_invert=bool(hihat_invert),
        positional_cc=None if positional_cc is None else int(positional_cc),
        choke_aftertouch=bool(choke_aftertouch),
        notes=tuple(notes),
        controls=controls,
    )


def learned_profile_to_dict(learned: LearnedProfile) -> dict:
    """Serialize *learned* to the mapping accepted by ``parse_profile_dict``."""

    return {
        "name": learned.name,
        "description": learned.description,
        "device_match": list(learned.device_match),
        "hihat_cc": learned.hihat_cc,
        "hihat_cc_max": learned.hihat_cc_max,
        "hihat_invert": learned.hihat_invert,
        "positional_cc": learned.positional_cc,
        "choke_aftertouch": learned.choke_aftertouch,
        "notes": {
            note.note: {
                "pad": note.pad,
                "group": note.group,
                "zone": note.zone,
                "min_velocity": note.min_velocity,
            }
            for note in learned.notes
        },
    }


__all__ = [
    "LearnedNote",
    "LearnedProfile",
    "learn_profile",
    "learned_profile_to_dict",
]
