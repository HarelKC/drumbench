"""Hands-free pad gestures for driving a drill or monitor session.

A *gesture* is a small burst of hits on one pad (for example two quick
hi-hat pedal taps).  :class:`GestureDetector` turns a stream of MIDI events
into :class:`GestureEvent` actions without owning any timing loop: callers
``feed`` events as they arrive and ``poll`` the detector with the current
nanosecond timestamp to expire pending overlapping gestures.

Overlapping counts
------------------
A pad may be bound to more than one hit count (the defaults bind
``snare_xstick`` to both 2 and 3 hits).  Waiting for the larger count avoids
firing the smaller gesture immediately, so three rapid rim clicks produce the
3-hit ``BPM_UP`` action rather than ``MUTE`` followed by ``BPM_UP``:

* If the hit count reaches the largest binding for the pad, the matching
  gesture fires immediately and the pad buffer is cleared.
* A smaller binding stays pending until either another hit arrives (possibly
  completing a larger binding) or ``poll`` sees that the pad's largest
  binding window has elapsed since the last hit.  On expiry, the largest
  binding whose count is satisfied by the buffered hits fires, and the buffer
  is cleared.  Because the expiry uses the largest window among the pad's
  bindings, the 2-hit rim-click gesture waits 750 ms (the 3-hit window)
  before firing as ``MUTE``.
* Pads with a single binding fire immediately as soon as their exact hit
  count is reached.

Timestamps are caller-supplied nanoseconds; the detector never reads a clock
itself, which keeps it deterministic and easy to test.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from drum_bench.models import HitEvent, MidiEvent


class GestureAction(str, Enum):
    """Action triggered by a recognised pad gesture."""

    PAUSE = "pause"
    BPM_UP = "bpm_up"
    BPM_DOWN = "bpm_down"
    MUTE = "mute"
    QUIT = "quit"


@dataclass(frozen=True, init=False)
class Gesture:
    """One pad gesture binding.

    Fields follow ``(pad, hits, window_ms, action, label)``.  ``window_ms``
    defaults to 450 ms; ``action`` and ``label`` are required.  For
    convenience ``Gesture(pad, hits, action, label)`` (omitting the window)
    is also accepted and uses the default window.

    Raises:
        ValueError: If ``hits < 2``, ``window_ms`` is not a positive finite
            number, the pad name is blank, or ``action`` is not a valid
            :class:`GestureAction`.
    """

    pad: str
    hits: int
    window_ms: float
    action: GestureAction
    label: str

    def __init__(
        self,
        pad: str,
        hits: int,
        window_ms: float | GestureAction = 450.0,
        action: GestureAction | str | None = None,
        label: str = "",
    ) -> None:
        # Also accept the natural (pad, hits, action, label[, window_ms])
        # positional form so callers do not have to spell out the default.
        if isinstance(window_ms, GestureAction):
            actual_action: GestureAction | str | None = window_ms
            actual_label = action if isinstance(action, str) else label
            actual_window: object = label if isinstance(label, (int, float)) else 450.0
            window_ms = actual_window  # type: ignore[assignment]
            action = actual_action
            label = actual_label if isinstance(actual_label, str) else ""

        if not isinstance(pad, str) or not pad.strip():
            raise ValueError(f"gesture pad must be a non-empty string, got {pad!r}")
        if isinstance(hits, bool) or not isinstance(hits, int) or hits < 2:
            raise ValueError(f"gesture hits must be an integer >= 2, got {hits!r}")
        try:
            window = float(window_ms)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"gesture window_ms must be a positive finite number, got {window_ms!r}"
            ) from exc
        if not math.isfinite(window) or window <= 0.0:
            raise ValueError(
                f"gesture window_ms must be a positive finite number, got {window_ms!r}"
            )
        if action is None:
            raise ValueError("gesture action is required")
        try:
            resolved_action = (
                action if isinstance(action, GestureAction) else GestureAction(action)
            )
        except ValueError as exc:
            raise ValueError(f"unknown gesture action {action!r}") from exc
        if not isinstance(label, str):
            raise ValueError(f"gesture label must be a string, got {label!r}")

        object.__setattr__(self, "pad", pad)
        object.__setattr__(self, "hits", hits)
        object.__setattr__(self, "window_ms", window)
        object.__setattr__(self, "action", resolved_action)
        object.__setattr__(self, "label", label)


@dataclass(frozen=True)
class GestureEvent:
    """A recognised gesture ready to be dispatched to an app."""

    action: GestureAction
    pad: str
    hits: int
    label: str
    timestamp_ns: int


DEFAULT_GESTURES: tuple[Gesture, ...] = (
    Gesture(
        "hihat_pedal",
        2,
        450.0,
        GestureAction.PAUSE,
        "double hi-hat pedal tap pauses/resumes",
    ),
    Gesture(
        "snare_xstick",
        2,
        500.0,
        GestureAction.MUTE,
        "double rim click mutes the click",
    ),
    Gesture(
        "snare_xstick",
        3,
        750.0,
        GestureAction.BPM_UP,
        "triple rim click raises BPM",
    ),
    Gesture(
        "tom3_head",
        2,
        500.0,
        GestureAction.BPM_DOWN,
        "double tom 3 lowers BPM",
    ),
    Gesture(
        "crash1_edge",
        3,
        800.0,
        GestureAction.QUIT,
        "triple crash edge saves and quits",
    ),
)


class GestureDetector:
    """Match configured hit bursts on gesture pads and emit actions.

    Args:
        gestures: Bindings to recognise.  Defaults to
            :data:`DEFAULT_GESTURES`.  Each pad may have several bindings
            with different hit counts, but duplicate ``(pad, hits)`` pairs
            are rejected because they would be ambiguous.

    Raises:
        ValueError: If any gesture is invalid or two bindings share the same
            ``(pad, hits)``.
    """

    def __init__(self, gestures: Sequence[Gesture] = DEFAULT_GESTURES) -> None:
        bindings = tuple(gestures)
        seen: set[tuple[str, int]] = set()
        by_pad: dict[str, list[Gesture]] = {}
        for gesture in bindings:
            if not isinstance(gesture, Gesture):
                raise ValueError(f"expected Gesture binding, got {gesture!r}")
            key = (gesture.pad, gesture.hits)
            if key in seen:
                raise ValueError(
                    f"duplicate gesture binding for pad {gesture.pad!r} "
                    f"with {gesture.hits} hits"
                )
            seen.add(key)
            by_pad.setdefault(gesture.pad, []).append(gesture)

        self.gestures: tuple[Gesture, ...] = bindings
        self._by_pad: dict[str, tuple[Gesture, ...]] = {
            pad: tuple(sorted(items, key=lambda item: item.hits))
            for pad, items in by_pad.items()
        }
        self._max_window_ns: dict[str, int] = {
            pad: max(
                max(1, int(round(item.window_ms * 1_000_000.0)))
                for item in items
            )
            for pad, items in self._by_pad.items()
        }
        self._buffers: dict[str, deque[int]] = {
            pad: deque() for pad in self._by_pad
        }

    def reset(self) -> None:
        """Clear every pending hit buffer."""

        for buffer in self._buffers.values():
            buffer.clear()

    def feed(self, event: MidiEvent) -> GestureEvent | None:
        """Consume one MIDI event and return an immediately completed gesture.

        Only :class:`~drum_bench.models.HitEvent` events on pads that have a
        binding are buffered.  A pad's largest binding fires immediately when
        its hit count is reached; smaller overlapping bindings remain pending
        for :meth:`poll`.
        """

        if not isinstance(event, HitEvent):
            return None
        pad = event.pad
        bindings = self._by_pad.get(pad)
        if bindings is None:
            return None

        timestamp_ns = int(event.timestamp_ns)
        window_ns = self._max_window_ns[pad]
        buffer = self._buffers[pad]
        buffer.append(timestamp_ns)
        cutoff = timestamp_ns - window_ns
        while buffer and buffer[0] < cutoff:
            buffer.popleft()

        max_hits = bindings[-1].hits
        count = len(buffer)
        if count >= max_hits:
            matches = [item for item in bindings if item.hits <= count]
            match = matches[-1]
            buffer.clear()
            return GestureEvent(
                action=match.action,
                pad=match.pad,
                hits=match.hits,
                label=match.label,
                timestamp_ns=timestamp_ns,
            )
        return None

    def poll(self, now_ns: int) -> GestureEvent | None:
        """Expire pending overlapping gestures and return at most one event.

        Returns the oldest pending pad (earliest last-hit timestamp) whose
        largest pad window has elapsed since its final hit.  The emitted hits
        count is the largest binding satisfied by the buffered hits.  Calling
        ``poll`` with no pending pads returns ``None``.
        """

        now = int(now_ns)
        best_pad: str | None = None
        best_last: int | None = None
        best_match: Gesture | None = None
        for pad, bindings in self._by_pad.items():
            buffer = self._buffers[pad]
            if not buffer:
                continue
            last_hit = int(buffer[-1])
            window_ns = self._max_window_ns[pad]
            if now - last_hit < window_ns:
                continue
            # Prune relative to the final hit of the burst, not to `now`, so a
            # late poll still sees the hits that formed the gesture.
            cutoff = last_hit - window_ns
            while buffer and buffer[0] < cutoff:
                buffer.popleft()
            count = len(buffer)
            matches = [item for item in bindings if item.hits <= count]
            if not matches:
                buffer.clear()
                continue
            if best_last is None or last_hit < best_last:
                best_pad = pad
                best_last = last_hit
                best_match = matches[-1]

        if best_pad is None or best_match is None:
            return None
        self._buffers[best_pad].clear()
        return GestureEvent(
            action=best_match.action,
            pad=best_match.pad,
            hits=best_match.hits,
            label=best_match.label,
            timestamp_ns=now,
        )


__all__ = [
    "DEFAULT_GESTURES",
    "Gesture",
    "GestureAction",
    "GestureDetector",
    "GestureEvent",
]
