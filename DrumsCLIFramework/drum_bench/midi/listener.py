"""MIDI port discovery, message conversion and the live input listener.

The listener timestamps incoming messages inside RtMidi's C++ callback thread
(where mido invokes us) and pushes lightweight :class:`RawMidiFrame` objects
onto a :class:`queue.Queue`.  Parsing into semantic events happens on the
consumer thread via :meth:`MidiListener.poll` / :meth:`MidiListener.drain`, so
the real-time callback never performs heavy work.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from drum_bench.models import (
    DEFAULT_MIDI_CHANNEL,
    ChokeEvent,
    HitEvent,
    KitProfile,
    MidiEvent,
    PedalEvent,
    RawMidiFrame,
)

try:  # pragma: no cover - depends on the host's MIDI backend
    import mido
except Exception:  # noqa: BLE001 - a broken backend must not break imports
    mido = None  # type: ignore[assignment]

#: Message types that can be translated into a :class:`RawMidiFrame`.
_FRAME_MESSAGE_TYPES = frozenset({"note_on", "note_off", "control_change", "polytouch"})

#: Pad groups that support Roland-style positional sensing (CC#16/CC#17).
#: Groups that carry a strike-position controller.  The TD-25 parameter guide
#: documents the position CC for the snare, ride and AUX inputs only — attaching
#: it to hi-hats stamps them with whatever position the last snare hit left in
#: the cache, which is how a VH-11 ended up reporting five "position zones".
_POSITIONAL_GROUPS = frozenset({"snare", "ride", "aux"})


def list_input_ports() -> list[str]:
    """Return available MIDI input port names, or ``[]`` when unavailable."""
    if mido is None:
        return []
    try:
        names = mido.get_input_names()
    except Exception:  # noqa: BLE001 - backend failed to initialise
        return []
    return [str(name) for name in names] if names else []


def list_output_ports() -> list[str]:
    """Return available MIDI output port names, or ``[]`` when unavailable."""
    if mido is None:
        return []
    try:
        names = mido.get_output_names()
    except Exception:  # noqa: BLE001 - backend failed to initialise
        return []
    return [str(name) for name in names] if names else []


def detect_port(
    ports: list[str],
    profile: KitProfile,
    preferred: str | None = None,
) -> str | None:
    """Pick the most likely MIDI port for *profile*.

    Args:
        ports: Candidate port names (normally from :func:`list_input_ports`).
        profile: Kit profile whose ``device_match`` fingerprints are tried in
            order.
        preferred: User-requested port name.  An exact match wins, then a
            case-insensitive substring match.  Raises :class:`ValueError` if it
            is not present at all.

    Returns:
        The matching port name, or the first available port, or ``None`` when
        *ports* is empty.
    """
    candidates = [str(port) for port in ports]

    if preferred:
        if preferred in candidates:
            return preferred
        needle = preferred.strip().lower()
        if needle:
            for port in candidates:
                if needle in port.lower():
                    return port
        available = ", ".join(candidates) or "<none>"
        raise ValueError(
            f"MIDI port {preferred!r} not found; available ports: {available}"
        )

    if not candidates:
        return None

    for device in profile.device_match:
        fingerprint = str(device).strip().lower()
        if not fingerprint:
            continue
        for port in candidates:
            if fingerprint in port.lower():
                return port

    return candidates[0]


def mido_msg_to_frame(msg: Any, timestamp_ns: int) -> RawMidiFrame | None:
    """Convert a ``mido.Message`` into a :class:`RawMidiFrame`.

    Returns ``None`` for message types drum-bench does not consume (clock,
    program changes, sysex, ...).
    """
    msg_type = getattr(msg, "type", None)
    if msg_type not in _FRAME_MESSAGE_TYPES:
        return None

    raw_channel = getattr(msg, "channel", None)
    channel = DEFAULT_MIDI_CHANNEL if raw_channel is None else int(raw_channel)

    if msg_type in {"note_on", "note_off"}:
        note = getattr(msg, "note", None)
        velocity = getattr(msg, "velocity", None)
        if note is None:
            return None
        return RawMidiFrame(
            timestamp_ns=int(timestamp_ns),
            msg_type=str(msg_type),
            note=int(note),
            velocity=int(velocity or 0),
            channel=channel,
        )

    if msg_type == "control_change":
        control = getattr(msg, "control", None)
        if control is None:
            return None
        return RawMidiFrame(
            timestamp_ns=int(timestamp_ns),
            msg_type="control_change",
            control=int(control),
            value=int(getattr(msg, "value", 0) or 0),
            channel=channel,
        )

    # polytouch (polyphonic aftertouch / choke gesture)
    note = getattr(msg, "note", None)
    if note is None:
        return None
    return RawMidiFrame(
        timestamp_ns=int(timestamp_ns),
        msg_type="polytouch",
        note=int(note),
        value=int(getattr(msg, "value", 0) or 0),
        channel=channel,
    )


class MidiParser:
    """Stateful translation of raw MIDI frames into semantic events.

    The parser remembers the latest hi-hat (CC#4) and positional (CC#16)
    controller values so note-on hits can be fused with the pedal state that
    was active when the stick landed.  Optional ``debounce_ms`` suppression
    drops retriggers/crosstalk from the same note within the debounce window.
    """

    def __init__(
        self,
        profile: KitProfile,
        start_ns: int | None = None,
        debounce_ms: float = 0.0,
    ) -> None:
        self.profile = profile
        self.start_ns: int = int(start_ns) if start_ns is not None else time.perf_counter_ns()
        self.debounce_ms = max(0.0, float(debounce_ms))
        self.hihat_cc4: int | None = None
        self.position_cc: int | None = None
        self._debounce_ns = int(self.debounce_ms * 1_000_000)
        self._last_hit_ns: dict[tuple[int, int], int] = {}

    # -- helpers ---------------------------------------------------------
    def session_time_s(self, timestamp_ns: int) -> float:
        """Seconds elapsed since the parser's session start (never negative)."""
        return max(0.0, (int(timestamp_ns) - self.start_ns) / 1_000_000_000.0)

    def reset(self, start_ns: int | None = None) -> None:
        """Clear cached controller state and per-note debounce bookkeeping."""
        if start_ns is not None:
            self.start_ns = int(start_ns)
        self.hihat_cc4 = None
        self.position_cc = None
        self._last_hit_ns.clear()

    def _debounced(self, channel: int, note: int, timestamp_ns: int) -> bool:
        if self._debounce_ns <= 0:
            return False
        key = (int(channel), int(note))
        previous = self._last_hit_ns.get(key)
        if previous is not None and 0 <= timestamp_ns - previous < self._debounce_ns:
            return True
        self._last_hit_ns[key] = int(timestamp_ns)
        return False

    # -- frame translation ----------------------------------------------
    def parse(self, frame: RawMidiFrame) -> MidiEvent | None:
        """Translate one frame into a :class:`HitEvent`/``PedalEvent``/``ChokeEvent``."""
        timestamp_ns = int(frame.timestamp_ns)
        session_time_s = self.session_time_s(timestamp_ns)

        if frame.msg_type == "note_on":
            velocity = int(frame.velocity or 0)
            if velocity <= 0 or frame.note is None:
                return None
            note = int(frame.note)
            if self._debounced(frame.channel, note, timestamp_ns):
                return None

            spec = self.profile.lookup_note(note)
            if velocity < spec.accepts:
                # Below the pad's noise floor: crosstalk/bleed, not a stroke.
                return None
            return HitEvent(
                timestamp_ns=timestamp_ns,
                session_time_s=session_time_s,
                note=note,
                velocity=velocity,
                pad=spec.pad,
                group=spec.group,
                zone=spec.zone,
                hihat_cc4=self.hihat_cc4 if spec.group == "hihat" else None,
                position_cc=self.position_cc if spec.group in _POSITIONAL_GROUPS else None,
            )

        if frame.msg_type == "note_off":
            return None

        if frame.msg_type == "control_change":
            control = int(frame.control if frame.control is not None else -1)
            value = int(frame.value or 0)
            if control == self.profile.hihat_cc:
                normalized = self.profile.normalize_hihat_cc(value)
                self.hihat_cc4 = normalized
                return PedalEvent(
                    timestamp_ns=timestamp_ns,
                    session_time_s=session_time_s,
                    control=control,
                    value=normalized,
                )
            if control == self.profile.positional_cc:
                self.position_cc = max(0, min(127, value))
                # Emitted rather than swallowed: strike position only reaches a
                # hit through this controller, so it must be timestamped to tell
                # whether the module sends it before or after the note-on.
                return PedalEvent(
                    timestamp_ns=timestamp_ns,
                    session_time_s=session_time_s,
                    control=control,
                    value=self.position_cc,
                )
            return None

        if frame.msg_type == "polytouch":
            if not self.profile.choke_aftertouch:
                return None
            pressure = int(frame.value or 0)
            if pressure <= 0 or frame.note is None:
                return None
            note = int(frame.note)
            spec = self.profile.lookup_note(note)
            return ChokeEvent(
                timestamp_ns=timestamp_ns,
                session_time_s=session_time_s,
                note=note,
                pad=spec.pad,
                pressure=pressure,
            )

        return None

    # Convenience aliases so callers can use feed/parse_frame vocabulary.
    def parse_frame(self, frame: RawMidiFrame) -> MidiEvent | None:
        """Alias for :meth:`parse`."""
        return self.parse(frame)

    def feed(self, frame: RawMidiFrame) -> MidiEvent | None:
        """Alias for :meth:`parse`."""
        return self.parse(frame)


class MidiListener:
    """Live MIDI input listener with a real-time-safe producer/consumer split.

    Example:
        >>> with MidiListener(profile) as listener:      # doctest: +SKIP
        ...     event = listener.poll(timeout=0.1)
    """

    def __init__(
        self,
        profile: KitProfile,
        port_name: str | None = None,
        debounce_ms: float = 0.0,
        latency_offset_ms: float = 0.0,
        queue_maxsize: int = 4096,
    ) -> None:
        self.profile = profile
        self._requested_port = port_name
        self._resolved_port: str | None = None
        self.debounce_ms = max(0.0, float(debounce_ms))
        self.latency_offset_ms = float(latency_offset_ms)
        self._latency_offset_ns = int(self.latency_offset_ms * 1_000_000)
        self._queue: queue.Queue[RawMidiFrame] = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._parser: MidiParser | None = None
        self._port: Any = None
        self._running = False
        self._lock = threading.Lock()
        self.dropped_frames = 0

    # -- state -----------------------------------------------------------
    @property
    def port_name(self) -> str | None:
        """The resolved port name once started, else the requested name."""
        return self._resolved_port or self._requested_port

    @property
    def running(self) -> bool:
        return self._running

    @property
    def parser(self) -> MidiParser | None:
        return self._parser

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "MidiListener":
        """Resolve and open the input port, then begin accepting callbacks."""
        with self._lock:
            if self._running:
                return self

            ports = list_input_ports()
            resolved = detect_port(ports, self.profile, preferred=self._requested_port)
            if resolved is None:
                raise RuntimeError(
                    "no MIDI input ports available; connect a drum module or use a mock source"
                )
            if mido is None:
                raise RuntimeError("mido is not available in this environment")

            self._parser = MidiParser(
                self.profile,
                start_ns=time.perf_counter_ns(),
                debounce_ms=self.debounce_ms,
            )
            try:
                self._port = mido.open_input(resolved, callback=self._on_message)
            except Exception as exc:  # noqa: BLE001 - surface a clean error
                self._parser = None
                raise RuntimeError(f"failed to open MIDI input port {resolved!r}: {exc}") from exc

            self._resolved_port = resolved
            self._running = True
            return self

    def stop(self) -> None:
        """Close the input port and stop accepting messages."""
        with self._lock:
            port = self._port
            self._port = None
            self._running = False
            if port is not None:
                try:
                    port.close()
                except Exception:  # noqa: BLE001 - closing must never raise
                    pass

    def __enter__(self) -> "MidiListener":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- real-time callback ---------------------------------------------
    def _on_message(self, msg: Any) -> None:
        """Invoked from RtMidi's callback thread; must stay allocation-light."""
        try:
            timestamp_ns = time.perf_counter_ns() - self._latency_offset_ns
            frame = mido_msg_to_frame(msg, timestamp_ns)
            if frame is None:
                return
            self._queue.put_nowait(frame)
        except queue.Full:
            self.dropped_frames += 1
        except Exception:  # noqa: BLE001 - never let a callback kill the backend
            self.dropped_frames += 1

    # -- consumer interface ---------------------------------------------
    def poll(self, timeout: float = 0.01) -> MidiEvent | None:
        """Return the next semantic event, waiting up to *timeout* seconds."""
        timeout = max(0.0, float(timeout))
        deadline = time.monotonic() + timeout
        parser = self._parser
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    frame = self._queue.get_nowait()
                else:
                    frame = self._queue.get(timeout=remaining)
            except queue.Empty:
                return None

            if parser is not None:
                event = parser.parse(frame)
                if event is not None:
                    return event

    def drain(self) -> list[MidiEvent]:
        """Return all currently queued events without blocking."""
        events: list[MidiEvent] = []
        parser = self._parser
        while True:
            try:
                frame = self._queue.get_nowait()
            except queue.Empty:
                return events
            if parser is not None:
                event = parser.parse(frame)
                if event is not None:
                    events.append(event)
