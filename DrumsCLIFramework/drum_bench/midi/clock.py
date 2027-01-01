"""Drift-free metronome / scheduler and a safe MIDI output sender."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from drum_bench.models import ClickPattern

try:  # pragma: no cover - depends on the host's MIDI backend
    import mido
except Exception:  # noqa: BLE001 - a broken backend must not break imports
    mido = None  # type: ignore[assignment]

#: Switch from coarse ``Event.wait`` sleeping to a busy spin this close to the
#: target, trading a little CPU for sub-millisecond scheduling accuracy.
SPIN_THRESHOLD_NS = 1_500_000

#: How long :meth:`HybridClock.stop` waits for the scheduler thread to exit.
_JOIN_TIMEOUT_S = 2.0

StepCallback = Callable[[int, int, bool, bool], None]


def _wait_until_ns(
    target_ns: int,
    stop_event: threading.Event,
    spin_threshold_ns: int = SPIN_THRESHOLD_NS,
) -> bool:
    """Hybrid sleep + busy-spin until *target_ns*; return ``False`` if interrupted."""
    while True:
        if stop_event.is_set():
            return False
        remaining = target_ns - time.perf_counter_ns()
        if remaining <= 0:
            return True
        if remaining > spin_threshold_ns:
            timeout = (remaining - spin_threshold_ns) / 1_000_000_000.0
            if stop_event.wait(timeout):
                return False
        else:
            # Spin briefly for sub-millisecond dispatch accuracy.
            pass


def compute_step_timestamps_ns(
    start_ns: int,
    bpm: float,
    subdivisions_per_beat: int,
    total_steps: int,
) -> list[int]:
    """Return absolute nanosecond timestamps for a grid of steps.

    Every timestamp is computed directly from ``start_ns + index * step_ns`` so
    floating point error never accumulates.
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm!r}")
    if subdivisions_per_beat <= 0:
        raise ValueError(
            f"subdivisions_per_beat must be positive, got {subdivisions_per_beat!r}"
        )
    if total_steps < 0:
        raise ValueError(f"total_steps must be non-negative, got {total_steps!r}")

    step_ns = 60_000_000_000.0 / float(bpm) / float(subdivisions_per_beat)
    return [int(round(int(start_ns) + index * step_ns)) for index in range(int(total_steps))]


class HybridClock:
    """A metronome whose events are anchored to an absolute grid.

    Events are always scheduled at ``t0_ns + step_index * step_ns`` rather than
    by cumulative sleeps, so a late wake-up never permanently shifts the grid.
    Close to each target the thread spin-waits on :func:`time.perf_counter_ns`
    for accurate timing.  ``bpm`` changes take effect at the next bar boundary.
    """

    def __init__(
        self,
        bpm: float = 120.0,
        subdivisions_per_beat: int = 4,
        *,
        beats_per_bar: int = 4,
        on_step: StepCallback | None = None,
        start_ns: int | None = None,
        realtime: bool = True,
    ) -> None:
        if bpm <= 0:
            raise ValueError(f"bpm must be positive, got {bpm!r}")
        if subdivisions_per_beat <= 0:
            raise ValueError(
                f"subdivisions_per_beat must be positive, got {subdivisions_per_beat!r}"
            )
        if beats_per_bar <= 0:
            raise ValueError(f"beats_per_bar must be positive, got {beats_per_bar!r}")

        self.subdivisions_per_beat = int(subdivisions_per_beat)
        self.beats_per_bar = int(beats_per_bar)
        self.on_step = on_step
        self.realtime = bool(realtime)
        self._start_ns = int(start_ns) if start_ns is not None else None
        self._bpm = float(bpm)
        self._pending_bpm: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()

    # -- configuration ---------------------------------------------------
    @property
    def steps_per_bar(self) -> int:
        return self.beats_per_bar * self.subdivisions_per_beat

    @property
    def bpm(self) -> float:
        """The currently effective tempo (pending changes apply next bar)."""
        return self._bpm

    @bpm.setter
    def bpm(self, value: float) -> None:
        value = float(value)
        if value <= 0:
            raise ValueError(f"bpm must be positive, got {value!r}")
        with self._lock:
            if self._running:
                self._pending_bpm = value
            else:
                self._bpm = value
                self._pending_bpm = None

    @property
    def running(self) -> bool:
        return self._running

    def step_duration_ns(self, bpm: float | None = None) -> float:
        """Nanoseconds per grid step at *bpm* (or the current tempo)."""
        tempo = self._bpm if bpm is None else float(bpm)
        return 60_000_000_000.0 / tempo / self.subdivisions_per_beat

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "HybridClock":
        with self._lock:
            if self._running:
                return self
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._run,
                name="drum-bench-hybrid-clock",
                daemon=True,
            )
            self._thread.start()
            return self

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_JOIN_TIMEOUT_S)
        with self._lock:
            self._running = False
            self._thread = None
            self._pending_bpm = None

    def __enter__(self) -> "HybridClock":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- scheduler -------------------------------------------------------
    def _run(self) -> None:
        anchor_ns = self._start_ns if self._start_ns is not None else time.perf_counter_ns()
        anchor_step = 0
        step_index = 0
        steps_per_bar = self.steps_per_bar
        current_bpm = self._bpm

        while not self._stop_event.is_set():
            if step_index > anchor_step and step_index % steps_per_bar == 0:
                boundary_ns = anchor_ns + int(
                    round((step_index - anchor_step) * self.step_duration_ns(current_bpm))
                )
                with self._lock:
                    pending = self._pending_bpm
                if pending is not None:
                    anchor_ns = boundary_ns
                    anchor_step = step_index
                    current_bpm = pending
                    with self._lock:
                        self._bpm = pending
                        self._pending_bpm = None

            step_ns = self.step_duration_ns(current_bpm)
            scheduled_ns = anchor_ns + int(round((step_index - anchor_step) * step_ns))

            if self.realtime:
                if not self._wait_until(scheduled_ns):
                    break
            elif self._stop_event.is_set():
                break

            callback = self.on_step
            if callback is not None:
                try:
                    callback(
                        step_index,
                        scheduled_ns,
                        step_index % steps_per_bar == 0,
                        step_index % self.subdivisions_per_beat == 0,
                    )
                except Exception:  # noqa: BLE001 - a bad callback must not kill the clock
                    pass

            step_index += 1

        self._running = False

    def _wait_until(self, target_ns: int) -> bool:
        """Hybrid sleep until *target_ns*; return ``False`` if stopped early."""
        return _wait_until_ns(target_ns, self._stop_event)


class MidiOutputSender:
    """Best-effort MIDI output wrapper (cue clicks, note feedback).

    Construction never raises when the backend or port is missing: the sender
    simply becomes a no-op.  This keeps monitor/drill modes usable without a
    connected output device.
    """

    def __init__(
        self,
        port_name: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.port_name = port_name
        self.enabled = bool(enabled)
        self._port: Any = None
        self._timers: set[threading.Timer] = set()
        self._lock = threading.Lock()
        self.last_error: str | None = None

        if self.enabled and port_name:
            if mido is None:
                self.last_error = "mido is not available"
            else:
                try:
                    self._port = mido.open_output(port_name)
                except Exception as exc:  # noqa: BLE001 - output is optional
                    self._port = None
                    self.last_error = str(exc)

    @property
    def available(self) -> bool:
        return self._port is not None

    def send_note(
        self,
        note: int,
        velocity: int,
        channel: int = 9,
        duration_s: float = 0.03,
    ) -> bool:
        """Send a note-on followed by a delayed note-off.

        Returns ``True`` when at least the note-on was handed to the backend.
        """
        port = self._port
        if port is None:
            return False

        note = max(0, min(127, int(note)))
        velocity = max(0, min(127, int(velocity)))
        channel = max(0, min(15, int(channel)))
        duration_s = max(0.0, float(duration_s))

        try:
            port.send(mido.Message("note_on", note=note, velocity=velocity, channel=channel))
        except Exception as exc:  # noqa: BLE001 - never crash the caller
            self.last_error = str(exc)
            return False

        def _note_off() -> None:
            try:
                port.send(
                    mido.Message("note_off", note=note, velocity=0, channel=channel)
                )
            except Exception:  # noqa: BLE001 - port may have closed meanwhile
                pass
            finally:
                with self._lock:
                    self._timers.discard(timer)

        timer = threading.Timer(duration_s, _note_off)
        timer.daemon = True
        with self._lock:
            self._timers.add(timer)
        timer.start()
        return True

    def close(self) -> None:
        """Cancel pending note-offs and close the output port."""
        with self._lock:
            timers = list(self._timers)
            self._timers.clear()
        for timer in timers:
            timer.cancel()

        port = self._port
        self._port = None
        if port is not None:
            try:
                port.close()
            except Exception:  # noqa: BLE001 - closing must never raise
                pass

    def __enter__(self) -> "MidiOutputSender":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


#: Drop cues that are already further behind wall time than this threshold so
#: resuming after a long pause never triggers a burst of stale clicks.
_MAX_STALE_CUE_NS = 50_000_000

#: Default General MIDI note for metronome / count-in clicks (side stick).
CLICK_NOTE = 37


def _append_phase_clicks(
    cues: list[tuple[int, int, int]],
    *,
    phase_start_ns: int,
    beat_ns: float,
    bars: int,
    beat_count: int,
    click: ClickPattern,
) -> None:
    """Append metronome cues for *bars* phase-local bars.

    The click cycle restarts at the start of the phase, so the first response
    bar is always clicked when ``click_bars >= 1``.  Beat positions are computed
    from one global offset (bar * beat_count + beat) rather than adding rounded
    bar starts, which keeps the default pattern bit-for-bit identical to the
    original one-click-per-beat implementation.
    """

    beats = sorted({beat for beat in click.beats if 0 <= beat < beat_count})
    if not beats:
        return

    subdivisions = int(click.subdivisions_per_beat)
    for local_bar in range(max(0, int(bars))):
        if not click.bar_is_active(local_bar):
            continue
        for beat in beats:
            for sub in range(subdivisions):
                offset = local_bar * beat_count + beat + sub / subdivisions
                due_ns = int(phase_start_ns) + int(round(offset * beat_ns))
                if beat == 0 and sub == 0:
                    velocity = click.accent_velocity
                elif sub == 0:
                    velocity = click.normal_velocity
                else:
                    velocity = click.subdivision_velocity
                cues.append((due_ns, int(click.click_note), int(velocity)))


def build_cycle_cues(
    *,
    start_ns: int,
    beat_ns: float,
    bars: int,
    beats_per_bar: float,
    call_slots: Sequence[Any],
    response_start_ns: int,
    count_in_bars: int = 1,
    click_note: int = CLICK_NOTE,
    click: ClickPattern | None = None,
) -> tuple[tuple[int, int, int], ...]:
    """Build sorted ``(due_ns, note, velocity)`` triples for one drill cycle.

    Args:
        start_ns: First count-in click.
        beat_ns: Nanoseconds per beat at the cycle tempo.
        bars: Response/call bars in the phase.
        beats_per_bar: Time-signature beats per bar (may be fractional).
        call_slots: Cue grid for the call phase.
        response_start_ns: First response-phase click.
        count_in_bars: Count-in length in bars; always clicked every beat.
        click_note: Legacy click note used when *click* is omitted.
        click: Click pattern for the call/response phases.  When omitted the
            classic all-beats pattern is used.  A supplied pattern's
            ``click_note`` always wins over *click_note*.
    """

    pattern = click if click is not None else ClickPattern(click_note=int(click_note))
    cues: list[tuple[int, int, int]] = []
    beat_count = max(1, int(round(beats_per_bar)))
    for beat in range(count_in_bars * beat_count):
        cues.append(
            (
                int(start_ns) + int(round(beat * beat_ns)),
                int(pattern.click_note),
                108 if beat % beat_count == 0 else 76,
            )
        )
    for slot in call_slots:
        cues.append(
            (
                int(slot.expected_ns),
                int(slot.step.midi_note),
                int(slot.step.cue_velocity),
            )
        )
    _append_phase_clicks(
        cues,
        phase_start_ns=int(response_start_ns),
        beat_ns=beat_ns,
        bars=bars,
        beat_count=beat_count,
        click=pattern,
    )
    cues.sort(key=lambda item: item[0])
    return tuple(cues)


class HybridCueScheduler:
    """Dedicated sub-millisecond scheduler for MIDI click & call cue sequences.

    Uses the same hybrid sleep + busy-spin wait as :class:`HybridClock` on a
    background daemon thread, decoupling MIDI-out click accuracy from the
    terminal UI refresh rate.
    """

    def __init__(
        self,
        sender: MidiOutputSender | None,
        *,
        muted_fn: Callable[[], bool] | None = None,
        channel: int = 9,
        duration_s: float = 0.03,
        spin_threshold_ns: int = SPIN_THRESHOLD_NS,
    ) -> None:
        self.sender = sender
        self._muted_fn = muted_fn
        self.channel = int(channel)
        self.duration_s = float(duration_s)
        self.spin_threshold_ns = int(spin_threshold_ns)

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._shutdown = False
        self._generation = 0
        self._events: list[tuple[int, int, int]] = []
        self._thread: threading.Thread | None = None
        self.sent_count = 0

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive() and not self._shutdown

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._shutdown = False
            self._thread = threading.Thread(
                target=self._run,
                name="drum-bench-cue-scheduler",
                daemon=True,
            )
            self._thread.start()

    def schedule(
        self,
        events: Sequence[tuple[int, int, int]],
        *,
        muted_fn: Callable[[], bool] | None = None,
    ) -> None:
        """Replace any pending queue with ``(due_ns, note, velocity)`` triples."""
        ordered = sorted(
            ((int(due_ns), int(note), int(vel)) for due_ns, note, vel in events),
            key=lambda item: item[0],
        )
        with self._lock:
            if muted_fn is not None:
                self._muted_fn = muted_fn
            self._events = ordered
            self._generation += 1
            self._ensure_thread()
            self._wake.set()

    def cancel(self) -> None:
        """Clear all pending cues without terminating the worker thread."""
        with self._lock:
            self._events = []
            self._generation += 1
            self._wake.set()

    def stop(self) -> None:
        """Cancel pending cues and shut down the background thread cleanly."""
        with self._lock:
            self._shutdown = True
            self._events = []
            self._generation += 1
            thread = self._thread
            self._wake.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_JOIN_TIMEOUT_S)
        with self._lock:
            self._thread = None

    def _is_muted(self) -> bool:
        fn = self._muted_fn
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001 - never break scheduler
            return False

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._shutdown:
                    return
                self._wake.clear()
                generation = self._generation
                events = list(self._events)

            if not events:
                self._wake.wait()
                continue

            for due_ns, note, velocity in events:
                if not _wait_until_ns(due_ns, self._wake, self.spin_threshold_ns):
                    break

                with self._lock:
                    if self._shutdown or self._generation != generation:
                        break

                if time.perf_counter_ns() - due_ns > _MAX_STALE_CUE_NS:
                    continue

                sender = self.sender
                if sender is not None and not self._is_muted():
                    try:
                        if sender.send_note(
                            note,
                            velocity,
                            channel=self.channel,
                            duration_s=self.duration_s,
                        ):
                            self.sent_count += 1
                    except Exception:  # noqa: BLE001 - output must not kill scheduler
                        pass

            with self._lock:
                if self._generation == generation:
                    self._events = []

    def __enter__(self) -> "HybridCueScheduler":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
