"""Adaptive call/response drill engine.

The drill engine drives one practice pattern at a time.  A cycle is laid out on
an absolute nanosecond grid:

``COUNT_IN`` -> ``CALL`` (cue) -> ``RESPONSE`` (player) -> ``EVALUATE``

Every grid position from :func:`drum_bench.midi.generator.build_grid_slots` is
shared between the cueing phase and the scoring phase, but the response grid is
shifted later in time by the count-in and call length.  The engine can be
stepped deterministically (offline tests) or driven from a real-time loop (the
TUI), which is why all phase transitions are expressed against caller-supplied
timestamps rather than internal sleeping.

Adaptive progression looks at every completed bar: consistently tight bars
build a streak that eventually raises the tempo (and, every second bump, the
difficulty level).  Consistently poor bars demote the tempo again.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

from drum_bench.analysis.dynamics import compute_dynamic_metrics, compute_pad_stats
from drum_bench.analysis.timing import align_hits_to_grid, score_bar
from drum_bench.db import SessionStore
from drum_bench.midi.generator import build_grid_slots, generate_pattern
from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_GOOD,
    TIMING_LOOSE,
    TIMING_TIGHT,
    ClickPattern,
    DrillBarResult,
    DrillHitRecord,
    DrillPattern,
    GridSlot,
    HitEvent,
    KitProfile,
    MidiEvent,
    PadStats,
    SessionSummary,
    TimingHitResult,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from drum_bench.charts.model import Chart

#: Number of bars used for the pre-roll click.
COUNT_IN_BARS = 1

#: Hits this far outside the nominal response window are still buffered so an
#: early beat-1 attack is never discarded at a phase boundary.
BOUNDARY_GRACE_NS = 65_000_000

#: Live-preview search radius: hits further than this from every slot are
#: reported as ``extra`` rather than being forced onto a far-away slot.
_PREVIEW_RADIUS_MS = 150.0

_TIGHT_MS = 15.0
_GOOD_MS = 30.0

_BEATS_PER_BAR = 4.0


class DrillPhase(str, Enum):
    """Lifecycle phase of a drill cycle."""

    IDLE = "idle"
    COUNT_IN = "count_in"
    CALL = "call"
    RESPONSE = "response"
    EVALUATE = "evaluate"
    PAUSED = "paused"
    FINISHED = "finished"


@dataclass
class DrillConfig:
    """Tunable drill settings for one practice session."""

    pattern_name: str = "paradiddle"
    bpm: float = 100.0
    min_bpm: float = 40.0
    max_bpm: float = 240.0
    bars: int = 4
    level: int = 1
    max_level: int = 5
    adaptive: bool = True
    play_along: bool = False
    bpm_step: float = 5.0
    promote_bars: int = 4
    promote_accuracy_pct: float = 90.0
    promote_max_abs_offset_ms: float = 15.0
    promote_max_jitter_ms: float = 18.0
    demote_bars: int = 2
    demote_accuracy_pct: float = 65.0
    record_raw: bool = False
    seed: int | None = None
    click: ClickPattern = field(default_factory=ClickPattern)
    #: Optional practice chart to compile instead of a built-in pattern.
    chart: Any | None = None
    #: Stored chart id linked to the persisted session summary.
    chart_id: str | None = None
    #: Optional 1-based inclusive bar section to drill.
    section_start_bar: int | None = None
    section_end_bar: int | None = None


@dataclass(frozen=True)
class ProgressionEvent:
    """An adaptive difficulty change emitted after a bar streak."""

    kind: str
    old_bpm: float
    new_bpm: float
    old_level: int
    new_level: int
    message: str


@dataclass(frozen=True)
class DrillSnapshot:
    """Live drill state consumed by the practice view."""

    session_id: str
    phase: DrillPhase
    pattern: DrillPattern
    bpm: float
    bpm_start: float
    bpm_peak: float
    level: int
    current_bar: int
    cycle_index: int
    last_bar_result: DrillBarResult | None
    recent_deltas_ms: tuple[float, ...]
    bar_results: tuple[DrillBarResult, ...]
    streak_good_bars: int
    last_progression: ProgressionEvent | None
    total_hits: int
    paused: bool
    click_muted: bool


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


class DrillEngine:
    """Call/response drill state machine with adaptive difficulty."""

    def __init__(
        self,
        profile: KitProfile,
        config: DrillConfig | None = None,
        session_id: str | None = None,
        notes: str = "",
        next_step: str = "",
    ) -> None:
        self.profile = profile
        self.config = config or DrillConfig()
        self.session_id = session_id or uuid.uuid4().hex
        self.notes = notes
        self.next_step = next_step

        self._started_at = datetime.now(timezone.utc)
        self._start_monotonic = time.perf_counter()

        cfg = self.config
        self.bpm_start = _clamp(cfg.bpm, cfg.min_bpm, cfg.max_bpm)
        self.bpm = self.bpm_start
        self.bpm_peak = self.bpm_start
        self.level = max(1, min(int(cfg.max_level), int(cfg.level)))

        self.phase = DrillPhase.IDLE
        self.paused = False
        self.click_muted = False
        self.current_bar = 0
        self.cycle_index = 0

        self.last_bar_result: DrillBarResult | None = None
        self.last_progression: ProgressionEvent | None = None
        self.streak_good_bars = 0
        self._poor_streak = 0
        self._bump_count = 0

        self.bar_results: list[DrillBarResult] = []
        self.drill_hits: list[DrillHitRecord] = []
        self._recent_deltas: deque[float] = deque(maxlen=64)
        self._hits: list[HitEvent] = []
        self._cycle_hits: list[HitEvent] = []
        self._raw_events: list[MidiEvent] = []
        self.total_hits = 0

        self.pattern = self._build_pattern()

        # Cycle timing (absolute nanoseconds).
        self._session_start_ns: int | None = None
        self._cycle_start_ns: int | None = None
        self._call_start_ns: int | None = None
        self._call_end_ns: int | None = None
        self._response_start_ns: int | None = None
        self._response_end_ns: int | None = None
        self._cycle_bar_ns: int | None = None
        self._last_end_ns: int | None = None
        self._cycle_bpm: float = self.bpm
        self._cycle_level: int = self.level
        self._cycle_start_bar_index: int = 0

        self._call_slots: list[GridSlot] = []
        self._response_slots: list[GridSlot] = []
        self._phase_before_pause: DrillPhase | None = None

    # -- pattern / timing helpers ---------------------------------------
    def _build_pattern(self) -> DrillPattern:
        cfg = self.config
        if cfg.chart is not None:
            from drum_bench.charts.compile import compile_chart, slice_pattern

            chart = cfg.chart
            pattern = compile_chart(chart, level=self.level)
            if cfg.section_start_bar is not None or cfg.section_end_bar is not None:
                start = 1 if cfg.section_start_bar is None else int(cfg.section_start_bar)
                end = int(pattern.bars) if cfg.section_end_bar is None else int(cfg.section_end_bar)
                pattern = slice_pattern(pattern, start, end)
            return pattern
        pattern = generate_pattern(
            cfg.pattern_name,
            bars=max(1, int(cfg.bars)),
            level=self.level,
            seed=cfg.seed,
        )
        if cfg.section_start_bar is not None or cfg.section_end_bar is not None:
            from drum_bench.charts.compile import slice_pattern

            start = 1 if cfg.section_start_bar is None else int(cfg.section_start_bar)
            end = int(pattern.bars) if cfg.section_end_bar is None else int(cfg.section_end_bar)
            pattern = slice_pattern(pattern, start, end)
        return pattern

    def _bar_ns(self, bpm: float | None = None) -> int:
        tempo = self.bpm if bpm is None else float(bpm)
        time_sig_den = self.pattern.time_sig_den if self.pattern.time_sig_den else 4
        beats_per_bar = self.pattern.time_sig_num * (4.0 / time_sig_den)
        return int(round((60_000_000_000.0 / tempo) * beats_per_bar))

    def _bar_at(self, now_ns: int, origin_ns: int | None) -> int:
        bar_ns = self._cycle_bar_ns
        bars = max(1, int(self.pattern.bars))
        if origin_ns is None or not bar_ns:
            return 0
        index = int((int(now_ns) - int(origin_ns)) // max(1, bar_ns))
        return max(0, min(bars - 1, index))

    # -- cycle lifecycle -------------------------------------------------
    @property
    def call_slots(self) -> tuple[GridSlot, ...]:
        """The current cycle's cue grid (empty in play-along mode)."""
        return tuple(self._call_slots)

    @property
    def response_slots(self) -> tuple[GridSlot, ...]:
        """The current cycle's scoring grid."""
        return tuple(self._response_slots)

    def start_cycle(
        self,
        start_ns: int,
        include_count_in: bool = True,
    ) -> list[GridSlot]:
        """Begin a fresh cycle and return the response grid to score against.

        Args:
            start_ns: Absolute nanosecond timestamp of the first count-in click
                (or the first call click when ``include_count_in`` is false).
            include_count_in: Insert a one-bar count-in before the call.
        """
        self.pattern = self._build_pattern()
        self.current_bar = 0
        self.cycle_index += 1
        self._cycle_hits = []
        self._cycle_bpm = self.bpm
        self._cycle_level = self.level
        self._cycle_start_bar_index = len(self.bar_results)

        start = int(start_ns)
        bar_ns = self._bar_ns()
        self._cycle_bar_ns = bar_ns

        if self._session_start_ns is None:
            self._session_start_ns = start
        self._cycle_start_ns = start

        count_in_bars = COUNT_IN_BARS if include_count_in else 0
        call_start = start + count_in_bars * bar_ns
        if self.config.play_along:
            call_end = call_start
        else:
            call_end = call_start + int(self.pattern.bars) * bar_ns

        response_start = call_end
        response_end = response_start + int(self.pattern.bars) * bar_ns

        self._call_start_ns = call_start
        self._call_end_ns = call_end
        self._response_start_ns = response_start
        self._response_end_ns = response_end
        self._last_end_ns = response_end

        if self.config.play_along:
            self._call_slots = []
        else:
            self._call_slots = build_grid_slots(
                self.pattern,
                call_start,
                self._cycle_bpm,
                start_bar_index=self._cycle_start_bar_index,
            )
        self._response_slots = build_grid_slots(
            self.pattern,
            response_start,
            self._cycle_bpm,
            start_bar_index=self._cycle_start_bar_index,
        )

        if include_count_in:
            self.phase = DrillPhase.COUNT_IN
        elif self.config.play_along:
            self.phase = DrillPhase.RESPONSE
        else:
            self.phase = DrillPhase.CALL

        return list(self._response_slots)

    def shift_schedule(self, delta_ns: int) -> None:
        """Shift the active cycle's absolute timeline by *delta_ns*.

        Used when resuming from a pause so the engine's grid stays aligned with
        real ``time.perf_counter_ns()`` timestamps produced by live MIDI input.
        """
        shift = int(delta_ns)
        if shift == 0:
            return
        if self._cycle_start_ns is not None:
            self._cycle_start_ns += shift
        if self._call_start_ns is not None:
            self._call_start_ns += shift
        if self._call_end_ns is not None:
            self._call_end_ns += shift
        if self._response_start_ns is not None:
            self._response_start_ns += shift
        if self._response_end_ns is not None:
            self._response_end_ns += shift
        if self._last_end_ns is not None:
            self._last_end_ns += shift
        if self._call_slots:
            self._call_slots = [
                replace(slot, expected_ns=slot.expected_ns + shift)
                for slot in self._call_slots
            ]
        if self._response_slots:
            self._response_slots = [
                replace(slot, expected_ns=slot.expected_ns + shift)
                for slot in self._response_slots
            ]
        if self._cycle_hits:
            self._cycle_hits = [
                replace(hit, timestamp_ns=hit.timestamp_ns + shift)
                for hit in self._cycle_hits
            ]

    def advance_phase(self, now_ns: int) -> DrillPhase:
        """Advance the phase machine to reflect *now_ns* and return the phase."""
        if self._response_end_ns is None or self.phase == DrillPhase.IDLE:
            return self.phase
        if self.paused:
            return DrillPhase.PAUSED
        if self.phase == DrillPhase.FINISHED:
            return self.phase

        now = int(now_ns)
        for _ in range(4):
            previous = self.phase
            if (
                self.phase == DrillPhase.COUNT_IN
                and self._call_start_ns is not None
                and now >= self._call_start_ns
            ):
                self.phase = (
                    DrillPhase.RESPONSE
                    if self.config.play_along
                    else DrillPhase.CALL
                )
            elif (
                self.phase == DrillPhase.CALL
                and self._response_start_ns is not None
                and now >= self._response_start_ns
            ):
                self.phase = DrillPhase.RESPONSE
            elif (
                self.phase == DrillPhase.RESPONSE
                and self._response_end_ns is not None
                and now >= self._response_end_ns
            ):
                self.phase = DrillPhase.EVALUATE
            if self.phase == previous:
                break

        if self.phase == DrillPhase.CALL:
            self.current_bar = self._bar_at(now, self._call_start_ns)
        elif self.phase == DrillPhase.RESPONSE:
            self.current_bar = self._bar_at(now, self._response_start_ns)
        elif self.phase in (DrillPhase.EVALUATE, DrillPhase.FINISHED):
            self.current_bar = max(0, int(self.pattern.bars) - 1)
        else:  # COUNT_IN
            self.current_bar = 0

        return self.phase

    # -- ingestion -------------------------------------------------------
    def _nearest_slot(
        self, hit: HitEvent
    ) -> tuple[GridSlot | None, float | None]:
        if not self._response_slots:
            return None, None
        same_group = [
            slot
            for slot in self._response_slots
            if slot.step.target_group == hit.group
        ]
        pool = same_group or self._response_slots
        best: GridSlot | None = None
        best_delta_ms: float | None = None
        for slot in pool:
            delta_ms = (hit.timestamp_ns - slot.expected_ns) / 1_000_000.0
            if best_delta_ms is None or abs(delta_ms) < abs(best_delta_ms):
                best = slot
                best_delta_ms = delta_ms
        return best, best_delta_ms

    def _preview(self, hit: HitEvent) -> TimingHitResult:
        slot, delta_ms = self._nearest_slot(hit)
        if slot is None or delta_ms is None or abs(delta_ms) > _PREVIEW_RADIUS_MS:
            return TimingHitResult(
                slot=None,
                hit=hit,
                delta_ms=None,
                classification=TIMING_EXTRA,
            )
        abs_delta = abs(delta_ms)
        if abs_delta <= _TIGHT_MS:
            classification = TIMING_TIGHT
        elif abs_delta <= _GOOD_MS:
            classification = TIMING_GOOD
        else:
            classification = TIMING_LOOSE
        return TimingHitResult(
            slot=slot,
            hit=hit,
            delta_ms=delta_ms,
            classification=classification,
        )

    def ingest(self, event: MidiEvent) -> TimingHitResult | None:
        """Ingest one event, returning the live timing preview for hits.

        Hits are buffered whenever they fall inside the response window (plus a
        small boundary grace) so remembered evaluation never loses an early
        downbeat.  The returned preview is only for instant UI feedback; the
        authoritative score comes from :meth:`evaluate_response`.
        """
        if not isinstance(event, HitEvent):
            if self.config.record_raw:
                self._raw_events.append(event)
            return None

        hit = event
        self.total_hits += 1
        self._hits.append(hit)
        if self.config.record_raw:
            self._raw_events.append(hit)

        if (
            self._response_start_ns is not None
            and self._response_end_ns is not None
            and self._response_start_ns - BOUNDARY_GRACE_NS
            <= hit.timestamp_ns
            <= self._response_end_ns + BOUNDARY_GRACE_NS
        ):
            self._cycle_hits.append(hit)

        if self.paused or not self._response_slots:
            return None

        preview = self._preview(hit)
        if preview.delta_ms is not None:
            self._recent_deltas.append(preview.delta_ms)
        return preview

    # -- scoring ---------------------------------------------------------
    def _bar_for_hit(self, hit: HitEvent | None) -> int:
        bars = max(1, int(self.pattern.bars))
        base = self._cycle_start_bar_index
        if hit is None or self._response_start_ns is None or not self._cycle_bar_ns:
            return base + bars - 1
        index = int(
            (hit.timestamp_ns - self._response_start_ns) // max(1, self._cycle_bar_ns)
        )
        return base + max(0, min(bars - 1, index))

    def evaluate_response(
        self,
        hits: Sequence[HitEvent] | None = None,
    ) -> tuple[list[DrillBarResult], ProgressionEvent | None]:
        """Score the current (or a supplied) response and update difficulty.

        Args:
            hits: Response hits to score.  When ``None`` the hits buffered by
                :meth:`ingest` during the response window are used.

        Returns:
            ``(bar_results, progression)`` where *progression* is the first
            adaptive change triggered while processing the bars.
        """
        if not self._response_slots:
            return [], None

        source = list(hits) if hits is not None else list(self._cycle_hits)
        source.sort(key=lambda hit: hit.timestamp_ns)

        results = align_hits_to_grid(self._response_slots, source)

        # Every scored slot carries its pattern sticking, which makes these
        # rows a labelled answer key for hand inference.
        for result in results:
            slot = result.slot
            if slot is None:
                continue
            self.drill_hits.append(
                DrillHitRecord(
                    session_id=self.session_id,
                    bar_index=slot.bar_index,
                    slot_index=slot.slot_index,
                    pattern_name=self.pattern.name,
                    expected_sticking=slot.step.sticking,
                    target_pad=slot.step.target_pad,
                    target_group=slot.step.target_group,
                    pad=result.hit.pad if result.hit is not None else None,
                    delta_ms=result.delta_ms,
                    velocity=result.hit.velocity if result.hit is not None else None,
                    classification=result.classification,
                    expected_offset_beats=float(slot.step.bar_offset_beats),
                )
            )

        slots_by_bar: dict[int, list[GridSlot]] = {}
        for slot in self._response_slots:
            slots_by_bar.setdefault(slot.bar_index, []).append(slot)

        results_by_bar: dict[int, list[TimingHitResult]] = {}
        for result in results:
            if result.slot is not None:
                results_by_bar.setdefault(result.slot.bar_index, []).append(result)
            else:
                bar_index = self._bar_for_hit(result.hit)
                results_by_bar.setdefault(bar_index, []).append(result)

        scoring_bpm = self._cycle_bpm
        scoring_level = self._cycle_level
        pattern_name = self.pattern.name

        new_results: list[DrillBarResult] = []
        progression: ProgressionEvent | None = None

        for bar_index in sorted(slots_by_bar):
            bar_slots = slots_by_bar[bar_index]
            bar_results = results_by_bar.get(bar_index, [])
            bar_result = score_bar(
                bar_index,
                pattern_name,
                scoring_bpm,
                scoring_level,
                bar_slots,
                bar_results,
            )
            self.bar_results.append(bar_result)
            self.last_bar_result = bar_result
            new_results.append(bar_result)

            event = self._record_streak(bar_result)
            if progression is None and event is not None:
                progression = event

        self.current_bar = max(0, int(self.pattern.bars) - 1)
        if not self.paused and self.phase != DrillPhase.FINISHED:
            self.phase = DrillPhase.EVALUATE

        self._cycle_hits = []
        return new_results, progression

    def _record_streak(self, bar: DrillBarResult) -> ProgressionEvent | None:
        cfg = self.config
        if not cfg.adaptive:
            return None

        good = (
            bar.accuracy_pct >= cfg.promote_accuracy_pct
            and abs(bar.mean_offset_ms) <= cfg.promote_max_abs_offset_ms
            and bar.jitter_ms <= cfg.promote_max_jitter_ms
        )

        if good:
            self.streak_good_bars += 1
            self._poor_streak = 0
            if self.streak_good_bars >= max(1, int(cfg.promote_bars)):
                self.streak_good_bars = 0
                return self._promote()
            return None

        self.streak_good_bars = 0
        if bar.accuracy_pct < cfg.demote_accuracy_pct:
            self._poor_streak += 1
            if (
                self._poor_streak >= max(1, int(cfg.demote_bars))
                and self.bpm > cfg.min_bpm
            ):
                self._poor_streak = 0
                return self._demote()
        else:
            self._poor_streak = 0
        return None

    def _promote(self) -> ProgressionEvent:
        cfg = self.config
        old_bpm = self.bpm
        old_level = self.level
        at_max_bpm = old_bpm >= cfg.max_bpm - 1e-9

        if at_max_bpm:
            new_bpm = old_bpm
            new_level = (
                min(int(cfg.max_level), old_level + 1)
                if old_level < cfg.max_level
                else old_level
            )
            kind = "level_up" if new_level > old_level else "bpm_up"
            message = (
                f"Level {new_level} at max tempo {new_bpm:.0f} BPM"
                if new_level > old_level
                else f"Already at maximum ({old_level}, {old_bpm:.0f} BPM)"
            )
        else:
            new_bpm = min(float(cfg.max_bpm), old_bpm + float(cfg.bpm_step))
            self._bump_count += 1
            if self._bump_count % 2 == 0 and old_level < cfg.max_level:
                new_level = old_level + 1
                kind = "level_up"
                message = (
                    f"Level {new_level} at {new_bpm:.0f} BPM "
                    f"(+{cfg.bpm_step:.0f} BPM)"
                )
            else:
                new_level = old_level
                kind = "bpm_up"
                message = f"Tempo up to {new_bpm:.0f} BPM (+{cfg.bpm_step:.0f})"

        self.bpm = new_bpm
        self.level = new_level
        self.bpm_peak = max(self.bpm_peak, new_bpm)
        if new_level != old_level:
            self.pattern = self._build_pattern()

        event = ProgressionEvent(
            kind=kind,
            old_bpm=old_bpm,
            new_bpm=new_bpm,
            old_level=old_level,
            new_level=new_level,
            message=message,
        )
        self.last_progression = event
        return event

    def _demote(self) -> ProgressionEvent:
        cfg = self.config
        old_bpm = self.bpm
        old_level = self.level
        new_bpm = max(float(cfg.min_bpm), old_bpm - float(cfg.bpm_step))
        self.bpm = new_bpm
        self._poor_streak = 0

        event = ProgressionEvent(
            kind="bpm_down",
            old_bpm=old_bpm,
            new_bpm=new_bpm,
            old_level=old_level,
            new_level=old_level,
            message=f"Tempo down to {new_bpm:.0f} BPM (-{cfg.bpm_step:.0f})",
        )
        self.last_progression = event
        return event

    # -- interactive controls -------------------------------------------
    def adjust_bpm(self, delta: float) -> float:
        """Nudge the tempo by *delta*, clamped to ``[min_bpm, max_bpm]``."""
        cfg = self.config
        self.bpm = _clamp(self.bpm + float(delta), cfg.min_bpm, cfg.max_bpm)
        self.bpm_peak = max(self.bpm_peak, self.bpm)
        return self.bpm

    def toggle_pause(self) -> bool:
        """Pause or resume the drill; returns the new paused state."""
        if self.paused:
            self.paused = False
            self.phase = self._phase_before_pause or DrillPhase.IDLE
            self._phase_before_pause = None
        else:
            self._phase_before_pause = self.phase
            self.paused = True
            self.phase = DrillPhase.PAUSED
        return self.paused

    def toggle_mute(self) -> bool:
        """Toggle the metronome click; returns the new muted state."""
        self.click_muted = not self.click_muted
        return self.click_muted

    # -- telemetry -------------------------------------------------------
    def snapshot(self) -> DrillSnapshot:
        """Return the current drill state for rendering."""
        return DrillSnapshot(
            session_id=self.session_id,
            phase=self.phase,
            pattern=self.pattern,
            bpm=self.bpm,
            bpm_start=self.bpm_start,
            bpm_peak=self.bpm_peak,
            level=self.level,
            current_bar=self.current_bar,
            cycle_index=self.cycle_index,
            last_bar_result=self.last_bar_result,
            recent_deltas_ms=tuple(self._recent_deltas),
            bar_results=tuple(self.bar_results),
            streak_good_bars=self.streak_good_bars,
            last_progression=self.last_progression,
            total_hits=self.total_hits,
            paused=self.paused,
            click_muted=self.click_muted,
        )

    # -- finalize --------------------------------------------------------
    def finalize(
        self,
        store: SessionStore | None = None,
        ended_at: str | None = None,
    ) -> tuple[SessionSummary, list[PadStats], list[DrillBarResult]]:
        """Build and optionally persist the drill session summary."""
        wall_elapsed = max(0.0, time.perf_counter() - self._start_monotonic)

        scheduled = 0.0
        if self._session_start_ns is not None and self._last_end_ns is not None:
            scheduled = max(
                0.0, (self._last_end_ns - self._session_start_ns) / 1_000_000_000.0
            )
        duration = max(wall_elapsed, scheduled)

        metrics = compute_dynamic_metrics(self._hits)
        pad_stats_map = compute_pad_stats(self._hits)
        pad_stats = [pad_stats_map[pad] for pad in sorted(pad_stats_map)]

        jitters = [bar.jitter_ms for bar in self.bar_results]
        mean_jitter = sum(jitters) / len(jitters) if jitters else None

        bar_ratios = [
            bar.hand_balance_ratio
            for bar in self.bar_results
            if bar.hand_balance_ratio is not None
        ]
        if bar_ratios:
            hand_balance = sum(bar_ratios) / len(bar_ratios)
        else:
            hand_balance = metrics.hand_balance_ratio

        drill_bars = list(self.bar_results)

        summary = SessionSummary(
            session_id=self.session_id,
            mode="drill",
            profile=self.profile.name,
            started_at=self._started_at.isoformat(),
            ended_at=ended_at or datetime.now(timezone.utc).isoformat(),
            duration_s=duration,
            total_hits=self.total_hits,
            bpm_start=self.bpm_start,
            bpm_peak=self.bpm_peak,
            mean_jitter_ms=mean_jitter,
            ghost_ratio=metrics.ghost_ratio,
            hand_balance=hand_balance,
            fatigue_onset_s=None,
            notes=self.notes,
            chart_id=(
                self.config.chart_id
                or getattr(self.config.chart, "id", None)
                or None
            ),
            next_step=self.next_step,
        )

        if store is not None:
            raw_events = self._raw_events if self.config.record_raw else ()
            store.save_session(
                summary,
                pad_stats=pad_stats,
                drill_bars=drill_bars,
                raw_events=raw_events,
                drill_hits=self.drill_hits,
            )

        if self.phase != DrillPhase.PAUSED:
            self.phase = DrillPhase.FINISHED

        return summary, pad_stats, drill_bars


__all__ = [
    "BOUNDARY_GRACE_NS",
    "COUNT_IN_BARS",
    "DrillConfig",
    "DrillEngine",
    "DrillPhase",
    "DrillSnapshot",
    "ProgressionEvent",
]
