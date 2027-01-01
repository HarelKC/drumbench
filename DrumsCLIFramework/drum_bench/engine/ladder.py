"""Tempo-ladder search for the fastest clean practice tempo.

A ladder walks a pattern through increasing metronome tempos and stops at the
first rung that is not clean.  This module contains only the pure summary logic
and dataclasses; :mod:`drum_bench.cli` owns the mock/live playback loops.

Rungs are expected to be supplied in chronological order with monotonically
non-decreasing BPM values.  The input is deliberately not over-validated: the
summarizer trusts its caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from drum_bench.models import DrillBarResult


@dataclass(frozen=True)
class LadderRung:
    """Aggregated result of one tempo rung."""

    bpm: float
    bars: tuple[DrillBarResult, ...]
    accuracy_pct: float
    mean_offset_ms: float | None
    mean_abs_offset_ms: float | None
    jitter_ms: float | None
    clean: bool


@dataclass(frozen=True)
class LadderResult:
    """The full tempo-ladder outcome."""

    pattern_name: str
    start_bpm: float
    step_bpm: float
    max_bpm: float
    clean_accuracy: float
    max_clean_bpm: float | None
    rungs: tuple[LadderRung, ...]
    #: Why the ladder stopped: ``"first_rung_failed"``, ``"failed_rung"``,
    #: ``"max_bpm"`` or ``"safety_limit"`` (the latter is set by the caller).
    stopped_reason: str


def next_bpm(current_bpm: float, step_bpm: float, max_bpm: float) -> float | None:
    """Return the next ladder tempo, or ``None`` when *max_bpm* is reached.

    The step is clamped so the final rung lands exactly on ``max_bpm`` instead
    of overshooting it.
    """

    current = float(current_bpm)
    step = float(step_bpm)
    maximum = float(max_bpm)
    if step <= 0.0:
        raise ValueError(f"step_bpm must be positive, got {step_bpm!r}")
    if current >= maximum - 1e-9:
        return None
    return min(maximum, current + step)


def _weighted_mean(
    values: Sequence[float],
    weights: Sequence[int],
) -> float | None:
    """Mean of *values* weighted by *weights*, falling back to unweighted."""

    if not values:
        return None
    total_weight = sum(max(0, int(weight)) for weight in weights)
    if total_weight > 0:
        weighted = sum(
            float(value) * max(0, int(weight))
            for value, weight in zip(values, weights)
        )
        return weighted / total_weight
    return sum(float(value) for value in values) / len(values)


def _summarize_rung(
    bpm: float,
    bars: Sequence[DrillBarResult],
    *,
    clean_accuracy: float,
    max_abs_offset_ms: float,
    max_jitter_ms: float,
) -> LadderRung:
    bar_tuple = tuple(bars)
    if not bar_tuple:
        return LadderRung(
            bpm=float(bpm),
            bars=(),
            accuracy_pct=0.0,
            mean_offset_ms=None,
            mean_abs_offset_ms=None,
            jitter_ms=None,
            clean=False,
        )

    expected = sum(max(0, int(bar.expected_count)) for bar in bar_tuple)
    hits = sum(max(0, int(bar.tight_count)) + max(0, int(bar.good_count)) for bar in bar_tuple)
    accuracy = 100.0 * hits / expected if expected > 0 else 0.0

    weights = [max(0, int(bar.matched_count)) for bar in bar_tuple]
    mean_offset = _weighted_mean(
        [float(bar.mean_offset_ms) for bar in bar_tuple], weights
    )
    mean_abs_offset = _weighted_mean(
        [abs(float(bar.mean_offset_ms)) for bar in bar_tuple], weights
    )
    jitter = _weighted_mean([float(bar.jitter_ms) for bar in bar_tuple], weights)

    clean = (
        accuracy >= float(clean_accuracy)
        and mean_offset is not None
        and abs(mean_offset) <= float(max_abs_offset_ms)
        and jitter is not None
        and jitter <= float(max_jitter_ms)
    )
    return LadderRung(
        bpm=float(bpm),
        bars=bar_tuple,
        accuracy_pct=accuracy,
        mean_offset_ms=mean_offset,
        mean_abs_offset_ms=mean_abs_offset,
        jitter_ms=jitter,
        clean=clean,
    )


def summarize_ladder(
    pattern_name: str,
    start_bpm: float,
    step_bpm: float,
    max_bpm: float,
    rung_bars: Sequence[tuple[float, Sequence[DrillBarResult]]],
    *,
    clean_accuracy: float = 90.0,
    max_abs_offset_ms: float = 25.0,
    max_jitter_ms: float = 25.0,
) -> LadderResult:
    """Aggregate per-rung bar results into a :class:`LadderResult`.

    Accuracy is ``100 * (tight + good) / expected`` across the rung's bars.
    Offsets and jitter are averaged across bars, weighted by each bar's matched
    hit count; bars without matched hits fall back to a plain unweighted mean.
    A rung is clean when accuracy, absolute mean offset and jitter all stay
    within their thresholds.  Rungs without bars score 0% and are not clean.

    Args:
        pattern_name: Drill pattern that was laddered.
        start_bpm: First tempo tried.
        step_bpm: Tempo increment between rungs.
        max_bpm: Upper tempo bound.
        rung_bars: ``(bpm, bars)`` pairs in chronological order with
            monotonically non-decreasing BPM values.
        clean_accuracy: Minimum accuracy percentage for a clean rung.
        max_abs_offset_ms: Largest tolerated absolute mean offset.
        max_jitter_ms: Largest tolerated jitter.

    Returns:
        The aggregated ladder result.  The last clean rung determines
        ``max_clean_bpm``; a failing last rung yields ``"first_rung_failed"``
        when it is the only rung, otherwise ``"failed_rung"``.  An empty run is
        treated as a failed first rung.
    """

    rungs = tuple(
        _summarize_rung(
            bpm,
            bars,
            clean_accuracy=clean_accuracy,
            max_abs_offset_ms=max_abs_offset_ms,
            max_jitter_ms=max_jitter_ms,
        )
        for bpm, bars in rung_bars
    )

    clean_bpms = [rung.bpm for rung in rungs if rung.clean]
    max_clean_bpm = max(clean_bpms) if clean_bpms else None

    if not rungs or not rungs[-1].clean:
        stopped_reason = "first_rung_failed" if len(rungs) <= 1 else "failed_rung"
    else:
        stopped_reason = "max_bpm"

    return LadderResult(
        pattern_name=pattern_name,
        start_bpm=float(start_bpm),
        step_bpm=float(step_bpm),
        max_bpm=float(max_bpm),
        clean_accuracy=float(clean_accuracy),
        max_clean_bpm=max_clean_bpm,
        rungs=rungs,
        stopped_reason=stopped_reason,
    )


__all__ = [
    "LadderResult",
    "LadderRung",
    "next_bpm",
    "summarize_ladder",
]
