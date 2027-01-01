"""Input-latency calibration from metronome clicks.

The player hears a click from the module's MIDI output and plays a note.  The
listener timestamps that note when the MIDI message arrives, which includes the
module's sensor-to-USB path plus any pad/backend delay.  Comparing the click
grid with the matching hits gives a stable offset; positive values mean the
timestamped hit arrived after the click, so the listener should subtract that
much from future timestamps.

Everything here is pure: no MIDI, no filesystem, no wall clock.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

#: Matched samples required for the "high" confidence label.
_HIGH_CONFIDENCE_SAMPLES = 12

#: MAD bound (milliseconds) for the "high" confidence label.
_HIGH_CONFIDENCE_MAD_MS = 8.0

#: Matched samples required for the "medium" confidence label.
_MEDIUM_CONFIDENCE_SAMPLES = 6


@dataclass(frozen=True)
class CalibrationSample:
    """One click/hit pair used by the latency estimate."""

    click_ns: int
    hit_ns: int
    delta_ms: float


@dataclass(frozen=True)
class LatencyCalibration:
    """Result of matching metronome clicks to recorded pad hits.

    ``samples`` is sorted by hit time.  When fewer than ``min_samples`` clicks
    could be matched, every statistical field is ``None`` and ``confidence`` is
    ``"none"``; the report can still show the raw matched samples.
    """

    samples: tuple[CalibrationSample, ...]
    matched_count: int
    median_delta_ms: float | None
    mean_delta_ms: float | None
    #: Median absolute deviation around :attr:`median_delta_ms`.
    mad_ms: float | None
    #: Median rounded to 0.1 ms, ready to store as the listener offset.
    recommended_offset_ms: float | None
    confidence: str
    tolerance_ms: float


def _empty_result(
    samples: Sequence[CalibrationSample],
    tolerance_ms: float,
) -> LatencyCalibration:
    return LatencyCalibration(
        samples=tuple(samples),
        matched_count=len(samples),
        median_delta_ms=None,
        mean_delta_ms=None,
        mad_ms=None,
        recommended_offset_ms=None,
        confidence="none",
        tolerance_ms=tolerance_ms,
    )


def _confidence(matched: int, mad_ms: float, min_samples: int) -> str:
    if matched >= _HIGH_CONFIDENCE_SAMPLES and mad_ms <= _HIGH_CONFIDENCE_MAD_MS:
        return "high"
    if matched >= _MEDIUM_CONFIDENCE_SAMPLES:
        return "medium"
    if matched >= min_samples:
        return "low"
    return "none"


def estimate_latency_offset(
    click_times_ns: Sequence[int],
    hit_times_ns: Sequence[int],
    *,
    tolerance_ms: float = 80.0,
    min_samples: int = 4,
) -> LatencyCalibration:
    """Estimate the raw input-latency offset from click and hit timestamp grids.

    Matching is greedy one-to-one by smallest absolute delta: every click/hit
    pair within ``±tolerance_ms`` is enumerated with a bisect window around each
    click, the globally smallest deltas are accepted first, and each click and
    hit is used at most once.  A hit outside every click's window is ignored.

    Deltas are ``hit - click`` in milliseconds, so a positive value means the
    hit arrived late.  ``recommended_offset_ms`` is the rounded median: a
    positive recommendation should be *subtracted* from raw hit timestamps.

    Args:
        click_times_ns: Click timestamps in nanoseconds (any order).
        hit_times_ns: Hit timestamps in nanoseconds (any order).
        tolerance_ms: Half-width of the matching window in milliseconds.
        min_samples: Minimum number of matched pairs for a recommendation.

    Raises:
        ValueError: if *tolerance_ms* is not finite and positive, or
            *min_samples* is not an integer >= 1.
    """

    tolerance = float(tolerance_ms)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(f"tolerance_ms must be finite and positive, got {tolerance_ms!r}")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise ValueError(f"min_samples must be an integer >= 1, got {min_samples!r}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples!r}")

    clicks = sorted(int(value) for value in click_times_ns)
    hits = sorted(int(value) for value in hit_times_ns)
    if not clicks or not hits:
        return _empty_result((), tolerance)

    tolerance_ns = tolerance * 1_000_000.0
    candidates: list[tuple[int, int, int]] = []
    for click_index, click_ns in enumerate(clicks):
        low = bisect.bisect_left(hits, click_ns - tolerance_ns)
        high = bisect.bisect_right(hits, click_ns + tolerance_ns)
        for hit_index in range(low, high):
            candidates.append((abs(hits[hit_index] - click_ns), click_index, hit_index))
    # Sorting by (delta, click index, hit index) keeps ties deterministic.
    candidates.sort()

    used_clicks: set[int] = set()
    used_hits: set[int] = set()
    samples: list[CalibrationSample] = []
    for _, click_index, hit_index in candidates:
        if click_index in used_clicks or hit_index in used_hits:
            continue
        used_clicks.add(click_index)
        used_hits.add(hit_index)
        samples.append(
            CalibrationSample(
                click_ns=clicks[click_index],
                hit_ns=hits[hit_index],
                delta_ms=(hits[hit_index] - clicks[click_index]) / 1_000_000.0,
            )
        )

    samples.sort(key=lambda sample: (sample.hit_ns, sample.click_ns))
    if len(samples) < min_samples:
        return _empty_result(samples, tolerance)

    deltas = [sample.delta_ms for sample in samples]
    median = float(statistics.median(deltas))
    mad = float(statistics.median([abs(delta - median) for delta in deltas]))
    mean = float(statistics.mean(deltas))

    return LatencyCalibration(
        samples=tuple(samples),
        matched_count=len(samples),
        median_delta_ms=median,
        mean_delta_ms=mean,
        mad_ms=mad,
        recommended_offset_ms=round(median, 1),
        confidence=_confidence(len(samples), mad, min_samples),
        tolerance_ms=tolerance,
    )


__all__ = [
    "CalibrationSample",
    "LatencyCalibration",
    "estimate_latency_offset",
]
