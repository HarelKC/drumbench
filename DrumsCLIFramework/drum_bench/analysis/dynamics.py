"""Dynamics analysis: velocity statistics, ghost notes and hand symmetry.

Everything in this module is pure and deterministic. The streaming
:class:`DynamicsTracker` is a thin convenience wrapper that retains ingested
events and recomputes the pure functions on demand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from drum_bench.models import (
    DynamicMetrics,
    HitEvent,
    PadStats,
    TimingHitResult,
)

VELOCITY_MIN = 1
VELOCITY_MAX = 127

#: Minimum per-pad hits before an automatic accent/tap split is attempted.
MIN_SPLIT_HITS = 8


@dataclass(frozen=True)
class AccentTapSplit:
    """Accent-versus-tap velocity separation for one pad.

    ``threshold`` is ``None`` when no split was found; in that case every hit
    is reported as a tap so ``accent_count + tap_count`` still equals the pad's
    hit count.  ``bimodal`` is ``True`` only when the split sits in a real
    valley between two velocity populations.
    """

    pad: str
    threshold: int | None
    accent_count: int
    tap_count: int
    accent_avg: float | None
    tap_avg: float | None
    ratio: float | None
    spread: float | None
    bimodal: bool


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _population_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def percentile(values: Sequence[float], p: float) -> float:
    """Return the *p*-th percentile (0..100) using linear interpolation.

    Args:
        values: Non-empty sequence of numbers.
        p: Percentile in ``[0, 100]``; values outside the range are clamped.

    Raises:
        ValueError: if *values* is empty.
    """
    data = sorted(float(value) for value in values)
    if not data:
        raise ValueError("percentile() requires at least one value")
    if p <= 0.0:
        return data[0]
    if p >= 100.0:
        return data[-1]
    rank = (len(data) - 1) * p / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return data[lower]
    fraction = rank - lower
    return data[lower] + (data[upper] - data[lower]) * fraction


#: Minimum snare hits before velocity bands are calibrated from the data.
MIN_CALIBRATION_HITS = 16

#: Minimum share of hits each side of an automatic split must hold.
MIN_CLUSTER_SHARE = 0.20


def _otsu_candidate(values: Sequence[int]) -> int | None:
    """Return the raw Otsu boundary (highest velocity of the quiet cluster).

    No sample-count or cluster-share guards are applied here; callers add the
    guards appropriate for their use case.
    """

    histogram = [0] * (VELOCITY_MAX + 1)
    for value in values:
        histogram[value] += 1

    total = len(values)
    sum_all = sum(index * count for index, count in enumerate(histogram))
    sum_background = 0
    weight_background = 0
    best_variance = -1.0
    best_threshold: int | None = None

    for threshold in range(VELOCITY_MIN, VELOCITY_MAX):
        weight_background += histogram[threshold]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += threshold * histogram[threshold]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        between = weight_background * weight_foreground * (
            mean_background - mean_foreground
        ) ** 2
        if between > best_variance:
            best_variance = between
            best_threshold = threshold

    return best_threshold


def otsu_threshold(velocities: Sequence[int]) -> int | None:
    """Return the velocity that best splits *velocities* into two clusters.

    Ghost notes and backbeats are two populations on the same pad, so the
    boundary between them belongs on the player's own velocity curve rather
    than at a fixed MIDI velocity.  Returns ``None`` when the sample is too
    small or too lopsided for a split to mean anything.
    """
    values = [max(VELOCITY_MIN, min(VELOCITY_MAX, int(value))) for value in velocities]
    if len(values) < MIN_CALIBRATION_HITS:
        return None

    best_threshold = _otsu_candidate(values)
    if best_threshold is None:
        return None

    below = sum(1 for value in values if value < best_threshold)
    above = len(values) - below
    if below < len(values) * MIN_CLUSTER_SHARE or above < len(values) * MIN_CLUSTER_SHARE:
        return None
    return best_threshold


def _is_bimodal(values: Sequence[int], split: int) -> bool:
    """True when *split* sits in a real valley between two separated peaks.

    Otsu always returns *a* threshold, even for a single hump, and a unimodal
    session then gets ~70% of its hits labelled "ghost".  Require the two sides
    to have distinct peaks separated by a sustained gap before trusting it.
    """
    histogram = [0] * (VELOCITY_MAX + 1)
    for value in values:
        histogram[max(VELOCITY_MIN, min(VELOCITY_MAX, int(value)))] += 1

    left_slice = range(VELOCITY_MIN, min(split, VELOCITY_MAX - 1) + 1)
    right_slice = range(max(split + 1, VELOCITY_MIN + 1), VELOCITY_MAX + 1)
    if not left_slice or not right_slice:  # pragma: no cover - defensive
        return False

    left_peak = max(left_slice, key=lambda index: histogram[index])
    right_peak = max(right_slice, key=lambda index: histogram[index])
    if histogram[left_peak] <= 0 or histogram[right_peak] <= 0:
        return False
    # The louder cluster must be clearly louder, not a shoulder of the same hump.
    if right_peak < left_peak * 1.5:
        return False
    valley = min(histogram[left_peak : right_peak + 1])
    return valley <= 0.20 * min(histogram[left_peak], histogram[right_peak])


def calibrate_velocity_bands(
    snare_velocities: Sequence[int],
    ghost_threshold: int | None = None,
    backbeat_min: int | None = None,
    backbeat_max: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(ghost, backbeat_min, backbeat_max)`` for a kit/player.

    Explicit arguments always win.  When the player's snare velocities form two
    clear clusters (ghosts plus backbeats) the boundary comes from an Otsu
    split.  A single-hump distribution has no ghost population to find, so the
    bands are placed relative to the player's own 90th percentile instead:
    ghost below ``0.60 x p90``, backbeat from ``0.85 x p90``, accent above.  The
    GM-style defaults are used when there are too few hits to calibrate.
    """
    values = [int(value) for value in snare_velocities]
    split = otsu_threshold(values) if ghost_threshold is None else None
    if split is not None and _is_bimodal(values, split):
        loud = [value for value in values if value >= split]
        ghost = int(split)
        low = (
            int(round(percentile(loud, 25.0)))
            if backbeat_min is None
            else int(backbeat_min)
        )
        high = (
            int(round(percentile(loud, 90.0)))
            if backbeat_max is None
            else int(backbeat_max)
        )
        low = max(ghost + 1, low)
        high = max(low, high)
        return ghost, low, high

    if not values or len(values) < MIN_CALIBRATION_HITS:
        ghost = 35 if ghost_threshold is None else int(ghost_threshold)
        low = 90 if backbeat_min is None else int(backbeat_min)
        high = 120 if backbeat_max is None else int(backbeat_max)
        return ghost, low, high

    reference = percentile(values, 90.0)
    ghost = (
        max(VELOCITY_MIN + 1, int(round(0.60 * reference)))
        if ghost_threshold is None
        else int(ghost_threshold)
    )
    low = (
        max(ghost + 1, int(round(0.85 * reference)))
        if backbeat_min is None
        else int(backbeat_min)
    )
    high = (
        max(low, min(VELOCITY_MAX, int(round(1.10 * reference))))
        if backbeat_max is None
        else int(backbeat_max)
    )
    return ghost, low, high


def is_bimodal_split(
    velocities: Sequence[int],
    split: int,
) -> bool:
    """Public wrapper around the internal valley test for a split point."""

    return _is_bimodal(velocities, int(split))


def _unsplit(pad: str, count: int) -> AccentTapSplit:
    """The canonical "no split" result: every hit is a tap."""

    return AccentTapSplit(
        pad=pad,
        threshold=None,
        accent_count=0,
        tap_count=count,
        accent_avg=None,
        tap_avg=None,
        ratio=None,
        spread=None,
        bimodal=False,
    )


def split_accent_tap(
    velocities: Sequence[int],
    *,
    threshold: int | None = None,
    min_count: int = MIN_SPLIT_HITS,
) -> AccentTapSplit:
    """Separate one pad's velocities into accent and tap populations.

    Velocities are clamped to the MIDI range ``1..127``.  With no explicit
    *threshold*, an Otsu split is accepted only when it is genuinely bimodal;
    otherwise the pad is returned unsplit.  An explicit threshold is always
    used for classification, but ``bimodal`` still reports whether that
    boundary lies in a real valley.

    The returned ``pad`` is empty; :func:`compute_accent_tap_by_pad` fills it
    in.  When either side would be empty, the result is the canonical unsplit
    shape (``threshold=None``, all taps) so callers never see a one-sided
    "split".

    Args:
        velocities: Hit velocities for one pad, in any order.
        threshold: Optional explicit split velocity (inclusive accent).
        min_count: Minimum hits before any split is attempted.

    Raises:
        ValueError: if *min_count* is below 1 or *threshold* is outside
            ``0..127``.
    """

    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
        raise ValueError(f"min_count must be an integer >= 1, got {min_count!r}")

    values = [max(VELOCITY_MIN, min(VELOCITY_MAX, int(value))) for value in velocities]
    if len(values) < min_count:
        return _unsplit("", len(values))

    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, int):
            raise ValueError(f"threshold must be an integer in 0..127, got {threshold!r}")
        if not 0 <= threshold <= 127:
            raise ValueError(f"threshold must be in 0..127, got {threshold!r}")
        split = int(threshold)
        bimodal = is_bimodal_split(values, split)
    else:
        # Use the raw Otsu boundary: the public ``otsu_threshold`` also requires
        # 20% of samples on each side, which rejects a clean two-population pad
        # where no hit sits below the quiet cluster's peak.
        candidate = _otsu_candidate(values)
        if candidate is None:
            return _unsplit("", len(values))
        # Otsu in this module returns the highest velocity of the quieter
        # cluster (its between-class score plateaus through the gap).  Shift by
        # one so the split is the first accent velocity, matching the
        # documented ``accent = velocity >= threshold`` rule.
        split = candidate + 1
        if split > VELOCITY_MAX or not is_bimodal_split(values, split):
            return _unsplit("", len(values))
        bimodal = True

    accents = [value for value in values if value >= split]
    taps = [value for value in values if value < split]
    if not accents or not taps:
        return _unsplit("", len(values))

    accent_avg = _mean(accents)
    tap_avg = _mean(taps)
    return AccentTapSplit(
        pad="",
        threshold=split,
        accent_count=len(accents),
        tap_count=len(taps),
        accent_avg=accent_avg,
        tap_avg=tap_avg,
        ratio=accent_avg / tap_avg if tap_avg > 0.0 else None,
        spread=accent_avg - tap_avg,
        bimodal=bimodal,
    )


def compute_accent_tap_by_pad(
    hits: Sequence[HitEvent],
    *,
    min_count: int = MIN_SPLIT_HITS,
) -> dict[str, AccentTapSplit]:
    """Run :func:`split_accent_tap` per pad, sorted by pad name.

    Non-bimodal pads are included so the report can show that a pad was
    examined and did not separate into accents and taps.
    """

    grouped: dict[str, list[int]] = {}
    for event in hits:
        grouped.setdefault(event.pad, []).append(int(event.velocity))

    return {
        pad: replace(split_accent_tap(velocities, min_count=min_count), pad=pad)
        for pad, velocities in sorted(grouped.items())
    }


def _histogram(velocities: Sequence[int], bins: int) -> tuple[int, ...]:
    counts = [0] * bins
    for velocity in velocities:
        clamped = max(VELOCITY_MIN, min(VELOCITY_MAX, int(velocity)))
        index = (clamped - VELOCITY_MIN) * bins // VELOCITY_MAX
        counts[min(bins - 1, index)] += 1
    return tuple(counts)


def compute_pad_stats(
    events: Sequence[HitEvent],
    bins: int = 8,
) -> dict[str, PadStats]:
    """Aggregate velocity statistics per pad.

    The histogram spans the MIDI note-on velocity range ``[1..127]`` across
    *bins* equal buckets. The returned mapping is sorted by pad name.
    """
    if bins <= 0:
        raise ValueError("bins must be positive")

    grouped: dict[str, list[HitEvent]] = {}
    for event in events:
        grouped.setdefault(event.pad, []).append(event)

    stats: dict[str, PadStats] = {}
    for pad in sorted(grouped):
        pad_events = grouped[pad]
        velocities = [int(event.velocity) for event in pad_events]
        stats[pad] = PadStats(
            pad=pad,
            group=pad_events[0].group,
            hit_count=len(velocities),
            vel_min=min(velocities),
            vel_avg=_mean(velocities),
            vel_p10=percentile(velocities, 10.0),
            vel_p90=percentile(velocities, 90.0),
            vel_max=max(velocities),
            histogram=_histogram(velocities, bins),
        )
    return stats


def _coefficient_of_variation(iois: Sequence[float]) -> float:
    if not iois:
        return 0.0
    mean = _mean(iois)
    if mean <= 0.0:
        return 0.0
    return _population_std(iois) / mean


def detect_alternating_runs(
    events: Sequence[HitEvent],
    group: str = "snare",
    max_ioi_ms: float = 250.0,
    max_cv: float = 0.25,
    min_run_len: int = 4,
) -> list[list[HitEvent]]:
    """Find contiguous rapid same-group runs of consistent spacing.

    A run breaks whenever an IOI exceeds *max_ioi_ms* or adding it would push
    the run's IOI coefficient of variation above *max_cv*. Such runs are the
    raw material for free-play alternating-stroke symmetry analysis.

    Args:
        events: Hit events (any order; sorted chronologically internally).
        group: Group to inspect (``"snare"`` by default).
        max_ioi_ms: Maximum gap for two hits to remain in the same run.
        max_cv: Maximum coefficient of variation of the run's IOIs.
        min_run_len: Minimum number of hits for a run to be returned.
    """
    if min_run_len < 2:
        raise ValueError("min_run_len must be at least 2")

    ordered = sorted(
        (event for event in events if event.group == group),
        key=lambda event: event.timestamp_ns,
    )
    if not ordered:
        return []

    runs: list[list[HitEvent]] = []
    current: list[HitEvent] = [ordered[0]]
    iois: list[float] = []

    for previous, event in zip(ordered, ordered[1:]):
        ioi = (event.timestamp_ns - previous.timestamp_ns) / 1_000_000.0
        if ioi <= 0.0 or ioi > max_ioi_ms:
            runs.append(current)
            current = [event]
            iois = []
            continue

        candidate_iois = iois + [ioi]
        if _coefficient_of_variation(candidate_iois) <= max_cv:
            current.append(event)
            iois = candidate_iois
        else:
            runs.append(current)
            # Start a fresh run from the previous hit so a single outlier
            # spacing does not throw away the pair that just formed.
            current = [previous, event]
            iois = [ioi]

    runs.append(current)
    return [run for run in runs if len(run) >= min_run_len]


def compute_dynamic_metrics(
    events: Sequence[HitEvent],
    ghost_threshold: int | None = None,
    backbeat_min: int | None = None,
    backbeat_max: int | None = None,
) -> DynamicMetrics:
    """Compute snare velocity-band counts and stroke symmetry.

    Velocity bands for ``group == "snare"``:

    * ghost: ``velocity < ghost_threshold``
    * soft: ``ghost_threshold <= velocity < backbeat_min``
    * backbeat: ``backbeat_min <= velocity <= backbeat_max``
    * accent: ``velocity > backbeat_max``

    When a threshold is left as ``None`` the bands are calibrated from the
    player's own snare velocities (see :func:`calibrate_velocity_bands`), so a
    kit whose backbeats peak at 70 is not judged against a GM velocity curve
    that peaks at 120.

    ``dynamic_spread`` is ``p90 - p10`` across snare hits (falling back to all
    hits when the session has no snare hits).

    Free-play ``hand_balance_ratio`` is always ``None``: with a single pad and
    no sticking labels there is no way to know which hand played a stroke, and
    guessing from stroke order invents a number.  What *is* measurable on
    single-pad runs is stroke symmetry — the velocity of each trailing stroke
    relative to the leading stroke — exposed as ``stroke_symmetry``.  Drill
    mode, which carries explicit sticking, is where real L/R balance lives.
    """
    snare_hits = [event for event in events if event.group == "snare"]
    snare_count = len(snare_hits)
    ghost_cut, backbeat_low, backbeat_high = calibrate_velocity_bands(
        [event.velocity for event in snare_hits],
        ghost_threshold=ghost_threshold,
        backbeat_min=backbeat_min,
        backbeat_max=backbeat_max,
    )

    ghost_hits = sum(1 for event in snare_hits if event.velocity < ghost_cut)
    soft_hits = sum(
        1 for event in snare_hits if ghost_cut <= event.velocity < backbeat_low
    )
    backbeat_hits = sum(
        1 for event in snare_hits if backbeat_low <= event.velocity <= backbeat_high
    )
    accent_hits = sum(1 for event in snare_hits if event.velocity > backbeat_high)

    ghost_ratio = ghost_hits / snare_count if snare_count else 0.0

    spread_source = snare_hits if snare_hits else list(events)
    if spread_source:
        dynamic_spread = percentile(
            [float(event.velocity) for event in spread_source], 90.0
        ) - percentile([float(event.velocity) for event in spread_source], 10.0)
    else:
        dynamic_spread = 0.0

    runs = detect_alternating_runs(events)
    leading: list[float] = []
    trailing: list[float] = []
    for run in runs:
        for index, event in enumerate(run):
            if index % 2 == 0:
                leading.append(float(event.velocity))
            else:
                trailing.append(float(event.velocity))

    stroke_symmetry: float | None = None
    if leading and trailing:
        leading_avg = _mean(leading)
        trailing_avg = _mean(trailing)
        if leading_avg > 0.0:
            stroke_symmetry = trailing_avg / leading_avg

    return DynamicMetrics(
        snare_hits=snare_count,
        ghost_hits=ghost_hits,
        soft_hits=soft_hits,
        backbeat_hits=backbeat_hits,
        accent_hits=accent_hits,
        ghost_ratio=ghost_ratio,
        dynamic_spread=dynamic_spread,
        hand_balance_ratio=None,
        left_avg_vel=None,
        right_avg_vel=None,
        alternating_runs=len(runs),
        stroke_symmetry=stroke_symmetry,
        alternating_strokes=len(leading) + len(trailing),
        ghost_threshold=ghost_cut,
        backbeat_min=backbeat_low,
        backbeat_max=backbeat_high,
    )


def compute_sticking_hand_balance(
    results: Sequence[TimingHitResult],
) -> tuple[float | None, float | None, float | None]:
    """Return ``(ratio_L_over_R, left_avg_vel, right_avg_vel)``.

    Only matched results whose slot has explicit ``"L"``/``"R"`` sticking are
    used. Any component is ``None`` when the corresponding hand has no hits;
    the ratio additionally requires a non-zero right-hand average.
    """
    left: list[float] = []
    right: list[float] = []
    for result in results:
        if result.slot is None or result.hit is None:
            continue
        sticking = result.slot.step.sticking
        if sticking == "L":
            left.append(float(result.hit.velocity))
        elif sticking == "R":
            right.append(float(result.hit.velocity))

    left_avg = _mean(left) if left else None
    right_avg = _mean(right) if right else None
    if left_avg is None or right_avg is None or right_avg == 0.0:
        ratio = None
    else:
        ratio = left_avg / right_avg
    return ratio, left_avg, right_avg


class DynamicsTracker:
    """Streaming wrapper around the pure dynamics functions with dirty caching.

    Per-pad velocity counts/histograms accumulate incrementally and snapshots
    are cached between hits so high-frequency UI ticks do O(1) work when idle
    and only recompute touched pads on updates.
    """

    def __init__(self, bins: int = 8) -> None:
        if bins <= 0:
            raise ValueError("bins must be positive")
        self._bins = int(bins)
        self._events: list[HitEvent] = []
        self._pad_group: dict[str, str] = {}
        self._pad_vels: dict[str, list[int]] = {}
        self._pad_hist: dict[str, list[int]] = {}
        self._dirty_pads: set[str] = set()
        self._pad_stats_cache: dict[str, PadStats] = {}
        self._metrics_dirty = True
        self._metrics_cache: DynamicMetrics | None = None

    @property
    def events(self) -> tuple[HitEvent, ...]:
        """A read-only view of the ingested events."""
        return tuple(self._events)

    def add_event(self, event: HitEvent) -> None:
        """Ingest one hit event."""
        self._events.append(event)
        pad = event.pad
        velocity = int(event.velocity)
        if pad not in self._pad_vels:
            self._pad_group[pad] = event.group
            self._pad_vels[pad] = []
            self._pad_hist[pad] = [0] * self._bins
        self._pad_vels[pad].append(velocity)
        clamped = max(VELOCITY_MIN, min(VELOCITY_MAX, velocity))
        bucket = min(self._bins - 1, (clamped - VELOCITY_MIN) * self._bins // VELOCITY_MAX)
        self._pad_hist[pad][bucket] += 1
        self._dirty_pads.add(pad)
        self._metrics_dirty = True

    def pad_stats(self) -> dict[str, PadStats]:
        """Per-pad velocity statistics for everything ingested so far."""
        if self._dirty_pads:
            for pad in self._dirty_pads:
                vels = self._pad_vels[pad]
                self._pad_stats_cache[pad] = PadStats(
                    pad=pad,
                    group=self._pad_group[pad],
                    hit_count=len(vels),
                    vel_min=min(vels),
                    vel_avg=_mean(vels),
                    vel_p10=percentile(vels, 10.0),
                    vel_p90=percentile(vels, 90.0),
                    vel_max=max(vels),
                    histogram=tuple(self._pad_hist[pad]),
                )
            self._dirty_pads.clear()
        return {pad: self._pad_stats_cache[pad] for pad in sorted(self._pad_stats_cache)}

    def metrics(self) -> DynamicMetrics:
        """Dynamic metrics for everything ingested so far."""
        if self._metrics_dirty or self._metrics_cache is None:
            self._metrics_cache = compute_dynamic_metrics(self._events)
            self._metrics_dirty = False
        return self._metrics_cache

    def reset(self) -> None:
        """Drop all ingested events."""
        self._events.clear()
        self._pad_group.clear()
        self._pad_vels.clear()
        self._pad_hist.clear()
        self._dirty_pads.clear()
        self._pad_stats_cache.clear()
        self._metrics_dirty = True
        self._metrics_cache = None


__all__ = [
    "AccentTapSplit",
    "DynamicsTracker",
    "MIN_SPLIT_HITS",
    "calibrate_velocity_bands",
    "compute_accent_tap_by_pad",
    "compute_dynamic_metrics",
    "compute_pad_stats",
    "compute_sticking_hand_balance",
    "detect_alternating_runs",
    "is_bimodal_split",
    "otsu_threshold",
    "percentile",
    "split_accent_tap",
]
