"""Timing analysis: inter-onset intervals, passive tempo and grid alignment.

All functions here are pure: they take model objects from
:mod:`drum_bench.models` and return plain values or model instances. No I/O,
no global state and no third-party dependencies.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_GOOD,
    TIMING_LOOSE,
    TIMING_MISS,
    TIMING_TIGHT,
    DrillBarResult,
    GridSlot,
    HitEvent,
    TimingHitResult,
)

#: Groups used when estimating a passive playing tempo. These are the limbs
#: that normally carry the pulse in a drum groove.
TEMPO_GROUPS = frozenset({"kick", "snare", "hihat"})

#: Width of the histogram bins (in BPM) used to cluster candidate tempos.
_BPM_BIN_WIDTH = 2.0

#: Candidate tempos within +-1 bin of the dominant bin are kept for the final
#: median estimate.
_CLUSTER_NEIGHBOURS = 1


def _median(values: Sequence[float]) -> float:
    """Return the median of *values* (caller guarantees non-empty)."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _population_std(values: Sequence[float]) -> float:
    """Population standard deviation (0.0 for fewer than two values)."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def compute_iois_ms(events: Sequence[HitEvent], group: str | None = None) -> list[float]:
    """Return inter-onset intervals in milliseconds between consecutive hits.

    Args:
        events: Hit events, in any order (they are sorted by ``timestamp_ns``).
        group: When given, only hits whose ``group`` matches are considered.

    Returns:
        A list of positive IOIs in milliseconds, in chronological order.
    """
    filtered = [event for event in events if group is None or event.group == group]
    filtered.sort(key=lambda event: event.timestamp_ns)
    iois: list[float] = []
    for previous, current in zip(filtered, filtered[1:]):
        ioi = (current.timestamp_ns - previous.timestamp_ns) / 1_000_000.0
        if ioi > 0.0:
            iois.append(ioi)
    return iois


def _fold_bpm(bpm: float, min_bpm: float, max_bpm: float) -> float | None:
    """Fold a candidate tempo by powers of two into ``[min_bpm, max_bpm]``."""
    if bpm <= 0.0:
        return None
    folded = bpm
    while folded < min_bpm:
        folded *= 2.0
    while folded > max_bpm:
        folded /= 2.0
    if min_bpm <= folded <= max_bpm:
        return folded
    return None


def _dominant_bpm(candidates: Sequence[float]) -> float:
    """Return the median of the dominant histogram cluster for *candidates*."""
    counts = Counter(int(bpm // _BPM_BIN_WIDTH) for bpm in candidates)
    overall_median = _median(candidates)
    best_bin, _ = max(
        counts.items(),
        key=lambda item: (
            item[1],
            -abs((item[0] + 0.5) * _BPM_BIN_WIDTH - overall_median),
        ),
    )
    low = (best_bin - _CLUSTER_NEIGHBOURS) * _BPM_BIN_WIDTH
    high = (best_bin + _CLUSTER_NEIGHBOURS + 1) * _BPM_BIN_WIDTH
    cluster = [bpm for bpm in candidates if low <= bpm < high]
    if not cluster:  # pragma: no cover - defensive: best bin always qualifies
        cluster = list(candidates)
    return _median(cluster)


def _matches_tempo(bpm: float, target: float, tolerance: float = 0.10) -> bool:
    return abs(bpm - target) / target <= tolerance


def _anchor_subharmonic_support(
    events: Sequence[HitEvent],
    half_bpm: float,
    full_bpm: float,
) -> bool:
    """Return True when kick/accented-snare pulse clearly anchors at *half_bpm*.

    In a real drum groove (e.g. 100 BPM rock with 8th-note hi-hats or 16th-note
    rolls), raw consecutive IOIs often cluster at double-time (200 BPM) because
    ``[min_bpm, max_bpm]`` spans more than two octaves. Comparing against the
    macro pulse (kick + accented snare hits >= 90 velocity) resolves that octave
    ambiguity without halving genuine fast quarter-note playing.
    """
    if half_bpm <= 0.0:
        return False

    anchor_bpms: list[float] = []
    for subset in (
        [e for e in events if e.group == "kick"],
        [e for e in events if e.group == "snare" and e.velocity >= 90],
        [e for e in events if e.group in {"kick", "snare"} and e.velocity >= 90],
    ):
        subset.sort(key=lambda e: e.timestamp_ns)
        for prev, curr in zip(subset, subset[1:]):
            ioi_ms = (curr.timestamp_ns - prev.timestamp_ns) / 1_000_000.0
            if ioi_ms <= 0.0:
                continue
            anchor_bpms.append(60_000.0 / ioi_ms)

    if len(anchor_bpms) < 4:
        return False

    half_matches = sum(
        1
        for bpm in anchor_bpms
        if _matches_tempo(bpm, half_bpm) or _matches_tempo(bpm, half_bpm / 2.0)
    )
    full_matches = sum(1 for bpm in anchor_bpms if _matches_tempo(bpm, full_bpm))
    total = len(anchor_bpms)
    return (half_matches / total) >= 0.45 and (full_matches / total) < 0.30


def estimate_bpm(
    events: Sequence[HitEvent],
    min_bpm: float = 50.0,
    max_bpm: float = 220.0,
) -> float | None:
    """Estimate a passive playing tempo from kick/snare/hi-hat IOIs.

    Every IOI is converted to a BPM candidate, folded by powers of two into
    ``[min_bpm, max_bpm]`` (so half-time and double-time feels collapse into
    range), and clustered in a BPM histogram. When the dominant cluster lands at
    a double-time subdivision while the kick/accented-snare macro pulse clearly
    anchors one octave lower, the estimate is disambiguated down to that beat
    tempo.

    Args:
        events: Hit events from the session.
        min_bpm: Lower bound of the accepted tempo range.
        max_bpm: Upper bound of the accepted tempo range.

    Returns:
        The estimated tempo in BPM, or ``None`` when fewer than four usable
        IOIs are available.
    """
    if min_bpm <= 0.0 or max_bpm <= min_bpm:
        raise ValueError("max_bpm must be greater than a positive min_bpm")

    filtered = [event for event in events if event.group in TEMPO_GROUPS]
    filtered.sort(key=lambda event: event.timestamp_ns)

    candidates: list[float] = []
    for previous, current in zip(filtered, filtered[1:]):
        ioi_ms = (current.timestamp_ns - previous.timestamp_ns) / 1_000_000.0
        if ioi_ms <= 0.0:
            continue
        folded = _fold_bpm(60_000.0 / ioi_ms, min_bpm, max_bpm)
        if folded is not None:
            candidates.append(folded)

    if len(candidates) < 4:
        return None

    estimate = _dominant_bpm(candidates)
    half = estimate / 2.0
    if half >= min_bpm and _anchor_subharmonic_support(filtered, half, estimate):
        return half
    return estimate


#: Bin width used to turn hit onsets into a pulse train for confidence scoring.
_TEMPO_BIN_MS = 10.0

#: Metrical relationships (relative to a candidate beat) that a tempo estimate
#: is allowed to move to.  3/2 and 2/3 are the shuffle/triplet relationships;
#: without them every swing or 12/8 feel reports 1.5x its real tempo.
_TEMPO_LEVELS: tuple[float, ...] = (1.0, 2.0 / 3.0, 3.0 / 2.0, 0.5, 2.0)

#: Minimum normalized autocorrelation for an estimate to count as stable.
TEMPO_CONFIDENCE_FLOOR = 0.35


@dataclass(frozen=True)
class TempoEstimate:
    """A tempo estimate that carries its own reliability.

    ``bpm`` is the most plausible metrical level, ``confidence`` in ``0..1``
    measures how much the hit pulse train actually repeats at that level
    (a contrast score, not a raw autocorrelation), and ``alternatives`` holds
    other metrical levels that scored within 60% of the winner.  ``stable`` is
    ``confidence >= TEMPO_CONFIDENCE_FLOOR``; callers should not persist or
    headline an unstable tempo as fact.
    """

    bpm: float | None
    confidence: float
    alternatives: tuple[float, ...] = ()
    stable: bool = False


def _pulse_train(events: Sequence[HitEvent], bin_ms: float) -> list[float]:
    """Bin hit onsets into a mean-centred pulse train."""
    if not events:
        return []
    ordered = sorted(event.timestamp_ns for event in events)
    bin_ns = int(bin_ms * 1_000_000.0)
    if bin_ns <= 0:
        return []
    start = ordered[0]
    length = (ordered[-1] - start) // bin_ns + 2
    pulses = [0.0] * int(length)
    for timestamp in ordered:
        index = min(len(pulses) - 1, int((timestamp - start) // bin_ns))
        pulses[index] += 1.0
    mean = sum(pulses) / len(pulses)
    return [value - mean for value in pulses]


def _pulse_energy(pulses: Sequence[float]) -> float:
    return sum(value * value for value in pulses)


def _autocorrelation(pulses: Sequence[float], energy: float, lag: int) -> float:
    """Normalized autocorrelation at *lag* (``1.0`` means perfect periodicity)."""
    if lag <= 0 or energy <= 0.0 or lag >= len(pulses):
        return 0.0
    total = 0.0
    for index in range(len(pulses) - lag):
        total += pulses[index] * pulses[index + lag]
    return total / energy


def _lag_ms(bpm: float) -> float:
    return 60_000.0 / bpm


def _level_score(
    pulses: Sequence[float],
    energy: float,
    bpm: float,
    tolerance: float = 0.04,
) -> float:
    """Best autocorrelation score near the lag for *bpm* (±*tolerance*)."""
    centre = _lag_ms(bpm) / _TEMPO_BIN_MS
    spread = max(1, int(round(centre * tolerance)))
    scores = []
    for offset in range(-spread, spread + 1):
        lag = int(round(centre)) + offset
        if lag >= 2:
            scores.append(_autocorrelation(pulses, energy, lag))
    return max(scores) if scores else 0.0


#: Autocorrelation peak that counts as "strongly periodic".  Sparse human
#: free play typically peaks around 0.10-0.20; a locked-in performance at a
#: steady tempo peaks well above 0.5.
_PERIODICITY_REFERENCE = 0.50


def _periodicity_confidence(peak: float) -> float:
    """Map an autocorrelation peak to a ``0..1`` confidence."""
    if peak <= 0.0:
        return 0.0
    return max(0.0, min(1.0, peak / _PERIODICITY_REFERENCE))


def estimate_tempo(
    events: Sequence[HitEvent],
    min_bpm: float = 50.0,
    max_bpm: float = 220.0,
) -> TempoEstimate:
    """Estimate tempo together with a periodicity confidence.

    Unlike :func:`estimate_bpm`, this considers the triplet relationship
    (``3/2``) as well as the octave relationship (``2``) when resolving which
    metrical level the player was on, and it reports how strongly the hit
    onsets actually repeat.  A shuffle such as the Rosanna groove has three
    evenly spaced hat/ghost positions per beat, so an octave-only estimator
    reports 1.5x the real tempo; scoring the ``2/3`` level against the pulse
    train compensates for that without guessing.

    Args:
        events: Hit events from the session (any order).
        min_bpm: Lower bound of the accepted tempo range.
        max_bpm: Upper bound of the accepted tempo range.

    Returns:
        A :class:`TempoEstimate`; ``bpm`` is ``None`` when there are too few
        hits to estimate anything.
    """
    if min_bpm <= 0.0 or max_bpm <= min_bpm:
        raise ValueError("max_bpm must be greater than a positive min_bpm")

    hits = [event for event in events if event.group != "unmapped"]
    if len(hits) < 8:
        return TempoEstimate(bpm=None, confidence=0.0)

    base = estimate_bpm(hits, min_bpm=min_bpm, max_bpm=max_bpm)
    if base is None:
        return TempoEstimate(bpm=None, confidence=0.0)

    pulses = _pulse_train(hits, _TEMPO_BIN_MS)
    energy = _pulse_energy(pulses)
    if energy <= 0.0:
        return TempoEstimate(bpm=base, confidence=0.0)

    candidates: list[float] = []
    for factor in _TEMPO_LEVELS:
        level = base * factor
        if min_bpm <= level <= max_bpm and all(
            abs(level - existing) > 0.5 for existing in candidates
        ):
            candidates.append(level)
    if not candidates:  # pragma: no cover - base is always inside the range
        candidates = [base]

    scored = [(candidate, _level_score(pulses, energy, candidate)) for candidate in candidates]
    best_score = max((score for _, score in scored), default=0.0)
    # Autocorrelation scores can be negative (anti-correlated lags), so a
    # multiplicative threshold would move the wrong way and select nothing.
    margin = max(1e-9, abs(best_score) * 0.15)
    near_best = [item for item in scored if item[1] >= best_score - margin]
    if not near_best:  # pragma: no cover - defensive
        near_best = [max(scored, key=lambda item: item[1])]
    # Prefer the dominant-IOI level when it is effectively tied; the metrical
    # level is genuinely ambiguous, so stability beats a marginal score win.
    best_bpm, _ = min(
        near_best,
        key=lambda item: (
            0 if abs(item[0] - base) < 0.5 else 1,
            abs(item[0] - 120.0),
        ),
    )

    lag_scores = []
    for bpm in range(int(min_bpm), int(max_bpm) + 1):
        lag_scores.append(_level_score(pulses, energy, bpm))
    confidence = _periodicity_confidence(max(lag_scores, default=0.0))
    alternatives = tuple(
        bpm
        for bpm, score in sorted(scored, key=lambda item: -item[1])
        if score >= best_score * 0.60 and bpm != best_bpm
    )
    return TempoEstimate(
        bpm=best_bpm,
        confidence=confidence,
        alternatives=alternatives,
        stable=confidence >= TEMPO_CONFIDENCE_FLOOR,
    )


def _window_from_timestamps(timestamps_ns: Sequence[int]) -> float:
    if len(timestamps_ns) < 2:
        return 50.0
    ordered = sorted(timestamps_ns)
    gaps = [
        (later - earlier) / 1_000_000.0
        for earlier, later in zip(ordered, ordered[1:])
        if later > earlier
    ]
    if not gaps:
        return 50.0
    return min(65.0, 0.45 * min(gaps))


def _default_window_ms(slots: Sequence[GridSlot]) -> float:
    """Compute a matching window from the smallest gap between grid slots."""
    return _window_from_timestamps([slot.expected_ns for slot in slots])


def _group_windows_ms(slots: Sequence[GridSlot]) -> dict[str, float]:
    """Compute per-group matching windows so cross-limb polyrhythms keep full tolerance."""
    by_group: dict[str, list[int]] = {}
    for slot in slots:
        by_group.setdefault(slot.step.target_group, []).append(slot.expected_ns)
    return {group: _window_from_timestamps(ts) for group, ts in by_group.items()}


def align_hits_to_grid(
    slots: Sequence[GridSlot],
    hits: Sequence[HitEvent],
    window_ms: float | None = None,
    tight_ms: float = 15.0,
    good_ms: float = 30.0,
    match_group: bool = True,
) -> list[TimingHitResult]:
    """Match actual hits to expected grid slots on a continuous timeline.

    Matching is greedy but optimal for the closest pairs: all candidate
    ``(abs(delta), slot_index, hit_index)`` triples inside the matching window
    are sorted and assigned one-to-one. Because *slots* is expected to span the
    whole drill (all bars), an early hit belonging to bar N+1 is matched to
    that bar's slot 0 instead of stealing bar N's final slot or being dropped.

    When *window_ms* is ``None`` and *match_group* is ``True``, each target pad
    group gets its own window computed from same-group slot gaps so close
    cross-limb hits (e.g. 5:4 polyrhythms) never over-shrink tolerance.
    """
    slot_list = list(slots)
    hit_list = list(hits)

    explicit_window: float | None = None
    group_windows: dict[str, float] | None = None
    if window_ms is not None:
        explicit_window = max(0.0, float(window_ms))
    elif match_group:
        group_windows = _group_windows_ms(slot_list)
    else:
        explicit_window = max(0.0, _default_window_ms(slot_list))

    # Index hits by timestamp (and group when match_group=True) so candidate
    # lookup runs in O(S log H) instead of O(S * H).
    if match_group:
        hits_by_group: dict[str, tuple[list[int], list[int]]] = {}
        raw_by_group: dict[str, list[tuple[int, int]]] = {}
        for hit_index, hit in enumerate(hit_list):
            raw_by_group.setdefault(hit.group, []).append((hit.timestamp_ns, hit_index))
        for group, pairs in raw_by_group.items():
            pairs.sort(key=lambda item: item[0])
            hits_by_group[group] = (
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs],
            )
    else:
        all_pairs = sorted((hit.timestamp_ns, idx) for idx, hit in enumerate(hit_list))
        all_ts = [pair[0] for pair in all_pairs]
        all_idx = [pair[1] for pair in all_pairs]

    candidates: list[tuple[float, int, int]] = []
    for slot_index, slot in enumerate(slot_list):
        if match_group:
            bucket = hits_by_group.get(slot.step.target_group)
            if bucket is None:
                continue
            ts_list, idx_list = bucket
            win_ms = (
                explicit_window
                if explicit_window is not None
                else group_windows.get(slot.step.target_group, 50.0)  # type: ignore[union-attr]
            )
        else:
            ts_list, idx_list = all_ts, all_idx
            win_ms = explicit_window if explicit_window is not None else 50.0

        win_ns = int(math.ceil(win_ms * 1_000_000.0))
        lo = bisect.bisect_left(ts_list, slot.expected_ns - win_ns)
        hi = bisect.bisect_right(ts_list, slot.expected_ns + win_ns)
        for pos in range(lo, hi):
            hit_index = idx_list[pos]
            delta_ms = (ts_list[pos] - slot.expected_ns) / 1_000_000.0
            abs_delta = abs(delta_ms)
            if abs_delta <= win_ms:
                candidates.append((abs_delta, slot_index, hit_index))

    candidates.sort(key=lambda candidate: (candidate[0], candidate[1], candidate[2]))

    slot_to_hit: dict[int, int] = {}
    matched_hits: set[int] = set()
    for _, slot_index, hit_index in candidates:
        if slot_index in slot_to_hit or hit_index in matched_hits:
            continue
        slot_to_hit[slot_index] = hit_index
        matched_hits.add(hit_index)

    results: list[TimingHitResult] = []
    for slot_index, slot in enumerate(slot_list):
        hit_index = slot_to_hit.get(slot_index)
        if hit_index is None:
            results.append(
                TimingHitResult(
                    slot=slot,
                    hit=None,
                    delta_ms=None,
                    classification=TIMING_MISS,
                )
            )
            continue
        hit = hit_list[hit_index]
        delta_ms = (hit.timestamp_ns - slot.expected_ns) / 1_000_000.0
        abs_delta = abs(delta_ms)
        if abs_delta <= tight_ms:
            classification = TIMING_TIGHT
        elif abs_delta <= good_ms:
            classification = TIMING_GOOD
        else:
            classification = TIMING_LOOSE
        results.append(
            TimingHitResult(
                slot=slot,
                hit=hit,
                delta_ms=delta_ms,
                classification=classification,
            )
        )

    for hit_index, hit in enumerate(hit_list):
        if hit_index not in matched_hits:
            results.append(
                TimingHitResult(
                    slot=None,
                    hit=hit,
                    delta_ms=None,
                    classification=TIMING_EXTRA,
                )
            )

    return results


def score_bar(
    bar_index: int,
    pattern_name: str,
    bpm: float,
    level: int,
    slots: Sequence[GridSlot],
    results: Sequence[TimingHitResult],
) -> DrillBarResult:
    """Summarize one bar of a drill run.

    ``accuracy_pct`` is the percentage of expected slots that landed ``tight``
    or ``good``: ``100 * (tight + good) / expected``, clamped to ``0..100``.
    Misses and loose hits reduce it directly; extra hits do not subtract from
    it (they are counted separately in ``extra_count``). A bar with no
    expected slots scores ``0.0``.

    Jitter is the population standard deviation of matched offsets; ``rmse``
    is ``sqrt(mean(delta**2))``. Both are ``0.0`` with fewer than two matched
    offsets. Hand balance uses matched slots with explicit ``"L"``/``"R"``
    sticking: ``mean(left velocity) / mean(right velocity)``.
    """
    slot_list = list(slots)
    result_list = list(results)

    expected_count = len(slot_list)
    tight_count = sum(1 for result in result_list if result.classification == TIMING_TIGHT)
    good_count = sum(1 for result in result_list if result.classification == TIMING_GOOD)
    miss_count = sum(1 for result in result_list if result.classification == TIMING_MISS)
    extra_count = sum(1 for result in result_list if result.classification == TIMING_EXTRA)

    matched = [
        result
        for result in result_list
        if result.slot is not None and result.hit is not None and result.delta_ms is not None
    ]
    matched_count = len(matched)

    if expected_count:
        accuracy_pct = 100.0 * (tight_count + good_count) / expected_count
        accuracy_pct = max(0.0, min(100.0, accuracy_pct))
    else:
        accuracy_pct = 0.0

    deltas = [result.delta_ms for result in matched if result.delta_ms is not None]
    if deltas:
        mean_offset_ms = sum(deltas) / len(deltas)
        jitter_ms = _population_std(deltas)
        rmse_ms = math.sqrt(sum(delta * delta for delta in deltas) / len(deltas))
    else:
        mean_offset_ms = 0.0
        jitter_ms = 0.0
        rmse_ms = 0.0

    left_velocities: list[float] = []
    right_velocities: list[float] = []
    left_offsets: list[float] = []
    right_offsets: list[float] = []
    for result in matched:
        assert result.slot is not None and result.hit is not None and result.delta_ms is not None
        sticking = result.slot.step.sticking
        if sticking == "L":
            left_velocities.append(float(result.hit.velocity))
            left_offsets.append(result.delta_ms)
        elif sticking == "R":
            right_velocities.append(float(result.hit.velocity))
            right_offsets.append(result.delta_ms)

    if left_velocities and right_velocities:
        left_mean = sum(left_velocities) / len(left_velocities)
        right_mean = sum(right_velocities) / len(right_velocities)
        hand_balance_ratio = left_mean / right_mean if right_mean else None
    else:
        hand_balance_ratio = None

    left_offset_ms = sum(left_offsets) / len(left_offsets) if left_offsets else None
    right_offset_ms = sum(right_offsets) / len(right_offsets) if right_offsets else None

    return DrillBarResult(
        bar_index=bar_index,
        pattern_name=pattern_name,
        bpm=bpm,
        level=level,
        expected_count=expected_count,
        matched_count=matched_count,
        tight_count=tight_count,
        good_count=good_count,
        miss_count=miss_count,
        extra_count=extra_count,
        accuracy_pct=accuracy_pct,
        mean_offset_ms=mean_offset_ms,
        jitter_ms=jitter_ms,
        rmse_ms=rmse_ms,
        hand_balance_ratio=hand_balance_ratio,
        left_offset_ms=left_offset_ms,
        right_offset_ms=right_offset_ms,
    )


__all__ = [
    "TEMPO_CONFIDENCE_FLOOR",
    "TEMPO_GROUPS",
    "TempoEstimate",
    "align_hits_to_grid",
    "compute_iois_ms",
    "estimate_bpm",
    "estimate_tempo",
    "score_bar",
]
