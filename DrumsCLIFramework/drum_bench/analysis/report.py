"""Per-session drill report and recurring-error detection.

The drill engine already stores a :class:`~drum_bench.models.DrillBarResult`
per scored bar and a :class:`~drum_bench.models.DrillHitRecord` per scored
slot.  This module turns those rows into a read-only report: per-pad timing
bias, overall accuracy/jitter, and a ranked list of recurring mistakes.

Everything here is pure and deterministic.  Empty inputs never raise; they
produce a zeroed report instead so the CLI can render a friendly empty state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_GOOD,
    TIMING_MISS,
    TIMING_TIGHT,
    DrillBarResult,
    DrillHitRecord,
)

#: Offsets beyond this window count as early/late rather than on the beat.
ERROR_WINDOW_MS = 15.0

#: Mean offset beyond this magnitude labels a pad (or bar) early/late.
BIAS_WINDOW_MS = 12.0

#: Minimum matched hits before a per-pad bias label is trusted.
BIAS_MIN_HITS = 4

#: Recurring-error thresholds.  Keep them together so the rules stay legible.
LATE_PAD_MIN_HITS = 4
LATE_PAD_MEAN_MS = 12.0
MISSED_PAD_MIN_EXPECTED = 4
MISSED_PAD_RATE = 0.25
WEAK_BAR_ACCURACY = 70.0
WEAK_SINGLE_BAR_ACCURACY = 50.0
HAND_BIAS_MIN_HITS = 4
HAND_BIAS_MIN_DIFF_MS = 10.0
WEAK_HAND_MIN_EXPECTED = 8
WEAK_HAND_MIN_DIFF_PCT = 15.0

#: Maximum number of recurring findings surfaced by the renderer.
MAX_RECURRING = 10


@dataclass(frozen=True)
class PadErrorSummary:
    """Timing/accuracy summary for one target pad within a session."""

    pad: str
    group: str
    expected: int
    matched: int
    miss: int
    mean_delta_ms: float | None
    mean_abs_delta_ms: float | None
    bias: str  # "late" | "early" | "centred" | "unknown"


@dataclass(frozen=True)
class RecurringError:
    """One recurring mistake, with the evidence that supports it."""

    kind: str
    label: str
    detail: str
    count: int
    severity: float


@dataclass(frozen=True)
class DrillReport:
    """Everything the ``report`` command needs for one drill session."""

    session_id: str
    bars: tuple[DrillBarResult, ...]
    hits: tuple[DrillHitRecord, ...]
    pad_errors: tuple[PadErrorSummary, ...]
    recurring: tuple[RecurringError, ...]
    overall_accuracy_pct: float
    expected_count: int
    matched_count: int
    tight_count: int
    good_count: int
    miss_count: int
    extra_count: int
    mean_offset_ms: float | None
    jitter_ms: float | None
    early_count: int
    late_count: int
    best_bar: DrillBarResult | None
    worst_bar: DrillBarResult | None


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _population_std(values: Sequence[float]) -> float | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def _is_matched(record: DrillHitRecord) -> bool:
    """A scored stroke that reached its pad (extras have no slot)."""

    return record.pad is not None and record.classification != TIMING_MISS


def _matched_deltas(hits: Sequence[DrillHitRecord]) -> list[float]:
    """Offsets that belong to real matched strokes, not misses/extras."""

    return [
        float(record.delta_ms)
        for record in hits
        if record.delta_ms is not None
        and record.classification not in {TIMING_MISS, TIMING_EXTRA}
    ]


def _bias_label(mean_delta_ms: float | None, matched: int) -> str:
    """Classify a mean offset into the four labels used by the UI."""

    if mean_delta_ms is None:
        return "unknown"
    if mean_delta_ms >= BIAS_WINDOW_MS:
        return "late"
    if mean_delta_ms <= -BIAS_WINDOW_MS:
        return "early"
    if matched >= BIAS_MIN_HITS:
        return "centred"
    return "unknown"


def _pad_summaries(hits: Sequence[DrillHitRecord]) -> tuple[PadErrorSummary, ...]:
    """Aggregate drill hits per target pad, sorted by miss rate."""

    grouped: dict[str, list[DrillHitRecord]] = {}
    groups: dict[str, str] = {}
    for record in hits:
        grouped.setdefault(record.target_pad, []).append(record)
        groups.setdefault(record.target_pad, record.target_group)

    summaries: list[PadErrorSummary] = []
    for pad, records in grouped.items():
        expected = len(records)
        matched_records = [record for record in records if _is_matched(record)]
        matched = len(matched_records)
        miss = sum(1 for record in records if record.classification == TIMING_MISS)
        deltas = [
            float(record.delta_ms)
            for record in matched_records
            if record.delta_ms is not None
        ]
        mean_delta = _mean(deltas)
        summaries.append(
            PadErrorSummary(
                pad=pad,
                group=groups[pad],
                expected=expected,
                matched=matched,
                miss=miss,
                mean_delta_ms=mean_delta,
                mean_abs_delta_ms=_mean([abs(value) for value in deltas]),
                bias=_bias_label(mean_delta, matched),
            )
        )

    def sort_key(item: PadErrorSummary) -> tuple[float, int, str]:
        miss_rate = item.miss / item.expected if item.expected else 0.0
        return (-miss_rate, -item.expected, item.pad)

    return tuple(sorted(summaries, key=sort_key))


def _weak_bar_errors(
    bars: Sequence[DrillBarResult], min_evidence: int
) -> list[RecurringError]:
    """Find bar positions that consistently score below 70% across cycles."""

    by_bar: dict[int, list[DrillBarResult]] = {}
    for bar in bars:
        by_bar.setdefault(int(bar.bar_index), []).append(bar)

    repeated = any(len(group) >= 2 for group in by_bar.values())
    threshold = max(1, int(min_evidence))
    errors: list[RecurringError] = []

    for bar_index in sorted(by_bar):
        group = by_bar[bar_index]
        if len(group) < threshold:
            continue
        mean_accuracy = sum(bar.accuracy_pct for bar in group) / len(group)
        if mean_accuracy >= WEAK_BAR_ACCURACY:
            continue
        errors.append(
            RecurringError(
                kind="weak_bar",
                label=f"bar {bar_index + 1} weak",
                detail=(
                    f"bar {bar_index + 1} averages {mean_accuracy:.1f}% "
                    f"across {len(group)} cycles"
                ),
                count=len(group),
                severity=max(0.0, (100.0 - mean_accuracy) / 100.0),
            )
        )

    if not repeated and bars:
        worst = min(bars, key=lambda bar: (bar.accuracy_pct, bar.bar_index))
        if worst.accuracy_pct <= WEAK_SINGLE_BAR_ACCURACY:
            errors.append(
                RecurringError(
                    kind="weak_bar",
                    label=f"bar {worst.bar_index + 1} weak",
                    detail=(
                        f"bar {worst.bar_index + 1} scored "
                        f"{worst.accuracy_pct:.1f}% in its only pass"
                    ),
                    count=1,
                    severity=max(0.0, (100.0 - worst.accuracy_pct) / 100.0),
                )
            )

    return errors


def _hand_errors(hits: Sequence[DrillHitRecord]) -> list[RecurringError]:
    """Detect one hand dragging or under-performing relative to the other."""

    deltas: dict[str, list[float]] = {"L": [], "R": []}
    expected: dict[str, int] = {"L": 0, "R": 0}
    accurate: dict[str, int] = {"L": 0, "R": 0}

    for record in hits:
        hand = record.expected_sticking
        if hand not in ("L", "R"):
            continue
        expected[hand] += 1
        if record.classification in {TIMING_TIGHT, TIMING_GOOD}:
            accurate[hand] += 1
        if (
            record.delta_ms is not None
            and record.classification not in {TIMING_MISS, TIMING_EXTRA}
        ):
            deltas[hand].append(float(record.delta_ms))

    errors: list[RecurringError] = []

    if (
        len(deltas["R"]) >= HAND_BIAS_MIN_HITS
        and len(deltas["L"]) >= HAND_BIAS_MIN_HITS
    ):
        mean_r = sum(deltas["R"]) / len(deltas["R"])
        mean_l = sum(deltas["L"]) / len(deltas["L"])
        difference = mean_r - mean_l
        if abs(difference) >= HAND_BIAS_MIN_DIFF_MS:
            later = "right" if difference > 0 else "left"
            errors.append(
                RecurringError(
                    kind="hand_bias",
                    label=f"{later} hand late",
                    detail=(
                        f"{later} hand lands {abs(difference):.1f} ms later "
                        f"({len(deltas['R'])} R vs {len(deltas['L'])} L hits)"
                    ),
                    count=len(deltas["R"]) + len(deltas["L"]),
                    severity=min(1.0, abs(difference) / 30.0),
                )
            )

    if (
        expected["L"] >= WEAK_HAND_MIN_EXPECTED
        and expected["R"] >= WEAK_HAND_MIN_EXPECTED
    ):
        rate_l = accurate["L"] / expected["L"] * 100.0
        rate_r = accurate["R"] / expected["R"] * 100.0
        difference = abs(rate_l - rate_r)
        if difference >= WEAK_HAND_MIN_DIFF_PCT:
            weaker = "left" if rate_l < rate_r else "right"
            weaker_key = "L" if weaker == "left" else "R"
            errors.append(
                RecurringError(
                    kind="weak_hand",
                    label=f"{weaker} hand weak",
                    detail=(
                        f"left hand {rate_l:.1f}% vs right hand {rate_r:.1f}% "
                        f"tight/good ({expected['L']} vs {expected['R']} expected hits)"
                    ),
                    count=expected[weaker_key],
                    severity=min(1.0, difference / 100.0),
                )
            )

    return errors


def detect_recurring_errors(
    bars: Sequence[DrillBarResult],
    hits: Sequence[DrillHitRecord],
    *,
    min_evidence: int = 2,
) -> tuple[RecurringError, ...]:
    """Return ranked recurring mistakes supported by enough evidence.

    Rules, in no particular order (the result is sorted by severity):

    * ``late_pad`` / ``early_pad`` — a pad with at least four matched hits and
      a mean offset of at least 12 ms in either direction.
    * ``missed_pad`` — at least four expected hits and a miss rate of 25%+.
    * ``weak_bar`` — a bar position that averages below 70% across cycles (or
      the single worst bar when no bar repeats and it scores 50% or less).
    * ``hand_bias`` — one hand lands at least 10 ms later than the other, with
      at least four matched hits per hand.
    * ``weak_hand`` — the tight+good rate differs by 15 percentage points or
      more, with at least eight expected hits per hand.

    ``min_evidence`` controls how many repeated cycles a weak bar needs.
    Duplicate ``(kind, label)`` findings keep the highest severity.
    """

    errors: list[RecurringError] = []

    for summary in _pad_summaries(hits):
        if (
            summary.matched >= LATE_PAD_MIN_HITS
            and summary.mean_delta_ms is not None
            and abs(summary.mean_delta_ms) >= LATE_PAD_MEAN_MS
        ):
            direction = "late" if summary.mean_delta_ms > 0 else "early"
            errors.append(
                RecurringError(
                    kind=f"{direction}_pad",
                    label=f"{summary.pad} {direction}",
                    detail=(
                        f"{summary.pad} averages "
                        f"{summary.mean_delta_ms:+.1f} ms across "
                        f"{summary.matched} matched hits"
                    ),
                    count=summary.matched,
                    severity=min(1.0, abs(summary.mean_delta_ms) / 30.0)
                    * min(1.0, summary.matched / 8.0),
                )
            )

        if summary.expected >= MISSED_PAD_MIN_EXPECTED:
            miss_rate = summary.miss / summary.expected
            if miss_rate >= MISSED_PAD_RATE:
                errors.append(
                    RecurringError(
                        kind="missed_pad",
                        label=f"{summary.pad} missed",
                        detail=(
                            f"{summary.miss} of {summary.expected} expected hits "
                            f"on {summary.pad} were missed ({miss_rate:.0%})"
                        ),
                        count=summary.miss,
                        severity=miss_rate,
                    )
                )

    errors.extend(_weak_bar_errors(bars, min_evidence))
    errors.extend(_hand_errors(hits))

    deduped: dict[tuple[str, str], RecurringError] = {}
    for error in errors:
        key = (error.kind, error.label)
        current = deduped.get(key)
        if current is None or error.severity > current.severity:
            deduped[key] = error

    return tuple(
        sorted(
            deduped.values(),
            key=lambda error: (-error.severity, error.kind, error.label),
        )
    )


def build_drill_report(
    session_id: str,
    bars: Sequence[DrillBarResult],
    hits: Sequence[DrillHitRecord],
    *,
    min_evidence: int = 2,
) -> DrillReport:
    """Build a complete per-session drill report.

    ``bars`` and ``hits`` are assumed to belong to ``session_id`` (the store
    loader already scopes them).  Accuracy is ``100 * (tight + good) /
    expected`` over all bars, clamped to ``0..100``.  Mean offset and jitter
    only use matched strokes with a recorded offset; jitter is the population
    standard deviation, matching the engine's per-bar metric.
    """

    bar_tuple = tuple(bars)
    hit_tuple = tuple(hits)

    expected_count = sum(int(bar.expected_count) for bar in bar_tuple)
    matched_count = sum(int(bar.matched_count) for bar in bar_tuple)
    tight_count = sum(int(bar.tight_count) for bar in bar_tuple)
    good_count = sum(int(bar.good_count) for bar in bar_tuple)
    miss_count = sum(int(bar.miss_count) for bar in bar_tuple)
    extra_count = sum(int(bar.extra_count) for bar in bar_tuple)

    if expected_count > 0:
        overall_accuracy = 100.0 * (tight_count + good_count) / expected_count
        overall_accuracy = max(0.0, min(100.0, overall_accuracy))
    else:
        overall_accuracy = 0.0

    deltas = _matched_deltas(hit_tuple)
    early_count = sum(1 for delta in deltas if delta < -ERROR_WINDOW_MS)
    late_count = sum(1 for delta in deltas if delta > ERROR_WINDOW_MS)

    best_bar = (
        max(bar_tuple, key=lambda bar: (bar.accuracy_pct, -bar.bar_index))
        if bar_tuple
        else None
    )
    worst_bar = (
        min(bar_tuple, key=lambda bar: (bar.accuracy_pct, bar.bar_index))
        if bar_tuple
        else None
    )

    return DrillReport(
        session_id=session_id,
        bars=bar_tuple,
        hits=hit_tuple,
        pad_errors=_pad_summaries(hit_tuple),
        recurring=detect_recurring_errors(
            bar_tuple, hit_tuple, min_evidence=min_evidence
        ),
        overall_accuracy_pct=overall_accuracy,
        expected_count=expected_count,
        matched_count=matched_count,
        tight_count=tight_count,
        good_count=good_count,
        miss_count=miss_count,
        extra_count=extra_count,
        mean_offset_ms=_mean(deltas),
        jitter_ms=_population_std(deltas),
        early_count=early_count,
        late_count=late_count,
        best_bar=best_bar,
        worst_bar=worst_bar,
    )


__all__ = [
    "BIAS_MIN_HITS",
    "BIAS_WINDOW_MS",
    "DrillReport",
    "ERROR_WINDOW_MS",
    "MAX_RECURRING",
    "PadErrorSummary",
    "RecurringError",
    "build_drill_report",
    "detect_recurring_errors",
]
