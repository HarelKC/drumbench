"""Fit sticking priors from the player's own drill sessions.

Every drill bar already records which hand each pattern slot asked for, so the
answer key exists without any labelling effort.  This module turns those rows
into the per-pad and per-group log-odds used by
:class:`~drum_bench.analysis.sticking.StickingModel`.

Fitting is a smoothed count, not a neural network: ``log((R + a) / (L + a))``
with ``a`` pseudo-counts pulled toward the built-in prior.  That means a pad you
have hit twice barely moves, and a pad you have hit two thousand times speaks
for itself.  It is deterministic, inspectable, and instant.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from drum_bench.analysis.sticking import (
    DEFAULT_GROUP_BIAS,
    LEFT,
    RIGHT,
    StickingModel,
)
from drum_bench.models import DrillHitRecord

#: Pseudo-counts pulling every fitted bias toward the built-in prior.
SMOOTHING = 4.0

#: Samples required before a pad gets its own bias instead of its group's.
MIN_PAD_SAMPLES = 12

#: Samples required before a group bias is adjusted at all.
MIN_GROUP_SAMPLES = 8


@dataclass(frozen=True)
class FittedSticking:
    """A fitted model plus enough provenance to explain it."""

    model: StickingModel
    samples: int
    pad_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    group_counts: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def right_share(self) -> float:
        right = sum(counts[0] for counts in self.pad_counts.values())
        left = sum(counts[1] for counts in self.pad_counts.values())
        total = right + left
        return right / total if total else 0.0

    def describe(self, limit: int = 8) -> list[str]:
        """Human-readable lines, strongest hand preferences first."""
        rows = []
        for pad, (right, left) in self.pad_counts.items():
            total = right + left
            if total < MIN_PAD_SAMPLES:
                continue
            share = right / total if total else 0.0
            if share >= 0.85:
                hand = "right hand"
            elif share <= 0.15:
                hand = "left hand"
            else:
                hand = "mixed"
            rows.append((total, pad, hand, share))
        rows.sort(key=lambda item: -item[0])
        return [
            f"{pad}: {hand} on {share:.0%} of {total} labelled strokes"
            for total, pad, hand, share in rows[:limit]
        ]


def _log_odds(right: int, left: int, prior_bias: float, smoothing: float) -> float:
    prior_right = 1.0 / (1.0 + math.exp(-prior_bias))
    numerator = right + smoothing * prior_right
    denominator = left + smoothing * (1.0 - prior_right)
    if numerator <= 0.0 or denominator <= 0.0:  # pragma: no cover - defensive
        return prior_bias
    return math.log(numerator / denominator)


def fit_sticking_model(
    records: Sequence[DrillHitRecord],
    base: StickingModel | None = None,
    smoothing: float = SMOOTHING,
    min_pad_samples: int = MIN_PAD_SAMPLES,
    min_group_samples: int = MIN_GROUP_SAMPLES,
) -> FittedSticking:
    """Fit per-player pad and group biases from labelled drill strokes.

    Args:
        records: Rows from ``drill_hits`` (missed strokes are ignored — there is
            no velocity, but the *intent* is still informative, so they are
            counted for the hand label using ``target_pad``).
        base: Starting model; the built-in priors when omitted.
        smoothing: Pseudo-counts pulling each estimate toward *base*.
        min_pad_samples: Labelled strokes before a pad gets its own bias.
        min_group_samples: Labelled strokes before a group bias is adjusted.
    """
    if base is None:
        base = StickingModel()
    if smoothing < 0.0:
        raise ValueError("smoothing must be non-negative")

    pad_counts: dict[str, list[int]] = {}
    group_of: dict[str, str] = {}
    group_counts: dict[str, list[int]] = {}

    for record in records:
        hand = record.expected_sticking
        if hand not in {LEFT, RIGHT}:
            continue
        pad = record.target_pad
        if not pad:
            continue
        pad_bucket = pad_counts.setdefault(pad, [0, 0])
        group_of.setdefault(pad, record.target_group or pad)
        group_bucket = group_counts.setdefault(group_of[pad], [0, 0])
        index = 0 if hand == RIGHT else 1
        pad_bucket[index] += 1
        group_bucket[index] += 1

    group_bias = dict(base.group_bias)
    for group, (right, left) in group_counts.items():
        if right + left < min_group_samples:
            continue
        prior = float(base.group_bias.get(group, DEFAULT_GROUP_BIAS.get(group, 0.0)))
        group_bias[group] = _log_odds(right, left, prior, smoothing)

    pad_bias: dict[str, float] = {}
    for pad, (right, left) in pad_counts.items():
        if right + left < min_pad_samples:
            continue
        group = group_of[pad]
        prior = float(group_bias.get(group, 0.0))
        pad_bias[pad] = _log_odds(right, left, prior, smoothing)

    model = StickingModel(
        group_bias=group_bias,
        pad_bias=pad_bias,
        same_pad_min_gap_ms=base.same_pad_min_gap_ms,
        cross_pad_min_gap_ms=base.cross_pad_min_gap_ms,
        repeat_cost=base.repeat_cost,
        impossible_cost=base.impossible_cost,
        velocity_bias=base.velocity_bias,
    )
    return FittedSticking(
        model=model,
        samples=sum(right + left for right, left in pad_counts.values()),
        pad_counts={pad: (counts[0], counts[1]) for pad, counts in pad_counts.items()},
        group_counts={
            group: (counts[0], counts[1]) for group, counts in group_counts.items()
        },
    )


__all__ = [
    "FittedSticking",
    "MIN_GROUP_SAMPLES",
    "MIN_PAD_SAMPLES",
    "SMOOTHING",
    "fit_sticking_model",
]
