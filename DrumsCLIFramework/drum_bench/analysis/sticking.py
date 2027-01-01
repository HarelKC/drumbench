"""Sticking inference: which hand played each stroke.

A MIDI drum kit reports *what* was hit and *when*, never *which hand*.  That is
the one piece of information every drummer metric silently assumes, and it is
recoverable well enough to be useful because hands are physically constrained:

* a stroke quieter than the pad's own prior still costs a hand a trip,
* one hand cannot hit two pads 30 ms apart,
* hats and ride sit under the right hand, toms lean left, and
* fast single-pad work alternates.

The decoder below is a two-state (L/R) hidden Markov model solved with Viterbi,
with foot groups (kick, hi-hat pedal) removed from the hand problem entirely.
Priors are per **group**, not per pad, so a user profile that renames `snare_head`
to `snare_1` still works.  Everything is deterministic and costs O(n).

Nothing here is learned from a black box: when the drummer plays a drill, the
pattern already contains the true sticking, which is how this model is scored
and how a per-player prior can be fitted later.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from drum_bench.models import HitEvent

LEFT = "L"
RIGHT = "R"
FOOT = "F"

#: Groups whose strokes are played by a foot and therefore consume no hand.
FOOT_GROUPS = frozenset({"kick", "hihat_pedal"})

#: Log-odds that a stroke on this group is played by the right hand (right-handed
#: drummer).  Positive favours R, negative favours L, zero is neutral.
DEFAULT_GROUP_BIAS: dict[str, float] = {
    "hihat": 1.7,
    "ride": 1.4,
    "crash1": 0.9,
    "crash2": 0.9,
    "splash": 0.7,
    "china": 0.7,
    "snare": 0.0,
    "tom1": -1.1,
    "tom2": -0.5,
    "tom3": 0.6,
    "tom4": 0.9,
}

#: Fallback bias for a group the table does not know.
UNKNOWN_GROUP_BIAS = 0.0

#: Two strokes by the same hand on the same pad closer than this are treated as
#: physically implausible, not merely unlikely.
SAME_PAD_MIN_GAP_MS = 62.0

#: Same hand, different pad: the hand has to travel.
CROSS_PAD_MIN_GAP_MS = 105.0

#: Cost of repeating a hand when a quicker alternation was available.
REPEAT_COST = 0.28

#: Cost of an implausible same-hand pair (still finite so the DP stays solvable).
IMPOSSIBLE_COST = 6.0

#: How strongly velocity leans toward the dominant (right) hand.  Accents are
#: usually played by the stronger hand; ghosts by the weaker one.
VELOCITY_BIAS = 0.5

#: Velocity treated as neutral evidence.
NEUTRAL_VELOCITY = 76

#: Velocity points per unit of accent evidence.
VELOCITY_SCALE = 40.0

#: Posterior margin below which a stroke is reported as ambiguous.
AMBIGUOUS_MARGIN = 0.25


@dataclass(frozen=True)
class StickingModel:
    """Priors and physical limits used by :func:`infer_sticking`."""

    group_bias: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GROUP_BIAS))
    #: Per-pad overrides fitted from the player's own drill sessions.  These win
    #: over the group prior when present.
    pad_bias: dict[str, float] = field(default_factory=dict)
    same_pad_min_gap_ms: float = SAME_PAD_MIN_GAP_MS
    cross_pad_min_gap_ms: float = CROSS_PAD_MIN_GAP_MS
    repeat_cost: float = REPEAT_COST
    impossible_cost: float = IMPOSSIBLE_COST
    velocity_bias: float = VELOCITY_BIAS

    @classmethod
    def for_left_handed(cls) -> "StickingModel":
        """Mirror the anatomical priors for a left-handed setup."""
        return cls(
            group_bias={group: -bias for group, bias in DEFAULT_GROUP_BIAS.items()},
            velocity_bias=-VELOCITY_BIAS,
        )

    def bias(
        self,
        group: str,
        velocity: int | None = None,
        pad: str | None = None,
    ) -> float:
        """Log-odds of a right-hand stroke on *group*/*pad* at *velocity*."""
        if pad is not None and pad in self.pad_bias:
            bias = float(self.pad_bias[pad])
        else:
            bias = float(self.group_bias.get(group, UNKNOWN_GROUP_BIAS))
        if velocity is not None:
            bias += (
                (float(velocity) - NEUTRAL_VELOCITY) / VELOCITY_SCALE
            ) * self.velocity_bias
        return bias


@dataclass(frozen=True)
class StickingInference:
    """Per-hit hand assignment with a confidence measure."""

    hands: tuple[str, ...]
    confidence: float
    ambiguous: tuple[int, ...] = ()
    hand_counts: dict[str, int] = field(default_factory=dict)

    @property
    def left_share(self) -> float:
        total = self.hand_counts.get(LEFT, 0) + self.hand_counts.get(RIGHT, 0)
        if not total:
            return 0.0
        return self.hand_counts.get(LEFT, 0) / total


def _emission(bias: float, hand: str) -> float:
    """Negative log-probability of *hand* given a group bias (log-odds of R)."""
    # P(R) = sigmoid(bias); cost = -log P(hand).
    p_right = 1.0 / (1.0 + math.exp(-bias))
    p = p_right if hand == RIGHT else 1.0 - p_right
    return -math.log(max(1e-9, p))


def _transition(
    model: StickingModel,
    previous: HitEvent,
    current: HitEvent,
    previous_hand: str,
    current_hand: str,
) -> float:
    """Cost of moving from *previous_hand* to *current_hand* for this pair."""
    if previous_hand != current_hand:
        return 0.0
    gap_ms = (current.timestamp_ns - previous.timestamp_ns) / 1_000_000.0
    same_pad = current.pad == previous.pad
    limit = model.same_pad_min_gap_ms if same_pad else model.cross_pad_min_gap_ms
    if gap_ms < limit:
        # One hand cannot be in two places that quickly.
        return model.impossible_cost
    if gap_ms < limit * 3.0:
        # Fast enough that an alternation was likely available.
        return model.repeat_cost
    return 0.05


def is_foot(hit: HitEvent) -> bool:
    """True when *hit* is played by a foot rather than a hand.

    Covers the kick, the hi-hat pedal (which arrives as a note on most modules,
    not only as a controller) and any pad explicitly mapped to a pedal zone.
    """
    if hit.group in FOOT_GROUPS or hit.group == "unmapped":
        return True
    if hit.group == "hihat" and hit.zone in {"pedal", "foot"}:
        return True
    return hit.pad.endswith("_pedal")


def _hand_hits(hits: Sequence[HitEvent]) -> list[int]:
    """Indices of hits that require a hand (foot strokes excluded)."""
    return [index for index, hit in enumerate(hits) if not is_foot(hit)]


def infer_sticking(
    hits: Sequence[HitEvent],
    model: StickingModel | None = None,
) -> StickingInference:
    """Assign ``L``/``R`` to every hit, ``F`` to foot strokes.

    The sequence is decoded with Viterbi over two hand states; the posterior
    margin comes from a forward-backward pass, so genuinely ambiguous strokes
    (a slow, evenly spaced snare pattern) are reported instead of hidden.

    Args:
        hits: Hit events in any order.
        model: Priors to use; a right-handed default is built when omitted.

    Returns:
        A :class:`StickingInference` aligned 1:1 with ``hits``.
    """
    if model is None:
        model = StickingModel()

    n = len(hits)
    if n == 0:
        return StickingInference(hands=(), confidence=0.0, hand_counts={})

    ordered_index = sorted(range(n), key=lambda index: hits[index].timestamp_ns)
    ordered = [hits[index] for index in ordered_index]

    hands_slots = _hand_hits(ordered)
    hands_ordered: list[str] = [FOOT] * n
    for index in range(n):
        if is_foot(ordered[index]):
            hands_ordered[index] = FOOT

    if not hands_slots:
        return StickingInference(
            hands=tuple(FOOT for _ in range(n)),
            confidence=0.0,
            hand_counts={FOOT: n},
        )

    states = (LEFT, RIGHT)
    m = len(hands_slots)
    # cost[i][state] = best path cost to hit i ending in ``state``.
    cost: list[dict[str, float]] = []
    back: list[dict[str, str]] = []

    first = ordered[hands_slots[0]]
    initial = {state: _emission(model.bias(first.group, first.velocity, first.pad), state) for state in states}
    cost.append(initial)
    back.append({state: state for state in states})

    for position in range(1, m):
        previous = ordered[hands_slots[position - 1]]
        current = ordered[hands_slots[position]]
        row: dict[str, float] = {}
        pointers: dict[str, str] = {}
        for state in states:
            best_cost = math.inf
            best_previous = state
            for candidate in states:
                total = (
                    cost[position - 1][candidate]
                    + _transition(model, previous, current, candidate, state)
                    + _emission(model.bias(current.group, current.velocity, current.pad), state)
                )
                if total < best_cost:
                    best_cost = total
                    best_previous = candidate
            row[state] = best_cost
            pointers[state] = best_previous
        cost.append(row)
        back.append(pointers)

    final_state = min(states, key=lambda state: cost[-1][state])
    path = [final_state]
    for position in range(m - 1, 0, -1):
        path.append(back[position][path[-1]])
    path.reverse()

    for offset, hit_index in enumerate(hands_slots):
        hands_ordered[hit_index] = path[offset]

    # Restore the caller's ordering: inference must not silently reorder hits.
    hands: list[str] = [FOOT] * n
    for sorted_position, original_index in enumerate(ordered_index):
        hands[original_index] = hands_ordered[sorted_position]

    posteriors = _posteriors(ordered, hands_slots, cost[0], model)
    margins = [abs(p - 0.5) * 2.0 for p in posteriors]
    ambiguous = tuple(
        ordered_index[hands_slots[index]]
        for index, margin in enumerate(margins)
        if margin < AMBIGUOUS_MARGIN
    )
    confidence = sum(margins) / len(margins) if margins else 0.0

    counts: dict[str, int] = {}
    for hand in hands:
        counts[hand] = counts.get(hand, 0) + 1

    return StickingInference(
        hands=tuple(hands),
        confidence=confidence,
        ambiguous=ambiguous,
        hand_counts=counts,
    )


def _logsumexp(values: Sequence[float]) -> float:
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(sum(math.exp(value - peak) for value in values))


def _posteriors(
    ordered: Sequence[HitEvent],
    hand_slots: Sequence[int],
    initial_cost: dict[str, float],
    model: StickingModel,
) -> list[float]:
    """Forward-backward posterior of the right hand for each hand stroke."""
    states = (LEFT, RIGHT)
    m = len(hand_slots)
    log_alpha: list[dict[str, float]] = [{state: initial_cost[state] for state in states}]
    for position in range(1, m):
        previous = ordered[hand_slots[position - 1]]
        current = ordered[hand_slots[position]]
        row: dict[str, float] = {}
        for state in states:
            options = [
                log_alpha[position - 1][candidate]
                + _transition(model, previous, current, candidate, state)
                for candidate in states
            ]
            row[state] = _logsumexp(options) + _emission(model.bias(current.group, current.velocity, current.pad), state)
        log_alpha.append(row)

    beta: dict[str, float] = {state: 0.0 for state in states}
    betas: list[dict[str, float]] = [beta]
    for position in range(m - 1, 0, -1):
        previous = ordered[hand_slots[position - 1]]
        current = ordered[hand_slots[position]]
        updated: dict[str, float] = {}
        for candidate in states:
            updated[candidate] = _logsumexp(
                [
                    _transition(model, previous, current, candidate, state)
                    + _emission(model.bias(current.group, current.velocity, current.pad), state)
                    + beta[state]
                    for state in states
                ]
            )
        beta = updated
        betas.append(beta)
    betas.reverse()

    posteriors: list[float] = []
    for position in range(m):
        right = log_alpha[position][RIGHT] + betas[position][RIGHT]
        left = log_alpha[position][LEFT] + betas[position][LEFT]
        shift = min(right, left)
        exp_right = math.exp(right - shift)
        exp_left = math.exp(left - shift)
        posteriors.append(exp_right / (exp_right + exp_left))
    return posteriors


def sticking_accuracy(
    predicted: Sequence[str],
    expected: Sequence[str],
) -> float:
    """Share of strokes whose hand matches the reference (foot strokes count)."""
    pairs = [
        (p, e)
        for p, e in zip(predicted, expected)
        if e in {LEFT, RIGHT, FOOT} and p in {LEFT, RIGHT, FOOT}
    ]
    if not pairs:
        return 0.0
    correct = sum(1 for predicted_hand, expected_hand in pairs if predicted_hand == expected_hand)
    return correct / len(pairs)


def sticking_confusion(
    predicted: Sequence[str],
    expected: Sequence[str],
) -> dict[tuple[str, str], int]:
    """Count ``(expected, predicted)`` pairs for a confusion table."""
    counts: dict[tuple[str, str], int] = {}
    for predicted_hand, expected_hand in zip(predicted, expected):
        if expected_hand not in {LEFT, RIGHT, FOOT}:
            continue
        key = (expected_hand, predicted_hand)
        counts[key] = counts.get(key, 0) + 1
    return counts


@dataclass(frozen=True)
class PadHandSummary:
    """Hand usage for one pad."""

    pad: str
    group: str
    strokes: int
    right: int
    left: int
    foot: int
    ambiguous: int


def summarize_by_pad(
    hits: Sequence[HitEvent],
    inference: StickingInference,
) -> list[PadHandSummary]:
    """Aggregate an inference per pad, sorted by stroke count."""
    ambiguous = set(inference.ambiguous)
    buckets: dict[str, dict[str, object]] = {}
    for index, (hit, hand) in enumerate(zip(hits, inference.hands)):
        bucket = buckets.setdefault(
            hit.pad,
            {
                "group": hit.group,
                "strokes": 0,
                "right": 0,
                "left": 0,
                "foot": 0,
                "ambiguous": 0,
            },
        )
        bucket["strokes"] = int(bucket["strokes"]) + 1
        if hand == RIGHT:
            bucket["right"] = int(bucket["right"]) + 1
        elif hand == LEFT:
            bucket["left"] = int(bucket["left"]) + 1
        elif hand == FOOT:
            bucket["foot"] = int(bucket["foot"]) + 1
        if index in ambiguous:
            bucket["ambiguous"] = int(bucket["ambiguous"]) + 1

    summaries = [
        PadHandSummary(
            pad=pad,
            group=str(bucket["group"]),
            strokes=int(bucket["strokes"]),
            right=int(bucket["right"]),
            left=int(bucket["left"]),
            foot=int(bucket["foot"]),
            ambiguous=int(bucket["ambiguous"]),
        )
        for pad, bucket in buckets.items()
    ]
    summaries.sort(key=lambda item: -item.strokes)
    return summaries


__all__ = [
    "AMBIGUOUS_MARGIN",
    "DEFAULT_GROUP_BIAS",
    "FOOT",
    "FOOT_GROUPS",
    "LEFT",
    "RIGHT",
    "PadHandSummary",
    "StickingInference",
    "StickingModel",
    "infer_sticking",
    "is_foot",
    "sticking_accuracy",
    "sticking_confusion",
    "summarize_by_pad",
]
