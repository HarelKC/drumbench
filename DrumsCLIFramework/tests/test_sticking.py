"""Sticking-inference tests.

The honest scope of this feature matters, so the tests encode it:

* strokes constrained by kit layout and hand travel are recovered,
* single-pad double strokes are *not* identifiable from MIDI alone and must be
  reported as ambiguous instead of guessed,
* foot strokes never consume a hand.

Generated drill patterns are deliberately not used as ground truth for hands:
the built-in generators rotate sticking for practice variety (hi-hats alternate
R/L), which is not how the instrument is actually played.
"""

from __future__ import annotations

import pytest

from drum_bench.analysis.sticking import (
    FOOT,
    LEFT,
    RIGHT,
    StickingModel,
    infer_sticking,
    sticking_accuracy,
    sticking_confusion,
)
from drum_bench.models import HitEvent


def _hit(
    t_ms: float,
    *,
    group: str = "snare",
    pad: str | None = None,
    velocity: int = 90,
) -> HitEvent:
    return HitEvent(
        timestamp_ns=int(round(t_ms * 1_000_000)),
        session_time_s=t_ms / 1000.0,
        note=38,
        velocity=velocity,
        pad=pad or f"{group}_head",
        group=group,
        zone="head",
    )


def _groove_with_known_sticking() -> tuple[list[HitEvent], list[str]]:
    """A right-handed 8th-note groove: hats R, backbeat snare L, kick F."""
    hits: list[HitEvent] = []
    expected: list[str] = []
    for bar in range(4):
        origin = bar * 2000.0
        for step in range(8):
            hits.append(_hit(origin + step * 250.0, group="hihat", pad="hihat_closed_bow", velocity=70))
            expected.append(RIGHT)
        for beat, hand in ((1, LEFT), (3, LEFT)):
            hits.append(_hit(origin + beat * 500.0, group="snare", velocity=100))
            expected.append(hand)
        hits.append(_hit(origin, group="kick", pad="kick", velocity=100))
        expected.append(FOOT)
        hits.append(_hit(origin + 1500.0, group="kick", pad="kick", velocity=100))
        expected.append(FOOT)
    order = sorted(range(len(hits)), key=lambda index: hits[index].timestamp_ns)
    return [hits[index] for index in order], [expected[index] for index in order]


# ---------------------------------------------------------------------------
# what the model can recover
# ---------------------------------------------------------------------------
def test_groove_with_layout_constraints_is_recovered():
    hits, expected = _groove_with_known_sticking()
    inference = infer_sticking(hits)
    accuracy = sticking_accuracy(inference.hands, expected)
    assert accuracy >= 0.95, sticking_confusion(inference.hands, expected)
    assert inference.hand_counts[FOOT] == 8
    assert inference.hand_counts[RIGHT] > inference.hand_counts[LEFT]


def test_strict_alternation_on_one_pad_is_recovered_when_fast():
    hits = [_hit(index * 70.0) for index in range(12)]
    expected = [RIGHT if index % 2 == 0 else LEFT for index in range(12)]
    inference = infer_sticking(hits)
    assert list(inference.hands) == expected


def test_pad_priors_follow_the_kit_layout():
    assert infer_sticking([_hit(0.0, group="hihat", pad="hihat_closed_bow")]).hands == (RIGHT,)
    assert infer_sticking([_hit(0.0, group="tom1", pad="tom1_head")]).hands == (LEFT,)
    # A lone snare stroke has no evidence either way and must say so.
    single = infer_sticking([_hit(0.0, group="snare")])
    assert single.hands[0] in {LEFT, RIGHT}
    assert single.ambiguous == (0,)


def test_left_handed_model_mirrors_the_priors():
    model = StickingModel.for_left_handed()
    assert infer_sticking([_hit(0.0, group="hihat", pad="hihat_closed_bow")], model).hands == (LEFT,)
    assert infer_sticking([_hit(0.0, group="tom1", pad="tom1_head")], model).hands == (RIGHT,)


def test_foot_strokes_do_not_break_the_hand_sequence():
    hits = [
        _hit(0.0, group="hihat", pad="hihat_closed_bow"),
        _hit(100.0, group="kick", pad="kick"),
        _hit(140.0, group="hihat", pad="hihat_closed_bow"),
        _hit(240.0, group="kick", pad="kick"),
        _hit(280.0, group="hihat", pad="hihat_closed_bow"),
    ]
    inference = infer_sticking(hits)
    assert inference.hands[1] == FOOT
    assert inference.hands[3] == FOOT
    assert all(inference.hands[index] == RIGHT for index in (0, 2, 4))


# ---------------------------------------------------------------------------
# what the model must refuse to claim
# ---------------------------------------------------------------------------
def test_single_pad_double_strokes_are_reported_ambiguous():
    # RRLL is indistinguishable from RLRL on one pad with no other evidence.
    hits = [_hit(index * 190.0) for index in range(16)]
    inference = infer_sticking(hits)
    assert len(inference.ambiguous) == len(hits)
    assert inference.confidence < 0.3


def test_slow_single_pad_playing_is_reported_ambiguous():
    hits = [_hit(index * 500.0) for index in range(8)]
    inference = infer_sticking(hits)
    assert len(inference.ambiguous) == len(hits)
    assert inference.confidence < 0.3


# ---------------------------------------------------------------------------
# mechanics
# ---------------------------------------------------------------------------
def test_hand_counts_and_left_share_are_consistent():
    hits = [
        _hit(0.0, group="hihat", pad="hihat_closed_bow"),
        _hit(120.0, group="snare"),
        _hit(240.0, group="hihat", pad="hihat_closed_bow"),
        _hit(360.0, group="snare"),
    ]
    inference = infer_sticking(hits)
    assert sum(inference.hand_counts.values()) == 4
    assert 0.0 <= inference.left_share <= 1.0


def test_empty_and_all_foot_inputs_are_safe():
    empty = infer_sticking([])
    assert empty.hands == ()
    assert empty.confidence == 0.0

    kicks = [_hit(index * 200.0, group="kick", pad="kick") for index in range(4)]
    result = infer_sticking(kicks)
    assert result.hands == (FOOT,) * 4
    assert result.hand_counts == {FOOT: 4}


def test_unsorted_input_is_ordered_before_decoding():
    hits = [
        _hit(200.0, group="hihat", pad="hihat_closed_bow"),
        _hit(0.0, group="snare"),
        _hit(400.0, group="hihat", pad="hihat_closed_bow"),
    ]
    inference = infer_sticking(hits)
    # Output stays aligned with the caller's list.
    assert len(inference.hands) == 3


def test_long_session_stays_linear():
    import time

    hits = [
        _hit(index * 60.0, group=("hihat", "snare", "tom1")[index % 3])
        for index in range(3000)
    ]
    started = time.perf_counter()
    inference = infer_sticking(hits)
    elapsed = time.perf_counter() - started
    assert len(inference.hands) == 3000
    assert elapsed < 1.5, f"inference took {elapsed:.2f}s for 3000 hits"


def test_accuracy_ignores_unknown_labels():
    assert sticking_accuracy([RIGHT, LEFT], ["R", "?"]) == pytest.approx(1.0)
    assert sticking_accuracy([], []) == 0.0
