"""Per-player sticking priors: capture, persistence and fitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from drum_bench.analysis.sticking import LEFT, RIGHT, infer_sticking
from drum_bench.analysis.sticking_fit import fit_sticking_model
from drum_bench.engine import DrillConfig, DrillEngine
from drum_bench.models import (
    DrillHitRecord,
    HitEvent,
    SessionSummary,
    PadStats,
)
from drum_bench.profiles import load_profile


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


def _hit(
    t_ns: int,
    *,
    group: str,
    pad: str,
    velocity: int = 90,
    note: int = 38,
) -> HitEvent:
    return HitEvent(
        timestamp_ns=int(t_ns),
        session_time_s=t_ns / 1_000_000_000.0,
        note=note,
        velocity=velocity,
        pad=pad,
        group=group,
        zone="head",
    )


def _record(
    hand: str,
    *,
    pad: str = "snare_head",
    group: str = "snare",
    velocity: int | None = 90,
    bar: int = 0,
    slot: int = 0,
) -> DrillHitRecord:
    return DrillHitRecord(
        session_id="s1",
        bar_index=bar,
        slot_index=slot,
        pattern_name="single_stroke",
        expected_sticking=hand,
        target_pad=pad,
        target_group=group,
        pad=pad,
        delta_ms=0.0,
        velocity=velocity,
        classification="tight",
    )


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------
def test_drill_engine_captures_one_labelled_row_per_slot(profile):
    engine = DrillEngine(profile, config=DrillConfig(pattern_name="single_stroke", bars=1))
    slots = engine.start_cycle(0)
    for slot in slots:
        engine.ingest(
            _hit(
                slot.expected_ns,
                group=slot.step.target_group,
                pad=slot.step.target_pad,
                velocity=slot.step.cue_velocity,
            )
        )
    engine.advance_phase(engine._response_end_ns)
    engine.evaluate_response()

    assert len(engine.drill_hits) == len(slots)
    hands = [row.expected_sticking for row in engine.drill_hits]
    assert set(hands) <= {"R", "L", "F"}
    assert [row.slot_index for row in engine.drill_hits] == [slot.slot_index for slot in slots]
    assert all(row.classification in {"tight", "good", "loose", "miss"} for row in engine.drill_hits)


def test_missed_slots_are_still_labelled(profile):
    engine = DrillEngine(profile, config=DrillConfig(pattern_name="single_stroke", bars=1))
    engine.start_cycle(0)
    engine.advance_phase(engine._response_end_ns)
    engine.evaluate_response()

    assert engine.drill_hits
    assert all(row.pad is None and row.velocity is None for row in engine.drill_hits)
    assert all(row.expected_sticking for row in engine.drill_hits)


def test_drill_hits_round_trip_through_the_store(profile, tmp_path: Path):
    from drum_bench.db import SessionStore

    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bars=1, record_raw=True),
    )
    slots = engine.start_cycle(0)
    for slot in slots:
        engine.ingest(
            _hit(
                slot.expected_ns,
                group=slot.step.target_group,
                pad=slot.step.target_pad,
                velocity=slot.step.cue_velocity,
            )
        )
    engine.advance_phase(engine._response_end_ns)
    engine.evaluate_response()

    db_path = tmp_path / "sessions.db"
    with SessionStore(db_path) as store:
        engine.finalize(store=store)
        samples = store.load_sticking_samples()

    assert len(samples) == len(engine.drill_hits)
    assert samples[0].expected_sticking == engine.drill_hits[0].expected_sticking
    assert samples[0].target_pad == engine.drill_hits[0].target_pad


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------
def test_fit_respects_the_minimum_sample_count():
    few = [_record(RIGHT) for _ in range(3)]
    fitted = fit_sticking_model(few)
    assert fitted.samples == 3
    assert fitted.model.pad_bias == {}


def test_fit_learns_a_pad_preference_from_enough_strokes():
    records = [_record(LEFT) for _ in range(40)]
    fitted = fit_sticking_model(records)
    assert fitted.samples == 40
    bias = fitted.model.pad_bias["snare_head"]
    assert bias < 0.0

    inference = infer_sticking([_hit(0, group="snare", pad="snare_head")], fitted.model)
    assert inference.hands == (LEFT,)


def test_fit_moves_a_pad_that_defaults_to_the_other_hand():
    # Hats default to the right hand; a player who plays them left must be able
    # to override that once there is enough evidence.
    records = [
        _record(LEFT, pad="hihat_closed_bow", group="hihat") for _ in range(60)
    ]
    fitted = fit_sticking_model(records)
    inference = infer_sticking(
        [_hit(0, group="hihat", pad="hihat_closed_bow")], fitted.model
    )
    assert inference.hands == (LEFT,)


def test_fit_is_deterministic_and_idempotent():
    records = [_record(RIGHT, pad="tom1_head", group="tom1") for _ in range(30)]
    first = fit_sticking_model(records)
    second = fit_sticking_model(records)
    assert first.model.pad_bias == second.model.pad_bias
    assert first.model.group_bias == second.model.group_bias


def test_smoothing_keeps_small_samples_near_the_prior():
    records = [_record(LEFT) for _ in range(12)]
    heavily_smoothed = fit_sticking_model(records, smoothing=50.0)
    lightly_smoothed = fit_sticking_model(records, smoothing=0.5)
    assert abs(lightly_smoothed.model.pad_bias["snare_head"]) > abs(
        heavily_smoothed.model.pad_bias["snare_head"]
    )


def test_fit_ignores_foot_and_unknown_labels():
    records = [
        _record("F", pad="kick", group="kick") for _ in range(20)
    ]
    fitted = fit_sticking_model(records)
    assert fitted.samples == 0
    assert "kick" not in fitted.model.pad_bias


def test_describe_reports_strong_pads_only():
    records = [_record(RIGHT) for _ in range(20)]
    fitted = fit_sticking_model(records)
    lines = fitted.describe()
    assert any("snare_head" in line and "right" in line for line in lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_sticking_uses_fitted_priors(tmp_path: Path, profile):
    from typer.testing import CliRunner

    from drum_bench.cli import app as cli_app
    from drum_bench.db import SessionStore

    db_path = tmp_path / "sessions.db"
    summary = SessionSummary(
        session_id="mon",
        mode="monitor",
        profile="roland_default",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:05:00+00:00",
        duration_s=300.0,
        total_hits=2,
    )
    # A player whose drill answer key says the snare is a left-hand pad.
    drill_rows = [_record(LEFT, bar=index // 4, slot=index) for index in range(24)]
    take = [_hit(0, group="snare", pad="snare_head", velocity=80)]

    with SessionStore(db_path) as store:
        store.save_session(summary, raw_events=take)
        store.save_session(
            SessionSummary(
                session_id="drill",
                mode="drill",
                profile="roland_default",
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:05:00+00:00",
                duration_s=120.0,
                total_hits=24,
            ),
            drill_hits=drill_rows,
        )

    result = CliRunner().invoke(
        cli_app, ["sticking", "--session", "mon", "--db", str(db_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Your own data" in result.output
    assert "labelled drill strokes" in result.output
