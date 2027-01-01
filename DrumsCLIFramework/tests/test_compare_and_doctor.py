"""Regression tests for kit health, tempo confidence, and take comparison."""

from __future__ import annotations

import random
from pathlib import Path

import mido
import pytest

from drum_bench.analysis.compare import (
    ReferenceHit,
    align_performance,
    compare_take_to_reference,
    load_reference_midi,
    summarize_comparison,
)
from drum_bench.analysis.diagnostics import (
    analyze_pedal,
    analyze_session_health,
    detect_phantoms_from_hits,
    detect_retriggers,
)
from drum_bench.analysis.dynamics import (
    calibrate_velocity_bands,
    compute_dynamic_metrics,
    otsu_threshold,
)
from drum_bench.analysis.practice import build_practice_plan
from drum_bench.analysis.timing import estimate_tempo
from drum_bench.engine.monitor import MonitorEngine
from drum_bench.midi.listener import MidiParser
from drum_bench.models import (
    HitEvent,
    KitProfile,
    PadSpec,
    PedalEvent,
    RawMidiFrame,
    SessionSummary,
)
from drum_bench.profiles import load_profile, parse_profile_dict


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _hit(
    t_ms: float,
    *,
    velocity: int = 90,
    group: str = "snare",
    pad: str | None = None,
    note: int = 38,
) -> HitEvent:
    return HitEvent(
        timestamp_ns=int(round(t_ms * 1_000_000)),
        session_time_s=t_ms / 1000.0,
        note=note,
        velocity=velocity,
        pad=pad or f"{group}_head",
        group=group,
        zone="head",
    )


def _pedal(t_ms: float, value: int, control: int = 4) -> PedalEvent:
    return PedalEvent(
        timestamp_ns=int(round(t_ms * 1_000_000)),
        session_time_s=t_ms / 1000.0,
        control=control,
        value=value,
    )


def _steady_hits(bpm: float, count: int = 64) -> list[HitEvent]:
    interval = 60_000.0 / bpm
    groups = ("kick", "snare", "hihat")
    return [
        _hit(index * interval, group=groups[index % 3], note=36 + index % 3)
        for index in range(count)
    ]


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


# ---------------------------------------------------------------------------
# tempo confidence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpm", [60, 90, 120, 150, 200])
def test_estimate_tempo_is_stable_on_a_locked_performance(bpm):
    estimate = estimate_tempo(_steady_hits(bpm))
    assert estimate.bpm == pytest.approx(bpm, abs=2.0)
    assert estimate.stable is True
    assert estimate.confidence >= 0.5


def test_estimate_tempo_survives_negative_autocorrelation(monkeypatch):
    # A sparse, anti-correlated pulse train scores all-negative lags. A
    # multiplicative "near best" threshold then selects nothing and crashed the
    # live monitor mid-session.
    from drum_bench.analysis import timing

    monkeypatch.setattr(timing, "_level_score", lambda *args, **kwargs: -0.01)
    estimate = timing.estimate_tempo(_steady_hits(120))
    assert estimate.bpm is not None
    assert estimate.bpm > 0.0
    assert estimate.stable is False


def test_estimate_tempo_flags_loose_free_play_as_unstable():
    rng = random.Random(11)
    onsets = sorted(rng.uniform(0.0, 30.0) for _ in range(240))
    hits = [_hit(t * 1000.0, group="hihat", note=42) for t in onsets]
    estimate = estimate_tempo(hits)
    assert estimate.bpm is not None
    assert estimate.stable is False
    assert estimate.confidence < 0.35


def test_monitor_only_persists_a_locked_tempo(profile):
    engine = MonitorEngine(profile, session_id="stable")
    for hit in _steady_hits(120, count=96):
        engine.ingest(hit)
    summary, _ = engine.finalize()
    assert summary.bpm_start == pytest.approx(120.0, abs=3.0)
    assert summary.bpm_peak is not None and summary.bpm_peak >= summary.bpm_start

    loose = MonitorEngine(profile, session_id="loose")
    rng = random.Random(3)
    for index in range(200):
        loose.ingest(_hit(rng.uniform(0.0, 25_000.0), group="hihat", note=42))
    loose_summary, _ = loose.finalize()
    assert loose_summary.bpm_start is None
    assert loose_summary.bpm_peak is None


def test_monitor_bpm_peak_tracks_the_maximum_locked_tempo(profile):
    engine = MonitorEngine(profile, session_id="peak")
    for hit in _steady_hits(90, count=64):
        engine.ingest(hit)
    engine._tempo_at_hits = -1  # force an immediate refresh
    for hit in _steady_hits(120, count=64):
        engine.ingest(_hit(hit.session_time_s * 1000.0 + 40_000.0))
    summary, _ = engine.finalize()
    assert summary.bpm_peak is not None
    assert summary.bpm_peak >= 90.0


# ---------------------------------------------------------------------------
# adaptive velocity bands
# ---------------------------------------------------------------------------
def test_otsu_splits_ghosts_from_backbeats():
    velocities = [22, 25, 28, 24, 26, 30, 20, 27, 68, 72, 75, 70, 74, 71, 69, 73]
    threshold = otsu_threshold(velocities)
    assert threshold is not None
    assert 28 <= threshold <= 68


def test_otsu_returns_none_for_a_single_population():
    assert otsu_threshold([60] * 30) is None
    assert otsu_threshold([20] * 5) is None


def test_calibrated_bands_follow_the_players_own_curve():
    snare = [22, 25, 28, 24, 26, 30, 20, 27, 68, 72, 75, 70, 74, 71, 69, 73] * 2
    ghost, low, high = calibrate_velocity_bands(snare)
    assert 28 <= ghost <= 68
    assert low > ghost
    assert high >= low


def test_explicit_bands_still_override_calibration():
    ghost, low, high = calibrate_velocity_bands(
        [20, 22, 24, 26, 70, 72, 74, 76] * 4,
        ghost_threshold=40,
        backbeat_min=80,
        backbeat_max=110,
    )
    assert (ghost, low, high) == (40, 80, 110)


def test_metrics_expose_the_bands_they_used():
    snare = [22, 25, 28, 24, 26, 30, 20, 27, 68, 72, 75, 70, 74, 71, 69, 73] * 2
    metrics = compute_dynamic_metrics(
        [_hit(index * 100.0, velocity=velocity) for index, velocity in enumerate(snare)]
    )
    assert metrics.ghost_threshold >= 28
    assert metrics.ghost_hits > 0
    assert metrics.hand_balance_ratio is None


def test_unimodal_snare_does_not_invent_a_ghost_cluster():
    # A single hump (here 30-45) has no ghost population: an Otsu split would
    # arbitrarily label ~70% of it "ghost", which is what happened to a real
    # soft-playing session.
    velocities = [30 + index % 16 for index in range(120)]
    ghost, low, high = calibrate_velocity_bands(velocities)
    assert ghost < 0.85 * low
    assert 0 < ghost <= 40
    assert high >= low

    metrics = compute_dynamic_metrics(
        [_hit(index * 100.0, velocity=velocity) for index, velocity in enumerate(velocities)]
    )
    assert metrics.ghost_ratio < 0.5


# ---------------------------------------------------------------------------
# kit diagnostics
# ---------------------------------------------------------------------------
def test_detect_retriggers_finds_chatter_but_not_fast_doubles():
    hits = []
    for index in range(10):
        hits.append(_hit(index * 500.0, velocity=100))
    # Three retriggers: quieter second hit 35 ms later.
    for base in (1000.0, 2000.0, 3000.0):
        hits.append(_hit(base, velocity=90))
        hits.append(_hit(base + 35.0, velocity=40))
    # A genuine loud double (second stroke louder) must not count.
    hits.append(_hit(4000.0, velocity=80))
    hits.append(_hit(4035.0, velocity=95))

    findings = detect_retriggers(hits)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.count == 3
    assert finding.median_gap_ms == pytest.approx(35.0, abs=1.0)
    assert finding.share == pytest.approx(3 / 18)


def test_detect_phantoms_only_flags_noise_level_pads():
    hits = [_hit(index * 400.0, velocity=12, group="crash1", pad="crash1_bow", note=49) for index in range(4)]
    hits += [_hit(index * 500.0, velocity=100, group="kick", pad="kick", note=36) for index in range(8)]
    phantoms = detect_phantoms_from_hits(hits)
    assert [finding.pad for finding in phantoms] == ["crash1_bow"]


def test_analyze_pedal_ignores_other_controllers():
    events = [
        _pedal(0.0, 10, control=4),
        _pedal(10.0, 90, control=4),
        _pedal(20.0, 5, control=16),
        _pedal(30.0, 120, control=16),
    ]
    report = analyze_pedal(events, control=4)
    assert report is not None
    assert report.samples == 2
    assert report.value_max == 90


def test_analyze_position_measures_lead_or_lag():
    from drum_bench.analysis.diagnostics import analyze_position

    hits = [_hit(1000.0, velocity=90), _hit(2000.0, velocity=90)]
    leading = [_pedal(990.0, 0, control=16), _pedal(1990.0, 64, control=16)]
    report = analyze_position([*hits, *leading], control=16)
    assert report is not None
    assert report.samples == 2
    assert report.leading == 2
    assert report.lagging == 0
    assert report.distinct_values == 2
    assert report.lead_median_ms == pytest.approx(-10.0, abs=1.0)

    lagging = [_pedal(1012.0, 0, control=16), _pedal(2012.0, 64, control=16)]
    report = analyze_position([*hits, *lagging], control=16)
    assert report is not None
    assert report.lagging == 2
    assert report.leading == 0
    assert report.lead_median_ms == pytest.approx(12.0, abs=1.0)


def test_position_that_never_varies_is_flagged():
    hits = [_hit(index * 200.0) for index in range(4)]
    positions = [_pedal(index * 200.0 - 5.0, 0, control=16) for index in range(4)]
    health = analyze_session_health(hits, [*hits, *positions])
    assert health.position is not None
    assert health.position.distinct_values == 1
    assert not health.position.usable
    assert any("never varied" in line for line in health.recommendations)


def test_monitor_records_position_controller_events(profile: KitProfile):
    engine = MonitorEngine(profile, record_raw=True, raw_cc_deadband=0)
    engine.ingest(_pedal(0.0, 30, control=16))
    engine.ingest(_hit(10.0, velocity=90))
    engine.finalize()
    recorded = [event for event in engine._raw_events if isinstance(event, PedalEvent)]
    assert [event.control for event in recorded] == [16]
    assert recorded[0].value == 30


def test_probe_renders_position_controller_as_a_control_line():
    from drum_bench.ui.render import render_probe_event

    line = render_probe_event(_pedal(0.0, 42, control=16))
    rendered = str(line)
    assert "CC#16" in rendered
    assert "PEDAL" not in rendered
    # Must not be drawn on the hi-hat's OPEN/CLOSED scale.
    assert "CC#4" not in rendered
    assert "CLOSED" not in rendered


def test_analyze_pedal_reports_a_capped_range():
    events = [_pedal(index * 100.0, value) for index, value in enumerate([0, 20, 60, 88, 90, 85])]
    report = analyze_pedal(events)
    assert report is not None
    assert report.value_max == 90
    assert report.missing_top is True
    assert report.barely_moves is False


def test_pedal_is_healthy_when_it_reaches_the_modules_ceiling():
    # The TD-25 sends 0..90 by design, so reaching 90 is full travel for it.
    events = [_pedal(index * 100.0, value) for index, value in enumerate([0, 20, 60, 88, 90, 85])]
    report = analyze_pedal(events, expected_max=90)
    assert report is not None
    assert report.missing_top is False

    health = analyze_session_health(
        [_hit(0.0)], events, hihat_cc_max=90
    )
    assert not any("pedal" in line.lower() for line in health.recommendations)


def test_roland_profile_declares_the_td25_pedal_ceiling(profile: KitProfile):
    assert profile.hihat_cc_max == 90


def test_health_report_explains_what_to_fix():
    hits = [_hit(index * 500.0, velocity=100) for index in range(10)]
    for base in (1000.0, 2000.0, 3000.0):
        hits += [_hit(base, velocity=90), _hit(base + 35.0, velocity=40)]
    hits += [_hit(index * 600.0, velocity=10, group="ride", pad="ride_bell", note=53) for index in range(3)]
    health = analyze_session_health(hits, [_pedal(0.0, 0), _pedal(100.0, 90)])
    assert health.has_issues
    joined = " ".join(health.recommendations)
    assert "retriggers" in joined
    assert "pedal" in joined.lower()


def test_rare_soft_pad_is_informational_not_a_recommendation():
    hits = [_hit(index * 400.0, velocity=100) for index in range(20)]
    # Only 10 soft open-hat hits out of a hat-heavy session: worth showing,
    # not worth telling the player their kit is broken.
    hits += [
        _hit(index * 700.0 + 50.0, velocity=18, group="hihat", pad="hihat_open_bow")
        for index in range(10)
    ]
    health = analyze_session_health(hits)
    assert [finding.pad for finding in health.phantoms] == ["hihat_open_bow"]
    assert not any("soft-only" in line for line in health.recommendations)


def test_many_soft_hits_do_get_a_recommendation():
    hits = [_hit(index * 120.0, velocity=15, group="crash1", pad="crash1_bow") for index in range(30)]
    health = analyze_session_health(hits)
    assert any("soft-only" in line for line in health.recommendations)


def test_health_report_without_raw_events_uses_pad_stats():
    from drum_bench.models import PadStats

    stats = [
        PadStats(
            pad="crash1_bow",
            group="crash1",
            hit_count=4,
            vel_min=7,
            vel_avg=12.0,
            vel_p10=8.0,
            vel_p90=16.0,
            vel_max=20,
            histogram=(4, 0, 0, 0, 0, 0, 0, 0),
        )
    ]
    health = analyze_session_health([], [], stats)
    assert health.has_raw_events is False
    assert [finding.pad for finding in health.phantoms] == ["crash1_bow"]


# ---------------------------------------------------------------------------
# practice plan
# ---------------------------------------------------------------------------
def _summary(**kwargs) -> SessionSummary:
    defaults = dict(
        session_id="s1",
        mode="monitor",
        profile="roland_default",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:10:00+00:00",
        duration_s=600.0,
        total_hits=1000,
    )
    defaults.update(kwargs)
    return SessionSummary(**defaults)


def test_plan_targets_hardware_first():
    hits = [_hit(index * 500.0, velocity=100) for index in range(10)]
    for base in (1000.0, 2000.0, 3000.0):
        hits += [_hit(base, velocity=90), _hit(base + 35.0, velocity=40)]
    health = analyze_session_health(hits)
    plan = build_practice_plan(_summary(bpm_peak=120.0), health, None)
    assert plan.hardware_notes
    assert plan.steps
    assert 50 <= plan.steps[0].bpm <= 160
    assert "drill" in plan.steps[0].command


def test_plan_calls_out_flat_dynamics():
    snare = [60, 62, 58, 61, 59, 63, 57, 60] * 4
    dynamics = compute_dynamic_metrics(
        [_hit(index * 120.0, velocity=velocity) for index, velocity in enumerate(snare)]
    )
    plan = build_practice_plan(_summary(bpm_peak=100.0), analyze_session_health([]), dynamics)
    assert any("flat" in item for item in plan.focus)


# ---------------------------------------------------------------------------
# take comparison
# ---------------------------------------------------------------------------
def _reference(bpm: float, count: int = 8) -> list[ReferenceHit]:
    interval = 60.0 / bpm
    return [
        ReferenceHit(
            time_s=index * interval,
            note=38,
            velocity=100,
            pad="snare_head",
            group="snare",
        )
        for index in range(count)
    ]


def test_alignment_matches_identical_sequences():
    reference = _reference(120.0)
    take = [_hit(hit.time_s * 1000.0) for hit in reference]
    report = compare_take_to_reference(reference, take)
    assert report.matched == 8
    assert report.missed == 0
    assert report.extra == 0
    assert report.mean_offset_ms == pytest.approx(0.0, abs=0.5)
    assert report.accuracy_pct == pytest.approx(100.0)


def test_constant_lateness_is_reported_as_the_start_offset():
    # A take that is uniformly 15 ms behind is indistinguishable from a
    # recording that started 15 ms early; the report must say so, not fake a
    # mean offset of zero.
    reference = _reference(120.0)
    take = [_hit(hit.time_s * 1000.0 + 15.0) for hit in reference]
    report = compare_take_to_reference(reference, take)
    assert report.matched == 8
    assert report.start_offset_ms == pytest.approx(15.0, abs=2.0)
    assert report.mean_offset_ms == pytest.approx(0.0, abs=1.0)


def test_alignment_reports_progressive_lateness():
    reference = _reference(120.0)
    take = [
        _hit(hit.time_s * 1000.0 + 12.0 * index)
        for index, hit in enumerate(reference)
    ]
    report = compare_take_to_reference(reference, take, tolerance_ms=150.0)
    assert report.matched >= 6
    assert report.mean_offset_ms > 10.0


def test_alignment_counts_missing_and_extra_strokes():
    reference = _reference(120.0, count=8)
    take = [_hit(hit.time_s * 1000.0) for hit in reference[:6]]
    take.append(_hit(5000.0))
    report = compare_take_to_reference(reference, take)
    assert report.matched == 6
    assert report.missed == 2
    assert report.extra >= 1


def test_alignment_flags_the_wrong_drum():
    reference = _reference(120.0, count=4)
    take = [_hit(hit.time_s * 1000.0, group="kick", pad="kick", note=36) for hit in reference]
    report = compare_take_to_reference(reference, take)
    assert report.matched == 4
    assert report.wrong_pad == 4
    assert report.accuracy_pct == pytest.approx(0.0)


def test_alignment_rejects_out_of_tolerance_pairs():
    reference = _reference(60.0, count=4)
    take = [_hit(hit.time_s * 1000.0 + 400.0) for hit in reference]
    pairs, missed, extras, wrong = align_performance(reference, take, tolerance_ms=120.0)
    assert pairs == []
    assert missed == 4


def test_alignment_handles_tempo_drift():
    reference = _reference(120.0, count=16)
    # The take runs 1.5% ahead by the end of the excerpt: inside tolerance, so
    # DTW must keep the strokes matched instead of declaring misses.
    take = [
        _hit(hit.time_s * 1000.0 * (1.0 + 0.015 * index / 15))
        for index, hit in enumerate(reference)
    ]
    report = compare_take_to_reference(reference, take, tolerance_ms=150.0)
    assert report.matched >= 14


def test_load_reference_midi_reads_absolute_times(tmp_path: Path, profile: KitProfile):
    path = tmp_path / "ref.mid"
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    track.append(mido.Message("note_on", note=36, velocity=100, time=0))
    track.append(mido.Message("note_on", note=38, velocity=90, time=480))
    track.append(mido.Message("note_on", note=42, velocity=80, time=480))
    midi.save(path)

    hits = load_reference_midi(path, profile)
    assert [hit.group for hit in hits] == ["kick", "snare", "hihat"]
    assert hits[0].time_s == pytest.approx(0.0)
    assert hits[1].time_s == pytest.approx(0.5)
    assert hits[2].time_s == pytest.approx(1.0)


def test_load_reference_midi_rejects_missing_files(tmp_path: Path, profile: KitProfile):
    with pytest.raises(FileNotFoundError):
        load_reference_midi(tmp_path / "nope.mid", profile)


# ---------------------------------------------------------------------------
# noise floor + raw recording hygiene
# ---------------------------------------------------------------------------
def test_profile_min_velocity_is_parsed_and_enforced():
    raw = {
        "name": "quiet_kit",
        "notes": {38: {"pad": "snare_head", "group": "snare", "min_velocity": 25}},
    }
    profile = parse_profile_dict(raw)
    parser = MidiParser(profile, start_ns=0)
    quiet = parser.parse(RawMidiFrame(timestamp_ns=0, msg_type="note_on", note=38, velocity=10))
    assert quiet is None
    loud = parser.parse(RawMidiFrame(timestamp_ns=1_000_000, msg_type="note_on", note=38, velocity=40))
    assert loud is not None and loud.pad == "snare_head"


def test_raw_cc_deadband_drops_insignificant_pedal_moves(profile: KitProfile):
    engine = MonitorEngine(profile, record_raw=True, raw_cc_deadband=3)
    engine.ingest(_pedal(0.0, 40))
    engine.ingest(_pedal(100.0, 41))
    engine.ingest(_pedal(200.0, 44))
    summary, _ = engine.finalize()
    # 40 recorded, 41 dropped (<3), 44 recorded.
    assert engine._raw_events and len(engine._raw_events) == 2
    assert summary.total_hits == 0


def test_strike_position_is_never_deadbanded(profile: KitProfile):
    # Position arrives once per hit; repeated identical values must survive or
    # the position report collapses to a handful of samples.
    engine = MonitorEngine(profile, record_raw=True, raw_cc_deadband=3)
    for index in range(5):
        engine.ingest(_pedal(index * 200.0, 0, control=16))
    engine.finalize()
    recorded = [event for event in engine._raw_events if isinstance(event, PedalEvent)]
    assert len(recorded) == 5


def test_compare_summary_without_pairs_is_safe():
    report = summarize_comparison(_reference(120.0, 3), [], [], 3, 0, 0)
    assert report.matched == 0
    assert report.accuracy_pct == 0.0
    assert report.mean_offset_ms == 0.0


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------
def _seed_store(db_path: Path) -> str:
    from drum_bench.db import SessionStore

    summary = _summary(session_id="seed")
    hits = [_hit(index * 500.0, velocity=100) for index in range(10)]
    for base in (1000.0, 2000.0, 3000.0):
        hits.append(_hit(base, velocity=90))
        hits.append(_hit(base + 35.0, velocity=40))
    hits.append(_hit(6000.0, velocity=10, group="crash1", pad="crash1_bow", note=49))

    with SessionStore(db_path) as store:
        store.save_session(
            summary,
            pad_stats=[],
            raw_events=[*hits, _pedal(0.0, 0), _pedal(500.0, 90)],
        )
    return summary.session_id


def test_cli_doctor_reports_findings(tmp_path: Path):
    from typer.testing import CliRunner

    from drum_bench.cli import app as cli_app

    db_path = tmp_path / "sessions.db"
    _seed_store(db_path)
    result = CliRunner().invoke(cli_app, ["doctor", "--session", "latest", "--db", str(db_path)])
    assert result.exit_code == 0, result.output
    assert "Kit Health" in result.output
    assert "retriggers" in result.output


def test_cli_prescribe_prints_a_command(tmp_path: Path):
    from typer.testing import CliRunner

    from drum_bench.cli import app as cli_app

    db_path = tmp_path / "sessions.db"
    _seed_store(db_path)
    result = CliRunner().invoke(cli_app, ["prescribe", "--db", str(db_path)])
    assert result.exit_code == 0, result.output
    assert "Practice Plan" in result.output
    assert "drum-bench drill" in result.output


def test_cli_compare_scores_a_clean_take(tmp_path: Path, profile: KitProfile):
    from typer.testing import CliRunner

    from drum_bench.cli import app as cli_app

    db_path = tmp_path / "sessions.db"
    _seed_store(db_path)

    reference = tmp_path / "ref.mid"
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    for _ in range(10):
        track.append(mido.Message("note_on", note=38, velocity=100, time=480))
    midi.save(reference)

    result = CliRunner().invoke(
        cli_app,
        ["compare", "--reference", str(reference), "--db", str(db_path), "--tolerance-ms", "80"],
    )
    assert result.exit_code == 0, result.output
    assert "Take vs" in result.output


def test_cli_compare_refuses_sessions_without_raw_events(tmp_path: Path):
    from typer.testing import CliRunner

    from drum_bench.cli import app as cli_app
    from drum_bench.db import SessionStore

    db_path = tmp_path / "sessions.db"
    with SessionStore(db_path) as store:
        store.save_session(_summary(session_id="noraw"))

    reference = tmp_path / "ref.mid"
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("note_on", note=38, velocity=100, time=0))
    midi.save(reference)

    result = CliRunner().invoke(
        cli_app,
        ["compare", "--reference", str(reference), "--db", str(db_path)],
    )
    assert result.exit_code == 1
    assert "raw" in result.output.lower()
