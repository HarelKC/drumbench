"""Tests for latency calibration, learned profiles and accent/tap dynamics."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from drum_bench.analysis.calibration import (
    CalibrationSample,
    LatencyCalibration,
    estimate_latency_offset,
)
from drum_bench.analysis.dynamics import (
    AccentTapSplit,
    compute_accent_tap_by_pad,
    compute_dynamic_metrics,
    is_bimodal_split,
    split_accent_tap,
)
from drum_bench.analysis.profile_learn import (
    LearnedProfile,
    learn_profile,
    learned_profile_to_dict,
)
from drum_bench.cli import _resolve_latency_offset
from drum_bench.cli import app as cli_app
from drum_bench.config import (
    get_latency_offset_ms,
    get_settings_path,
    load_settings,
    save_settings,
    set_latency_offset_ms,
)
from drum_bench.db import SessionStore
from drum_bench.models import HitEvent, KitProfile, PadSpec, PedalEvent, SessionSummary
from drum_bench.profiles import (
    load_profile,
    parse_profile_dict,
    profile_to_dict,
    write_profile,
)
from drum_bench.ui import (
    render_calibration_report,
    render_dynamics_report,
    render_learned_profile,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep settings and user-profile writes away from the real home dir."""

    monkeypatch.setenv("DRUM_BENCH_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("DRUM_BENCH_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


def render_plain(renderable: object) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text(clear=False)


def make_hit(note: int, velocity: int, index: int = 0) -> HitEvent:
    return HitEvent(
        timestamp_ns=index * 1_000_000_000,
        session_time_s=float(index),
        note=note,
        velocity=velocity,
        pad=f"note_{note}",
        group="unmapped",
        zone="unknown",
    )


def make_pad_hit(pad: str, velocity: int, index: int = 0) -> HitEvent:
    group = pad.split("_")[0]
    return HitEvent(
        timestamp_ns=index * 1_000_000_000,
        session_time_s=float(index),
        note=38,
        velocity=velocity,
        pad=pad,
        group=group,
        zone="head",
    )


def make_pedal(control: int, value: int, index: int = 0) -> PedalEvent:
    return PedalEvent(
        timestamp_ns=index * 1_000_000_000,
        session_time_s=float(index),
        control=control,
        value=value,
    )


def make_learned(
    *,
    name: str = "learned_kit",
    velocities: tuple[int, ...] = (60, 62, 64, 66, 68, 70, 72, 74),
) -> LearnedProfile:
    events = [make_hit(38, velocity, index) for index, velocity in enumerate(velocities)]
    return learn_profile(events, name=name)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def test_estimate_latency_exact_offset() -> None:
    clicks = [index * 1_000_000_000 for index in range(12)]
    hits = [click + 25_000_000 for click in clicks]

    result = estimate_latency_offset(clicks, hits)

    assert result.matched_count == 12
    assert result.median_delta_ms == pytest.approx(25.0)
    assert result.mean_delta_ms == pytest.approx(25.0)
    assert result.mad_ms == pytest.approx(0.0)
    assert result.recommended_offset_ms == 25.0
    assert result.confidence == "high"
    assert result.tolerance_ms == 80.0
    assert [sample.click_ns for sample in result.samples] == clicks
    assert all(sample.delta_ms == pytest.approx(25.0) for sample in result.samples)


def test_estimate_latency_jitter_median_mean_and_mad() -> None:
    clicks = [index * 1_000_000_000 for index in range(4)]
    deltas_ms = [20, 22, 25, 28]
    hits = [click + round(delta * 1_000_000) for click, delta in zip(clicks, deltas_ms)]

    result = estimate_latency_offset(clicks, hits)

    assert result.matched_count == 4
    assert result.median_delta_ms == pytest.approx(23.5)
    assert result.mean_delta_ms == pytest.approx(23.75)
    assert result.mad_ms == pytest.approx(2.5)
    assert result.recommended_offset_ms == 23.5
    assert result.confidence == "low"


def test_estimate_latency_ignores_out_of_tolerance_hits() -> None:
    result = estimate_latency_offset(
        [0, 1_000_000_000],
        [200_000_000, -200_000_000, 1_050_000_000],
        tolerance_ms=80.0,
    )

    assert result.matched_count == 1
    assert result.samples[0].delta_ms == pytest.approx(50.0)


def test_estimate_latency_tolerance_boundary_is_inclusive() -> None:
    result = estimate_latency_offset([0], [80_000_000], tolerance_ms=80.0, min_samples=1)
    assert result.matched_count == 1
    assert result.median_delta_ms == pytest.approx(80.0)


def test_estimate_latency_matching_is_one_to_one_greedy() -> None:
    # Both hits sit nearer to the first click; only the closer one may pair.
    result = estimate_latency_offset(
        [0, 1_000_000_000],
        [10_000_000, 12_000_000],
        min_samples=1,
    )

    assert result.matched_count == 1
    assert result.median_delta_ms == pytest.approx(10.0)


def test_estimate_latency_one_hit_cannot_match_two_clicks() -> None:
    result = estimate_latency_offset(
        [0, 1_000_000_000],
        [1_010_000_000],
        min_samples=1,
    )

    assert result.matched_count == 1
    assert result.samples[0].click_ns == 1_000_000_000


def test_estimate_latency_empty_input_returns_none_fields() -> None:
    result = estimate_latency_offset([], [])

    assert result == LatencyCalibration(
        samples=(),
        matched_count=0,
        median_delta_ms=None,
        mean_delta_ms=None,
        mad_ms=None,
        recommended_offset_ms=None,
        confidence="none",
        tolerance_ms=80.0,
    )


def test_estimate_latency_insufficient_samples_returns_none_fields() -> None:
    result = estimate_latency_offset(
        [0, 1_000_000_000], [5_000_000, 1_005_000_000], min_samples=4
    )

    assert result.matched_count == 2
    assert len(result.samples) == 2
    assert result.median_delta_ms is None
    assert result.mean_delta_ms is None
    assert result.mad_ms is None
    assert result.recommended_offset_ms is None
    assert result.confidence == "none"


@pytest.mark.parametrize("tolerance", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_estimate_latency_invalid_tolerance_raises(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance_ms"):
        estimate_latency_offset([], [], tolerance_ms=tolerance)


@pytest.mark.parametrize("min_samples", [0, -1, 1.5, True, "4"])
def test_estimate_latency_invalid_min_samples_raises(min_samples: object) -> None:
    with pytest.raises(ValueError, match="min_samples"):
        estimate_latency_offset([], [], min_samples=min_samples)  # type: ignore[arg-type]


def test_estimate_latency_negative_offsets() -> None:
    clicks = [index * 1_000_000_000 for index in range(6)]
    hits = [click - 30_000_000 for click in clicks]

    result = estimate_latency_offset(clicks, hits)

    assert result.median_delta_ms == pytest.approx(-30.0)
    assert result.recommended_offset_ms == -30.0
    assert result.confidence == "medium"


def test_estimate_latency_high_confidence_requires_tight_mad() -> None:
    clicks = [index * 1_000_000_000 for index in range(12)]
    deltas = [0.0, 20.0] * 6
    hits = [click + round(delta * 1_000_000) for click, delta in zip(clicks, deltas)]

    result = estimate_latency_offset(clicks, hits, tolerance_ms=40.0)

    assert result.matched_count == 12
    assert result.median_delta_ms == pytest.approx(10.0)
    assert result.mad_ms == pytest.approx(10.0)
    assert result.confidence == "medium"


def test_estimate_latency_medium_and_low_confidence_boundaries() -> None:
    six_clicks = [index * 1_000_000_000 for index in range(6)]
    six_hits = [click + 10_000_000 for click in six_clicks]
    assert estimate_latency_offset(six_clicks, six_hits).confidence == "medium"

    four_clicks = six_clicks[:4]
    four_hits = six_hits[:4]
    assert estimate_latency_offset(four_clicks, four_hits).confidence == "low"

    three = estimate_latency_offset(
        four_clicks[:3], [click + 10_000_000 for click in four_clicks[:3]]
    )
    assert three.matched_count == 3
    assert three.confidence == "none"


def test_estimate_latency_samples_sorted_by_hit_time() -> None:
    clicks = [2_000_000_000, 0, 1_000_000_000]
    hits = [2_010_000_000, 10_000_000, 1_010_000_000]

    result = estimate_latency_offset(clicks, hits, min_samples=1)

    hit_times = [sample.hit_ns for sample in result.samples]
    assert hit_times == sorted(hit_times)


def test_calibration_sample_is_frozen() -> None:
    sample = CalibrationSample(click_ns=0, hit_ns=1, delta_ms=0.001)
    with pytest.raises(Exception):
        sample.delta_ms = 2.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Settings persistence
# ---------------------------------------------------------------------------
def test_settings_missing_returns_empty_and_default_latency() -> None:
    assert load_settings() == {}
    assert get_latency_offset_ms() == 0.0
    assert get_settings_path().name == "settings.json"


def test_settings_round_trip_and_atomic_format() -> None:
    path = save_settings({"b": 2, "a": 1})

    assert path == get_settings_path()
    assert load_settings() == {"a": 1, "b": 2}
    text = path.read_text(encoding="utf-8")
    assert text.startswith('{\n  "a": 1')
    assert text.index('"a"') < text.index('"b"')
    assert text.endswith("\n")


def test_settings_invalid_json_falls_back_to_empty() -> None:
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    assert load_settings() == {}
    assert get_latency_offset_ms() == 0.0


def test_settings_non_mapping_json_falls_back_to_empty() -> None:
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[1, 2, 3]", encoding="utf-8")

    assert load_settings() == {}


def test_settings_invalid_utf8_falls_back_to_empty() -> None:
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xfe\x00not utf-8")

    assert load_settings() == {}
    assert get_latency_offset_ms() == 0.0


def test_set_latency_persists_rounded_clamped_and_merges() -> None:
    save_settings({"keep": "me"})

    path = set_latency_offset_ms(12.34)

    assert path == get_settings_path()
    assert get_latency_offset_ms() == pytest.approx(12.3)
    settings = load_settings()
    assert settings["keep"] == "me"
    assert settings["latency_offset_ms"] == pytest.approx(12.3)

    set_latency_offset_ms(10_000.0)
    assert get_latency_offset_ms() == 250.0

    set_latency_offset_ms(-10_000.0)
    assert get_latency_offset_ms() == -250.0


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_set_latency_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        set_latency_offset_ms(value)


@pytest.mark.parametrize(
    "raw",
    ["25", None, True, [1], {"x": 1}, math.nan, math.inf, -math.inf],
)
def test_get_latency_tolerates_bad_values(raw: object) -> None:
    save_settings({"latency_offset_ms": raw})
    assert get_latency_offset_ms() == 0.0


def test_get_latency_clamps_stored_outliers() -> None:
    save_settings({"latency_offset_ms": 900})
    assert get_latency_offset_ms() == 250.0


def test_settings_respect_config_dir_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_settings({"latency_offset_ms": 10.0})
    first = get_settings_path()
    assert first.exists()

    other = tmp_path / "other-config"
    monkeypatch.setenv("DRUM_BENCH_CONFIG_DIR", str(other))

    assert load_settings() == {}
    assert get_latency_offset_ms() == 0.0
    assert get_settings_path() == other / "settings.json"


def test_resolve_latency_offset_prefers_explicit_value() -> None:
    assert _resolve_latency_offset(None) == 0.0

    set_latency_offset_ms(18.5)
    assert _resolve_latency_offset(None) == pytest.approx(18.5)
    assert _resolve_latency_offset(0.0) == 0.0
    assert _resolve_latency_offset(-4.0) == -4.0

    with pytest.raises(typer.Exit):
        _resolve_latency_offset(math.nan)


# ---------------------------------------------------------------------------
# Profile learning
# ---------------------------------------------------------------------------
def test_learn_profile_known_and_unknown_notes() -> None:
    base = load_profile("roland_default")
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((60, 70, 80))
    ]
    events.append(make_hit(99, 90, index=3))

    learned = learn_profile(events, name="learned", base_profile=base)

    assert [note.note for note in learned.notes] == [38, 99]
    known, unknown = learned.notes

    assert (known.pad, known.group, known.zone) == ("snare_head", "snare", "head")
    assert (unknown.pad, unknown.group, unknown.zone) == ("note_99", "note_99", "unknown")
    assert learned.device_match == base.device_match
    assert learned.description == "Learned from recorded session data."
    assert learned.hihat_cc == base.hihat_cc
    assert learned.hihat_cc_max == base.hihat_cc_max
    assert learned.positional_cc == base.positional_cc
    assert learned.hihat_invert is base.hihat_invert
    assert learned.choke_aftertouch is base.choke_aftertouch


def test_learn_profile_min_hits_filters_notes() -> None:
    events = [
        make_hit(38, 80, 0),
        make_hit(38, 82, 1),
        make_hit(40, 90, 2),
    ]

    learned = learn_profile(events, name="filtered", min_hits=2)

    assert [note.note for note in learned.notes] == [38]
    assert learned.notes[0].hits == 2


def test_learn_profile_notes_are_sorted_by_note() -> None:
    events = [make_hit(99, 80, 0), make_hit(38, 80, 1)]

    learned = learn_profile(events, name="sorted")

    assert [note.note for note in learned.notes] == [38, 99]


def test_learn_profile_velocity_statistics_use_linear_p10() -> None:
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((20, 40, 60, 80, 100))
    ]

    note = learn_profile(events, name="stats").notes[0]

    assert note.hits == 5
    assert note.vel_min == 20
    assert note.vel_p10 == pytest.approx(28.0)  # linear interpolation
    assert note.vel_avg == pytest.approx(60.0)
    assert note.vel_max == 100
    assert note.min_velocity == 0


def test_learn_profile_noise_floor_ignores_clean_distribution() -> None:
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((50, 52, 54, 56, 58, 60, 62, 64))
    ]

    assert learn_profile(events, name="clean").notes[0].min_velocity == 0


def test_learn_profile_noise_floor_caps_clear_outlier() -> None:
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((5, 60, 65, 70, 75, 80, 85, 90))
    ]

    note = learn_profile(events, name="outlier").notes[0]

    assert note.vel_p10 == pytest.approx(43.5)
    assert note.min_velocity == 12


def test_learn_profile_noise_floor_clamps_to_one() -> None:
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((1, 3, 3, 3, 3, 3, 3, 3))
    ]

    assert learn_profile(events, name="quiet").notes[0].min_velocity == 1


def test_learn_profile_noise_floor_requires_eight_hits() -> None:
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((5, 60, 65, 70, 75, 80, 85))
    ]

    assert learn_profile(events, name="short").notes[0].min_velocity == 0


def test_learn_profile_infers_controls_without_a_base() -> None:
    events = [make_hit(38, 80, 0)]
    events += [
        make_pedal(4, 10, 1),
        make_pedal(4, 90, 2),
        make_pedal(4, 127, 3),
        make_pedal(16, 5, 4),
        make_pedal(16, 80, 5),
        make_pedal(16, 127, 6),
        make_pedal(1, 64, 7),
    ]

    learned = learn_profile(events, name="inferred")

    assert learned.hihat_cc == 4
    assert learned.hihat_cc_max == 127
    assert learned.positional_cc == 16
    assert learned.hihat_invert is False
    assert learned.choke_aftertouch is True
    assert learned.device_match == ("inferred",)
    assert learned.controls == ((4, 3), (16, 3), (1, 1))


def test_learn_profile_control_ties_prefer_lower_number() -> None:
    events = [
        make_hit(38, 80, 0),
        make_pedal(7, 20, 1),
        make_pedal(7, 80, 2),
        make_pedal(3, 20, 3),
        make_pedal(3, 80, 4),
    ]

    learned = learn_profile(events, name="ties")

    assert learned.hihat_cc == 3
    assert learned.positional_cc == 7
    assert learned.controls == ((3, 2), (7, 2))


def test_learn_profile_positional_needs_two_events() -> None:
    events = [
        make_hit(38, 80, 0),
        make_pedal(4, 20, 1),
        make_pedal(4, 80, 2),
        make_pedal(16, 64, 3),
    ]

    learned = learn_profile(events, name="position")

    assert learned.hihat_cc == 4
    assert learned.positional_cc is None


def test_learn_profile_without_pedals_uses_defaults() -> None:
    learned = learn_profile([make_hit(38, 80)], name="no_pedals")

    assert learned.hihat_cc == 4
    assert learned.hihat_cc_max == 127
    assert learned.positional_cc is None
    assert learned.controls == ()


def test_learn_profile_base_controllers_win_over_observed() -> None:
    base = load_profile("roland_default")
    events = [make_hit(38, 80, 0)]
    events += [make_pedal(7, value, index + 1) for index, value in enumerate((1, 2, 3, 4))]
    events += [make_pedal(4, 30, 5), make_pedal(4, 20, 6)]

    learned = learn_profile(events, name="based", base_profile=base)

    assert learned.hihat_cc == 4
    assert learned.hihat_cc_max == 90
    assert learned.positional_cc == 16
    assert learned.controls == ((7, 4), (4, 2))


def test_learned_profile_to_dict_round_trips_through_parser() -> None:
    learned = make_learned(velocities=(5, 60, 61, 62, 63, 64, 65, 66))

    payload = learned_profile_to_dict(learned)

    assert set(payload) == {
        "name",
        "description",
        "device_match",
        "hihat_cc",
        "hihat_cc_max",
        "hihat_invert",
        "positional_cc",
        "choke_aftertouch",
        "notes",
    }
    assert payload["notes"][38]["pad"] == "note_38"

    profile = parse_profile_dict(payload)

    assert isinstance(profile, KitProfile)
    assert profile.name == learned.name
    assert profile.description == learned.description
    assert profile.notes[38] == PadSpec(
        pad="note_38",
        group="note_38",
        zone="unknown",
        min_velocity=learned.notes[0].min_velocity,
    )


@pytest.mark.parametrize("name", ["", "   "])
def test_learn_profile_rejects_blank_name(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        learn_profile([make_hit(38, 80)], name=name)


@pytest.mark.parametrize("min_hits", [0, -1, 1.5])
def test_learn_profile_rejects_bad_min_hits(min_hits: object) -> None:
    with pytest.raises(ValueError, match="min_hits"):
        learn_profile([make_hit(38, 80)], name="kit", min_hits=min_hits)  # type: ignore[arg-type]


def test_learn_profile_requires_a_surviving_note() -> None:
    with pytest.raises(ValueError, match="no notes survived"):
        learn_profile([], name="empty")
    with pytest.raises(ValueError, match="no notes survived"):
        learn_profile([make_hit(38, 80)], name="filtered", min_hits=2)


# ---------------------------------------------------------------------------
# Profile writer
# ---------------------------------------------------------------------------
def test_profile_to_dict_contains_every_profile_key() -> None:
    profile = load_profile("roland_default")

    payload = profile_to_dict(profile)

    assert payload["name"] == profile.name
    assert payload["notes"][38] == {
        "pad": "snare_head",
        "group": "snare",
        "zone": "head",
        "min_velocity": 0,
    }
    assert payload["hihat_cc_max"] == profile.hihat_cc_max


def test_write_profile_yaml_round_trip_creates_parents(tmp_path: Path) -> None:
    profile = load_profile("yamaha_dtx")
    target = tmp_path / "nested" / "deeper" / "kit.yaml"

    written = write_profile(profile, target)

    assert written == target
    assert target.is_file()
    loaded = load_profile(str(target))
    assert loaded.name == profile.name
    assert loaded.notes == profile.notes
    assert loaded.device_match == profile.device_match
    assert loaded.positional_cc == profile.positional_cc


def test_write_profile_json_round_trip(tmp_path: Path) -> None:
    profile = load_profile("alesis_nitro")
    target = tmp_path / "kit.json"

    written = write_profile(profile, target)

    assert written == target
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["notes"]["38"]["pad"] == "snare_head"
    loaded = load_profile(str(target))
    assert loaded.notes == profile.notes


def test_write_profile_rejects_unsupported_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported profile format"):
        write_profile(load_profile("roland_default"), tmp_path / "kit.txt")


def test_write_profile_refuses_a_directory(tmp_path: Path) -> None:
    target = tmp_path / "kit.yaml"
    target.mkdir()

    with pytest.raises(IsADirectoryError):
        write_profile(load_profile("roland_default"), target)


# ---------------------------------------------------------------------------
# CLI: profile learn
# ---------------------------------------------------------------------------
def _seed_raw_session(
    db_path: Path,
    *,
    session_id: str = "raw-session",
    raw_events: list | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    events = list(raw_events or [])
    summary = SessionSummary(
        session_id=session_id,
        mode="drill",
        profile="roland_default",
        started_at=(now - timedelta(minutes=2)).isoformat(),
        ended_at=now.isoformat(),
        duration_s=60.0,
        total_hits=8,
        bpm_start=100.0,
        bpm_peak=100.0,
    )
    store = SessionStore(db_path)
    try:
        store.save_session(summary, raw_events=events)
    finally:
        store.close()
    return session_id


def _profile_events() -> list:
    events: list = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate((50, 60, 70, 80, 90, 100, 110, 120))
    ]
    events.append(make_hit(99, 64, 8))
    events.append(make_pedal(4, 100, 9))
    return events


def test_cli_profile_learn_writes_and_loads_profile(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=_profile_events())
    out = tmp_path / "profiles" / "my_kit.yaml"

    result = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "my_kit",
            "--out",
            str(out),
            "--db",
            str(db),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "Learned Kit Profile" in result.output
    loaded = load_profile(str(out))
    assert loaded.name == "my_kit"
    assert loaded.notes[38].pad == "snare_head"
    assert loaded.notes[99].pad == "note_99"


def test_cli_profile_learn_default_name_and_out(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, session_id="raw-default-1234", raw_events=_profile_events())

    result = runner.invoke(
        cli_app,
        ["profile", "learn", "--session", session_id, "--db", str(db)],
    )

    assert result.exit_code == 0, result.output
    target = tmp_path / "config" / "profiles" / f"learned_{session_id[:8]}.yaml"
    assert target.exists()
    assert load_profile(str(target)).name == f"learned_{session_id[:8]}"


def test_cli_profile_learn_refuses_overwrite_without_force(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=_profile_events())
    out = tmp_path / "kit.yaml"
    out.write_text("name: existing\nnotes:\n  36: {pad: kick}\n", encoding="utf-8")

    blocked = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "kit",
            "--out",
            str(out),
            "--db",
            str(db),
        ],
    )
    assert blocked.exit_code != 0
    assert "already exists" in blocked.output

    forced = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "kit",
            "--out",
            str(out),
            "--force",
            "--db",
            str(db),
        ],
    )
    assert forced.exit_code == 0, forced.output
    assert load_profile(str(out)).name == "kit"


def test_cli_profile_learn_requires_raw_events(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=[])
    out = tmp_path / "kit.yaml"

    result = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "kit",
            "--out",
            str(out),
            "--db",
            str(db),
        ],
    )

    assert result.exit_code != 0
    assert "--record-raw" in result.output
    assert not out.exists()


@pytest.mark.parametrize("name", ["bad/name", "bad.name", "", "with space"])
def test_cli_profile_learn_rejects_invalid_names(tmp_path: Path, name: str) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=_profile_events())

    result = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            name,
            "--out",
            str(tmp_path / "kit.yaml"),
            "--db",
            str(db),
        ],
    )

    assert result.exit_code != 0
    assert "invalid profile name" in result.output or "--name must not be blank" in result.output


def test_cli_profile_learn_rejects_unsupported_suffix(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=_profile_events())

    result = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "kit",
            "--out",
            str(tmp_path / "kit.txt"),
            "--db",
            str(db),
        ],
    )

    assert result.exit_code != 0
    assert "unsupported profile format" in result.output


def test_cli_profile_learn_min_hits_can_drop_all_notes(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=[make_hit(38, 80)])
    out = tmp_path / "kit.yaml"

    result = runner.invoke(
        cli_app,
        [
            "profile",
            "learn",
            "--session",
            session_id,
            "--name",
            "kit",
            "--out",
            str(out),
            "--min-hits",
            "2",
            "--db",
            str(db),
        ],
    )

    assert result.exit_code != 0
    assert "no notes survived" in result.output
    assert not out.exists()


# ---------------------------------------------------------------------------
# Accent / tap separation
# ---------------------------------------------------------------------------
def test_split_accent_tap_finds_bimodal_populations() -> None:
    velocities = [20] * 8 + [100] * 8

    split = split_accent_tap(velocities)

    assert split.pad == ""
    assert split.bimodal is True
    assert split.threshold is not None
    assert 20 < split.threshold <= 100
    assert split.accent_count == 8
    assert split.tap_count == 8
    assert split.accent_avg == pytest.approx(100.0)
    assert split.tap_avg == pytest.approx(20.0)
    assert split.ratio == pytest.approx(5.0)
    assert split.spread == pytest.approx(80.0)


def test_split_accent_tap_unimodal_has_no_split() -> None:
    split = split_accent_tap([80] * 16)

    assert split.threshold is None
    assert split.accent_count == 0
    assert split.tap_count == 16
    assert split.accent_avg is None
    assert split.tap_avg is None
    assert split.ratio is None
    assert split.spread is None
    assert split.bimodal is False


def test_split_accent_tap_explicit_threshold_and_ratio_math() -> None:
    split = split_accent_tap(
        [60, 70, 90, 100], threshold=80, min_count=4
    )

    assert split.threshold == 80
    assert split.accent_count == 2
    assert split.tap_count == 2
    assert split.accent_avg == pytest.approx(95.0)
    assert split.tap_avg == pytest.approx(65.0)
    assert split.ratio == pytest.approx(95.0 / 65.0)
    assert split.spread == pytest.approx(30.0)
    # Two tight clusters either side of 80 still form a real valley.
    assert split.bimodal is True


def test_split_accent_tap_explicit_threshold_on_a_single_hump_is_not_bimodal() -> None:
    velocities = [60, 62, 64, 66, 68, 70, 72, 74]

    split = split_accent_tap(velocities, threshold=70)

    assert split.threshold == 70
    assert split.accent_count == 3
    assert split.tap_count == 5
    assert split.bimodal is False


def test_split_accent_tap_explicit_threshold_can_be_bimodal() -> None:
    velocities = [20] * 8 + [100] * 8

    split = split_accent_tap(velocities, threshold=60)

    assert split.threshold == 60
    assert split.bimodal is True
    assert split.accent_count == 8
    assert split.tap_count == 8


def test_split_accent_tap_min_count() -> None:
    split = split_accent_tap([20, 30, 40, 100, 110, 120, 125], min_count=8)

    assert split.threshold is None
    assert split.accent_count == 0
    assert split.tap_count == 7
    assert split.bimodal is False


def test_split_accent_tap_clamps_velocities() -> None:
    split = split_accent_tap([0, 200], threshold=50, min_count=2)

    assert split.tap_count == 1
    assert split.accent_count == 1
    assert split.tap_avg == pytest.approx(1.0)
    assert split.accent_avg == pytest.approx(127.0)


def test_split_accent_tap_empty_input() -> None:
    split = split_accent_tap([])

    assert split.threshold is None
    assert split.accent_count == 0
    assert split.tap_count == 0
    assert split.bimodal is False


def test_split_accent_tap_one_sided_explicit_threshold_is_unsplit() -> None:
    split = split_accent_tap([50, 60, 70, 80], threshold=0, min_count=4)

    assert split.threshold is None
    assert split.accent_count == 0
    assert split.tap_count == 4


@pytest.mark.parametrize("threshold", [-1, 128, 1.5, True])
def test_split_accent_tap_rejects_bad_thresholds(threshold: object) -> None:
    with pytest.raises(ValueError, match="threshold"):
        split_accent_tap([60, 90], threshold=threshold, min_count=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("min_count", [0, -2, 1.5])
def test_split_accent_tap_rejects_bad_min_count(min_count: object) -> None:
    with pytest.raises(ValueError, match="min_count"):
        split_accent_tap([60], min_count=min_count)  # type: ignore[arg-type]


def test_is_bimodal_split_public_wrapper() -> None:
    assert is_bimodal_split([20] * 8 + [100] * 8, 60) is True
    assert is_bimodal_split([80] * 16, 60) is False


def test_compute_accent_tap_by_pad_sorted_and_includes_flat_pads() -> None:
    hits = [make_pad_hit("snare_head", velocity, index) for index, velocity in enumerate([20] * 8 + [100] * 8)]
    hits += [make_pad_hit("kick", 80, index) for index in range(8)]

    splits = compute_accent_tap_by_pad(hits)

    assert list(splits) == ["kick", "snare_head"]
    assert all(isinstance(split, AccentTapSplit) for split in splits.values())
    assert splits["snare_head"].pad == "snare_head"
    assert splits["snare_head"].bimodal is True
    assert splits["kick"].pad == "kick"
    assert splits["kick"].bimodal is False
    assert splits["kick"].tap_count == 8


# ---------------------------------------------------------------------------
# CLI: dynamics
# ---------------------------------------------------------------------------
def test_cli_dynamics_reports_accent_tap_split(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    events = [
        make_hit(38, velocity, index)
        for index, velocity in enumerate([20] * 8 + [100] * 8)
    ]
    session_id = _seed_raw_session(db, session_id="dynamics-session", raw_events=events)

    result = runner.invoke(
        cli_app, ["dynamics", "--session", session_id, "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "Dynamics" in result.output
    assert "Accent / Tap Separation" in result.output
    assert "snare_head" in result.output
    assert "5.00" in result.output


def test_cli_dynamics_requires_raw_hits(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    session_id = _seed_raw_session(db, raw_events=[])

    result = runner.invoke(
        cli_app, ["dynamics", "--session", session_id, "--db", str(db)]
    )

    assert result.exit_code != 0
    assert "--record-raw" in result.output


# ---------------------------------------------------------------------------
# CLI: calibrate
# ---------------------------------------------------------------------------
def test_cli_calibrate_mock_recommends_simulated_latency() -> None:
    result = runner.invoke(
        cli_app,
        [
            "calibrate",
            "--mock",
            "--mock-latency-ms",
            "25",
            "--clicks",
            "8",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Latency Calibration" in result.output
    match = re.search(r"Recommended offset\s+\+(\d+\.\d) ms", result.output)
    assert match is not None, result.output
    assert 20.0 <= float(match.group(1)) <= 30.0


def test_cli_calibrate_mock_save_writes_settings() -> None:
    result = runner.invoke(
        cli_app,
        [
            "calibrate",
            "--mock",
            "--mock-latency-ms",
            "25",
            "--mock-jitter-ms",
            "1",
            "--clicks",
            "8",
            "--seed",
            "7",
            "--save",
        ],
    )

    assert result.exit_code == 0, result.output
    path = get_settings_path()
    assert path.exists()
    assert "settings.json" in result.output
    stored = load_settings()["latency_offset_ms"]
    assert 20.0 <= stored <= 30.0
    assert get_latency_offset_ms() == pytest.approx(stored)


def test_cli_calibrate_mock_insufficient_data_warns() -> None:
    result = runner.invoke(
        cli_app,
        ["calibrate", "--mock", "--clicks", "1"],
    )

    assert result.exit_code == 0, result.output
    assert "insufficient data" in result.output


def test_cli_calibrate_mock_save_without_recommendation_saves_nothing() -> None:
    result = runner.invoke(
        cli_app,
        ["calibrate", "--mock", "--clicks", "1", "--save"],
    )

    assert result.exit_code == 0, result.output
    assert "nothing saved" in result.output
    assert not get_settings_path().exists()


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["--clicks", "0"], "clicks"),
        (["--bpm", "0"], "bpm"),
        (["--mock-latency-ms", "nan"], "mock-latency-ms"),
        (["--mock-jitter-ms=-1"], "mock-jitter-ms"),
        (["--mock-jitter-ms", "inf"], "mock-jitter-ms"),
    ],
)
def test_cli_calibrate_rejects_invalid_values(args: list[str], match: str) -> None:
    result = runner.invoke(cli_app, ["calibrate", "--mock", *args])

    assert result.exit_code != 0
    assert match in result.output


def test_cli_calibrate_live_collects_matching_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_ns = [5_000_000_000]
    scheduled: list[int] = []
    emitted: set[int] = set()
    offset_ns = 10_000_000

    class FakeSender:
        available = True
        last_error = None

        def __init__(self, port_name=None, enabled=True) -> None:
            self.port_name = port_name
            self.enabled = enabled
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakeScheduler:
        def __init__(self, sender) -> None:
            self.sender = sender
            self.stopped = False

        def schedule(self, events) -> None:
            scheduled.extend(due for due, _note, _velocity in events)

        def stop(self) -> None:
            self.stopped = True

    class FakeListener:
        def __init__(
            self,
            profile,
            *,
            port_name=None,
            debounce_ms=0.0,
            latency_offset_ms=0.0,
        ) -> None:
            self.profile = profile
            self.port_name = port_name
            self.latency_offset_ms = latency_offset_ms
            self.started = False
            self.stopped = False

        def start(self) -> None:
            self.started = True

        def drain(self):
            events = []
            for due in scheduled:
                hit_ns = due + offset_ns
                if hit_ns <= clock_ns[0] and due not in emitted:
                    emitted.add(due)
                    events.append(
                        HitEvent(
                            timestamp_ns=hit_ns,
                            session_time_s=(hit_ns - 5_000_000_000) / 1e9,
                            note=38,
                            velocity=100,
                            pad="snare_head",
                            group="snare",
                            zone="head",
                        )
                    )
            return events

        def stop(self) -> None:
            self.stopped = True

    def fake_perf_counter_ns() -> int:
        return clock_ns[0]

    def fake_sleep(seconds: float) -> None:
        clock_ns[0] += int(round(seconds * 1_000_000_000))

    monkeypatch.setattr("drum_bench.cli._resolve_output_port", lambda *a, **k: "Mock Out")
    monkeypatch.setattr("drum_bench.cli.MidiOutputSender", FakeSender)
    monkeypatch.setattr("drum_bench.cli.HybridCueScheduler", FakeScheduler)
    monkeypatch.setattr("drum_bench.cli.MidiListener", FakeListener)
    monkeypatch.setattr("drum_bench.cli.time.perf_counter_ns", fake_perf_counter_ns)
    monkeypatch.setattr("drum_bench.cli.time.sleep", fake_sleep)

    result = runner.invoke(
        cli_app,
        ["calibrate", "--bpm", "500", "--clicks", "8", "--pad", "snare"],
    )

    assert result.exit_code == 0, result.output
    assert len(scheduled) == 8
    assert "+10.0 ms" in result.output
    assert "Matched clicks" in result.output


def test_cli_calibrate_live_without_output_port_suggests_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("drum_bench.cli.list_output_ports", lambda: [])

    result = runner.invoke(cli_app, ["calibrate"])

    assert result.exit_code != 0
    assert "metronome output" in result.output
    assert "--mock" in result.output


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def test_render_calibration_report_no_data_state() -> None:
    result = estimate_latency_offset([], [])

    output = render_plain(render_calibration_report(result, "roland_default", "snare"))

    assert "Latency Calibration" in output
    assert "insufficient data" in output
    assert "Confidence" in output
    assert "none" in output
    assert "Recommended offset" in output


def test_render_calibration_report_with_samples_and_recommendation() -> None:
    clicks = [index * 1_000_000_000 for index in range(8)]
    hits = [click + 25_000_000 for click in clicks]
    result = estimate_latency_offset(clicks, hits)

    output = render_plain(render_calibration_report(result, "kit", "snare_head"))

    assert "Latency Calibration" in output
    assert "+25.0 ms" in output
    assert "recommended" in output
    assert "--save" in output
    assert "Matched clicks" in output
    assert "Click #" in output


def test_render_learned_profile_includes_stats_and_note() -> None:
    learned = make_learned()
    profile = parse_profile_dict(learned_profile_to_dict(learned))

    output = render_plain(
        render_learned_profile(
            profile,
            source_session="abcdef123456",
            path=Path("/tmp/learned_kit.yaml"),
            learned=learned,
        )
    )

    assert "Learned Kit Profile" in output
    assert "learned_kit" in output
    assert "abcdef12" in output
    assert "/tmp/learned_kit.yaml" in output
    assert "note_38" in output
    assert "min_velocity" in output
    assert "8" in output


def test_render_learned_profile_without_learning_stats_shows_dashes() -> None:
    learned = make_learned()
    profile = parse_profile_dict(learned_profile_to_dict(learned))

    output = render_plain(
        render_learned_profile(profile, "session-1", Path("kit.yaml"))
    )

    assert "Learned Kit Profile" in output
    assert "—" in output


def test_render_dynamics_report_non_bimodal_row() -> None:
    hits = [make_pad_hit("kick", 80, index) for index in range(12)]
    metrics = compute_dynamic_metrics(hits)
    splits = compute_accent_tap_by_pad(hits)

    output = render_plain(
        render_dynamics_report(_summary(), metrics, splits)
    )

    assert "Dynamics" in output
    assert "Accent / Tap Separation" in output
    assert "kick" in output
    assert "no" in output
    assert "—" in output
    assert "ghost <" in output


def test_render_dynamics_report_empty_splits_has_caption() -> None:
    metrics = compute_dynamic_metrics([])

    output = render_plain(
        render_dynamics_report(_summary(), metrics, {})
    )

    assert "no per-pad hits to separate" in output


def _summary() -> SessionSummary:
    now = datetime.now(timezone.utc)
    return SessionSummary(
        session_id="render-session",
        mode="monitor",
        profile="roland_default",
        started_at=now.isoformat(),
        ended_at=now.isoformat(),
        duration_s=60.0,
        total_hits=12,
    )
