"""End-to-end integration and adversarial edge-case tests for drum-bench.

This module complements the focused unit suites with:

* full CLI + SQLite persistence workflows driven through ``CliRunner`` and real
  subprocesses (isolated with ``DRUM_BENCH_DATA_DIR``/``DRUM_BENCH_CONFIG_DIR``);
* MIDI parser / listener / clock / output edge cases (velocity boundaries,
  debounce crosstalk, hi-hat inversion, positional CC fusion, chokes, latency,
  dropped frames, port detection and drift);
* analytics math verification for grid alignment, scoring, tempo folding,
  dynamics bands and fatigue windows;
* adaptive drill progression stress (caps, floors, streak resets, pause);
* Textual TUI robustness at compact and large terminal sizes, plus CLI flag
  validation that must fail cleanly instead of hanging or dumping a traceback.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from drum_bench.analysis.dynamics import (
    compute_dynamic_metrics,
    compute_pad_stats,
    detect_alternating_runs,
    percentile,
)
from drum_bench.analysis.fatigue import FatigueTracker
from drum_bench.analysis.timing import (
    align_hits_to_grid,
    estimate_bpm,
    score_bar,
)
from drum_bench.cli import app as cli_app
from drum_bench.config import get_db_path
from drum_bench.db import SessionStore
from drum_bench.engine import (
    DrillConfig,
    DrillEngine,
    DrillPhase,
    MonitorEngine,
)
from drum_bench.midi import (
    PATTERN_NAMES,
    HybridClock,
    MidiListener,
    MidiOutputSender,
    MidiParser,
    MockDrummerConfig,
    MockMidiSource,
    compute_step_timestamps_ns,
    detect_port,
)
from drum_bench.models import (
    TIMING_EXTRA,
    TIMING_MISS,
    TIMING_TIGHT,
    ChokeEvent,
    DrillBarResult,
    GridSlot,
    HitEvent,
    PadStats,
    PatternStep,
    PedalEvent,
    RawMidiFrame,
    SessionSummary,
)
from drum_bench.profiles import load_profile
from drum_bench.ui.tui import DrillApp, MonitorApp

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".venv" / "bin" / "drum-bench"
runner = CliRunner()

DATA_ENV = "DRUM_BENCH_DATA_DIR"
CONFIG_ENV = "DRUM_BENCH_CONFIG_DIR"


# ---------------------------------------------------------------------------
# Fixtures & small builders
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Isolate data + config dirs so no real user state is touched."""
    data = tmp_path / "data"
    config = tmp_path / "config"
    config.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(DATA_ENV, str(data))
    monkeypatch.setenv(CONFIG_ENV, str(config))
    return data, config


def _hit(
    timestamp_ns: int,
    *,
    group: str = "snare",
    pad: str | None = None,
    velocity: int = 100,
    note: int = 38,
    zone: str = "head",
) -> HitEvent:
    return HitEvent(
        timestamp_ns=int(timestamp_ns),
        session_time_s=timestamp_ns / 1_000_000_000.0,
        note=int(note),
        velocity=int(velocity),
        pad=pad or (group if group in {"kick", "ride", "hihat"} else f"{group}_head"),
        group=group,
        zone=zone,
    )


def _step(
    group: str = "snare",
    *,
    sticking: str = "R",
    pad: str | None = None,
    note: int = 38,
    velocity: int = 100,
) -> PatternStep:
    return PatternStep(
        bar_offset_beats=0.0,
        subdivision_index=0,
        target_group=group,
        target_pad=pad or (group if group == "kick" else f"{group}_head"),
        sticking=sticking,
        accent=False,
        midi_note=note,
        cue_velocity=velocity,
    )


def _slot(
    slot_index: int,
    expected_ns: int,
    *,
    group: str = "snare",
    sticking: str = "R",
    bar_index: int = 0,
) -> GridSlot:
    return GridSlot(
        slot_index=slot_index,
        bar_index=bar_index,
        expected_ns=int(expected_ns),
        step=_step(group, sticking=sticking),
    )


def _pad_stats(
    pad: str,
    group: str,
    count: int,
    low: int = 40,
    high: int = 110,
) -> PadStats:
    return PadStats(
        pad=pad,
        group=group,
        hit_count=count,
        vel_min=low,
        vel_avg=(low + high) / 2.0,
        vel_p10=float(low),
        vel_p90=float(high),
        vel_max=high,
        histogram=(count,) + (0,) * 7,
    )


def _summary(
    session_id: str,
    *,
    mode: str = "monitor",
    started: datetime | None = None,
    duration_s: float = 60.0,
    total_hits: int = 0,
    bpm_start: float | None = None,
    bpm_peak: float | None = None,
    jitter: float | None = None,
    ghost: float | None = None,
    hand: float | None = None,
    fatigue: float | None = None,
    notes: str = "",
) -> SessionSummary:
    started = started or datetime.now(timezone.utc)
    ended = started + timedelta(seconds=duration_s)
    return SessionSummary(
        session_id=session_id,
        mode=mode,
        profile="roland_default",
        started_at=started.isoformat(),
        ended_at=ended.isoformat(),
        duration_s=duration_s,
        total_hits=total_hits,
        bpm_start=bpm_start,
        bpm_peak=bpm_peak,
        mean_jitter_ms=jitter,
        ghost_ratio=ghost,
        hand_balance=hand,
        fatigue_onset_s=fatigue,
        notes=notes,
    )


def _seed_session(
    db_path: Path | str,
    session_id: str,
    *,
    pads: list[PadStats] | None = None,
    bars: list[DrillBarResult] | None = None,
    raw: list | None = None,
    **summary_kw,
) -> str:
    store = SessionStore(db_path)
    try:
        store.save_session(
            _summary(session_id, **summary_kw),
            pad_stats=pads or [],
            drill_bars=bars or [],
            raw_events=raw or [],
        )
    finally:
        store.close()
    return session_id


def _invoke(*args: str):
    return runner.invoke(cli_app, list(args))


def _count_probe_events(output: str) -> int:
    return sum(output.count(tag) for tag in ("HIT", "PEDAL", "CHOKE"))


# ===========================================================================
# 1. End-to-end CLI & persistence workflows
# ===========================================================================
BUILTIN_PROFILES = ("roland_default", "alesis_nitro", "yamaha_dtx")


@pytest.mark.parametrize("profile_name", BUILTIN_PROFILES)
def test_cli_probe_mock_builtin_profiles(isolated_env, profile_name):
    result = _invoke(
        "probe",
        "--mock",
        "--profile",
        profile_name,
        "--count",
        "6",
    )
    assert result.exit_code == 0, result.output
    assert _count_probe_events(result.output) >= 6


def test_cli_custom_yaml_profile_discovered_from_config_dir(isolated_env):
    _, config = isolated_env
    profiles_dir = config / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "studio_custom.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "studio_custom",
                "description": "integration test kit",
                "device_match": ["Studio Kit"],
                "hihat_cc": 4,
                "hihat_invert": False,
                "positional_cc": 16,
                "choke_aftertouch": True,
                "notes": {
                    36: {"pad": "kick", "group": "kick", "zone": "head"},
                    38: {"pad": "snare_head", "group": "snare", "zone": "head"},
                    42: {"pad": "hihat_closed", "group": "hihat", "zone": "closed"},
                    49: {"pad": "crash1_bow", "group": "crash1", "zone": "bow"},
                },
            }
        ),
        encoding="utf-8",
    )

    listed = _invoke("profiles")
    assert listed.exit_code == 0
    assert "studio_custom" in listed.output

    probed = _invoke(
        "probe", "--mock", "--profile", "studio_custom", "--count", "5"
    )
    assert probed.exit_code == 0, probed.output
    assert _count_probe_events(probed.output) >= 5


def test_cli_custom_json_profile_without_name_uses_filename(isolated_env):
    _, config = isolated_env
    profiles_dir = config / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "garage_kit.json").write_text(
        json.dumps(
            {
                "description": "json kit with implicit name",
                "device_match": ["Garage"],
                "notes": {
                    "36": {"pad": "kick", "group": "kick", "zone": "head"},
                    "38": {"pad": "snare_head", "group": "snare", "zone": "head"},
                    "42": {"pad": "hihat_closed", "group": "hihat", "zone": "closed"},
                    "51": {"pad": "ride_bow", "group": "ride", "zone": "bow"},
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = _invoke("probe", "--mock", "--profile", "garage_kit", "--count", "4")
    assert loaded.exit_code == 0, loaded.output
    assert _count_probe_events(loaded.output) >= 4


def test_full_monitor_stats_export_pipeline(isolated_env):
    monitor = _invoke(
        "monitor",
        "--mock",
        "--no-tui",
        "--duration",
        "0.6",
        "--record-raw",
    )
    assert monitor.exit_code == 0, monitor.output
    assert "Session Recap" in monitor.output

    db_path = get_db_path()
    store = SessionStore(db_path)
    try:
        sessions = store.list_sessions()
        assert len(sessions) == 1
        session = sessions[0]
        assert session.mode == "monitor"
        assert session.total_hits > 0
        session_id = session.session_id
        record = store.get_session(session_id)
        assert record is not None
        raw_count = record["raw_event_count"]
        assert raw_count > 0
    finally:
        store.close()

    stats = _invoke("stats", "--last", "7d")
    assert stats.exit_code == 0, stats.output
    assert "Practice Stats" in stats.output
    assert "Recent Sessions" in stats.output

    exported = _invoke("export", session_id, "--format", "json")
    assert exported.exit_code == 0, exported.output
    payload = json.loads(exported.output)
    assert payload["summary"]["session_id"] == session_id
    assert payload["summary"]["mode"] == "monitor"
    assert isinstance(payload["pad_stats"], list)
    assert sum(item["hit_count"] for item in payload["pad_stats"]) == (
        session.total_hits
    )
    assert len(payload["raw_events"]) == raw_count
    hit_events = [e for e in payload["raw_events"] if e["event_type"] == "hit"]
    assert len(hit_events) == session.total_hits

    jsonl_path = get_db_path().parent / "events.jsonl"
    exported_lines = _invoke(
        "export", session_id, "--format", "jsonl", "--out", str(jsonl_path)
    )
    assert exported_lines.exit_code == 0, exported_lines.output
    lines = [
        line
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(lines) == raw_count
    parsed = [json.loads(line) for line in lines]
    assert all("event_type" in item and "session_time_s" in item for item in parsed)
    assert sum(1 for item in parsed if item["event_type"] == "hit") == (
        session.total_hits
    )


def test_monitor_without_record_raw_persists_no_raw_events(isolated_env):
    result = _invoke(
        "monitor", "--mock", "--no-tui", "--duration", "0.35"
    )
    assert result.exit_code == 0, result.output

    store = SessionStore(get_db_path())
    try:
        session = store.list_sessions()[0]
        record = store.get_session(session.session_id)
        assert record is not None
        assert record["raw_event_count"] == 0
        assert record["summary"].total_hits > 0
    finally:
        store.close()


@pytest.mark.parametrize("pattern", PATTERN_NAMES)
@pytest.mark.parametrize("level", [1, 3, 5])
@pytest.mark.parametrize("adaptive", [True, False])
def test_cli_drill_all_patterns_levels_and_adaptive(
    isolated_env, pattern, level, adaptive
):
    flag = "--adaptive" if adaptive else "--no-adaptive"
    result = _invoke(
        "drill",
        "--mock",
        "--no-tui",
        "--cycles",
        "1",
        "--bars",
        "1",
        "--pattern",
        pattern,
        "--level",
        str(level),
        flag,
    )
    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output
    assert "Session Recap" in result.output

    store = SessionStore(get_db_path())
    try:
        session = store.list_sessions()[0]
        assert session.mode == "drill"
        assert session.bpm_start == pytest.approx(100.0)
        record = store.get_session(session.session_id)
        assert record is not None
        assert len(record["drill_bars"]) == 1
        bar = record["drill_bars"][0]
        assert bar.pattern_name == pattern
        assert bar.level == level
        assert bar.expected_count > 0
        assert bar.matched_count == bar.expected_count
        assert bar.accuracy_pct == pytest.approx(100.0, abs=1e-6)
    finally:
        store.close()


@pytest.mark.parametrize("pattern", PATTERN_NAMES)
def test_cli_drill_play_along_patterns(isolated_env, pattern):
    result = _invoke(
        "drill",
        "--mock",
        "--no-tui",
        "--cycles",
        "1",
        "--bars",
        "1",
        "--pattern",
        pattern,
        "--play-along",
    )
    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output

    store = SessionStore(get_db_path())
    try:
        record = store.get_session(store.list_sessions()[0].session_id)
        assert record is not None
        assert len(record["drill_bars"]) == 1
        assert record["drill_bars"][0].matched_count > 0
    finally:
        store.close()


def test_cli_drill_no_adaptive_never_changes_tempo(isolated_env):
    result = _invoke(
        "drill",
        "--mock",
        "--no-tui",
        "--cycles",
        "3",
        "--bars",
        "1",
        "--bpm",
        "90",
        "--no-adaptive",
    )
    assert result.exit_code == 0, result.output

    store = SessionStore(get_db_path())
    try:
        record = store.get_session(store.list_sessions()[0].session_id)
        assert record is not None
        assert all(bar.bpm == pytest.approx(90.0) for bar in record["drill_bars"])
    finally:
        store.close()


def test_mixed_monitor_and_drill_history(isolated_env):
    monitor = _invoke(
        "monitor", "--mock", "--no-tui", "--duration", "0.4"
    )
    assert monitor.exit_code == 0, monitor.output
    drill_run = _invoke(
        "drill", "--mock", "--no-tui", "--cycles", "1", "--bars", "1"
    )
    assert drill_run.exit_code == 0, drill_run.output

    store = SessionStore(get_db_path())
    try:
        sessions = store.list_sessions()
        assert len(sessions) == 2
        assert {item.mode for item in sessions} == {"monitor", "drill"}
        # Newest first: the drill ran after the monitor session.
        assert sessions[0].mode == "drill"

        for window in ("1h", "24h", "7d", "30d"):
            report = store.aggregate_stats(last=window)
            assert report["session_count"] == 2, window
            assert report["total_hits"] > 0
            assert report["top_pads"]

        assert store.aggregate_stats(last="7d", mode="monitor")["session_count"] == 1
        assert store.aggregate_stats(last="7d", mode="drill")["session_count"] == 1
    finally:
        store.close()

    for mode in ("monitor", "drill"):
        result = _invoke("stats", "--last", "7d", "--mode", mode)
        assert result.exit_code == 0, result.output
        assert "Practice Stats" in result.output


def test_stats_last_window_excludes_old_sessions(isolated_env):
    db_path = get_db_path()
    now = datetime.now(timezone.utc)
    _seed_session(
        db_path,
        "old-session",
        mode="monitor",
        started=now - timedelta(days=40),
        total_hits=10,
    )
    _seed_session(
        db_path,
        "recent-session",
        mode="drill",
        started=now - timedelta(hours=2),
        total_hits=20,
    )

    store = SessionStore(db_path)
    try:
        assert store.aggregate_stats(last="30d")["session_count"] == 1
        assert store.aggregate_stats(last="1h")["session_count"] == 0
        assert store.aggregate_stats(last="24h")["session_count"] == 1
        assert store.aggregate_stats(last="2w")["session_count"] == 1
    finally:
        store.close()

    recent_only = _invoke("stats", "--last", "30d", "--mode", "drill")
    assert recent_only.exit_code == 0
    assert "Practice Stats" in recent_only.output

    none_recent = _invoke("stats", "--last", "1h", "--mode", "drill")
    assert none_recent.exit_code == 0
    assert "no sessions recorded" in none_recent.output.lower()


def test_aggregate_trend_ordering_and_top_pad_aggregation(isolated_env):
    db_path = get_db_path()
    now = datetime.now(timezone.utc)
    _seed_session(
        db_path,
        "t3",
        started=now - timedelta(hours=3),
        total_hits=10,
        bpm_peak=100.0,
        jitter=9.0,
        pads=[_pad_stats("snare_head", "snare", 10)],
    )
    _seed_session(
        db_path,
        "t2",
        started=now - timedelta(hours=2),
        total_hits=25,
        bpm_peak=110.0,
        jitter=5.0,
        pads=[
            _pad_stats("kick", "kick", 20),
            _pad_stats("snare_head", "snare", 5),
        ],
    )
    _seed_session(
        db_path,
        "t1",
        started=now - timedelta(hours=1),
        total_hits=30,
        bpm_peak=120.0,
        jitter=7.0,
        pads=[_pad_stats("snare_head", "snare", 30)],
    )

    store = SessionStore(db_path)
    try:
        report = store.aggregate_stats(last="7d")
        assert report["session_count"] == 3
        assert report["total_hits"] == 65
        assert report["peak_bpm"] == pytest.approx(120.0)
        # Trends are chronological (oldest -> newest).
        assert report["jitter_trend"] == pytest.approx([9.0, 5.0, 7.0])
        assert report["bpm_trend"] == pytest.approx([100.0, 110.0, 120.0])
        assert report["top_pads"][0] == ("snare_head", 45)
        assert report["top_pads"][1] == ("kick", 20)
        # Session list is newest first.
        assert [s.session_id for s in report["sessions"]] == ["t1", "t2", "t3"]
    finally:
        store.close()


def test_delete_session_cascades_and_is_idempotent(isolated_env):
    db_path = get_db_path()
    bars = [
        DrillBarResult(
            bar_index=0,
            pattern_name="single_stroke",
            bpm=100.0,
            level=1,
            expected_count=16,
            matched_count=16,
            tight_count=16,
            good_count=0,
            miss_count=0,
            extra_count=0,
            accuracy_pct=100.0,
            mean_offset_ms=0.0,
            jitter_ms=0.0,
            rmse_ms=0.0,
            hand_balance_ratio=None,
            left_offset_ms=None,
            right_offset_ms=None,
        )
    ]
    raw = [
        _hit(1_000_000_000, velocity=90),
        PedalEvent(
            timestamp_ns=1_100_000_000,
            session_time_s=1.1,
            control=4,
            value=64,
        ),
    ]
    _seed_session(
        db_path,
        "cascade",
        mode="drill",
        total_hits=1,
        pads=[_pad_stats("snare_head", "snare", 1)],
        bars=bars,
        raw=raw,
    )

    store = SessionStore(db_path)
    try:
        assert store.get_session("cascade") is not None
        assert store.delete_session("cascade") is True
        assert store.get_session("cascade") is None
        for table in ("pad_stats", "drill_bars", "raw_events"):
            remaining = store.connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", ("cascade",)
            ).fetchone()[0]
            assert remaining == 0, table
        assert store.delete_session("cascade") is False
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Real subprocess smoke tests against the installed console script
# ---------------------------------------------------------------------------
pytestmark_subprocess = pytest.mark.skipif(
    not BIN.exists(), reason="console script not installed in .venv"
)


def _subprocess_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env[DATA_ENV] = str(tmp_path / "subprocess-data")
    env[CONFIG_ENV] = str(tmp_path / "subprocess-config")
    Path(env[CONFIG_ENV]).mkdir(parents=True, exist_ok=True)
    return env


def _run_bin(args: list[str], env: dict[str, str], timeout: float = 60.0):
    return subprocess.run(
        [str(BIN), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytestmark_subprocess
@pytest.mark.parametrize(
    "args,needle",
    [
        (["version"], "0.1.0"),
        (["profiles"], "roland_default"),
        (["devices"], "MIDI Devices"),
        (["probe", "--mock", "--count", "5"], "HIT"),
        (
            ["monitor", "--mock", "--no-tui", "--duration", "0.25"],
            "Session Recap",
        ),
        (
            ["drill", "--mock", "--no-tui", "--cycles", "1", "--bars", "1"],
            "Bar Results",
        ),
    ],
)
def test_console_script_smoke(tmp_path, args, needle):
    env = _subprocess_env(tmp_path)
    completed = _run_bin(args, env)
    assert completed.returncode == 0, completed.stderr
    assert needle in (completed.stdout + completed.stderr)
    assert "Traceback" not in completed.stderr


@pytestmark_subprocess
def test_console_script_stats_after_persisted_drill(tmp_path):
    env = _subprocess_env(tmp_path)
    drill = _run_bin(
        ["drill", "--mock", "--no-tui", "--cycles", "1", "--bars", "1"], env
    )
    assert drill.returncode == 0, drill.stderr

    stats = _run_bin(["stats", "--last", "7d"], env)
    assert stats.returncode == 0, stats.stderr
    assert "Practice Stats" in stats.stdout
    assert "Traceback" not in stats.stderr

    store = SessionStore(Path(env[DATA_ENV]) / "sessions.db")
    try:
        sessions = store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].mode == "drill"
    finally:
        store.close()


# ===========================================================================
# 2. MIDI & hardware edge cases
# ===========================================================================
def _frame(
    timestamp_ns: int,
    *,
    msg_type: str = "note_on",
    note: int | None = 38,
    velocity: int | None = 100,
    control: int | None = None,
    value: int | None = None,
    channel: int = 9,
) -> RawMidiFrame:
    return RawMidiFrame(
        timestamp_ns=int(timestamp_ns),
        msg_type=msg_type,
        note=note,
        velocity=velocity,
        control=control,
        value=value,
        channel=channel,
    )


@pytest.mark.parametrize("velocity", [1, 34, 35, 89, 90, 120, 121, 127])
def test_parser_preserves_every_velocity_boundary(profile, velocity):
    parser = MidiParser(profile, start_ns=0)
    event = parser.parse(_frame(1_000_000_000, velocity=velocity))
    assert isinstance(event, HitEvent)
    assert event.velocity == velocity
    assert event.pad == "snare_head"
    assert event.group == "snare"


def test_parser_treats_velocity_zero_and_note_off_as_silence(profile):
    parser = MidiParser(profile, start_ns=0)
    assert parser.parse(_frame(1_000_000_000, velocity=0)) is None
    assert (
        parser.parse(_frame(1_100_000_000, msg_type="note_off", velocity=64))
        is None
    )


def test_parser_preserves_unmapped_notes(profile):
    parser = MidiParser(profile, start_ns=0)
    event = parser.parse(_frame(1_000_000_000, note=99, velocity=80))
    assert isinstance(event, HitEvent)
    assert event.note == 99
    assert event.pad == "note_99"
    assert event.group == "unmapped"
    assert event.zone == "unknown"


def test_debounce_boundary_inside_vs_exactly_at_window(profile):
    parser = MidiParser(profile, start_ns=0, debounce_ms=10.0)
    base = 1_000_000_000
    assert parser.parse(_frame(base)) is not None
    # 9.999 ms later: still inside the debounce window -> suppressed.
    assert parser.parse(_frame(base + 9_999_999)) is None
    # Exactly debounce_ms later: allowed again.
    assert parser.parse(_frame(base + 10_000_000)) is not None


def test_debounce_never_suppresses_simultaneous_different_pads(profile):
    parser = MidiParser(profile, start_ns=0, debounce_ms=10.0)
    same_ns = 2_000_000_000
    kick = parser.parse(_frame(same_ns, note=36))
    snare = parser.parse(_frame(same_ns, note=38))
    crash = parser.parse(_frame(same_ns, note=49))
    assert all(isinstance(event, HitEvent) for event in (kick, snare, crash))
    assert {event.pad for event in (kick, snare, crash)} == {
        "kick",
        "snare_head",
        "crash1_bow",
    }


def test_debounce_suppresses_same_pad_at_same_timestamp(profile):
    parser = MidiParser(profile, start_ns=0, debounce_ms=10.0)
    ts = 3_000_000_000
    assert parser.parse(_frame(ts, note=38)) is not None
    assert parser.parse(_frame(ts, note=38)) is None


@pytest.mark.parametrize(
    "invert,value,expected",
    [
        (False, 200, 127),
        (False, -5, 0),
        (True, 200, 0),
        (True, -5, 127),
        (False, 64, 64),
        (True, 64, 63),
    ],
)
def test_hihat_cc_clamping_and_polarity(profile, invert, value, expected):
    kit = replace(profile, hihat_invert=invert)
    parser = MidiParser(kit, start_ns=0)
    event = parser.parse(
        _frame(1_000_000_000, msg_type="control_change", control=4, value=value)
    )
    assert isinstance(event, PedalEvent)
    assert event.value == expected
    assert parser.hihat_cc4 == expected


def test_positional_cc16_is_fused_into_following_hit(profile):
    parser = MidiParser(profile, start_ns=0)
    event = parser.parse(
        _frame(1_000_000_000, msg_type="control_change", control=16, value=90)
    )
    # Emitted so the controller is timestamped and visible in probe/raw sessions.
    assert isinstance(event, PedalEvent)
    assert event.control == 16
    assert event.value == 90
    assert parser.position_cc == 90
    hit = parser.parse(_frame(1_100_000_000, note=38, velocity=100))
    assert isinstance(hit, HitEvent)
    assert hit.position_cc == 90
    assert hit.hihat_cc4 is None


def test_positional_cc_ignored_when_profile_has_none():
    kit = load_profile("alesis_nitro")
    parser = MidiParser(kit, start_ns=0)
    assert (
        parser.parse(
            _frame(1_000_000_000, msg_type="control_change", control=16, value=100)
        )
        is None
    )
    assert parser.position_cc is None


@pytest.mark.parametrize(
    "profile_name,expect_choke",
    [
        ("roland_default", True),
        ("yamaha_dtx", True),
        ("alesis_nitro", False),
    ],
)
def test_polytouch_choke_respects_profile(profile_name, expect_choke):
    kit = load_profile(profile_name)
    parser = MidiParser(kit, start_ns=0)
    event = parser.parse(
        _frame(1_000_000_000, msg_type="polytouch", note=49, value=64)
    )
    if expect_choke:
        assert isinstance(event, ChokeEvent)
        assert event.pad == "crash1_bow"
        assert event.pressure == 64
    else:
        assert event is None


def test_polytouch_zero_pressure_is_not_a_choke(profile):
    parser = MidiParser(profile, start_ns=0)
    assert (
        parser.parse(_frame(1_000_000_000, msg_type="polytouch", note=49, value=0))
        is None
    )


def test_listener_latency_offset_shifts_timestamps(profile, monkeypatch):
    mido = pytest.importorskip("mido")
    listener = MidiListener(profile, latency_offset_ms=10.0)
    listener._parser = MidiParser(profile, start_ns=0)

    monkeypatch.setattr(
        "drum_bench.midi.listener.time.perf_counter_ns", lambda: 1_000_000_000
    )
    listener._on_message(
        mido.Message("note_on", note=38, velocity=100, channel=9)
    )
    events = listener.drain()
    assert len(events) == 1
    assert events[0].timestamp_ns == 990_000_000
    assert events[0].session_time_s == pytest.approx(0.99)


def test_listener_without_latency_offset_keeps_raw_timestamp(profile, monkeypatch):
    mido = pytest.importorskip("mido")
    listener = MidiListener(profile)
    listener._parser = MidiParser(profile, start_ns=0)
    monkeypatch.setattr(
        "drum_bench.midi.listener.time.perf_counter_ns", lambda: 2_000_000_000
    )
    listener._on_message(
        mido.Message("note_on", note=36, velocity=110, channel=9)
    )
    events = listener.drain()
    assert len(events) == 1
    assert events[0].timestamp_ns == 2_000_000_000


def test_listener_counts_dropped_frames_when_queue_is_full(profile):
    mido = pytest.importorskip("mido")
    listener = MidiListener(profile, queue_maxsize=1)
    listener._parser = MidiParser(profile, start_ns=0)
    listener._on_message(mido.Message("note_on", note=38, velocity=100))
    listener._on_message(mido.Message("note_on", note=40, velocity=100))
    assert listener.dropped_frames == 1
    assert len(listener.drain()) == 1


def test_detect_port_empty_and_missing_preferred(profile):
    assert detect_port([], profile) is None
    with pytest.raises(ValueError, match="not found"):
        detect_port([], profile, preferred="TD-25")
    with pytest.raises(ValueError, match="available ports"):
        detect_port(["Yamaha DTX"], profile, preferred="Roland")


def test_detect_port_exact_then_case_insensitive_substring(profile):
    ports = ["Other MIDI", "My TD-25 Module"]
    assert detect_port(ports, profile, preferred="My TD-25 Module") == (
        "My TD-25 Module"
    )
    assert detect_port(ports, profile, preferred="td-25") == "My TD-25 Module"


def test_detect_port_uses_device_fingerprints_in_order(profile):
    ports = ["Yamaha DTX-PRO", "Roland TD-25"]
    assert detect_port(ports, profile) == "Roland TD-25"
    assert detect_port(["Generic USB MIDI"], profile) == "Generic USB MIDI"


def test_hybrid_clock_grid_has_zero_cumulative_drift():
    start_ns = 123_456_789
    bpm = 137.0
    subdivisions = 4
    steps = 64
    timestamps = compute_step_timestamps_ns(start_ns, bpm, subdivisions, steps)
    step_ns = 60_000_000_000.0 / bpm / subdivisions
    assert len(timestamps) == steps
    for index, timestamp in enumerate(timestamps):
        assert timestamp == int(round(start_ns + index * step_ns))
    # The last step is anchored to the absolute grid, not to accumulated error.
    assert timestamps[-1] - timestamps[0] == int(
        round((steps - 1) * step_ns)
    )
    assert HybridClock.step_duration_ns


def test_midi_output_sender_is_a_safe_noop_when_disabled():
    sender = MidiOutputSender(port_name=None, enabled=False)
    assert sender.available is False
    assert sender.send_note(38, 100) is False
    sender.close()
    sender.close()  # closing twice must stay safe


def test_midi_output_sender_is_a_noop_without_backend(monkeypatch):
    monkeypatch.setattr("drum_bench.midi.clock.mido", None)
    sender = MidiOutputSender(port_name="Bogus Port", enabled=True)
    assert sender.available is False
    assert sender.last_error == "mido is not available"
    assert sender.send_note(38, 100) is False
    sender.close()


# ===========================================================================
# 3. Analytics edge cases & math verification
# ===========================================================================
def test_align_simultaneous_chord_matches_all_three_slots(profile):
    ns = 2_000_000_000
    slots = [
        _slot(0, ns, group="kick"),
        _slot(1, ns, group="crash1"),
        _slot(2, ns, group="snare"),
    ]
    hits = [
        _hit(ns, group="kick", pad="kick", note=36),
        _hit(ns, group="crash1", pad="crash1_bow", note=49),
        _hit(ns, group="snare", pad="snare_head", note=38),
    ]
    results = align_hits_to_grid(slots, hits)
    assert [r.classification for r in results] == [TIMING_TIGHT] * 3
    assert all(r.hit is not None for r in results)
    assert len({id(r.hit) for r in results}) == 3
    assert sum(1 for r in results if r.classification == TIMING_EXTRA) == 0

    bar = score_bar(0, "single_stroke", 120.0, 1, slots, results)
    assert bar.matched_count == 3
    assert bar.accuracy_pct == pytest.approx(100.0)
    assert bar.extra_count == 0


def test_align_wrong_group_hit_rejected_or_matched_by_flag():
    slot = _slot(0, 1_000_000_000, group="snare")
    kick_hit = _hit(1_000_000_000, group="kick", pad="kick", note=36)

    strict = align_hits_to_grid([slot], [kick_hit], match_group=True)
    assert strict[0].classification == TIMING_MISS
    assert strict[1].classification == TIMING_EXTRA

    lenient = align_hits_to_grid([slot], [kick_hit], match_group=False)
    assert lenient[0].classification == TIMING_TIGHT
    assert lenient[0].hit is kick_hit
    assert len(lenient) == 1


def test_align_early_hit_before_next_bar_matches_next_bar_slot_zero():
    bar_ns = 1_000_000_000
    slots = [
        _slot(0, 1_000_000_000, bar_index=0),
        _slot(1, 2_000_000_000, bar_index=1),
    ]
    early = _hit(2_000_000_000 - 12_000_000)
    results = align_hits_to_grid(slots, [early])
    assert results[0].classification == TIMING_MISS
    assert results[1].hit is early
    assert results[1].delta_ms == pytest.approx(-12.0)
    assert results[1].classification == TIMING_TIGHT
    assert len(results) == 2


def test_align_late_hit_after_previous_bar_stays_on_previous_slot():
    slots = [
        _slot(0, 1_000_000_000, bar_index=0),
        _slot(1, 2_000_000_000, bar_index=1),
    ]
    late = _hit(1_000_000_000 + 12_000_000)
    results = align_hits_to_grid(slots, [late])
    assert results[0].hit is late
    assert results[0].delta_ms == pytest.approx(12.0)
    assert results[0].classification == TIMING_TIGHT
    assert results[1].classification == TIMING_MISS


def test_align_zero_hits_is_all_misses_and_zero_accuracy():
    slots = [_slot(i, 1_000_000_000 + i * 100_000_000) for i in range(4)]
    results = align_hits_to_grid(slots, [])
    assert len(results) == 4
    assert all(r.classification == TIMING_MISS for r in results)
    bar = score_bar(0, "single_stroke", 120.0, 1, slots, results)
    assert bar.accuracy_pct == 0.0
    assert bar.miss_count == 4
    assert bar.matched_count == 0
    assert bar.expected_count == 4


def test_align_zero_slots_marks_every_hit_extra():
    hits = [
        _hit(1_000_000_000),
        _hit(1_000_000_000, group="kick", pad="kick", note=36),
    ]
    results = align_hits_to_grid([], hits)
    assert len(results) == 2
    assert all(r.classification == TIMING_EXTRA for r in results)
    bar = score_bar(0, "single_stroke", 120.0, 1, [], results)
    assert bar.expected_count == 0
    assert bar.accuracy_pct == 0.0
    assert bar.extra_count == 2
    assert bar.matched_count == 0


def test_score_bar_exact_mean_jitter_and_rmse():
    base = 1_000_000_000
    slots = [_slot(i, base + i * 100_000_000) for i in range(3)]
    offsets_ms = [0.0, 6.0, -12.0]
    hits = [
        _hit(slot.expected_ns + int(round(offset * 1_000_000)))
        for slot, offset in zip(slots, offsets_ms)
    ]
    results = align_hits_to_grid(slots, hits)
    bar = score_bar(7, "single_stroke", 120.0, 2, slots, results)

    mean = sum(offsets_ms) / 3
    variance = sum((value - mean) ** 2 for value in offsets_ms) / 3
    rmse = math.sqrt(sum(value * value for value in offsets_ms) / 3)
    assert bar.mean_offset_ms == pytest.approx(mean)
    assert bar.jitter_ms == pytest.approx(math.sqrt(variance))
    assert bar.rmse_ms == pytest.approx(rmse)
    assert bar.tight_count == 3
    assert bar.accuracy_pct == pytest.approx(100.0)
    assert bar.hand_balance_ratio is None  # all hits are right-handed


@pytest.mark.parametrize("sticking", ["L", "R"])
def test_score_bar_hand_balance_requires_both_hands(sticking):
    slots = [
        _slot(0, 1_000_000_000, sticking=sticking),
        _slot(1, 1_100_000_000, sticking=sticking),
    ]
    hits = [
        _hit(1_000_000_000, velocity=90),
        _hit(1_100_000_000, velocity=110),
    ]
    results = align_hits_to_grid(slots, hits)
    bar = score_bar(0, "single_stroke", 120.0, 1, slots, results)
    assert bar.hand_balance_ratio is None
    if sticking == "L":
        assert bar.left_offset_ms == pytest.approx(0.0)
        assert bar.right_offset_ms is None
    else:
        assert bar.left_offset_ms is None
        assert bar.right_offset_ms == pytest.approx(0.0)


def test_score_bar_extra_hits_never_subtract_accuracy():
    slots = [
        _slot(0, 1_000_000_000),
        _slot(1, 1_100_000_000),
    ]
    hits = [
        _hit(1_000_000_000),
        _hit(1_100_000_000),
        _hit(1_050_000_000, group="tom1", pad="tom1_head", note=48),
        _hit(1_150_000_000, group="tom1", pad="tom1_head", note=48),
        _hit(1_250_000_000, group="tom1", pad="tom1_head", note=48),
    ]
    results = align_hits_to_grid(slots, hits)
    bar = score_bar(0, "single_stroke", 120.0, 1, slots, results)
    assert bar.tight_count == 2
    assert bar.extra_count == 3
    assert bar.accuracy_pct == pytest.approx(100.0)


def _tempo_hits(bpm: float, count: int = 12, subdivision: float = 1.0):
    interval_ns = int(round(60_000_000_000.0 / bpm / subdivision))
    groups = ["kick", "snare", "hihat"]
    return [
        _hit(
            i * interval_ns,
            group=groups[i % 3],
            pad=None if groups[i % 3] == "hihat" else None,
            note=[36, 38, 42][i % 3],
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("bpm", [60, 72, 90, 120, 150, 180, 200])
def test_estimate_bpm_steady_tempos(bpm):
    estimate = estimate_bpm(_tempo_hits(bpm, count=16))
    assert estimate is not None
    assert estimate == pytest.approx(bpm, abs=2.0)


@pytest.mark.parametrize(
    "played_bpm,subdivision,expected",
    [
        (120, 2.0, 120),  # eighth notes at 120 fold 240 -> 120
        (80, 0.5, 80),  # half-time at 80 folds 40 -> 80
    ],
)
def test_estimate_bpm_folds_half_and_double_time(played_bpm, subdivision, expected):
    estimate = estimate_bpm(_tempo_hits(played_bpm, count=16, subdivision=subdivision))
    assert estimate is not None
    assert estimate == pytest.approx(expected, abs=2.0)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_estimate_bpm_returns_none_for_sparse_playing(count):
    assert estimate_bpm(_tempo_hits(120, count=count)) is None


def test_estimate_bpm_tracks_jittery_human_playing():
    rng = random.Random(2024)
    interval_ns = 500_000_000
    hits = []
    for index in range(24):
        jitter_ns = int(round(rng.uniform(-4.0, 4.0) * 1_000_000))
        hits.append(_hit(index * interval_ns + jitter_ns))
    estimate = estimate_bpm(hits)
    assert estimate is not None
    assert estimate == pytest.approx(120.0, abs=4.0)


def test_dynamics_with_no_snare_hits_uses_all_hits_for_spread():
    events = [
        _hit(i * 100_000_000, group="kick", pad="kick", velocity=velocity)
        for i, velocity in enumerate((60, 70, 80, 90, 100))
    ]
    metrics = compute_dynamic_metrics(events)
    assert metrics.snare_hits == 0
    assert metrics.ghost_hits == 0
    assert metrics.ghost_ratio == 0.0
    velocities = [60.0, 70.0, 80.0, 90.0, 100.0]
    expected = percentile(velocities, 90.0) - percentile(velocities, 10.0)
    assert metrics.dynamic_spread == pytest.approx(expected)


def test_dynamics_all_ghost_notes():
    events = [
        _hit(i * 100_000_000, velocity=20) for i in range(6)
    ]
    metrics = compute_dynamic_metrics(events)
    assert metrics.snare_hits == 6
    assert metrics.ghost_hits == 6
    assert metrics.ghost_ratio == pytest.approx(1.0)
    assert metrics.soft_hits == 0
    assert metrics.backbeat_hits == 0
    assert metrics.accent_hits == 0
    assert metrics.dynamic_spread == pytest.approx(0.0)


def test_dynamics_all_accented_rimshots():
    events = [
        _hit(i * 100_000_000, velocity=125, zone="rim") for i in range(5)
    ]
    metrics = compute_dynamic_metrics(events)
    assert metrics.snare_hits == 5
    assert metrics.accent_hits == 5
    assert metrics.backbeat_hits == 0
    assert metrics.ghost_hits == 0
    assert metrics.ghost_ratio == 0.0


def test_dynamics_single_hit_has_zero_spread():
    metrics = compute_dynamic_metrics([_hit(1_000_000_000, velocity=100)])
    assert metrics.dynamic_spread == pytest.approx(0.0)
    assert metrics.ghost_ratio == 0.0
    assert metrics.hand_balance_ratio is None


def test_alternating_runs_match_regular_grid_and_split_on_pause():
    regular = [_hit(i * 120_000_000) for i in range(8)]
    runs = detect_alternating_runs(regular, min_run_len=4)
    assert len(runs) == 1
    assert len(runs[0]) == 8

    split = [_hit(i * 120_000_000) for i in range(4)] + [
        _hit(360_000_000 + 400_000_000 + i * 120_000_000) for i in range(4)
    ]
    paused_runs = detect_alternating_runs(split, min_run_len=4)
    assert len(paused_runs) == 2
    assert all(len(run) == 4 for run in paused_runs)


def test_alternating_runs_break_on_irregular_iois():
    timestamps = [0]
    for index in range(7):
        interval = 100 if index % 2 == 0 else 240
        timestamps.append(timestamps[-1] + interval)
    hits = [_hit(ts * 1_000_000) for ts in timestamps]
    assert detect_alternating_runs(hits, min_run_len=4) == []


def test_pad_stats_velocity_boundaries_and_histogram():
    velocities = [1, 34, 35, 89, 90, 120, 121, 127]
    events = [
        _hit(i * 10_000_000, velocity=velocity)
        for i, velocity in enumerate(velocities)
    ]
    stats = compute_pad_stats(events, bins=8)
    assert set(stats) == {"snare_head"}
    snare = stats["snare_head"]
    assert snare.hit_count == 8
    assert snare.vel_min == 1
    assert snare.vel_max == 127
    assert snare.vel_avg == pytest.approx(sum(velocities) / 8)
    assert snare.vel_p10 == pytest.approx(
        percentile([float(v) for v in velocities], 10.0)
    )
    assert snare.vel_p90 == pytest.approx(
        percentile([float(v) for v in velocities], 90.0)
    )
    assert snare.histogram == (1, 0, 2, 0, 0, 2, 0, 3)


# ---------------------------------------------------------------------------
# Fatigue tracker stress scenarios
# ---------------------------------------------------------------------------
def _fatigue_hit(timestamp_s: float, group: str, velocity: int) -> HitEvent:
    timestamp_ns = int(round(timestamp_s * 1_000_000_000))
    return _hit(timestamp_ns, group=group, velocity=velocity)


def _snare_window(
    tracker: FatigueTracker,
    start_s: float,
    *,
    velocity: int,
    offsets: list[float],
) -> None:
    for offset in sorted(offsets):
        tracker.add_event(_fatigue_hit(start_s + offset, "snare", velocity))


def test_fatigue_20_minute_session_only_kick_alerts(profile):
    tracker = FatigueTracker(
        window_s=60.0,
        baseline_windows=2,
        vel_drop_threshold_pct=15.0,
        jitter_increase_threshold_pct=25.0,
        consecutive_windows=2,
        idle_gap_s=5.0,
        min_hits_per_window=8,
    )
    for index in range(20):
        start = index * 60.0
        kick_vel = 110 if index < 2 else max(55, 110 - 4 * (index - 2))
        events: list[tuple[float, str, int]] = []
        for hit_index in range(12):
            offset = hit_index * 0.5
            if index >= 2:
                swing = 0.004 * index
                offset += swing if hit_index % 2 == 0 else -swing
            events.append((max(0.0, offset), "kick", kick_vel))
        for hit_index in range(12):
            events.append((hit_index * 0.5, "snare", 100))
        for offset, group, velocity in sorted(events):
            tracker.add_event(_fatigue_hit(start + offset, group, velocity))
    # Close the final window (the sentinel group is not tracked).
    tracker.add_event(_fatigue_hit(20 * 60.0, "tom1", 90))

    snapshot = tracker.snapshot()
    assert snapshot.baseline_ready is True
    assert tracker.alerts, "gradual kick fatigue should alert"
    assert {alert.group for alert in tracker.alerts} == {"kick"}
    assert all(alert.velocity_drop_pct >= 15.0 for alert in tracker.alerts)
    assert tracker.fatigue_onset_s == pytest.approx(420.0)
    assert snapshot.group_states["kick"].fatigued is True
    assert snapshot.group_states["snare"].fatigued is False


def test_fatigue_quiet_tight_jazz_never_false_alerts():
    tracker = FatigueTracker(
        window_s=60.0,
        baseline_windows=2,
        vel_drop_threshold_pct=15.0,
        jitter_increase_threshold_pct=25.0,
        consecutive_windows=2,
        min_hits_per_window=8,
    )
    for index in range(8):
        start = index * 60.0
        velocity = 100 if index < 2 else 55
        _snare_window(
            tracker,
            start,
            velocity=velocity,
            offsets=[hit * 0.4 for hit in range(12)],
        )
    tracker.add_event(_fatigue_hit(8 * 60.0, "tom1", 90))

    snapshot = tracker.snapshot()
    assert tracker.alerts == ()
    assert tracker.fatigue_onset_s is None
    assert snapshot.group_states["snare"].fatigued is False
    assert snapshot.group_states["snare"].velocity_drop_pct >= 40.0
    assert snapshot.group_states["snare"].jitter_increase_pct < 25.0


def test_fatigue_idle_gap_is_excluded_from_jitter():
    tracker = FatigueTracker(
        window_s=10.0,
        baseline_windows=1,
        vel_drop_threshold_pct=15.0,
        jitter_increase_threshold_pct=25.0,
        consecutive_windows=1,
        idle_gap_s=5.0,
        min_hits_per_window=8,
    )
    _snare_window(
        tracker, 0.0, velocity=100, offsets=[hit * 0.1 for hit in range(8)]
    )
    # Same tight burst on either side of a >5s rest: the rest must not be
    # counted as an IOI, so the window stays "tight".
    offsets = [hit * 0.1 for hit in range(4)] + [
        6.3 + hit * 0.1 for hit in range(4)
    ]
    _snare_window(tracker, 10.0, velocity=70, offsets=offsets)
    tracker.add_event(_fatigue_hit(20.0, "tom1", 90))

    assert tracker.alerts == ()


def test_fatigue_whole_idle_windows_reset_degradation_streak():
    tracker = FatigueTracker(
        window_s=5.0,
        baseline_windows=1,
        vel_drop_threshold_pct=15.0,
        jitter_increase_threshold_pct=25.0,
        consecutive_windows=2,
        idle_gap_s=5.0,
        min_hits_per_window=2,
    )
    _snare_window(tracker, 0.0, velocity=100, offsets=[0.0, 0.1, 0.2])
    # First degraded window: only one in the streak, no alert yet.
    _snare_window(tracker, 5.0, velocity=70, offsets=[0.0, 0.05, 0.35])
    tracker.add_event(_fatigue_hit(10.0, "tom1", 90))
    assert tracker.alerts == ()

    # A 20s rest (whole idle windows) resets the streak.
    _snare_window(tracker, 30.0, velocity=70, offsets=[0.0, 0.05, 0.35])
    tracker.add_event(_fatigue_hit(35.0, "tom1", 90))
    assert tracker.alerts == ()  # reset prevented a premature alert

    # The next degraded window re-forms a streak of two; the alert fires when
    # the second window closes but is stamped with the onset of the streak,
    # i.e. the start of the first degraded window after the reset (30s).
    _snare_window(tracker, 35.0, velocity=70, offsets=[0.0, 0.05, 0.35])
    tracker.add_event(_fatigue_hit(40.0, "tom1", 90))
    assert len(tracker.alerts) == 1
    assert tracker.alerts[0].timestamp_s == pytest.approx(30.0)
    assert tracker.fatigue_onset_s == pytest.approx(30.0)


def test_fatigue_multiple_alerts_keep_first_onset():
    tracker = FatigueTracker(
        window_s=5.0,
        baseline_windows=1,
        vel_drop_threshold_pct=15.0,
        jitter_increase_threshold_pct=25.0,
        consecutive_windows=1,
        idle_gap_s=5.0,
        min_hits_per_window=2,
    )
    _snare_window(tracker, 0.0, velocity=100, offsets=[0.0, 0.1, 0.2])
    _snare_window(tracker, 5.0, velocity=70, offsets=[0.0, 0.05, 0.35])
    tracker.add_event(_fatigue_hit(10.0, "tom1", 90))
    assert len(tracker.alerts) == 1
    assert tracker.alerts[0].timestamp_s == pytest.approx(5.0)

    _snare_window(tracker, 10.0, velocity=100, offsets=[0.0, 0.1, 0.2])
    tracker.add_event(_fatigue_hit(15.0, "tom1", 90))
    _snare_window(tracker, 15.0, velocity=70, offsets=[0.0, 0.05, 0.35])
    tracker.add_event(_fatigue_hit(20.0, "tom1", 90))

    assert len(tracker.alerts) == 2
    assert [alert.timestamp_s for alert in tracker.alerts] == pytest.approx(
        [5.0, 15.0]
    )
    assert tracker.fatigue_onset_s == pytest.approx(5.0)


# ===========================================================================
# 4. Adaptive drill engine stress & progression
# ===========================================================================
def _run_perfect_cycle(engine: DrillEngine, cursor_ns: int):
    slots = engine.start_cycle(cursor_ns)
    for slot in slots:
        step = slot.step
        engine.ingest(
            _hit(
                slot.expected_ns,
                group=step.target_group,
                pad=step.target_pad,
                velocity=step.cue_velocity,
                note=step.midi_note,
            )
        )
    response_end = engine._response_end_ns
    engine.advance_phase(response_end)
    results, progression = engine.evaluate_response()
    return results, progression, response_end


def _good_bar(index: int = 0) -> DrillBarResult:
    return DrillBarResult(
        bar_index=index,
        pattern_name="single_stroke",
        bpm=100.0,
        level=1,
        expected_count=16,
        matched_count=16,
        tight_count=16,
        good_count=0,
        miss_count=0,
        extra_count=0,
        accuracy_pct=100.0,
        mean_offset_ms=0.0,
        jitter_ms=0.0,
        rmse_ms=0.0,
        hand_balance_ratio=None,
        left_offset_ms=None,
        right_offset_ms=None,
    )


def _bad_bar(index: int = 0) -> DrillBarResult:
    return DrillBarResult(
        bar_index=index,
        pattern_name="single_stroke",
        bpm=100.0,
        level=1,
        expected_count=16,
        matched_count=0,
        tight_count=0,
        good_count=0,
        miss_count=16,
        extra_count=0,
        accuracy_pct=0.0,
        mean_offset_ms=0.0,
        jitter_ms=0.0,
        rmse_ms=0.0,
        hand_balance_ratio=None,
        left_offset_ms=None,
        right_offset_ms=None,
    )


def test_adaptive_progression_climbs_to_both_caps(profile):
    config = DrillConfig(
        pattern_name="single_stroke",
        bpm=40.0,
        min_bpm=40.0,
        max_bpm=60.0,
        bars=1,
        level=1,
        max_level=3,
        adaptive=True,
        promote_bars=1,
        bpm_step=5.0,
        seed=3,
    )
    engine = DrillEngine(profile, config=config)
    cursor = 0
    for _ in range(14):
        _, _, cursor = _run_perfect_cycle(engine, cursor)

    assert engine.bpm == pytest.approx(60.0)
    assert engine.bpm_peak == pytest.approx(60.0)
    assert engine.level == 3
    assert all(40.0 <= bar.bpm <= 60.0 for bar in engine.bar_results)
    assert all(1 <= bar.level <= 3 for bar in engine.bar_results)


def test_adaptive_level_cap_never_exceeded_at_max_tempo(profile):
    config = DrillConfig(
        pattern_name="single_stroke",
        bpm=80.0,
        min_bpm=40.0,
        max_bpm=80.0,
        bars=1,
        level=1,
        max_level=2,
        adaptive=True,
        promote_bars=1,
        seed=4,
    )
    engine = DrillEngine(profile, config=config)
    cursor = 0
    for _ in range(8):
        _, _, cursor = _run_perfect_cycle(engine, cursor)

    assert engine.bpm == pytest.approx(80.0)
    assert engine.level == 2
    assert engine.bpm_peak == pytest.approx(80.0)


def test_adaptive_demotion_stops_at_min_bpm(profile):
    config = DrillConfig(
        pattern_name="single_stroke",
        bpm=60.0,
        min_bpm=40.0,
        max_bpm=80.0,
        bars=1,
        adaptive=True,
        promote_bars=99,
        demote_bars=1,
        bpm_step=5.0,
        seed=5,
    )
    engine = DrillEngine(profile, config=config)
    cursor = 0
    new_bpms: list[float] = []
    for _ in range(8):
        engine.start_cycle(cursor)
        cursor = engine._response_end_ns
        engine.advance_phase(cursor)
        _, progression = engine.evaluate_response(hits=[])
        if progression is not None:
            new_bpms.append(progression.new_bpm)

    assert engine.bpm == pytest.approx(40.0)
    assert new_bpms == pytest.approx([55.0, 50.0, 45.0, 40.0])
    assert all(value >= 40.0 for value in new_bpms)


def test_adaptive_alternating_good_and_bad_never_promotes_early(profile):
    config = DrillConfig(
        pattern_name="single_stroke",
        bpm=100.0,
        min_bpm=40.0,
        max_bpm=240.0,
        bars=1,
        adaptive=True,
        promote_bars=2,
        demote_bars=5,
        seed=6,
    )
    engine = DrillEngine(profile, config=config)

    assert engine._record_streak(_good_bar()) is None
    assert engine.streak_good_bars == 1
    assert engine._record_streak(_bad_bar()) is None
    assert engine.streak_good_bars == 0
    assert engine._record_streak(_good_bar()) is None
    assert engine.streak_good_bars == 1
    assert engine.bpm == pytest.approx(100.0)
    assert engine.level == 1

    promoted = engine._record_streak(_good_bar())
    assert promoted is not None
    assert engine.bpm == pytest.approx(105.0)


def test_adjust_bpm_clamps_both_directions(profile):
    engine = DrillEngine(
        profile,
        config=DrillConfig(bpm=100.0, min_bpm=60.0, max_bpm=140.0),
    )
    assert engine.adjust_bpm(+1000.0) == pytest.approx(140.0)
    assert engine.bpm_peak == pytest.approx(140.0)
    engine.adjust_bpm(-50.0)
    assert engine.bpm == pytest.approx(90.0)
    assert engine.adjust_bpm(-1000.0) == pytest.approx(60.0)
    assert engine.bpm_peak == pytest.approx(140.0)


def test_paused_drill_ignores_phase_progression(profile):
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=120.0, bars=1),
    )
    engine.start_cycle(0)
    call_start = engine._call_start_ns
    assert engine.phase == DrillPhase.COUNT_IN

    assert engine.toggle_pause() is True
    assert engine.phase == DrillPhase.PAUSED
    # Even far past every boundary, a paused engine stays paused.
    assert engine.advance_phase(call_start + 60_000_000_000) == DrillPhase.PAUSED
    assert engine.phase == DrillPhase.PAUSED

    assert engine.toggle_pause() is False
    assert engine.phase == DrillPhase.COUNT_IN
    assert engine.advance_phase(call_start) == DrillPhase.CALL


# ===========================================================================
# 5. Textual TUI robustness (compact + large terminals)
# ===========================================================================
def _monitor_app(profile, tmp_path, session_id: str, *, bpm: float = 200.0):
    engine = MonitorEngine(profile, session_id=session_id, record_raw=True)
    source = MockMidiSource(
        profile,
        MockDrummerConfig(bpm=bpm, jitter_ms=0.0, realtime=False, seed=2),
    )
    store = SessionStore(tmp_path / f"{session_id}.db")
    app = MonitorApp(engine, source, store=store, refresh_hz=2.0)
    return engine, store, app


@pytest.mark.parametrize("size", [(80, 24), (140, 40)])
async def test_monitor_app_renders_at_both_terminal_sizes(profile, tmp_path, size):
    engine, store, app = _monitor_app(
        profile, tmp_path, f"tui-monitor-{size[0]}"
    )
    try:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            app._tick()
            assert app.last_snapshot is not None
            assert engine.total_hits > 0
            await pilot.press("space")
            await pilot.pause()
            assert app.paused is True
            await pilot.press("space")
            await pilot.pause()
            assert app.paused is False
            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.mode == "monitor"
        assert app.final_pad_stats
        assert len(store.list_sessions()) == 1
    finally:
        store.close()


@pytest.mark.parametrize("size", [(80, 24), (140, 40)])
async def test_drill_app_renders_and_handles_rapid_keys(profile, tmp_path, size):
    session_id = f"tui-drill-{size[0]}"
    config = DrillConfig(
        pattern_name="single_stroke", bpm=120.0, bars=1, seed=7
    )
    engine = DrillEngine(profile, config=config, session_id=session_id)
    store = SessionStore(tmp_path / f"{session_id}.db")
    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=120.0, jitter_ms=0.0, realtime=False, seed=7
        ),
        refresh_hz=1.0,
    )
    try:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            assert engine.cycle_index == 1
            for key in ("space", "plus", "plus", "minus", "m", "space", "q"):
                await pilot.press(key)
                await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.mode == "drill"
        assert len(store.list_sessions()) == 1
    finally:
        store.close()


async def test_monitor_double_finalize_is_idempotent(profile, tmp_path):
    engine, store, app = _monitor_app(profile, tmp_path, "tui-double-mon")
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app._tick()
            await pilot.press("q")
            await pilot.pause()
        assert app.final_summary is not None
        app._finalize()
        app._finalize()
        assert len(store.list_sessions()) == 1
        record = store.get_session("tui-double-mon")
        assert record is not None
        assert record["summary"].total_hits > 0
    finally:
        store.close()


async def test_drill_double_finalize_is_idempotent(profile, tmp_path):
    engine = DrillEngine(
        profile,
        config=DrillConfig(pattern_name="single_stroke", bpm=120.0, bars=1),
        session_id="tui-double-drill",
    )
    store = SessionStore(tmp_path / "double-drill.db")
    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=120.0, jitter_ms=0.0, realtime=False, seed=8
        ),
        refresh_hz=1.0,
    )
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
        assert app.final_summary is not None
        app._finalize()
        app._finalize()
        assert len(store.list_sessions()) == 1
    finally:
        store.close()


async def test_drill_app_live_mock_cycle_completes_and_scores(profile, tmp_path):
    engine = DrillEngine(
        profile,
        config=DrillConfig(
            pattern_name="single_stroke", bpm=240.0, bars=1, seed=9
        ),
        session_id="tui-live-cycle",
    )
    store = SessionStore(tmp_path / "live-cycle.db")
    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=240.0, jitter_ms=0.0, realtime=False, seed=9
        ),
        refresh_hz=1.0,
    )
    try:
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            assert engine.cycle_index == 1
            schedule = app._schedule
            assert schedule is not None

            # Drive app time to the end of the response window: the tick must
            # inject the queued mock performance, evaluate the bars and start
            # the next cycle without raising.
            app._tick(now_ns=schedule.response_end_ns + 1)

            assert engine.cycle_index == 2
            assert len(engine.bar_results) == 1
            last_bar = engine.last_bar_result
            assert last_bar is not None
            assert last_bar.matched_count > 0
            assert last_bar.expected_count > 0
            assert app.last_snapshot is not None
            assert app.last_snapshot.bar_results

            app._tick()  # a second tick in the new cycle must also be safe
            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert len(store.list_sessions()) == 1
    finally:
        store.close()


# ===========================================================================
# 6. CLI validation & adversarial inputs
# ===========================================================================
@pytest.mark.parametrize("bpm", ["0", "-10", "-0.5", "nan", "inf"])
def test_cli_drill_rejects_bad_bpm_cleanly(isolated_env, bpm):
    result = _invoke(
        "drill", "--mock", "--no-tui", "--cycles", "1", "--bpm", bpm
    )
    assert result.exit_code != 0
    assert "bpm must be a positive number" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("duration", ["-1", "-0.001", "nan", "inf"])
def test_cli_probe_rejects_bad_duration_cleanly(isolated_env, duration):
    result = _invoke("probe", "--mock", "--duration", duration)
    assert result.exit_code != 0
    assert "--duration must be a non-negative number" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("duration", ["-1", "nan"])
def test_cli_monitor_rejects_bad_duration_cleanly(isolated_env, duration):
    result = _invoke(
        "monitor", "--mock", "--no-tui", "--duration", duration
    )
    assert result.exit_code != 0
    assert "--duration must be a non-negative number" in result.output
    assert "Traceback" not in result.output


def test_cli_missing_profile_is_a_clean_error(isolated_env):
    for command in (
        ["probe", "--mock", "--profile", "does_not_exist", "--count", "1"],
        ["drill", "--mock", "--no-tui", "--profile", "does_not_exist"],
        ["devices", "--profile", "does_not_exist"],
    ):
        result = _invoke(*command)
        assert result.exit_code != 0, command
        assert "not found" in result.output
        assert "Traceback" not in result.output


def test_cli_corrupted_yaml_profile_is_a_clean_error(isolated_env):
    _, config = isolated_env
    profiles_dir = config / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "broken.yaml").write_text(
        "name: broken\nnotes: [unterminated\n  - : :\n", encoding="utf-8"
    )
    result = _invoke(
        "probe", "--mock", "--profile", "broken", "--count", "1"
    )
    assert result.exit_code != 0
    assert "profile" in result.output.lower()
    assert "Traceback" not in result.output


def test_cli_invalid_pattern_is_a_clean_error(isolated_env):
    result = _invoke(
        "drill", "--mock", "--no-tui", "--pattern", "not_a_pattern"
    )
    assert result.exit_code != 0
    assert "unknown pattern" in result.output
    assert "single_stroke" in result.output
    assert "Traceback" not in result.output


def test_cli_invalid_stats_window_and_mode_are_clean(isolated_env):
    bad_window = _invoke("stats", "--last", "soon")
    assert bad_window.exit_code != 0
    assert "invalid duration spec" in bad_window.output

    bad_mode = _invoke("stats", "--last", "7d", "--mode", "freeplay")
    assert bad_mode.exit_code != 0
    assert "invalid mode" in bad_mode.output

    zero_window = _invoke("stats", "--last", "0d")
    assert zero_window.exit_code != 0
    assert "duration must be positive" in zero_window.output


def test_cli_export_validation_errors_are_clean(isolated_env):
    missing = _invoke("export", "missing-session", "--format", "json")
    assert missing.exit_code != 0
    assert "session not found" in missing.output

    bad_format = _invoke("export", "whatever", "--format", "yaml")
    assert bad_format.exit_code != 0
    assert "unsupported export format" in bad_format.output

    missing_out = _invoke("export", "whatever", "--format", "jsonl")
    assert missing_out.exit_code != 0
    assert "requires --out" in missing_out.output


def test_cli_export_unwritable_path_is_a_clean_error(isolated_env):
    _seed_session(get_db_path(), "export-bad", total_hits=1)
    blocker = get_db_path().parent / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    result = _invoke(
        "export",
        "export-bad",
        "--format",
        "json",
        "--out",
        str(blocker / "session.json"),
    )
    assert result.exit_code != 0
    assert "cannot write export file" in result.output
    assert "Traceback" not in result.output


def test_cli_stats_with_directory_database_is_a_clean_error(isolated_env, tmp_path):
    result = _invoke("stats", "--last", "7d", "--db", str(tmp_path))
    assert result.exit_code != 0
    assert "cannot open session database" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["drill", "--mock", "--no-tui", "--bars", "0"],
        ["drill", "--mock", "--no-tui", "--cycles", "0"],
        ["drill", "--mock", "--no-tui", "--level", "0"],
        ["probe", "--mock", "--count", "-1"],
    ],
)
def test_cli_rejects_non_positive_integer_options(isolated_env, args):
    result = _invoke(*args)
    assert result.exit_code != 0
    assert "Traceback" not in result.output


