"""Tests for the Textual dashboards (:mod:`drum_bench.ui.tui`) and the CLI.

The TUI tests use Textual's headless *pilot* so key bindings, widget updates and
the shutdown/finalize path are exercised for real.  The CLI tests drive the
Typer app through ``CliRunner`` against throwaway SQLite databases.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from drum_bench.cli import app as cli_app
from drum_bench.db import SessionStore
from drum_bench.engine import DrillConfig, DrillEngine, MonitorEngine
from drum_bench.midi import MockDrummerConfig, MockMidiSource
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    HitEvent,
    PadStats,
    PedalEvent,
    SessionSummary,
)
from drum_bench.profiles import load_profile
from drum_bench.ui.tui import DrillApp, MonitorApp

runner = CliRunner()

PROBE_TAGS = ("HIT", "PEDAL", "CHOKE")


@pytest.fixture(scope="module")
def profile():
    return load_profile("roland_default")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _seed_session(db_path, session_id: str = "seed-session") -> str:
    """Persist one fully-populated drill session for stats/export tests."""

    now = datetime.now(timezone.utc)
    summary = SessionSummary(
        session_id=session_id,
        mode="drill",
        profile="roland_default",
        started_at=(now - timedelta(minutes=5)).isoformat(),
        ended_at=now.isoformat(),
        duration_s=120.0,
        total_hits=42,
        bpm_start=100.0,
        bpm_peak=120.0,
        mean_jitter_ms=8.0,
        ghost_ratio=0.2,
        hand_balance=0.95,
    )
    pads = [
        PadStats(
            pad="snare_head",
            group="snare",
            hit_count=42,
            vel_min=20,
            vel_avg=80.0,
            vel_p10=40.0,
            vel_p90=110.0,
            vel_max=120,
            histogram=(1, 2, 3, 4, 5),
        )
    ]
    bars = [
        DrillBarResult(
            bar_index=0,
            pattern_name="paradiddle",
            bpm=100.0,
            level=1,
            expected_count=16,
            matched_count=15,
            tight_count=10,
            good_count=4,
            miss_count=1,
            extra_count=0,
            accuracy_pct=93.75,
            mean_offset_ms=2.5,
            jitter_ms=6.0,
            rmse_ms=6.5,
            hand_balance_ratio=0.9,
            left_offset_ms=3.0,
            right_offset_ms=2.0,
        )
    ]
    raw_events = [
        HitEvent(
            timestamp_ns=1_000_000_000,
            session_time_s=1.0,
            note=38,
            velocity=100,
            pad="snare_head",
            group="snare",
            zone="head",
        ),
        PedalEvent(
            timestamp_ns=1_500_000_000,
            session_time_s=1.5,
            control=4,
            value=64,
        ),
        ChokeEvent(
            timestamp_ns=1_750_000_000,
            session_time_s=1.75,
            note=49,
            pad="crash1_bow",
            pressure=64,
        ),
    ]

    store = SessionStore(db_path)
    try:
        store.save_session(
            summary,
            pad_stats=pads,
            drill_bars=bars,
            raw_events=raw_events,
        )
    finally:
        store.close()
    return session_id


# ---------------------------------------------------------------------------
# Textual TUI: MonitorApp
# ---------------------------------------------------------------------------
async def test_monitor_app_mounts_ingests_pauses_and_saves(profile, tmp_path):
    engine = MonitorEngine(profile, session_id="tui-monitor-session")
    source = MockMidiSource(
        profile,
        MockDrummerConfig(bpm=180.0, jitter_ms=0.0, realtime=False, seed=5),
    )
    store = SessionStore(tmp_path / "monitor.db")

    app = MonitorApp(engine, source, store=store, refresh_hz=30.0)
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            app._tick()

            assert app.last_snapshot is not None
            assert engine.total_hits > 0
            assert app.paused is False

            await pilot.press("space")
            await pilot.pause()
            assert app.paused is True

            # While paused, ticks must not drain the source.
            frozen = engine.total_hits
            app._tick()
            assert engine.total_hits == frozen

            await pilot.press("space")
            await pilot.pause()
            assert app.paused is False

            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.session_id == "tui-monitor-session"
        assert app.final_summary.mode == "monitor"
        assert app.final_pad_stats

        record = store.get_session("tui-monitor-session")
        assert record is not None
        assert record["summary"].mode == "monitor"
        assert record["summary"].total_hits >= 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Textual TUI: DrillApp
# ---------------------------------------------------------------------------
async def test_drill_app_mounts_controls_and_saves(profile, tmp_path):
    config = DrillConfig(pattern_name="paradiddle", bpm=100.0, bars=1, seed=7)
    engine = DrillEngine(profile, config=config, session_id="tui-drill-session")
    store = SessionStore(tmp_path / "drill.db")

    app = DrillApp(
        engine,
        store=store,
        mock_mode=True,
        mock_config=MockDrummerConfig(
            bpm=100.0, jitter_ms=0.0, realtime=False, seed=3
        ),
        refresh_hz=30.0,
    )
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            assert engine.cycle_index == 1
            assert app.last_snapshot is not None
            assert app._schedule is not None

            # The sticking strip playhead is live during the call/response grid.
            engine.advance_phase(app._schedule.call_start_ns)
            app._refresh_view()
            active_slot = app._active_slot(app.last_snapshot)
            assert active_slot is not None
            assert 0 <= active_slot < 16  # 1 bar x 16 subdivisions

            await pilot.press("plus")
            await pilot.pause()
            assert engine.bpm == pytest.approx(105.0)

            await pilot.press("=")
            await pilot.pause()
            assert engine.bpm == pytest.approx(110.0)

            await pilot.press("minus")
            await pilot.pause()
            assert engine.bpm == pytest.approx(105.0)

            await pilot.press("m")
            await pilot.pause()
            assert engine.click_muted is True

            await pilot.press("m")
            await pilot.pause()
            assert engine.click_muted is False

            await pilot.press("space")
            await pilot.pause()
            assert engine.paused is True

            await pilot.press("space")
            await pilot.pause()
            assert engine.paused is False

            await pilot.press("q")
            await pilot.pause()

        assert app.final_summary is not None
        assert app.final_summary.session_id == "tui-drill-session"
        assert app.final_summary.mode == "drill"

        record = store.get_session("tui-drill-session")
        assert record is not None
        assert record["summary"].mode == "drill"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# CLI: inspection commands
# ---------------------------------------------------------------------------
def test_cli_version() -> None:
    result = runner.invoke(cli_app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_help_lists_every_command() -> None:
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "version",
        "profiles",
        "devices",
        "probe",
        "calibrate",
        "monitor",
        "drill",
        "ladder",
        "chart",
        "report",
        "dynamics",
        "bests",
        "stats",
        "export",
        "profile",
    ):
        assert command in result.output


def test_cli_profiles() -> None:
    result = runner.invoke(cli_app, ["profiles"])
    assert result.exit_code == 0
    assert "roland_default" in result.output
    assert "yamaha_dtx" in result.output


def test_cli_devices() -> None:
    result = runner.invoke(cli_app, ["devices"])
    assert result.exit_code == 0
    assert "MIDI Devices" in result.output


def test_cli_probe_mock_counts_events() -> None:
    result = runner.invoke(cli_app, ["probe", "--mock", "--count", "5"])
    assert result.exit_code == 0
    seen = sum(result.output.count(tag) for tag in PROBE_TAGS)
    assert seen >= 5


# ---------------------------------------------------------------------------
# CLI: monitor
# ---------------------------------------------------------------------------
def test_cli_monitor_headless_persists_session(tmp_path) -> None:
    db = tmp_path / "monitor.db"
    result = runner.invoke(
        cli_app,
        [
            "monitor",
            "--mock",
            "--no-tui",
            "--duration",
            "0.3",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Session Recap" in result.output

    store = SessionStore(db)
    try:
        sessions = store.list_sessions()
    finally:
        store.close()
    assert len(sessions) == 1
    assert sessions[0].mode == "monitor"


# ---------------------------------------------------------------------------
# CLI: drill
# ---------------------------------------------------------------------------
def test_cli_drill_headless_persists_session(tmp_path) -> None:
    db = tmp_path / "drill.db"
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--cycles",
            "2",
            "--pattern",
            "paradiddle",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Bar Results" in result.output
    assert "Session Recap" in result.output

    store = SessionStore(db)
    try:
        sessions = store.list_sessions()
        record = store.get_session(sessions[0].session_id)
    finally:
        store.close()
    assert len(sessions) == 1
    assert sessions[0].mode == "drill"
    assert record is not None
    assert len(record["drill_bars"]) == 8  # 4 bars x 2 cycles


def test_cli_drill_rejects_unknown_pattern(tmp_path) -> None:
    db = tmp_path / "drill.db"
    result = runner.invoke(
        cli_app,
        [
            "drill",
            "--mock",
            "--no-tui",
            "--pattern",
            "not_a_pattern",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code != 0
    assert "unknown pattern" in result.output
    assert "paradiddle" in result.output


# ---------------------------------------------------------------------------
# CLI: stats
# ---------------------------------------------------------------------------
def test_cli_stats_reports_seeded_session(tmp_path) -> None:
    db = tmp_path / "stats.db"
    _seed_session(db)
    result = runner.invoke(cli_app, ["stats", "--last", "7d", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "Practice Stats" in result.output
    assert "Recent Sessions" in result.output


def test_cli_stats_empty_database(tmp_path) -> None:
    db = tmp_path / "empty.db"
    result = runner.invoke(cli_app, ["stats", "--last", "7d", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "no sessions recorded" in result.output.lower()


def test_cli_stats_rejects_bad_window(tmp_path) -> None:
    db = tmp_path / "stats.db"
    _seed_session(db)
    result = runner.invoke(cli_app, ["stats", "--last", "soon", "--db", str(db)])
    assert result.exit_code != 0
    assert "invalid duration spec" in result.output


# ---------------------------------------------------------------------------
# CLI: export
# ---------------------------------------------------------------------------
def test_cli_export_json_to_stdout(tmp_path) -> None:
    db = tmp_path / "export.db"
    session_id = _seed_session(db)

    result = runner.invoke(
        cli_app, ["export", session_id, "--format", "json", "--db", str(db)]
    )
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert payload["summary"]["session_id"] == session_id
    assert payload["summary"]["mode"] == "drill"
    assert payload["pad_stats"][0]["pad"] == "snare_head"
    assert payload["drill_bars"][0]["pattern_name"] == "paradiddle"
    assert len(payload["raw_events"]) == 3


def test_cli_export_json_to_file_without_raw(tmp_path) -> None:
    db = tmp_path / "export.db"
    session_id = _seed_session(db)
    out = tmp_path / "session.json"

    result = runner.invoke(
        cli_app,
        [
            "export",
            session_id,
            "--format",
            "json",
            "--out",
            str(out),
            "--no-raw",
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "raw_events" not in payload
    assert payload["summary"]["session_id"] == session_id


def test_cli_export_jsonl(tmp_path) -> None:
    db = tmp_path / "export.db"
    session_id = _seed_session(db)
    out = tmp_path / "session.jsonl"

    result = runner.invoke(
        cli_app,
        [
            "export",
            session_id,
            "--format",
            "jsonl",
            "--out",
            str(out),
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()

    lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["event_type"] == "hit"
    assert first["pad"] == "snare_head"


def test_cli_export_unknown_session(tmp_path) -> None:
    db = tmp_path / "export.db"
    _seed_session(db)
    result = runner.invoke(
        cli_app, ["export", "missing-session", "--format", "json", "--db", str(db)]
    )
    assert result.exit_code != 0
    assert "session not found" in result.output


def test_cli_export_jsonl_requires_out(tmp_path) -> None:
    db = tmp_path / "export.db"
    session_id = _seed_session(db)
    result = runner.invoke(
        cli_app, ["export", session_id, "--format", "jsonl", "--db", str(db)]
    )
    assert result.exit_code != 0
    assert "requires --out" in result.output
