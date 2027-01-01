"""Tests for SQLite persistence, history queries and session exports."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from drum_bench.db import SessionStore, parse_duration_window
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    HitEvent,
    PadStats,
    PedalEvent,
    SessionSummary,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def make_summary(
    session_id: str = "session-1",
    *,
    mode: str = "monitor",
    profile: str = "roland_default",
    started_at: datetime | None = None,
    duration_s: float = 600.0,
    total_hits: int = 500,
    bpm_start: float | None = 90.0,
    bpm_peak: float | None = 120.0,
    mean_jitter_ms: float | None = 12.5,
    ghost_ratio: float | None = 0.12,
    hand_balance: float | None = 0.55,
    fatigue_onset_s: float | None = 420.0,
    notes: str = "test session",
) -> SessionSummary:
    started = started_at or datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    ended = started + timedelta(seconds=duration_s)
    return SessionSummary(
        session_id=session_id,
        mode=mode,
        profile=profile,
        started_at=iso(started),
        ended_at=iso(ended),
        duration_s=duration_s,
        total_hits=total_hits,
        bpm_start=bpm_start,
        bpm_peak=bpm_peak,
        mean_jitter_ms=mean_jitter_ms,
        ghost_ratio=ghost_ratio,
        hand_balance=hand_balance,
        fatigue_onset_s=fatigue_onset_s,
        notes=notes,
    )


def make_pad_stats(
    pad: str = "snare_head",
    *,
    group: str = "snare",
    hit_count: int = 120,
    histogram: tuple[int, ...] = (1, 2, 3, 4),
) -> PadStats:
    return PadStats(
        pad=pad,
        group=group,
        hit_count=hit_count,
        vel_min=10,
        vel_avg=88.25,
        vel_p10=40.0,
        vel_p90=115.5,
        vel_max=127,
        histogram=histogram,
    )


def make_drill_bar(
    bar_index: int = 0,
    *,
    pattern_name: str = "single_stroke_16",
    hand_balance_ratio: float | None = 0.47,
) -> DrillBarResult:
    return DrillBarResult(
        bar_index=bar_index,
        pattern_name=pattern_name,
        bpm=96.0,
        level=2,
        expected_count=16,
        matched_count=15,
        tight_count=9,
        good_count=6,
        miss_count=1,
        extra_count=1,
        accuracy_pct=93.75,
        mean_offset_ms=-2.5,
        jitter_ms=8.75,
        rmse_ms=11.25,
        hand_balance_ratio=hand_balance_ratio,
        left_offset_ms=-1.5,
        right_offset_ms=3.0,
    )


def make_raw_events() -> list[HitEvent | PedalEvent | ChokeEvent]:
    return [
        HitEvent(
            timestamp_ns=1_000_000_000,
            session_time_s=1.0,
            note=38,
            velocity=104,
            pad="snare_head",
            group="snare",
            zone="head",
            hihat_cc4=None,
            position_cc=64,
        ),
        PedalEvent(
            timestamp_ns=1_500_000_000,
            session_time_s=1.5,
            control=4,
            value=72,
        ),
        ChokeEvent(
            timestamp_ns=2_000_000_000,
            session_time_s=2.0,
            note=49,
            pad="crash",
            pressure=55,
        ),
    ]


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    session_store = SessionStore(tmp_path / "sessions.db")
    try:
        yield session_store
    finally:
        session_store.close()


# ---------------------------------------------------------------------------
# Duration parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("7d", timedelta(days=7)),
        ("30d", timedelta(days=30)),
        ("24h", timedelta(hours=24)),
        ("2w", timedelta(weeks=2)),
        ("90m", timedelta(minutes=90)),
        (" 12H ", timedelta(hours=12)),
    ],
)
def test_parse_duration_window_valid(spec: str, expected: timedelta) -> None:
    assert parse_duration_window(spec) == expected


@pytest.mark.parametrize(
    "spec", ["", "7", "7x", "day", "7 days", "-7d", "0d", "1.5y", "++7d"]
)
def test_parse_duration_window_invalid(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_duration_window(spec)


# ---------------------------------------------------------------------------
# Connection and schema
# ---------------------------------------------------------------------------
def test_pragmas_and_wal_mode(store: SessionStore) -> None:
    conn = store.connection

    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL


def test_schema_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "idempotent.db"

    first = SessionStore(db_path)
    first.close()

    second = SessionStore(db_path)
    try:
        second._apply_schema()  # running the schema again must not fail
        conn = second.connection

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"schema_meta", "sessions", "pad_stats", "drill_bars", "raw_events"} <= tables

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert {
            "idx_sessions_started_at",
            "idx_pad_stats_session_id",
            "idx_drill_bars_session_id",
            "idx_raw_events_session_id",
        } <= indexes

        version_rows = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchall()
        assert len(version_rows) == 1
        assert version_rows[0][0] == "1"
    finally:
        second.close()


def test_default_db_path_uses_xdg_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DRUM_BENCH_DATA_DIR", str(data_dir))

    store = SessionStore()
    try:
        assert store.db_path == data_dir / "sessions.db"
        assert store.db_path.exists()
    finally:
        store.close()


def test_context_manager_closes_store(tmp_path: Path) -> None:
    with SessionStore(tmp_path / "ctx.db") as store:
        store.save_session(make_summary("ctx"))

    with pytest.raises(RuntimeError):
        store.list_sessions()


def test_invalid_mode_is_rejected_by_schema(store: SessionStore) -> None:
    summary = make_summary("bogus", mode="bogus")

    with pytest.raises(sqlite3.IntegrityError):
        store.save_session(summary)

    assert store.list_sessions() == []


# ---------------------------------------------------------------------------
# Save / load round trips
# ---------------------------------------------------------------------------
def test_monitor_session_round_trip(store: SessionStore) -> None:
    summary = make_summary("monitor-1")
    pad_stats = [
        make_pad_stats("kick", group="kick", hit_count=200),
        make_pad_stats("snare_head", group="snare", hit_count=150),
    ]
    raw_events = make_raw_events()

    assert (
        store.save_session(summary, pad_stats=pad_stats, raw_events=raw_events)
        == "monitor-1"
    )

    record = store.get_session("monitor-1")
    assert record is not None
    assert record["summary"] == summary
    assert record["pad_stats"] == pad_stats
    assert record["drill_bars"] == []
    assert record["raw_event_count"] == len(raw_events)


def test_drill_session_round_trip(store: SessionStore) -> None:
    summary = make_summary(
        "drill-1",
        mode="drill",
        bpm_start=None,
        bpm_peak=None,
        mean_jitter_ms=None,
        ghost_ratio=None,
        hand_balance=None,
        fatigue_onset_s=None,
        notes="",
    )
    pad_stats = [make_pad_stats("snare_head", hit_count=64)]
    drill_bars = [make_drill_bar(0), make_drill_bar(1, hand_balance_ratio=None)]
    raw_events = make_raw_events()[:1]

    store.save_session(
        summary,
        pad_stats=pad_stats,
        drill_bars=drill_bars,
        raw_events=raw_events,
    )

    record = store.get_session("drill-1")
    assert record is not None
    assert record["summary"] == summary
    assert record["pad_stats"] == pad_stats
    assert record["drill_bars"] == drill_bars
    assert record["drill_bars"][1].hand_balance_ratio is None
    assert record["raw_event_count"] == 1


def test_get_session_missing_returns_none(store: SessionStore) -> None:
    assert store.get_session("does-not-exist") is None


def test_duplicate_session_is_atomic(store: SessionStore) -> None:
    summary = make_summary("duplicate")
    store.save_session(summary, pad_stats=[make_pad_stats("kick")])

    with pytest.raises(sqlite3.IntegrityError):
        store.save_session(
            summary,
            pad_stats=[make_pad_stats("snare_head")],
            drill_bars=[make_drill_bar()],
        )

    record = store.get_session("duplicate")
    assert record is not None
    assert len(record["pad_stats"]) == 1
    assert record["pad_stats"][0].pad == "kick"
    assert record["drill_bars"] == []
    assert len(store.list_sessions()) == 1


def test_raw_events_are_persisted(store: SessionStore) -> None:
    summary = make_summary("raw")
    raw_events = make_raw_events()
    store.save_session(summary, raw_events=raw_events)

    rows = store.connection.execute(
        "SELECT event_type, session_time_s, note, velocity, control, value, pad "
        "FROM raw_events WHERE session_id = ? ORDER BY id",
        ("raw",),
    ).fetchall()

    assert [row["event_type"] for row in rows] == ["hit", "pedal", "choke"]
    assert [row["session_time_s"] for row in rows] == [1.0, 1.5, 2.0]
    assert rows[0]["note"] == 38
    assert rows[0]["velocity"] == 104
    assert rows[1]["control"] == 4
    assert rows[1]["value"] == 72
    assert rows[2]["value"] == 55  # choke pressure
    assert rows[2]["pad"] == "crash"


# ---------------------------------------------------------------------------
# Historical queries
# ---------------------------------------------------------------------------
def _seed_time_window(store: SessionStore) -> datetime:
    now = datetime.now(timezone.utc)
    store.save_session(
        make_summary("recent", started_at=now - timedelta(hours=3), duration_s=600)
    )
    store.save_session(
        make_summary("yesterday", started_at=now - timedelta(days=1))
    )
    store.save_session(
        make_summary("old", started_at=now - timedelta(days=10))
    )
    return now


def test_list_sessions_newest_first(store: SessionStore) -> None:
    _seed_time_window(store)

    sessions = store.list_sessions()

    assert [session.session_id for session in sessions] == [
        "recent",
        "yesterday",
        "old",
    ]


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        ("7d", ["recent", "yesterday"]),
        ("24h", ["recent"]),
        ("2w", ["recent", "yesterday", "old"]),
        ("90m", []),
    ],
)
def test_list_sessions_last_window(
    store: SessionStore, last: str, expected: list[str]
) -> None:
    _seed_time_window(store)

    sessions = store.list_sessions(last=last)

    assert [session.session_id for session in sessions] == expected


def test_list_sessions_since(store: SessionStore) -> None:
    now = _seed_time_window(store)

    sessions = store.list_sessions(since=now - timedelta(days=2))

    assert [session.session_id for session in sessions] == ["recent", "yesterday"]


def test_list_sessions_invalid_last(store: SessionStore) -> None:
    with pytest.raises(ValueError):
        store.list_sessions(last="seven days")


def test_list_sessions_limit(store: SessionStore) -> None:
    _seed_time_window(store)

    assert len(store.list_sessions(limit=2)) == 2
    assert store.list_sessions(limit=0) == []


def test_list_sessions_mode_filter(store: SessionStore) -> None:
    now = datetime.now(timezone.utc)
    store.save_session(
        make_summary("monitor-a", mode="monitor", started_at=now - timedelta(hours=1))
    )
    store.save_session(
        make_summary("drill-a", mode="drill", started_at=now - timedelta(hours=2))
    )
    store.save_session(
        make_summary("drill-b", mode="drill", started_at=now - timedelta(hours=3))
    )

    drill = store.list_sessions(mode="drill")
    monitor = store.list_sessions(mode="monitor")

    assert [session.session_id for session in drill] == ["drill-a", "drill-b"]
    assert [session.session_id for session in monitor] == ["monitor-a"]

    with pytest.raises(ValueError):
        store.list_sessions(mode="bogus")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _seed_aggregate(store: SessionStore) -> None:
    now = datetime.now(timezone.utc)

    store.save_session(
        make_summary(
            "s1",
            started_at=now - timedelta(days=3),
            duration_s=60.0,
            total_hits=100,
            bpm_peak=90.0,
            mean_jitter_ms=5.0,
            ghost_ratio=0.1,
            hand_balance=0.5,
        ),
        pad_stats=[
            make_pad_stats("kick", group="kick", hit_count=60),
            make_pad_stats("snare_head", group="snare", hit_count=40),
        ],
    )
    store.save_session(
        make_summary(
            "s2",
            started_at=now - timedelta(days=2),
            duration_s=120.0,
            total_hits=200,
            bpm_peak=100.0,
            mean_jitter_ms=7.0,
            ghost_ratio=0.2,
            hand_balance=0.6,
        ),
        pad_stats=[
            make_pad_stats("kick", group="kick", hit_count=100),
            make_pad_stats("snare_head", group="snare", hit_count=80),
            make_pad_stats("hihat_closed", group="hihat", hit_count=20),
        ],
    )
    store.save_session(
        make_summary(
            "s3",
            mode="drill",
            started_at=now - timedelta(days=1),
            duration_s=30.0,
            total_hits=50,
            bpm_peak=None,
            mean_jitter_ms=None,
            ghost_ratio=None,
            hand_balance=None,
        ),
        pad_stats=[make_pad_stats("snare_head", group="snare", hit_count=50)],
        drill_bars=[make_drill_bar()],
    )
    # Outside the default 7-day window.
    store.save_session(
        make_summary(
            "outside",
            started_at=now - timedelta(days=10),
            total_hits=999,
            bpm_peak=200.0,
            mean_jitter_ms=99.0,
        )
    )


def test_aggregate_stats_default_window(store: SessionStore) -> None:
    _seed_aggregate(store)

    stats = store.aggregate_stats()

    assert stats["session_count"] == 3
    assert stats["total_hits"] == 350
    assert stats["total_duration_s"] == pytest.approx(210.0)
    assert stats["peak_bpm"] == pytest.approx(100.0)
    assert stats["avg_jitter_ms"] == pytest.approx(6.0)
    assert stats["avg_ghost_ratio"] == pytest.approx(0.15)
    assert stats["avg_hand_balance"] == pytest.approx(0.55)
    assert stats["jitter_trend"] == pytest.approx([5.0, 7.0])
    assert stats["bpm_trend"] == pytest.approx([90.0, 100.0])
    assert [session.session_id for session in stats["sessions"]] == ["s3", "s2", "s1"]
    assert stats["top_pads"] == [
        ("snare_head", 170),
        ("kick", 160),
        ("hihat_closed", 20),
    ]


def test_aggregate_stats_mode_filter(store: SessionStore) -> None:
    _seed_aggregate(store)

    stats = store.aggregate_stats(mode="monitor")

    assert stats["session_count"] == 2
    assert stats["total_hits"] == 300
    assert stats["peak_bpm"] == pytest.approx(100.0)
    assert stats["jitter_trend"] == pytest.approx([5.0, 7.0])
    assert stats["top_pads"] == [
        ("kick", 160),
        ("snare_head", 120),
        ("hihat_closed", 20),
    ]
    assert all(session.mode == "monitor" for session in stats["sessions"])


def test_aggregate_stats_all_time_and_empty(store: SessionStore) -> None:
    empty = store.aggregate_stats()
    assert empty["session_count"] == 0
    assert empty["total_hits"] == 0
    assert empty["peak_bpm"] is None
    assert empty["avg_jitter_ms"] is None
    assert empty["jitter_trend"] == []
    assert empty["bpm_trend"] == []
    assert empty["sessions"] == []
    assert empty["top_pads"] == []

    _seed_aggregate(store)
    stats = store.aggregate_stats(last=None)

    assert stats["session_count"] == 4
    assert stats["total_hits"] == 1349
    assert stats["peak_bpm"] == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------
def test_delete_session_cascades(store: SessionStore) -> None:
    store.save_session(
        make_summary("doomed"),
        pad_stats=[make_pad_stats("kick"), make_pad_stats("snare_head")],
        drill_bars=[make_drill_bar(0), make_drill_bar(1)],
        raw_events=make_raw_events(),
    )

    assert store.delete_session("doomed") is True

    assert store.get_session("doomed") is None
    conn = store.connection
    for table in ("pad_stats", "drill_bars", "raw_events"):
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", ("doomed",)
        ).fetchone()[0]
        assert count == 0

    assert store.delete_session("doomed") is False


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------
def _seed_export_session(store: SessionStore) -> SessionSummary:
    summary = make_summary("export")
    store.save_session(
        summary,
        pad_stats=[make_pad_stats("kick")],
        drill_bars=[make_drill_bar()],
        raw_events=make_raw_events(),
    )
    return summary


def test_export_session_json(store: SessionStore) -> None:
    summary = _seed_export_session(store)

    text = store.export_session_json("export")
    payload = json.loads(text)

    assert set(payload) == {"summary", "pad_stats", "drill_bars", "raw_events"}
    assert payload["summary"] == asdict(summary)
    # Tuples become JSON arrays, so compare through a JSON round trip.
    expected_pads = json.loads(json.dumps([asdict(make_pad_stats("kick"))]))
    assert payload["pad_stats"] == expected_pads
    assert payload["drill_bars"] == [asdict(make_drill_bar())]

    events = payload["raw_events"]
    assert [event["event_type"] for event in events] == ["hit", "pedal", "choke"]
    assert events[0]["note"] == 38
    assert events[0]["velocity"] == 104
    assert events[0]["position_cc"] == 64
    assert events[1]["control"] == 4
    assert events[1]["value"] == 72
    assert events[2]["note"] == 49
    assert events[2]["pad"] == "crash"
    assert events[2]["pressure"] == 55


def test_export_session_json_without_raw_events(store: SessionStore) -> None:
    _seed_export_session(store)

    payload = json.loads(store.export_session_json("export", include_raw=False))

    assert "raw_events" not in payload
    assert payload["summary"]["session_id"] == "export"


def test_export_session_json_writes_file(store: SessionStore, tmp_path: Path) -> None:
    _seed_export_session(store)
    out_path = tmp_path / "nested" / "session.json"

    text = store.export_session_json("export", out_path=out_path)

    assert out_path.exists()
    written = out_path.read_text(encoding="utf-8")
    assert written.endswith("\n")
    assert json.loads(written) == json.loads(text)


def test_export_session_json_missing_raises(store: SessionStore) -> None:
    with pytest.raises(KeyError):
        store.export_session_json("missing")


def test_export_session_jsonl_raw_events(store: SessionStore, tmp_path: Path) -> None:
    _seed_export_session(store)
    out_path = tmp_path / "events.jsonl"

    count = store.export_session_jsonl("export", out_path)

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert count == 3
    assert len(lines) == 3

    events = [json.loads(line) for line in lines]
    assert [event["event_type"] for event in events] == ["hit", "pedal", "choke"]
    assert events[0]["session_time_s"] == 1.0
    assert events[1]["control"] == 4
    assert events[2]["pressure"] == 55
    assert "pressure" not in events[0]


def test_export_session_jsonl_falls_back_to_drill_bars(
    store: SessionStore, tmp_path: Path
) -> None:
    summary = make_summary("bars-only", mode="drill")
    store.save_session(
        summary,
        drill_bars=[make_drill_bar(0), make_drill_bar(1)],
    )
    out_path = tmp_path / "bars.jsonl"

    count = store.export_session_jsonl("bars-only", out_path)

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert count == 2
    payloads = [json.loads(line) for line in lines]
    assert [item["bar_index"] for item in payloads] == [0, 1]
    assert payloads[0]["pattern_name"] == "single_stroke_16"


def test_export_session_jsonl_empty_session(store: SessionStore, tmp_path: Path) -> None:
    store.save_session(make_summary("empty"))
    out_path = tmp_path / "empty.jsonl"

    count = store.export_session_jsonl("empty", out_path)

    assert count == 0
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8") == ""


def test_export_session_jsonl_missing_raises(store: SessionStore, tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        store.export_session_jsonl("missing", tmp_path / "missing.jsonl")
