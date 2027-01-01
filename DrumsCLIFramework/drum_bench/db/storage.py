"""SQLite persistence, historical queries, and JSON/CSV-ish exports.

The store keeps one row per completed session in ``sessions`` plus child rows
in ``pad_stats``, ``drill_bars`` and ``raw_events``.  Child rows cascade on
delete.  Timestamps are stored exactly as the caller supplied them; callers
are expected to pass ISO-8601 UTC strings (as documented on
``SessionSummary``), which sort lexicographically and therefore keep the
``sessions(started_at)`` index usable for range queries.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from drum_bench.charts.model import Chart, slugify_chart_id
from drum_bench.config import get_db_path
from drum_bench.models import (
    ChokeEvent,
    DrillBarResult,
    DrillHitRecord,
    HitEvent,
    MidiEvent,
    PadStats,
    PedalEvent,
    SessionSummary,
)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = "1"

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([mhdw])\s*$", re.IGNORECASE)
_DURATION_UNIT_SECONDS = {
    "m": 60.0,
    "h": 60.0 * 60.0,
    "d": 24.0 * 60.0 * 60.0,
    "w": 7.0 * 24.0 * 60.0 * 60.0,
}

_VALID_MODES = frozenset({"monitor", "drill"})

_SESSION_COLUMNS = (
    "session_id",
    "mode",
    "profile",
    "started_at",
    "ended_at",
    "duration_s",
    "total_hits",
    "bpm_start",
    "bpm_peak",
    "mean_jitter_ms",
    "ghost_ratio",
    "hand_balance",
    "fatigue_onset_s",
    "notes",
    "chart_id",
    "next_step",
)

_RAW_EVENT_COLUMNS = (
    "session_id",
    "session_time_s",
    "event_type",
    "note",
    "velocity",
    "control",
    "value",
    "pad",
    "hihat_cc4",
    "position_cc",
)


def parse_duration_window(spec: str) -> timedelta:
    """Parse a human duration such as ``"7d"``, ``"24h"``, ``"90m"`` or ``"2w"``.

    Supported units are minutes (``m``), hours (``h``), days (``d``) and weeks
    (``w``).  The value must be positive; anything else raises ``ValueError``.
    """

    if not isinstance(spec, str):
        raise ValueError(f"invalid duration spec: {spec!r}")

    match = _DURATION_RE.match(spec)
    if match is None:
        raise ValueError(
            f"invalid duration spec: {spec!r} (expected e.g. '7d', '24h', '90m', '2w')"
        )

    amount = float(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        raise ValueError(f"duration must be positive: {spec!r}")

    return timedelta(seconds=amount * _DURATION_UNIT_SECONDS[unit])


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso_utc(value: datetime) -> str:
    """Render a datetime as a canonical ISO-8601 UTC string for comparisons."""

    return _as_aware_utc(value).isoformat()


def _normalize_timestamp(value: str) -> str:
    """Normalize valid ISO-8601 strings (including 'Z' suffixes) to canonical UTC."""
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return value
    return _iso_utc(parsed)


class SessionStore:
    """A thin SQLite-backed repository for drum-bench session history."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            self.db_path = get_db_path(ensure_dir=True)
        elif str(db_path) == ":memory:":
            self.db_path = Path(":memory:")
        else:
            self.db_path = Path(db_path).expanduser()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(self.db_path), isolation_level=""
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._apply_schema()

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------
    @property
    def connection(self) -> sqlite3.Connection:
        """The underlying connection (useful for diagnostics and tests)."""

        return self._require_conn()

    def __enter__(self) -> "SessionStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        """Close the connection; calling it twice is safe."""

        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SessionStore is closed")
        return self._conn

    def _apply_schema(self) -> None:
        conn = self._require_conn()
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema_sql)
        self._migrate(conn)

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Bring older databases up to date without changing schema_version.

        ``schema.sql`` uses ``CREATE TABLE IF NOT EXISTS``, so existing tables
        keep their original columns.  Missing additive columns are added with
        ``ALTER TABLE``; the stored ``schema_version`` meta stays ``"1"`` for
        backwards compatibility, while ``PRAGMA user_version`` records the
        additive migration level.
        """

        additions = (
            ("sessions", "chart_id", "TEXT"),
            ("sessions", "next_step", "TEXT NOT NULL DEFAULT ''"),
            ("drill_hits", "expected_offset_beats", "REAL"),
        )
        with conn:
            for table, column, definition in additions:
                rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
                existing = {row[1] for row in rows}
                if column not in existing:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                    )
            conn.execute("PRAGMA user_version = 2")

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def save_session(
        self,
        summary: SessionSummary,
        pad_stats: Sequence[PadStats] = (),
        drill_bars: Sequence[DrillBarResult] = (),
        raw_events: Sequence[MidiEvent] = (),
        drill_hits: Sequence["DrillHitRecord"] = (),
    ) -> str:
        """Atomically persist a session and its children; returns the id."""

        conn = self._require_conn()

        placeholders = ", ".join("?" for _ in _SESSION_COLUMNS)
        session_values = (
            summary.session_id,
            summary.mode,
            summary.profile,
            _normalize_timestamp(summary.started_at),
            _normalize_timestamp(summary.ended_at),
            summary.duration_s,
            summary.total_hits,
            summary.bpm_start,
            summary.bpm_peak,
            summary.mean_jitter_ms,
            summary.ghost_ratio,
            summary.hand_balance,
            summary.fatigue_onset_s,
            summary.notes,
            summary.chart_id,
            summary.next_step,
        )

        with conn:
            conn.execute(
                f"INSERT INTO sessions ({', '.join(_SESSION_COLUMNS)}) "
                f"VALUES ({placeholders})",
                session_values,
            )

            if pad_stats:
                conn.executemany(
                    """
                    INSERT INTO pad_stats (
                        session_id, pad, group_name, hit_count, vel_min,
                        vel_avg, vel_p10, vel_p90, vel_max, histogram_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            summary.session_id,
                            stats.pad,
                            stats.group,
                            stats.hit_count,
                            stats.vel_min,
                            stats.vel_avg,
                            stats.vel_p10,
                            stats.vel_p90,
                            stats.vel_max,
                            json.dumps(list(stats.histogram)),
                        )
                        for stats in pad_stats
                    ],
                )

            if drill_bars:
                conn.executemany(
                    """
                    INSERT INTO drill_bars (
                        session_id, bar_index, pattern_name, bpm, level,
                        expected_count, matched_count, tight_count, good_count,
                        miss_count, extra_count, accuracy_pct, mean_offset_ms,
                        jitter_ms, rmse_ms, hand_balance_ratio, left_offset_ms,
                        right_offset_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            summary.session_id,
                            bar.bar_index,
                            bar.pattern_name,
                            bar.bpm,
                            bar.level,
                            bar.expected_count,
                            bar.matched_count,
                            bar.tight_count,
                            bar.good_count,
                            bar.miss_count,
                            bar.extra_count,
                            bar.accuracy_pct,
                            bar.mean_offset_ms,
                            bar.jitter_ms,
                            bar.rmse_ms,
                            bar.hand_balance_ratio,
                            bar.left_offset_ms,
                            bar.right_offset_ms,
                        )
                        for bar in drill_bars
                    ],
                )

            if raw_events:
                conn.executemany(
                    f"INSERT INTO raw_events ({', '.join(_RAW_EVENT_COLUMNS)}) "
                    f"VALUES ({', '.join('?' for _ in _RAW_EVENT_COLUMNS)})",
                    [self._raw_event_values(summary.session_id, event) for event in raw_events],
                )

            if drill_hits:
                conn.executemany(
                    """
                    INSERT INTO drill_hits (
                        session_id, bar_index, slot_index, pattern_name,
                        expected_sticking, target_pad, target_group, pad,
                        delta_ms, velocity, classification, expected_offset_beats
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            summary.session_id,
                            record.bar_index,
                            record.slot_index,
                            record.pattern_name,
                            record.expected_sticking,
                            record.target_pad,
                            record.target_group,
                            record.pad,
                            record.delta_ms,
                            record.velocity,
                            record.classification,
                            record.expected_offset_beats,
                        )
                        for record in drill_hits
                    ],
                )

        return summary.session_id

    def load_sticking_samples(self) -> list["DrillHitRecord"]:
        """Return every stored per-stroke drill label, oldest session first.

        These rows are the answer key for sticking inference: the pattern said
        which hand was supposed to play the stroke, so they can be used to fit
        per-player priors without any labelling work.
        """
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM drill_hits ORDER BY session_id, bar_index, slot_index"
        ).fetchall()
        return [self._drill_hit_from_row(row) for row in rows]

    def load_drill_hits(self, session_id: str) -> list["DrillHitRecord"]:
        """Return the per-stroke labels for one session, in play order."""

        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM drill_hits WHERE session_id = ? "
            "ORDER BY bar_index, slot_index, id",
            (session_id,),
        ).fetchall()
        return [self._drill_hit_from_row(row) for row in rows]

    @staticmethod
    def _raw_event_values(session_id: str, event: MidiEvent) -> tuple[Any, ...]:
        """Flatten a MIDI event into the ``raw_events`` column order.

        Choke pressure has no dedicated column, so it is stored in the generic
        ``value`` column (and restored as ``pressure`` during export).
        """

        if isinstance(event, HitEvent):
            return (
                session_id,
                event.session_time_s,
                "hit",
                event.note,
                event.velocity,
                None,
                None,
                event.pad,
                event.hihat_cc4,
                event.position_cc,
            )
        if isinstance(event, PedalEvent):
            return (
                session_id,
                event.session_time_s,
                "pedal",
                None,
                None,
                event.control,
                event.value,
                None,
                None,
                None,
            )
        if isinstance(event, ChokeEvent):
            return (
                session_id,
                event.session_time_s,
                "choke",
                event.note,
                None,
                None,
                event.pressure,
                event.pad,
                None,
                None,
            )
        raise TypeError(f"unsupported MIDI event type: {type(event).__name__}")

    def delete_session(self, session_id: str) -> bool:
        """Delete a session; child rows cascade. Returns whether a row existed."""

        conn = self._require_conn()
        with conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Chart storage
    # ------------------------------------------------------------------
    def _find_chart_row(self, identifier: str) -> sqlite3.Row | None:
        """Resolve an id (exact, then case-insensitive) or name (case-insensitive)."""

        if not isinstance(identifier, str):
            raise ValueError(f"chart identifier must be a string, got {identifier!r}")
        wanted = identifier.strip()
        if not wanted:
            return None
        conn = self._require_conn()

        row = conn.execute(
            "SELECT * FROM charts WHERE id = ?", (wanted,)
        ).fetchone()
        if row is not None:
            return row

        rows = conn.execute(
            "SELECT * FROM charts WHERE lower(id) = lower(?) ORDER BY id",
            (wanted,),
        ).fetchall()
        if len(rows) == 1:
            return rows[0]
        if len(rows) > 1:
            ids = ", ".join(str(item["id"]) for item in rows)
            raise ValueError(
                f"chart id {identifier!r} is ambiguous; matching ids: {ids}"
            )

        rows = conn.execute(
            "SELECT * FROM charts WHERE lower(name) = lower(?) ORDER BY id",
            (wanted,),
        ).fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            ids = ", ".join(str(item["id"]) for item in rows)
            raise ValueError(
                f"chart name {identifier!r} is ambiguous; matching ids: {ids}"
            )
        return rows[0]

    @staticmethod
    def _chart_from_row(row: sqlite3.Row) -> Chart:
        payload = {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "time_sig_num": row["time_sig_num"],
            "time_sig_den": row["time_sig_den"],
            "bars": row["bars"],
            "subdivisions_per_beat": row["subdivisions_per_beat"],
            "events": json.loads(row["events_json"] or "[]"),
            "tempo_bpm": row["tempo_bpm"],
            "book": row["book"],
            "page": row["page"],
            "source": row["source"],
            "source_path": row["source_path"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "notes": row["notes"],
        }
        return Chart.from_dict(payload)

    def save_chart(self, chart: Chart, *, overwrite: bool = False) -> Chart:
        """Persist *chart*, assigning a slug id when it has none.

        Raises:
            ValueError: if the chart is invalid or the id already exists and
                *overwrite* is false.
        """

        if not isinstance(chart, Chart):
            raise ValueError(f"expected a Chart, got {type(chart).__name__}")
        chart.validate()
        chart_id = (chart.id or "").strip() or slugify_chart_id(chart.name)
        conn = self._require_conn()

        existing = conn.execute(
            "SELECT created_at FROM charts WHERE id = ?", (chart_id,)
        ).fetchone()
        if existing is not None and not overwrite:
            raise ValueError(
                f"chart already exists: {chart_id} (use --force to replace)"
            )

        now = _utc_now().isoformat()
        created_at = existing["created_at"] if existing is not None else now
        events_json = json.dumps([event.to_dict() for event in chart.events])
        tags_json = json.dumps(list(chart.tags))
        values = (
            chart.name,
            chart.description,
            int(chart.time_sig_num),
            int(chart.time_sig_den),
            int(chart.bars),
            int(chart.subdivisions_per_beat),
            events_json,
            None if chart.tempo_bpm is None else float(chart.tempo_bpm),
            chart.book,
            None if chart.page is None else int(chart.page),
            chart.source,
            chart.source_path,
            tags_json,
            chart.notes,
            now,
            chart_id,
        )

        with conn:
            if existing is not None:
                conn.execute(
                    """
                    UPDATE charts SET
                        name = ?, description = ?, time_sig_num = ?,
                        time_sig_den = ?, bars = ?, subdivisions_per_beat = ?,
                        events_json = ?, tempo_bpm = ?, book = ?, page = ?,
                        source = ?, source_path = ?, tags_json = ?, notes = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    values,
                )
            else:
                conn.execute(
                    """
                    INSERT INTO charts (
                        name, description, time_sig_num, time_sig_den, bars,
                        subdivisions_per_beat, events_json, tempo_bpm, book,
                        page, source, source_path, tags_json, notes, created_at,
                        updated_at, id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values[:14] + (created_at, now, chart_id),
                )

        return replace(chart, id=chart_id)

    def get_chart(self, identifier: str) -> Chart | None:
        """Load a chart by exact id, case-insensitive id, then name."""

        row = self._find_chart_row(identifier)
        if row is None:
            return None
        return self._chart_from_row(row)

    def resolve_chart_id(self, identifier: str) -> str | None:
        """Resolve a chart identifier to its stored id, or ``None``."""

        row = self._find_chart_row(identifier)
        return None if row is None else str(row["id"])

    def list_charts(self) -> list[Chart]:
        """Return every stored chart ordered by name, then id."""

        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM charts ORDER BY name COLLATE NOCASE ASC, id ASC"
        ).fetchall()
        return [self._chart_from_row(row) for row in rows]

    def delete_chart(self, identifier: str) -> bool:
        """Delete a chart by id or (unambiguous) name; return whether it existed."""

        row = self._find_chart_row(identifier)
        if row is None:
            return False
        conn = self._require_conn()
        with conn:
            cursor = conn.execute("DELETE FROM charts WHERE id = ?", (row["id"],))
        return cursor.rowcount > 0

    def list_chart_sessions(self, chart_id: str) -> list[SessionSummary]:
        """Return sessions recorded against *chart_id*, newest first."""

        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM sessions WHERE chart_id = ? "
            "ORDER BY started_at DESC, session_id DESC",
            (chart_id,),
        ).fetchall()
        return [self._summary_from_row(row) for row in rows]

    def list_sessions_for_chart(self, identifier: str) -> list[SessionSummary]:
        """Resolve *identifier* and return its sessions, newest first.

        If no chart row exists for the identifier, sessions annotated with that
        exact chart id are still returned (useful for imported/removed charts).
        """

        resolved = self.resolve_chart_id(identifier)
        if resolved is None:
            return self.list_chart_sessions(identifier.strip())
        return self.list_chart_sessions(resolved)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def get_session(self, session_id: str) -> dict | None:
        """Hydrate a session summary plus pad stats, drill bars and event count."""

        conn = self._require_conn()
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None

        pad_rows = conn.execute(
            "SELECT * FROM pad_stats WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        bar_rows = conn.execute(
            "SELECT * FROM drill_bars WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        raw_count = conn.execute(
            "SELECT COUNT(*) FROM raw_events WHERE session_id = ?", (session_id,)
        ).fetchone()[0]

        return {
            "summary": self._summary_from_row(row),
            "pad_stats": [self._pad_stats_from_row(item) for item in pad_rows],
            "drill_bars": [self._drill_bar_from_row(item) for item in bar_rows],
            "raw_event_count": int(raw_count),
        }

    def list_sessions(
        self,
        since: datetime | None = None,
        last: str | None = None,
        mode: str | None = None,
        limit: int = 100,
    ) -> list[SessionSummary]:
        """Return sessions newest first, optionally filtered by time and mode."""

        cutoff = self._resolve_cutoff(since, last)
        rows = self._fetch_sessions(
            cutoff=cutoff,
            mode=self._validate_mode(mode),
            limit=limit,
            ascending=False,
        )
        return [self._summary_from_row(row) for row in rows]

    def aggregate_stats(
        self, last: str | None = "7d", mode: str | None = None
    ) -> dict:
        """Aggregate KPIs and chronological trends over a time window."""

        cutoff = self._resolve_cutoff(None, last)
        valid_mode = self._validate_mode(mode)

        newest_first = self._fetch_sessions(
            cutoff=cutoff, mode=valid_mode, limit=None, ascending=False
        )
        oldest_first = list(reversed(newest_first))
        sessions = [self._summary_from_row(row) for row in newest_first]

        jitter_trend = [
            float(row["mean_jitter_ms"])
            for row in oldest_first
            if row["mean_jitter_ms"] is not None
        ]
        bpm_trend = [
            float(row["bpm_peak"])
            for row in oldest_first
            if row["bpm_peak"] is not None
        ]

        peak_bpm: float | None = None
        for row in oldest_first:
            value = row["bpm_peak"]
            if value is not None and (peak_bpm is None or value > peak_bpm):
                peak_bpm = float(value)

        return {
            "session_count": len(sessions),
            "total_hits": sum(session.total_hits for session in sessions),
            "total_duration_s": sum(session.duration_s for session in sessions),
            "peak_bpm": peak_bpm,
            "avg_jitter_ms": self._mean(
                session.mean_jitter_ms for session in sessions
            ),
            "avg_ghost_ratio": self._mean(
                session.ghost_ratio for session in sessions
            ),
            "avg_hand_balance": self._mean(
                session.hand_balance for session in sessions
            ),
            "jitter_trend": jitter_trend,
            "bpm_trend": bpm_trend,
            "sessions": sessions,
            "top_pads": self._top_pads(cutoff, valid_mode),
        }

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------
    def export_session_json(
        self,
        session_id: str,
        out_path: Path | str | None = None,
        include_raw: bool = True,
    ) -> str:
        """Serialize a full session to pretty JSON (and optionally a file)."""

        payload = self._session_payload(session_id, include_raw=include_raw)
        text = json.dumps(payload, indent=2, ensure_ascii=False)

        if out_path is not None:
            path = Path(out_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")

        return text

    def export_session_jsonl(
        self, session_id: str, out_path: Path | str
    ) -> int:
        """Write raw events (or drill bars when absent) as JSON lines."""

        record = self.get_session(session_id)
        if record is None:
            raise KeyError(f"session not found: {session_id}")

        raw_rows = self._raw_event_rows(session_id)
        if raw_rows:
            items = [self._raw_event_payload(row) for row in raw_rows]
        else:
            items = [asdict(bar) for bar in record["drill_bars"]]

        lines = [
            json.dumps(item, separators=(",", ":"), ensure_ascii=False)
            for item in items
        ]
        path = Path(out_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        return len(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _session_payload(self, session_id: str, include_raw: bool) -> dict:
        record = self.get_session(session_id)
        if record is None:
            raise KeyError(f"session not found: {session_id}")

        payload: dict[str, Any] = {
            "summary": asdict(record["summary"]),
            "pad_stats": [asdict(stats) for stats in record["pad_stats"]],
            "drill_bars": [asdict(bar) for bar in record["drill_bars"]],
        }
        if include_raw:
            payload["raw_events"] = [
                self._raw_event_payload(row) for row in self._raw_event_rows(session_id)
            ]
        return payload

    def _raw_event_rows(self, session_id: str) -> list[sqlite3.Row]:
        conn = self._require_conn()
        return conn.execute(
            "SELECT * FROM raw_events WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

    def load_raw_events(
        self,
        session_id: str,
        profile: Any | None = None,
    ) -> list[MidiEvent]:
        """Rebuild typed events from the raw table.

        The raw table stores the MIDI note but not the pad's group/zone, so a
        kit *profile* should be supplied to re-resolve them exactly as the
        listener did.  Without one, the group falls back to the first token of
        the stored pad name, which is enough for pad-level diagnostics.

        Returns an empty list when the session was recorded without
        ``--record-raw``.
        """
        events: list[MidiEvent] = []
        for row in self._raw_event_rows(session_id):
            timestamp_ns = int(round(float(row["session_time_s"] or 0.0) * 1_000_000_000))
            session_time_s = float(row["session_time_s"] or 0.0)
            kind = row["event_type"]
            note = row["note"]
            if kind == "hit":
                pad = row["pad"] or f"note_{note}"
                if profile is not None and note is not None:
                    spec = profile.lookup_note(int(note))
                    pad, group, zone = spec.pad, spec.group, spec.zone
                else:
                    group, _, zone = pad.partition("_")
                    group = group or pad
                    zone = zone or "unknown"
                events.append(
                    HitEvent(
                        timestamp_ns=timestamp_ns,
                        session_time_s=session_time_s,
                        note=int(note) if note is not None else -1,
                        velocity=int(row["velocity"] or 0),
                        pad=str(pad),
                        group=str(group),
                        zone=str(zone),
                        hihat_cc4=row["hihat_cc4"],
                        position_cc=row["position_cc"],
                    )
                )
            elif kind == "pedal":
                events.append(
                    PedalEvent(
                        timestamp_ns=timestamp_ns,
                        session_time_s=session_time_s,
                        control=int(row["control"] if row["control"] is not None else -1),
                        value=int(row["value"] or 0),
                    )
                )
            elif kind == "choke":
                events.append(
                    ChokeEvent(
                        timestamp_ns=timestamp_ns,
                        session_time_s=session_time_s,
                        note=int(note) if note is not None else -1,
                        pad=str(row["pad"] or ""),
                        pressure=int(row["value"] or 0),
                    )
                )
        return events

    @staticmethod
    def _raw_event_payload(row: sqlite3.Row) -> dict:
        event_type = row["event_type"]
        payload: dict[str, Any] = {
            "event_type": event_type,
            "session_time_s": row["session_time_s"],
        }
        if event_type == "hit":
            payload.update(
                note=row["note"],
                velocity=row["velocity"],
                pad=row["pad"],
                hihat_cc4=row["hihat_cc4"],
                position_cc=row["position_cc"],
            )
        elif event_type == "pedal":
            payload.update(control=row["control"], value=row["value"])
        elif event_type == "choke":
            payload.update(
                note=row["note"],
                pad=row["pad"],
                pressure=row["value"],
            )
        else:  # forward-compatible fallback
            payload.update(
                note=row["note"],
                velocity=row["velocity"],
                control=row["control"],
                value=row["value"],
                pad=row["pad"],
                hihat_cc4=row["hihat_cc4"],
                position_cc=row["position_cc"],
            )
        return payload

    def _fetch_sessions(
        self,
        cutoff: datetime | None,
        mode: str | None,
        limit: int | None,
        ascending: bool,
    ) -> list[sqlite3.Row]:
        conn = self._require_conn()

        clauses: list[str] = []
        params: list[Any] = []
        if cutoff is not None:
            clauses.append("started_at >= ?")
            params.append(_iso_utc(cutoff))
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)

        order = "ASC" if ascending else "DESC"
        sql = "SELECT * FROM sessions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += f" ORDER BY started_at {order}, session_id {order}"

        if limit is not None:
            if limit < 0:
                raise ValueError(f"limit must be non-negative: {limit}")
            sql += " LIMIT ?"
            params.append(limit)

        return conn.execute(sql, params).fetchall()

    def _top_pads(
        self, cutoff: datetime | None, mode: str | None
    ) -> list[tuple[str, int]]:
        conn = self._require_conn()

        clauses: list[str] = []
        params: list[Any] = []
        if cutoff is not None:
            clauses.append("s.started_at >= ?")
            params.append(_iso_utc(cutoff))
        if mode is not None:
            clauses.append("s.mode = ?")
            params.append(mode)

        sql = (
            "SELECT ps.pad AS pad, SUM(ps.hit_count) AS total "
            "FROM pad_stats AS ps "
            "JOIN sessions AS s ON s.session_id = ps.session_id"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " GROUP BY ps.pad ORDER BY total DESC, pad ASC LIMIT 10"

        return [
            (row["pad"], int(row["total"]))
            for row in conn.execute(sql, params).fetchall()
        ]

    def _resolve_cutoff(
        self, since: datetime | None, last: str | None
    ) -> datetime | None:
        cutoff = _as_aware_utc(since) if since is not None else None
        if last is not None:
            last_cutoff = _utc_now() - parse_duration_window(last)
            cutoff = last_cutoff if cutoff is None else max(cutoff, last_cutoff)
        return cutoff

    @staticmethod
    def _validate_mode(mode: str | None) -> str | None:
        if mode is not None and mode not in _VALID_MODES:
            raise ValueError(
                f"invalid mode: {mode!r} (expected 'monitor' or 'drill')"
            )
        return mode

    @staticmethod
    def _mean(values: Any) -> float | None:
        present = [float(value) for value in values if value is not None]
        if not present:
            return None
        return sum(present) / len(present)

    @staticmethod
    def _summary_from_row(row: sqlite3.Row) -> SessionSummary:
        return SessionSummary(
            session_id=row["session_id"],
            mode=row["mode"],
            profile=row["profile"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            duration_s=float(row["duration_s"]),
            total_hits=int(row["total_hits"]),
            bpm_start=row["bpm_start"],
            bpm_peak=row["bpm_peak"],
            mean_jitter_ms=row["mean_jitter_ms"],
            ghost_ratio=row["ghost_ratio"],
            hand_balance=row["hand_balance"],
            fatigue_onset_s=row["fatigue_onset_s"],
            notes=row["notes"],
            chart_id=row["chart_id"],
            next_step=row["next_step"],
        )

    @staticmethod
    def _pad_stats_from_row(row: sqlite3.Row) -> PadStats:
        return PadStats(
            pad=row["pad"],
            group=row["group_name"],
            hit_count=int(row["hit_count"]),
            vel_min=int(row["vel_min"]),
            vel_avg=float(row["vel_avg"]),
            vel_p10=float(row["vel_p10"]),
            vel_p90=float(row["vel_p90"]),
            vel_max=int(row["vel_max"]),
            histogram=tuple(int(value) for value in json.loads(row["histogram_json"])),
        )

    @staticmethod
    def _drill_hit_from_row(row: sqlite3.Row) -> DrillHitRecord:
        return DrillHitRecord(
            session_id=row["session_id"],
            bar_index=int(row["bar_index"]),
            slot_index=int(row["slot_index"]),
            pattern_name=row["pattern_name"],
            expected_sticking=row["expected_sticking"],
            target_pad=row["target_pad"],
            target_group=row["target_group"],
            pad=row["pad"],
            delta_ms=row["delta_ms"],
            velocity=row["velocity"],
            classification=row["classification"],
            expected_offset_beats=row["expected_offset_beats"],
        )

    @staticmethod
    def _drill_bar_from_row(row: sqlite3.Row) -> DrillBarResult:
        return DrillBarResult(
            bar_index=int(row["bar_index"]),
            pattern_name=row["pattern_name"],
            bpm=float(row["bpm"]),
            level=int(row["level"]),
            expected_count=int(row["expected_count"]),
            matched_count=int(row["matched_count"]),
            tight_count=int(row["tight_count"]),
            good_count=int(row["good_count"]),
            miss_count=int(row["miss_count"]),
            extra_count=int(row["extra_count"]),
            accuracy_pct=float(row["accuracy_pct"]),
            mean_offset_ms=float(row["mean_offset_ms"]),
            jitter_ms=float(row["jitter_ms"]),
            rmse_ms=float(row["rmse_ms"]),
            hand_balance_ratio=row["hand_balance_ratio"],
            left_offset_ms=row["left_offset_ms"],
            right_offset_ms=row["right_offset_ms"],
        )
