//! SQLite-backed repository for drum-bench sessions, charts and history.

use crate::{StorageError, SCHEMA_SQL};
use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, SecondsFormat, Utc};
use drum_bench_core::{
    slugify_chart_id, Chart, ChokeEvent, DrillBarResult, DrillHitRecord, HitEvent, KitProfile,
    MidiEvent, PadStats, PedalEvent, SessionSummary,
};
use rusqlite::{
    params, params_from_iter, types::Value as SqlValue, Connection, OptionalExtension, Row,
    Transaction,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::Duration as StdDuration;

/// Default row cap used by callers of [`SessionStore::list_sessions`].
pub const DEFAULT_SESSION_LIMIT: usize = 100;

const VALID_MODES: [&str; 2] = ["monitor", "drill"];

/// Parse a human duration such as `"7d"`, `"24h"`, `"90m"` or `"2w"`.
///
/// Supported units are minutes (`m`), hours (`h`), days (`d`) and weeks (`w`).
/// The value must be positive; anything else returns
/// [`StorageError::InvalidArgument`].
pub fn parse_duration_window(spec: &str) -> Result<Duration, StorageError> {
    let invalid = || {
        StorageError::InvalidArgument(format!(
            "invalid duration spec: {spec:?} (expected e.g. '7d', '24h', '90m', '2w')"
        ))
    };

    let trimmed = spec.trim();
    let mut chars = trimmed.chars();
    let unit = chars.next_back().ok_or_else(invalid)?;
    let amount_text = chars.as_str().trim();

    let mut pieces = amount_text.split('.');
    let whole = pieces.next().unwrap_or("");
    let fraction = pieces.next();
    if pieces.next().is_some()
        || whole.is_empty()
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(invalid());
    }
    if let Some(fraction) = fraction {
        if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid());
        }
    }

    let unit_seconds = match unit.to_ascii_lowercase() {
        'm' => 60.0,
        'h' => 60.0 * 60.0,
        'd' => 24.0 * 60.0 * 60.0,
        'w' => 7.0 * 24.0 * 60.0 * 60.0,
        _ => return Err(invalid()),
    };

    let amount: f64 = amount_text.parse().map_err(|_| invalid())?;
    if !amount.is_finite() {
        return Err(invalid());
    }
    if amount <= 0.0 {
        return Err(StorageError::InvalidArgument(format!(
            "duration must be positive: {spec:?}"
        )));
    }
    let seconds = amount * unit_seconds;
    let std_duration = StdDuration::try_from_secs_f64(seconds).map_err(|_| invalid())?;
    Duration::from_std(std_duration).map_err(|_| invalid())
}

/// Normalize valid ISO-8601 strings (including `Z` suffixes) to canonical UTC.
///
/// Strings that cannot be parsed are returned unchanged, matching the Python
/// reference behavior.
fn normalize_timestamp(value: &str) -> String {
    if let Ok(parsed) = DateTime::parse_from_rfc3339(value) {
        return iso_utc(&parsed.with_timezone(&Utc));
    }
    for format in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(value, format) {
            let parsed = DateTime::<Utc>::from_naive_utc_and_offset(naive, Utc);
            return iso_utc(&parsed);
        }
    }
    if let Ok(date) = NaiveDate::parse_from_str(value, "%Y-%m-%d") {
        if let Some(naive) = date.and_hms_opt(0, 0, 0) {
            let parsed = DateTime::<Utc>::from_naive_utc_and_offset(naive, Utc);
            return iso_utc(&parsed);
        }
    }
    value.to_string()
}

fn iso_utc(value: &DateTime<Utc>) -> String {
    value
        .with_timezone(&Utc)
        .to_rfc3339_opts(SecondsFormat::AutoSi, false)
}

fn now_iso_utc() -> String {
    iso_utc(&Utc::now())
}

/// A hydrated session with its pad stats, drill bars and raw event count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub summary: SessionSummary,
    pub pad_stats: Vec<PadStats>,
    pub drill_bars: Vec<DrillBarResult>,
    pub raw_event_count: usize,
}

/// Song metadata stored in the local song library for fingerprint matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongRecord {
    pub song_id: String,
    pub title: String,
    pub artist: String,
    pub duration_s: Option<f64>,
    pub bpm: Option<f64>,
    pub source_path: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Binary fingerprint blob associated with a song in the library.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredFingerprint {
    pub id: i64,
    pub song_id: String,
    pub label: String,
    pub duration_s: f64,
    pub sample_count: usize,
    pub hashes_blob: Vec<u8>,
    pub created_at: String,
}

/// Segmented take inside a recorded session, optionally linked to a song.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionTakeRecord {
    pub take_index: i32,
    pub start_s: f64,
    pub end_s: f64,
    pub active_duration_s: f64,
    pub hit_count: usize,
    pub estimated_bpm: Option<f64>,
    pub ioi_jitter_ms: Option<f64>,
    pub mean_velocity: Option<f64>,
    pub ghost_ratio: Option<f64>,
    pub song_id: Option<String>,
    pub song_offset_s: Option<f64>,
    pub match_confidence: Option<f64>,
}

/// Take joined with its parent session id and UTC start timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionTakeWithSession {
    pub session_id: String,
    pub started_at: String,
    pub take: SessionTakeRecord,
}

/// Aggregated KPIs and chronological trends over a time window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateStats {
    pub session_count: usize,
    pub total_hits: usize,
    pub total_duration_s: f64,
    pub peak_bpm: Option<f64>,
    pub avg_jitter_ms: Option<f64>,
    pub avg_ghost_ratio: Option<f64>,
    pub avg_hand_balance: Option<f64>,
    pub jitter_trend: Vec<f64>,
    pub bpm_trend: Vec<f64>,
    pub sessions: Vec<SessionSummary>,
    /// `(pad, total_hits)` ordered by hits descending, then pad ascending.
    pub top_pads: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
struct RawEventRow {
    session_time_s: f64,
    event_type: String,
    note: Option<i32>,
    velocity: Option<i32>,
    control: Option<i32>,
    value: Option<i32>,
    pad: Option<String>,
    hihat_cc4: Option<i32>,
    position_cc: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum RawEventPayload {
    Hit {
        event_type: String,
        session_time_s: f64,
        note: Option<i32>,
        velocity: Option<i32>,
        pad: Option<String>,
        hihat_cc4: Option<i32>,
        position_cc: Option<i32>,
    },
    Pedal {
        event_type: String,
        session_time_s: f64,
        control: Option<i32>,
        value: Option<i32>,
    },
    Choke {
        event_type: String,
        session_time_s: f64,
        note: Option<i32>,
        pad: Option<String>,
        pressure: Option<i32>,
    },
    Other {
        event_type: String,
        session_time_s: f64,
        note: Option<i32>,
        velocity: Option<i32>,
        control: Option<i32>,
        value: Option<i32>,
        pad: Option<String>,
        hihat_cc4: Option<i32>,
        position_cc: Option<i32>,
    },
}

#[derive(Serialize)]
struct SessionExportPayload<'a> {
    summary: &'a SessionSummary,
    pad_stats: &'a [PadStats],
    drill_bars: &'a [DrillBarResult],
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_events: Option<Vec<RawEventPayload>>,
}

/// A thin SQLite-backed repository for drum-bench session history and charts.
pub struct SessionStore {
    conn: Connection,
    db_path: Option<std::path::PathBuf>,
}

impl SessionStore {
    // ------------------------------------------------------------------
    // Connection lifecycle
    // ------------------------------------------------------------------

    /// Open (or create) a database file and apply the schema/migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let path = path.as_ref();
        let is_memory = path == Path::new(":memory:");
        if !is_memory {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
        }
        let conn = if is_memory {
            Connection::open_in_memory()?
        } else {
            Connection::open(path)?
        };
        let stored_path = if is_memory {
            None
        } else {
            Some(path.to_path_buf())
        };
        Self::from_connection(conn, stored_path)
    }

    /// Open a private in-memory database and apply the schema/migrations.
    pub fn open_in_memory() -> Result<Self, StorageError> {
        Self::from_connection(Connection::open_in_memory()?, None)
    }

    fn from_connection(
        conn: Connection,
        db_path: Option<std::path::PathBuf>,
    ) -> Result<Self, StorageError> {
        configure_connection(&conn)?;
        let mut store = Self { conn, db_path };
        store.apply_schema()?;
        Ok(store)
    }

    /// The underlying SQLite connection (useful for diagnostics and tests).
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// The database path, or `None` for an in-memory store.
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Apply `schema.sql` and additive migrations. Safe to call repeatedly.
    pub fn apply_schema(&mut self) -> Result<(), StorageError> {
        self.conn.execute_batch(SCHEMA_SQL)?;
        self.migrate()?;
        Ok(())
    }

    /// Bring older databases up to date without changing schema_version.
    ///
    /// `schema.sql` uses `CREATE TABLE IF NOT EXISTS`, so existing tables keep
    /// their original columns. Missing additive columns are added with
    /// `ALTER TABLE`; the stored `schema_version` meta stays `"1"` for
    /// backwards compatibility, while `PRAGMA user_version` records the
    /// additive migration level.
    fn migrate(&mut self) -> Result<(), StorageError> {
        let additions = [
            ("sessions", "chart_id", "TEXT"),
            ("sessions", "next_step", "TEXT NOT NULL DEFAULT ''"),
            ("sessions", "audio_path", "TEXT"),
            ("drill_hits", "expected_offset_beats", "REAL"),
        ];
        let tx = self.conn.transaction()?;
        for (table, column, definition) in additions {
            let existing = table_columns(&tx, table)?;
            if !existing.iter().any(|name| name == column) {
                tx.execute(
                    &format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"),
                    [],
                )?;
            }
        }
        tx.execute_batch("PRAGMA user_version = 4")?;
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Session writes
    // ------------------------------------------------------------------

    /// Atomically persist a session and its children; returns the session id.
    pub fn save_session(
        &mut self,
        summary: &SessionSummary,
        pad_stats: &[PadStats],
        drill_bars: &[DrillBarResult],
        raw_events: &[MidiEvent],
        drill_hits: &[DrillHitRecord],
    ) -> Result<String, StorageError> {
        let session_id = summary.session_id.as_str();
        let tx = self.conn.transaction()?;

        tx.execute(
            "INSERT INTO sessions (
                session_id, mode, profile, started_at, ended_at, duration_s,
                total_hits, bpm_start, bpm_peak, mean_jitter_ms, ghost_ratio,
                hand_balance, fatigue_onset_s, notes, chart_id, next_step, audio_path
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            params![
                session_id,
                summary.mode.as_str(),
                summary.profile.as_str(),
                normalize_timestamp(&summary.started_at),
                normalize_timestamp(&summary.ended_at),
                summary.duration_s,
                summary.total_hits as i64,
                summary.bpm_start,
                summary.bpm_peak,
                summary.mean_jitter_ms,
                summary.ghost_ratio,
                summary.hand_balance,
                summary.fatigue_onset_s,
                summary.notes.as_str(),
                summary.chart_id.as_deref(),
                summary.next_step.as_str(),
                summary.audio_path.as_deref(),
            ],
        )?;

        if !pad_stats.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO pad_stats (
                    session_id, pad, group_name, hit_count, vel_min,
                    vel_avg, vel_p10, vel_p90, vel_max, histogram_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for stats in pad_stats {
                stmt.execute(params![
                    session_id,
                    stats.pad.as_str(),
                    stats.group.as_str(),
                    stats.hit_count as i64,
                    stats.vel_min,
                    stats.vel_avg,
                    stats.vel_p10,
                    stats.vel_p90,
                    stats.vel_max,
                    serde_json::to_string(&stats.histogram)?,
                ])?;
            }
        }

        if !drill_bars.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO drill_bars (
                    session_id, bar_index, pattern_name, bpm, level,
                    expected_count, matched_count, tight_count, good_count,
                    miss_count, extra_count, accuracy_pct, mean_offset_ms,
                    jitter_ms, rmse_ms, hand_balance_ratio, left_offset_ms,
                    right_offset_ms
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
            )?;
            for bar in drill_bars {
                stmt.execute(params![
                    session_id,
                    bar.bar_index,
                    bar.pattern_name.as_str(),
                    bar.bpm,
                    bar.level,
                    bar.expected_count as i64,
                    bar.matched_count as i64,
                    bar.tight_count as i64,
                    bar.good_count as i64,
                    bar.miss_count as i64,
                    bar.extra_count as i64,
                    bar.accuracy_pct,
                    bar.mean_offset_ms,
                    bar.jitter_ms,
                    bar.rmse_ms,
                    bar.hand_balance_ratio,
                    bar.left_offset_ms,
                    bar.right_offset_ms,
                ])?;
            }
        }

        insert_raw_events(&tx, session_id, raw_events)?;

        if !drill_hits.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO drill_hits (
                    session_id, bar_index, slot_index, pattern_name,
                    expected_sticking, target_pad, target_group, pad,
                    delta_ms, velocity, classification, expected_offset_beats
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            )?;
            for record in drill_hits {
                stmt.execute(params![
                    session_id,
                    record.bar_index,
                    record.slot_index,
                    record.pattern_name.as_str(),
                    record.expected_sticking.as_str(),
                    record.target_pad.as_str(),
                    record.target_group.as_str(),
                    record.pad.as_deref(),
                    record.delta_ms,
                    record.velocity,
                    record.classification.as_str(),
                    record.expected_offset_beats,
                ])?;
            }
        }

        tx.commit()?;
        Ok(summary.session_id.clone())
    }

    /// Create or update a monitor session, replacing its pad stats and
    /// appending only *new_raw_events* in one transaction.
    ///
    /// Existing `raw_events` rows are never rewritten or deleted, so periodic
    /// checkpoints are O(pads + new events) and preserve stable row ids. The
    /// session `mode` is immutable once inserted.
    pub fn checkpoint_monitor_session(
        &mut self,
        summary: &SessionSummary,
        pad_stats: &[PadStats],
        new_raw_events: &[MidiEvent],
    ) -> Result<(), StorageError> {
        if summary.mode != "monitor" {
            return Err(StorageError::InvalidArgument(format!(
                "checkpoint_monitor_session requires mode 'monitor', got '{}'",
                summary.mode
            )));
        }
        let session_id = summary.session_id.as_str();
        let tx = self.conn.transaction()?;
        let existing_mode: Option<String> = tx
            .query_row(
                "SELECT mode FROM sessions WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(mode) = existing_mode {
            if mode != "monitor" {
                return Err(StorageError::InvalidArgument(format!(
                    "cannot checkpoint monitor session '{session_id}': \
                     existing session has mode '{mode}'"
                )));
            }
        }
        tx.execute(
            "INSERT INTO sessions (
                session_id, mode, profile, started_at, ended_at, duration_s,
                total_hits, bpm_start, bpm_peak, mean_jitter_ms, ghost_ratio,
                hand_balance, fatigue_onset_s, notes, chart_id, next_step, audio_path
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
            ON CONFLICT(session_id) DO UPDATE SET
                profile = excluded.profile,
                started_at = excluded.started_at,
                ended_at = excluded.ended_at,
                duration_s = excluded.duration_s,
                total_hits = excluded.total_hits,
                bpm_start = excluded.bpm_start,
                bpm_peak = excluded.bpm_peak,
                mean_jitter_ms = excluded.mean_jitter_ms,
                ghost_ratio = excluded.ghost_ratio,
                hand_balance = excluded.hand_balance,
                fatigue_onset_s = excluded.fatigue_onset_s,
                notes = excluded.notes,
                chart_id = excluded.chart_id,
                next_step = excluded.next_step,
                audio_path = COALESCE(excluded.audio_path, sessions.audio_path)",
            params![
                session_id,
                summary.mode.as_str(),
                summary.profile.as_str(),
                normalize_timestamp(&summary.started_at),
                normalize_timestamp(&summary.ended_at),
                summary.duration_s,
                summary.total_hits as i64,
                summary.bpm_start,
                summary.bpm_peak,
                summary.mean_jitter_ms,
                summary.ghost_ratio,
                summary.hand_balance,
                summary.fatigue_onset_s,
                summary.notes.as_str(),
                summary.chart_id.as_deref(),
                summary.next_step.as_str(),
                summary.audio_path.as_deref(),
            ],
        )?;

        tx.execute(
            "DELETE FROM pad_stats WHERE session_id = ?1",
            params![session_id],
        )?;
        if !pad_stats.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO pad_stats (
                    session_id, pad, group_name, hit_count, vel_min,
                    vel_avg, vel_p10, vel_p90, vel_max, histogram_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for stats in pad_stats {
                stmt.execute(params![
                    session_id,
                    stats.pad.as_str(),
                    stats.group.as_str(),
                    stats.hit_count as i64,
                    stats.vel_min,
                    stats.vel_avg,
                    stats.vel_p10,
                    stats.vel_p90,
                    stats.vel_max,
                    serde_json::to_string(&stats.histogram)?,
                ])?;
            }
        }

        insert_raw_events(&tx, session_id, new_raw_events)?;
        tx.commit()?;
        Ok(())
    }

    /// Delete a session; child rows cascade. Returns whether a row existed.
    pub fn delete_session(&mut self, session_id: &str) -> Result<bool, StorageError> {
        let deleted = self
            .conn
            .execute("DELETE FROM sessions WHERE session_id = ?", params![session_id])?;
        Ok(deleted > 0)
    }

    // ------------------------------------------------------------------
    // Session reads
    // ------------------------------------------------------------------

    /// Hydrate a session summary plus pad stats, drill bars and event count.
    pub fn get_session(&self, session_id: &str) -> Result<Option<SessionRecord>, StorageError> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM sessions WHERE session_id = ?")?;
        let mut rows = stmt.query(params![session_id])?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        let summary = summary_from_row(row)?;
        drop(rows);
        drop(stmt);

        let mut stmt = self.conn.prepare(
            "SELECT * FROM pad_stats WHERE session_id = ? ORDER BY id",
        )?;
        let mut rows = stmt.query(params![session_id])?;
        let mut pad_stats = Vec::new();
        while let Some(row) = rows.next()? {
            pad_stats.push(pad_stats_from_row(row)?);
        }
        drop(rows);
        drop(stmt);

        let mut stmt = self.conn.prepare(
            "SELECT * FROM drill_bars WHERE session_id = ? ORDER BY id",
        )?;
        let mut rows = stmt.query(params![session_id])?;
        let mut drill_bars = Vec::new();
        while let Some(row) = rows.next()? {
            drill_bars.push(drill_bar_from_row(row)?);
        }
        drop(rows);
        drop(stmt);

        let raw_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM raw_events WHERE session_id = ?",
            params![session_id],
            |row| row.get(0),
        )?;

        Ok(Some(SessionRecord {
            summary,
            pad_stats,
            drill_bars,
            raw_event_count: raw_count as usize,
        }))
    }

    /// Return sessions newest first, optionally filtered by time and mode.
    pub fn list_sessions(
        &self,
        since: Option<DateTime<Utc>>,
        last: Option<&str>,
        mode: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionSummary>, StorageError> {
        let cutoff = self.resolve_cutoff(since, last)?;
        let valid_mode = validate_mode(mode)?;
        self.fetch_sessions(cutoff, valid_mode, Some(limit), false)
    }

    /// Aggregate KPIs and chronological trends over a time window.
    ///
    /// `last: None` aggregates all time; `last: Some("7d")` restricts to recent
    /// sessions. `mode` may be `"monitor"` or `"drill"`.
    pub fn aggregate_stats(
        &self,
        last: Option<&str>,
        mode: Option<&str>,
    ) -> Result<AggregateStats, StorageError> {
        let cutoff = self.resolve_cutoff(None, last)?;
        let valid_mode = validate_mode(mode)?;

        let sessions = self.fetch_sessions(cutoff, valid_mode, None, false)?;

        let mut jitter_trend = Vec::new();
        let mut bpm_trend = Vec::new();
        let mut peak_bpm: Option<f64> = None;
        for session in sessions.iter().rev() {
            if let Some(jitter) = session.mean_jitter_ms {
                jitter_trend.push(jitter);
            }
            if let Some(bpm) = session.bpm_peak {
                bpm_trend.push(bpm);
                if peak_bpm.map_or(true, |current| bpm > current) {
                    peak_bpm = Some(bpm);
                }
            }
        }

        let total_hits: usize = sessions.iter().map(|session| session.total_hits).sum();
        let total_duration_s: f64 = sessions.iter().map(|session| session.duration_s).sum();
        let avg_jitter_ms = mean_option(sessions.iter().map(|session| session.mean_jitter_ms));
        let avg_ghost_ratio = mean_option(sessions.iter().map(|session| session.ghost_ratio));
        let avg_hand_balance = mean_option(sessions.iter().map(|session| session.hand_balance));
        let top_pads = self.top_pads(cutoff, valid_mode)?;

        Ok(AggregateStats {
            session_count: sessions.len(),
            total_hits,
            total_duration_s,
            peak_bpm,
            avg_jitter_ms,
            avg_ghost_ratio,
            avg_hand_balance,
            jitter_trend,
            bpm_trend,
            sessions,
            top_pads,
        })
    }

    /// Return the per-stroke labels for one session, in play order.
    pub fn load_drill_hits(&self, session_id: &str) -> Result<Vec<DrillHitRecord>, StorageError> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM drill_hits WHERE session_id = ? \
             ORDER BY bar_index, slot_index, id",
        )?;
        let mut rows = stmt.query(params![session_id])?;
        let mut hits = Vec::new();
        while let Some(row) = rows.next()? {
            hits.push(drill_hit_from_row(row)?);
        }
        Ok(hits)
    }

    /// Return every stored per-stroke drill label, oldest session first.
    pub fn load_sticking_samples(&self) -> Result<Vec<DrillHitRecord>, StorageError> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM drill_hits ORDER BY session_id, bar_index, slot_index",
        )?;
        let mut rows = stmt.query([])?;
        let mut hits = Vec::new();
        while let Some(row) = rows.next()? {
            hits.push(drill_hit_from_row(row)?);
        }
        Ok(hits)
    }

    /// Rebuild typed events from the raw table.
    ///
    /// The raw table stores the MIDI note but not the pad's group/zone, so a
    /// kit profile should be supplied to re-resolve them exactly as the
    /// listener did. Without one, the group falls back to the first token of
    /// the stored pad name.
    pub fn load_raw_events(
        &self,
        session_id: &str,
        profile: Option<&KitProfile>,
    ) -> Result<Vec<MidiEvent>, StorageError> {
        let rows = self.raw_event_rows(session_id)?;
        let mut events = Vec::with_capacity(rows.len());
        for row in rows {
            let timestamp_ns = (row.session_time_s * 1_000_000_000.0).round() as i64;
            let session_time_s = row.session_time_s;
            match row.event_type.as_str() {
                "hit" => {
                    let note = row.note;
                    let mut pad = row
                        .pad
                        .clone()
                        .filter(|value| !value.is_empty())
                        .unwrap_or_else(|| format!("note_{}", note.unwrap_or(-1)));
                    let group;
                    let zone;
                    if let (Some(profile), Some(note)) = (profile, note) {
                        let spec = profile.lookup_note(note);
                        pad = spec.pad;
                        group = spec.group;
                        zone = spec.zone;
                    } else {
                        match pad.split_once('_') {
                            Some((prefix, suffix)) => {
                                group = if prefix.is_empty() {
                                    pad.clone()
                                } else {
                                    prefix.to_string()
                                };
                                zone = if suffix.is_empty() {
                                    "unknown".to_string()
                                } else {
                                    suffix.to_string()
                                };
                            }
                            None => {
                                group = pad.clone();
                                zone = "unknown".to_string();
                            }
                        }
                    }
                    events.push(MidiEvent::Hit(HitEvent {
                        timestamp_ns,
                        session_time_s,
                        note: note.unwrap_or(-1),
                        velocity: row.velocity.unwrap_or(0),
                        pad,
                        group,
                        zone,
                        hihat_cc4: row.hihat_cc4,
                        position_cc: row.position_cc,
                    }));
                }
                "pedal" => {
                    events.push(MidiEvent::Pedal(PedalEvent {
                        timestamp_ns,
                        session_time_s,
                        control: row.control.unwrap_or(-1),
                        value: row.value.unwrap_or(0),
                    }));
                }
                "choke" => {
                    events.push(MidiEvent::Choke(ChokeEvent {
                        timestamp_ns,
                        session_time_s,
                        note: row.note.unwrap_or(-1),
                        pad: row.pad.unwrap_or_default(),
                        pressure: row.value.unwrap_or(0),
                    }));
                }
                _ => {}
            }
        }
        Ok(events)
    }

    // ------------------------------------------------------------------
    // Chart storage
    // ------------------------------------------------------------------

    /// Persist *chart*, assigning a slug id when it has none.
    ///
    /// Returns an [`StorageError::Validation`] error when the chart is
    /// invalid, [`StorageError::AlreadyExists`] when the id already exists and
    /// `overwrite` is false.
    pub fn save_chart(
        &mut self,
        chart: &Chart,
        overwrite: bool,
    ) -> Result<Chart, StorageError> {
        chart.validate().map_err(StorageError::Validation)?;
        let trimmed_id = chart.id.trim();
        let chart_id = if trimmed_id.is_empty() {
            slugify_chart_id(&chart.name)
        } else {
            trimmed_id.to_string()
        };

        let existing_created_at: Option<String> = self
            .conn
            .query_row(
                "SELECT created_at FROM charts WHERE id = ?",
                params![chart_id.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        if existing_created_at.is_some() && !overwrite {
            return Err(StorageError::AlreadyExists(format!(
                "chart already exists: {chart_id} (use --force to replace)"
            )));
        }

        let now = now_iso_utc();
        let created_at = existing_created_at.unwrap_or_else(|| now.clone());
        let events_json = serde_json::to_string(&chart.events)?;
        let tags_json = serde_json::to_string(&chart.tags)?;

        let tx = self.conn.transaction()?;
        if tx
            .query_row(
                "SELECT 1 FROM charts WHERE id = ?",
                params![chart_id.as_str()],
                |_| Ok(()),
            )
            .optional()?
            .is_some()
        {
            tx.execute(
                "UPDATE charts SET
                    name = ?1, description = ?2, time_sig_num = ?3,
                    time_sig_den = ?4, bars = ?5, subdivisions_per_beat = ?6,
                    events_json = ?7, tempo_bpm = ?8, book = ?9, page = ?10,
                    source = ?11, source_path = ?12, tags_json = ?13, notes = ?14,
                    updated_at = ?15
                 WHERE id = ?16",
                params![
                    chart.name.as_str(),
                    chart.description.as_str(),
                    chart.time_sig_num,
                    chart.time_sig_den,
                    chart.bars,
                    chart.subdivisions_per_beat,
                    events_json,
                    chart.tempo_bpm,
                    chart.book.as_str(),
                    chart.page,
                    chart.source.as_str(),
                    chart.source_path.as_deref(),
                    tags_json,
                    chart.notes.as_str(),
                    now,
                    chart_id.as_str(),
                ],
            )?;
        } else {
            tx.execute(
                "INSERT INTO charts (
                    name, description, time_sig_num, time_sig_den, bars,
                    subdivisions_per_beat, events_json, tempo_bpm, book,
                    page, source, source_path, tags_json, notes, created_at,
                    updated_at, id
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
                params![
                    chart.name.as_str(),
                    chart.description.as_str(),
                    chart.time_sig_num,
                    chart.time_sig_den,
                    chart.bars,
                    chart.subdivisions_per_beat,
                    events_json,
                    chart.tempo_bpm,
                    chart.book.as_str(),
                    chart.page,
                    chart.source.as_str(),
                    chart.source_path.as_deref(),
                    tags_json,
                    chart.notes.as_str(),
                    created_at,
                    now,
                    chart_id.as_str(),
                ],
            )?;
        }
        tx.commit()?;

        let mut saved = chart.clone();
        saved.id = chart_id;
        Ok(saved)
    }

    /// Load a chart by exact id, case-insensitive id, then case-insensitive name.
    pub fn get_chart(&self, identifier: &str) -> Result<Option<Chart>, StorageError> {
        self.find_chart(identifier)
    }

    /// Resolve a chart identifier to its stored id, or `None`.
    pub fn resolve_chart_id(&self, identifier: &str) -> Result<Option<String>, StorageError> {
        Ok(self.find_chart(identifier)?.map(|chart| chart.id))
    }

    /// Return every stored chart ordered by name, then id.
    pub fn list_charts(&self) -> Result<Vec<Chart>, StorageError> {
        self.query_charts(
            "SELECT * FROM charts ORDER BY name COLLATE NOCASE ASC, id ASC",
            None,
        )
    }

    /// Delete a chart by id or unambiguous name; return whether it existed.
    pub fn delete_chart(&mut self, identifier: &str) -> Result<bool, StorageError> {
        let Some(chart) = self.find_chart(identifier)? else {
            return Ok(false);
        };
        let deleted = self
            .conn
            .execute("DELETE FROM charts WHERE id = ?", params![chart.id.as_str()])?;
        Ok(deleted > 0)
    }

    /// Return sessions recorded against *chart_id*, newest first.
    pub fn list_chart_sessions(&self, chart_id: &str) -> Result<Vec<SessionSummary>, StorageError> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM sessions WHERE chart_id = ? \
             ORDER BY started_at DESC, session_id DESC",
        )?;
        let mut rows = stmt.query(params![chart_id])?;
        let mut sessions = Vec::new();
        while let Some(row) = rows.next()? {
            sessions.push(summary_from_row(row)?);
        }
        Ok(sessions)
    }

    /// Resolve *identifier* and return its sessions, newest first.
    ///
    /// If no chart row exists for the identifier, sessions annotated with that
    /// exact chart id are still returned (useful for imported/removed charts).
    pub fn list_sessions_for_chart(
        &self,
        identifier: &str,
    ) -> Result<Vec<SessionSummary>, StorageError> {
        if let Some(resolved) = self.resolve_chart_id(identifier)? {
            self.list_chart_sessions(&resolved)
        } else {
            self.list_chart_sessions(identifier.trim())
        }
    }

    fn query_charts(
        &self,
        sql: &str,
        wanted: Option<&str>,
    ) -> Result<Vec<Chart>, StorageError> {
        let mut stmt = self.conn.prepare(sql)?;
        let mut charts = Vec::new();
        let mut rows = match wanted {
            Some(wanted) => stmt.query(params![wanted])?,
            None => stmt.query([])?,
        };
        while let Some(row) = rows.next()? {
            charts.push(chart_from_row(row)?);
        }
        Ok(charts)
    }

    fn find_chart(&self, identifier: &str) -> Result<Option<Chart>, StorageError> {
        let wanted = identifier.trim();
        if wanted.is_empty() {
            return Ok(None);
        }

        let exact = self.query_charts(
            "SELECT * FROM charts WHERE id = ? ORDER BY id",
            Some(wanted),
        )?;
        if let Some(chart) = exact.into_iter().next() {
            return Ok(Some(chart));
        }

        let by_id = self.query_charts(
            "SELECT * FROM charts WHERE lower(id) = lower(?) ORDER BY id",
            Some(wanted),
        )?;
        if by_id.len() == 1 {
            return Ok(by_id.into_iter().next());
        }
        if by_id.len() > 1 {
            let ids = by_id
                .iter()
                .map(|chart| chart.id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(StorageError::AmbiguousChart(format!(
                "chart id '{identifier}' is ambiguous; matching ids: {ids}"
            )));
        }

        let by_name = self.query_charts(
            "SELECT * FROM charts WHERE lower(name) = lower(?) ORDER BY id",
            Some(wanted),
        )?;
        match by_name.len() {
            0 => Ok(None),
            1 => Ok(by_name.into_iter().next()),
            _ => {
                let ids = by_name
                    .iter()
                    .map(|chart| chart.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                Err(StorageError::AmbiguousChart(format!(
                    "chart name '{identifier}' is ambiguous; matching ids: {ids}"
                )))
            }
        }
    }

    // ------------------------------------------------------------------
    // Exports
    // ------------------------------------------------------------------

    /// Serialize a full session to pretty JSON (and optionally a file).
    pub fn export_session_json(
        &self,
        session_id: &str,
        out_path: Option<&Path>,
        include_raw: bool,
    ) -> Result<String, StorageError> {
        let record = self
            .get_session(session_id)?
            .ok_or_else(|| StorageError::NotFound(format!("session not found: {session_id}")))?;
        let raw_events = if include_raw {
            Some(self.raw_event_payloads(session_id)?)
        } else {
            None
        };
        let payload = SessionExportPayload {
            summary: &record.summary,
            pad_stats: &record.pad_stats,
            drill_bars: &record.drill_bars,
            raw_events,
        };
        let text = serde_json::to_string_pretty(&payload)?;

        if let Some(path) = out_path {
            ensure_parent(path)?;
            fs::write(path, format!("{text}\n"))?;
        }
        Ok(text)
    }

    /// Write raw events (or drill bars when absent) as JSON lines.
    pub fn export_session_jsonl(
        &self,
        session_id: &str,
        out_path: impl AsRef<Path>,
    ) -> Result<usize, StorageError> {
        let record = self
            .get_session(session_id)?
            .ok_or_else(|| StorageError::NotFound(format!("session not found: {session_id}")))?;
        let raw_rows = self.raw_event_rows(session_id)?;

        let lines: Vec<String> = if !raw_rows.is_empty() {
            let mut lines = Vec::with_capacity(raw_rows.len());
            for row in &raw_rows {
                lines.push(serde_json::to_string(&raw_event_payload(row))?);
            }
            lines
        } else {
            let mut lines = Vec::with_capacity(record.drill_bars.len());
            for bar in &record.drill_bars {
                lines.push(serde_json::to_string(bar)?);
            }
            lines
        };

        let mut text = lines.join("\n");
        if !lines.is_empty() {
            text.push('\n');
        }
        let path = out_path.as_ref();
        ensure_parent(path)?;
        fs::write(path, text)?;
        Ok(lines.len())
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    fn resolve_cutoff(
        &self,
        since: Option<DateTime<Utc>>,
        last: Option<&str>,
    ) -> Result<Option<DateTime<Utc>>, StorageError> {
        let mut cutoff = since.map(|value| value.with_timezone(&Utc));
        if let Some(last) = last {
            let last_cutoff = Utc::now() - parse_duration_window(last)?;
            cutoff = Some(match cutoff {
                Some(existing) => existing.max(last_cutoff),
                None => last_cutoff,
            });
        }
        Ok(cutoff)
    }

    fn fetch_sessions(
        &self,
        cutoff: Option<DateTime<Utc>>,
        mode: Option<&str>,
        limit: Option<usize>,
        ascending: bool,
    ) -> Result<Vec<SessionSummary>, StorageError> {
        let mut clauses: Vec<&str> = Vec::new();
        let mut values: Vec<SqlValue> = Vec::new();
        if let Some(cutoff) = cutoff {
            clauses.push("started_at >= ?");
            values.push(SqlValue::Text(iso_utc(&cutoff)));
        }
        if let Some(mode) = mode {
            clauses.push("mode = ?");
            values.push(SqlValue::Text(mode.to_string()));
        }

        let order = if ascending { "ASC" } else { "DESC" };
        let mut sql = "SELECT * FROM sessions".to_string();
        if !clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&clauses.join(" AND "));
        }
        sql.push_str(&format!(
            " ORDER BY started_at {order}, session_id {order}"
        ));
        if let Some(limit) = limit {
            sql.push_str(" LIMIT ?");
            values.push(SqlValue::Integer(limit as i64));
        }

        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(values))?;
        let mut sessions = Vec::new();
        while let Some(row) = rows.next()? {
            sessions.push(summary_from_row(row)?);
        }
        Ok(sessions)
    }

    fn top_pads(
        &self,
        cutoff: Option<DateTime<Utc>>,
        mode: Option<&str>,
    ) -> Result<Vec<(String, usize)>, StorageError> {
        let mut clauses: Vec<&str> = Vec::new();
        let mut values: Vec<SqlValue> = Vec::new();
        if let Some(cutoff) = cutoff {
            clauses.push("s.started_at >= ?");
            values.push(SqlValue::Text(iso_utc(&cutoff)));
        }
        if let Some(mode) = mode {
            clauses.push("s.mode = ?");
            values.push(SqlValue::Text(mode.to_string()));
        }

        let mut sql = "SELECT ps.pad AS pad, SUM(ps.hit_count) AS total \
                       FROM pad_stats AS ps \
                       JOIN sessions AS s ON s.session_id = ps.session_id"
            .to_string();
        if !clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&clauses.join(" AND "));
        }
        sql.push_str(" GROUP BY ps.pad ORDER BY total DESC, pad ASC LIMIT 10");

        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(values))?;
        let mut pads = Vec::new();
        while let Some(row) = rows.next()? {
            let pad: String = row.get("pad")?;
            let total: i64 = row.get("total")?;
            pads.push((pad, total as usize));
        }
        Ok(pads)
    }

    // ------------------------------------------------------------------
    // Song library, fingerprints and session takes
    // ------------------------------------------------------------------

    /// Insert or update a song in the local library.
    pub fn upsert_song(&mut self, song: &SongRecord) -> Result<(), StorageError> {
        let id = song.song_id.trim();
        let title = song.title.trim();
        if id.is_empty() {
            return Err(StorageError::InvalidArgument(
                "song_id must not be empty".to_string(),
            ));
        }
        if title.is_empty() {
            return Err(StorageError::InvalidArgument(
                "song title must not be empty".to_string(),
            ));
        }
        let created = normalize_timestamp(&song.created_at);
        let updated = normalize_timestamp(&song.updated_at);
        self.conn.execute(
            "INSERT INTO songs (
                song_id, title, artist, duration_s, bpm, source_path, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(song_id) DO UPDATE SET
                title = excluded.title,
                artist = CASE WHEN excluded.artist = '' THEN songs.artist ELSE excluded.artist END,
                duration_s = COALESCE(excluded.duration_s, songs.duration_s),
                bpm = COALESCE(excluded.bpm, songs.bpm),
                source_path = COALESCE(excluded.source_path, songs.source_path),
                updated_at = excluded.updated_at",
            params![
                id,
                title,
                song.artist.trim(),
                song.duration_s,
                song.bpm,
                song.source_path.as_deref(),
                created,
                updated,
            ],
        )?;
        Ok(())
    }

    /// List all songs in the local library ordered by title.
    pub fn list_songs(&self) -> Result<Vec<SongRecord>, StorageError> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM songs ORDER BY lower(title), song_id")?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(SongRecord {
                song_id: row.get("song_id")?,
                title: row.get("title")?,
                artist: row.get("artist")?,
                duration_s: row.get("duration_s")?,
                bpm: row.get("bpm")?,
                source_path: row.get("source_path")?,
                created_at: row.get("created_at")?,
                updated_at: row.get("updated_at")?,
            });
        }
        Ok(out)
    }

    /// Load one song by id.
    pub fn get_song(&self, song_id: &str) -> Result<Option<SongRecord>, StorageError> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM songs WHERE song_id = ?1")?;
        let mut rows = stmt.query(params![song_id])?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        Ok(Some(SongRecord {
            song_id: row.get("song_id")?,
            title: row.get("title")?,
            artist: row.get("artist")?,
            duration_s: row.get("duration_s")?,
            bpm: row.get("bpm")?,
            source_path: row.get("source_path")?,
            created_at: row.get("created_at")?,
            updated_at: row.get("updated_at")?,
        }))
    }

    /// Delete a song and cascade-delete its fingerprints (takes keep NULL song_id).
    pub fn delete_song(&mut self, song_id: &str) -> Result<bool, StorageError> {
        let deleted = self
            .conn
            .execute("DELETE FROM songs WHERE song_id = ?1", params![song_id])?;
        Ok(deleted > 0)
    }

    /// Attach a serialized constellation fingerprint blob to a song.
    pub fn add_song_fingerprint(
        &mut self,
        song_id: &str,
        label: &str,
        duration_s: f64,
        sample_count: usize,
        hashes_blob: &[u8],
    ) -> Result<i64, StorageError> {
        let created_at = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::AutoSi, false);
        self.conn.execute(
            "INSERT INTO song_fingerprints (
                song_id, label, duration_s, sample_count, hashes_blob, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                song_id,
                label,
                duration_s,
                sample_count as i64,
                hashes_blob,
                created_at,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Return all stored song fingerprints for offline matching.
    pub fn list_song_fingerprints(&self) -> Result<Vec<StoredFingerprint>, StorageError> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM song_fingerprints ORDER BY song_id, id")?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(StoredFingerprint {
                id: row.get("id")?,
                song_id: row.get("song_id")?,
                label: row.get("label")?,
                duration_s: row.get("duration_s")?,
                sample_count: row.get::<_, i64>("sample_count")? as usize,
                hashes_blob: row.get("hashes_blob")?,
                created_at: row.get("created_at")?,
            });
        }
        Ok(out)
    }

    /// Atomically replace segmented takes for one session.
    pub fn replace_session_takes(
        &mut self,
        session_id: &str,
        takes: &[SessionTakeRecord],
    ) -> Result<(), StorageError> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM session_takes WHERE session_id = ?1",
            params![session_id],
        )?;
        if !takes.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO session_takes (
                    session_id, take_index, start_s, end_s, active_duration_s,
                    hit_count, estimated_bpm, ioi_jitter_ms, mean_velocity,
                    ghost_ratio, song_id, song_offset_s, match_confidence
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            )?;
            for take in takes {
                stmt.execute(params![
                    session_id,
                    take.take_index,
                    take.start_s,
                    take.end_s,
                    take.active_duration_s,
                    take.hit_count as i64,
                    take.estimated_bpm,
                    take.ioi_jitter_ms,
                    take.mean_velocity,
                    take.ghost_ratio,
                    take.song_id.as_deref(),
                    take.song_offset_s,
                    take.match_confidence,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Return all stored takes for one session ordered by `take_index`.
    pub fn list_session_takes(
        &self,
        session_id: &str,
    ) -> Result<Vec<SessionTakeRecord>, StorageError> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM session_takes WHERE session_id = ?1 ORDER BY take_index",
        )?;
        let mut rows = stmt.query(params![session_id])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(session_take_from_row(row)?);
        }
        Ok(out)
    }

    /// Update the song linkage on one persisted take.
    pub fn assign_take_song(
        &mut self,
        session_id: &str,
        take_index: i32,
        song_id: Option<&str>,
        song_offset_s: Option<f64>,
        match_confidence: Option<f64>,
    ) -> Result<bool, StorageError> {
        let updated = self.conn.execute(
            "UPDATE session_takes
             SET song_id = ?3, song_offset_s = ?4, match_confidence = ?5
             WHERE session_id = ?1 AND take_index = ?2",
            params![session_id, take_index, song_id, song_offset_s, match_confidence],
        )?;
        Ok(updated > 0)
    }

    /// Return every take linked to `song_id` joined with its session timestamp.
    pub fn list_takes_for_song(
        &self,
        song_id: &str,
    ) -> Result<Vec<SessionTakeWithSession>, StorageError> {
        let mut stmt = self.conn.prepare(
            "SELECT st.*, s.started_at
             FROM session_takes st
             JOIN sessions s ON s.session_id = st.session_id
             WHERE st.song_id = ?1
             ORDER BY s.started_at, st.session_id, st.take_index",
        )?;
        let mut rows = stmt.query(params![song_id])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(SessionTakeWithSession {
                session_id: row.get("session_id")?,
                started_at: row.get("started_at")?,
                take: session_take_from_row(row)?,
            });
        }
        Ok(out)
    }

    fn raw_event_rows(&self, session_id: &str) -> Result<Vec<RawEventRow>, StorageError> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM raw_events WHERE session_id = ? ORDER BY id")?;
        let mut rows = stmt.query(params![session_id])?;
        let mut result = Vec::new();
        while let Some(row) = rows.next()? {
            result.push(RawEventRow {
                session_time_s: row
                    .get::<_, Option<f64>>("session_time_s")?
                    .unwrap_or(0.0),
                event_type: row.get("event_type")?,
                note: row.get("note")?,
                velocity: row.get("velocity")?,
                control: row.get("control")?,
                value: row.get("value")?,
                pad: row.get("pad")?,
                hihat_cc4: row.get("hihat_cc4")?,
                position_cc: row.get("position_cc")?,
            });
        }
        Ok(result)
    }

    fn raw_event_payloads(&self, session_id: &str) -> Result<Vec<RawEventPayload>, StorageError> {
        Ok(self
            .raw_event_rows(session_id)?
            .iter()
            .map(raw_event_payload)
            .collect())
    }
}

fn insert_raw_events(
    tx: &Transaction<'_>,
    session_id: &str,
    raw_events: &[MidiEvent],
) -> Result<(), StorageError> {
    if raw_events.is_empty() {
        return Ok(());
    }
    let mut stmt = tx.prepare(
        "INSERT INTO raw_events (
            session_id, session_time_s, event_type, note, velocity,
            control, value, pad, hihat_cc4, position_cc
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
    )?;
    let no_int: Option<i32> = None;
    let no_text: Option<&str> = None;
    for event in raw_events {
        match event {
            MidiEvent::Hit(hit) => {
                stmt.execute(params![
                    session_id,
                    hit.session_time_s,
                    "hit",
                    Some(hit.note),
                    Some(hit.velocity),
                    no_int,
                    no_int,
                    Some(hit.pad.as_str()),
                    hit.hihat_cc4,
                    hit.position_cc,
                ])?;
            }
            MidiEvent::Pedal(pedal) => {
                stmt.execute(params![
                    session_id,
                    pedal.session_time_s,
                    "pedal",
                    no_int,
                    no_int,
                    Some(pedal.control),
                    Some(pedal.value),
                    no_text,
                    no_int,
                    no_int,
                ])?;
            }
            MidiEvent::Choke(choke) => {
                stmt.execute(params![
                    session_id,
                    choke.session_time_s,
                    "choke",
                    Some(choke.note),
                    no_int,
                    no_int,
                    Some(choke.pressure),
                    Some(choke.pad.as_str()),
                    no_int,
                    no_int,
                ])?;
            }
        }
    }
    Ok(())
}

fn configure_connection(conn: &Connection) -> Result<(), StorageError> {
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;\n\
         PRAGMA foreign_keys=ON;\n\
         PRAGMA synchronous=NORMAL;\n\
         PRAGMA busy_timeout=5000;",
    )?;
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>, rusqlite::Error> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    let mut columns = Vec::new();
    while let Some(row) = rows.next()? {
        columns.push(row.get::<_, String>(1)?);
    }
    Ok(columns)
}

fn validate_mode(mode: Option<&str>) -> Result<Option<&str>, StorageError> {
    if let Some(mode) = mode {
        if !VALID_MODES.contains(&mode) {
            return Err(StorageError::InvalidArgument(format!(
                "invalid mode: '{mode}' (expected 'monitor' or 'drill')"
            )));
        }
    }
    Ok(mode)
}

fn mean_option(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut total = 0.0;
    let mut count = 0usize;
    for value in values.flatten() {
        total += value;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some(total / count as f64)
    }
}

fn session_take_from_row(row: &Row<'_>) -> Result<SessionTakeRecord, StorageError> {
    Ok(SessionTakeRecord {
        take_index: row.get("take_index")?,
        start_s: row.get("start_s")?,
        end_s: row.get("end_s")?,
        active_duration_s: row.get("active_duration_s")?,
        hit_count: row.get::<_, i64>("hit_count")? as usize,
        estimated_bpm: row.get("estimated_bpm")?,
        ioi_jitter_ms: row.get("ioi_jitter_ms")?,
        mean_velocity: row.get("mean_velocity")?,
        ghost_ratio: row.get("ghost_ratio")?,
        song_id: row.get("song_id")?,
        song_offset_s: row.get("song_offset_s")?,
        match_confidence: row.get("match_confidence")?,
    })
}

fn summary_from_row(row: &Row<'_>) -> Result<SessionSummary, StorageError> {
    Ok(SessionSummary {
        session_id: row.get("session_id")?,
        mode: row.get("mode")?,
        profile: row.get("profile")?,
        started_at: row.get("started_at")?,
        ended_at: row.get("ended_at")?,
        duration_s: row.get("duration_s")?,
        total_hits: row.get::<_, i64>("total_hits")? as usize,
        bpm_start: row.get("bpm_start")?,
        bpm_peak: row.get("bpm_peak")?,
        mean_jitter_ms: row.get("mean_jitter_ms")?,
        ghost_ratio: row.get("ghost_ratio")?,
        hand_balance: row.get("hand_balance")?,
        fatigue_onset_s: row.get("fatigue_onset_s")?,
        notes: row.get("notes")?,
        chart_id: row.get("chart_id")?,
        next_step: row.get("next_step")?,
        audio_path: row.get("audio_path")?,
    })
}

fn pad_stats_from_row(row: &Row<'_>) -> Result<PadStats, StorageError> {
    let histogram_json: String = row.get("histogram_json")?;
    let histogram = if histogram_json.trim().is_empty() {
        Vec::new()
    } else {
        serde_json::from_str::<Vec<usize>>(&histogram_json)?
    };
    Ok(PadStats {
        pad: row.get("pad")?,
        group: row.get("group_name")?,
        hit_count: row.get::<_, i64>("hit_count")? as usize,
        vel_min: row.get("vel_min")?,
        vel_avg: row.get("vel_avg")?,
        vel_p10: row.get("vel_p10")?,
        vel_p90: row.get("vel_p90")?,
        vel_max: row.get("vel_max")?,
        histogram,
    })
}

fn drill_bar_from_row(row: &Row<'_>) -> Result<DrillBarResult, StorageError> {
    Ok(DrillBarResult {
        bar_index: row.get("bar_index")?,
        pattern_name: row.get("pattern_name")?,
        bpm: row.get("bpm")?,
        level: row.get("level")?,
        expected_count: row.get::<_, i64>("expected_count")? as usize,
        matched_count: row.get::<_, i64>("matched_count")? as usize,
        tight_count: row.get::<_, i64>("tight_count")? as usize,
        good_count: row.get::<_, i64>("good_count")? as usize,
        miss_count: row.get::<_, i64>("miss_count")? as usize,
        extra_count: row.get::<_, i64>("extra_count")? as usize,
        accuracy_pct: row.get("accuracy_pct")?,
        mean_offset_ms: row.get("mean_offset_ms")?,
        jitter_ms: row.get("jitter_ms")?,
        rmse_ms: row.get("rmse_ms")?,
        hand_balance_ratio: row.get("hand_balance_ratio")?,
        left_offset_ms: row.get("left_offset_ms")?,
        right_offset_ms: row.get("right_offset_ms")?,
    })
}

fn drill_hit_from_row(row: &Row<'_>) -> Result<DrillHitRecord, StorageError> {
    Ok(DrillHitRecord {
        session_id: row.get("session_id")?,
        bar_index: row.get("bar_index")?,
        slot_index: row.get("slot_index")?,
        pattern_name: row.get("pattern_name")?,
        expected_sticking: row.get("expected_sticking")?,
        target_pad: row.get("target_pad")?,
        target_group: row.get("target_group")?,
        pad: row.get("pad")?,
        delta_ms: row.get("delta_ms")?,
        velocity: row.get("velocity")?,
        classification: row.get("classification")?,
        expected_offset_beats: row.get("expected_offset_beats")?,
    })
}

fn chart_from_row(row: &Row<'_>) -> Result<Chart, StorageError> {
    let events_json: String = row.get("events_json")?;
    let tags_json: String = row.get("tags_json")?;
    let events_value = if events_json.trim().is_empty() {
        serde_json::json!([])
    } else {
        serde_json::from_str::<serde_json::Value>(&events_json)?
    };
    let tags_value = if tags_json.trim().is_empty() {
        serde_json::json!([])
    } else {
        serde_json::from_str::<serde_json::Value>(&tags_json)?
    };

    let payload = serde_json::json!({
        "id": row.get::<_, String>("id")?,
        "name": row.get::<_, String>("name")?,
        "description": row.get::<_, String>("description")?,
        "time_sig_num": row.get::<_, i32>("time_sig_num")?,
        "time_sig_den": row.get::<_, i32>("time_sig_den")?,
        "bars": row.get::<_, i32>("bars")?,
        "subdivisions_per_beat": row.get::<_, i32>("subdivisions_per_beat")?,
        "events": events_value,
        "tempo_bpm": row.get::<_, Option<f64>>("tempo_bpm")?,
        "book": row.get::<_, String>("book")?,
        "page": row.get::<_, Option<i32>>("page")?,
        "source": row.get::<_, String>("source")?,
        "source_path": row.get::<_, Option<String>>("source_path")?,
        "tags": tags_value,
        "notes": row.get::<_, String>("notes")?,
    });
    Chart::from_value(&payload).map_err(StorageError::Validation)
}

fn raw_event_payload(row: &RawEventRow) -> RawEventPayload {
    match row.event_type.as_str() {
        "hit" => RawEventPayload::Hit {
            event_type: row.event_type.clone(),
            session_time_s: row.session_time_s,
            note: row.note,
            velocity: row.velocity,
            pad: row.pad.clone(),
            hihat_cc4: row.hihat_cc4,
            position_cc: row.position_cc,
        },
        "pedal" => RawEventPayload::Pedal {
            event_type: row.event_type.clone(),
            session_time_s: row.session_time_s,
            control: row.control,
            value: row.value,
        },
        "choke" => RawEventPayload::Choke {
            event_type: row.event_type.clone(),
            session_time_s: row.session_time_s,
            note: row.note,
            pad: row.pad.clone(),
            pressure: row.value,
        },
        _ => RawEventPayload::Other {
            event_type: row.event_type.clone(),
            session_time_s: row.session_time_s,
            note: row.note,
            velocity: row.velocity,
            control: row.control,
            value: row.value,
            pad: row.pad.clone(),
            hihat_cc4: row.hihat_cc4,
            position_cc: row.position_cc,
        },
    }
}

fn ensure_parent(path: &Path) -> Result<(), StorageError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use drum_bench_core::{ChartEvent, PadSpec};
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn make_summary(session_id: &str) -> SessionSummary {
        SessionSummary {
            session_id: session_id.to_string(),
            mode: "monitor".to_string(),
            profile: "roland_default".to_string(),
            started_at: "2026-01-01T12:00:00+00:00".to_string(),
            ended_at: "2026-01-01T12:10:00+00:00".to_string(),
            duration_s: 600.0,
            total_hits: 500,
            bpm_start: Some(90.0),
            bpm_peak: Some(120.0),
            mean_jitter_ms: Some(12.5),
            ghost_ratio: Some(0.12),
            hand_balance: Some(0.55),
            fatigue_onset_s: Some(420.0),
            notes: "test session".to_string(),
            chart_id: None,
            next_step: String::new(),
            audio_path: None,
        }
    }

    fn summary_at(session_id: &str, mode: &str, started: DateTime<Utc>) -> SessionSummary {
        let mut summary = make_summary(session_id);
        summary.mode = mode.to_string();
        summary.started_at = iso_utc(&started);
        summary.ended_at = iso_utc(&(started + Duration::seconds(600)));
        summary
    }

    fn make_pad_stats(pad: &str, group: &str, hit_count: usize) -> PadStats {
        PadStats {
            pad: pad.to_string(),
            group: group.to_string(),
            hit_count,
            vel_min: 10,
            vel_avg: 88.25,
            vel_p10: 40.0,
            vel_p90: 115.5,
            vel_max: 127,
            histogram: vec![1, 2, 3, 4],
        }
    }

    fn make_drill_bar(bar_index: i32) -> DrillBarResult {
        DrillBarResult {
            bar_index,
            pattern_name: "single_stroke_16".to_string(),
            bpm: 96.0,
            level: 2,
            expected_count: 16,
            matched_count: 15,
            tight_count: 9,
            good_count: 6,
            miss_count: 1,
            extra_count: 1,
            accuracy_pct: 93.75,
            mean_offset_ms: -2.5,
            jitter_ms: 8.75,
            rmse_ms: 11.25,
            hand_balance_ratio: Some(0.47),
            left_offset_ms: Some(-1.5),
            right_offset_ms: Some(3.0),
        }
    }

    fn make_drill_hit(session_id: &str, slot: i32, offset: Option<f64>) -> DrillHitRecord {
        DrillHitRecord {
            session_id: session_id.to_string(),
            bar_index: 0,
            slot_index: slot,
            pattern_name: "single_stroke_16".to_string(),
            expected_sticking: "R".to_string(),
            target_pad: "snare_head".to_string(),
            target_group: "snare".to_string(),
            pad: None,
            delta_ms: None,
            velocity: None,
            classification: "miss".to_string(),
            expected_offset_beats: offset,
        }
    }

    fn make_raw_events() -> Vec<MidiEvent> {
        vec![
            MidiEvent::Hit(HitEvent {
                timestamp_ns: 1_000_000_000,
                session_time_s: 1.0,
                note: 38,
                velocity: 104,
                pad: "snare_head".to_string(),
                group: "snare".to_string(),
                zone: "head".to_string(),
                hihat_cc4: None,
                position_cc: Some(64),
            }),
            MidiEvent::Pedal(PedalEvent {
                timestamp_ns: 1_500_000_000,
                session_time_s: 1.5,
                control: 4,
                value: 72,
            }),
            MidiEvent::Choke(ChokeEvent {
                timestamp_ns: 2_000_000_000,
                session_time_s: 2.0,
                note: 49,
                pad: "crash".to_string(),
                pressure: 55,
            }),
        ]
    }

    fn make_chart(name: &str) -> Chart {
        Chart {
            name: name.to_string(),
            description: "first".to_string(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.0,
                    target_group: "snare".to_string(),
                    target_pad: "snare_head".to_string(),
                    sticking: "R".to_string(),
                    accent: true,
                    ghost: false,
                    midi_note: 38,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 1.0,
                    target_group: "kick".to_string(),
                    target_pad: "kick".to_string(),
                    sticking: "F".to_string(),
                    accent: false,
                    ghost: false,
                    midi_note: 36,
                    velocity: Some(80),
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 1,
                    beat_offset: 2.5,
                    target_group: "hihat".to_string(),
                    target_pad: "hihat_closed".to_string(),
                    sticking: "R".to_string(),
                    accent: false,
                    ghost: true,
                    midi_note: 42,
                    velocity: None,
                    duration_beats: 0.25,
                },
            ],
            tempo_bpm: Some(92.5),
            book: "Book".to_string(),
            page: Some(7),
            source: "ascii".to_string(),
            source_path: Some("/tmp/x.txt".to_string()),
            tags: vec!["a".to_string(), "b".to_string()],
            notes: "notes".to_string(),
            id: String::new(),
        }
    }

    fn chart_payload_keys() -> Vec<String> {
        vec![
            "summary".to_string(),
            "pad_stats".to_string(),
            "drill_bars".to_string(),
            "raw_events".to_string(),
        ]
    }

    #[test]
    fn parse_duration_window_valid() {
        assert_eq!(parse_duration_window("7d").unwrap(), Duration::days(7));
        assert_eq!(parse_duration_window("30d").unwrap(), Duration::days(30));
        assert_eq!(parse_duration_window("24h").unwrap(), Duration::hours(24));
        assert_eq!(parse_duration_window("2w").unwrap(), Duration::weeks(2));
        assert_eq!(parse_duration_window("90m").unwrap(), Duration::minutes(90));
        assert_eq!(parse_duration_window(" 12H ").unwrap(), Duration::hours(12));
        assert_eq!(parse_duration_window("1.5h").unwrap(), Duration::minutes(90));
    }

    #[test]
    fn parse_duration_window_invalid() {
        for spec in [
            "", "7", "7x", "day", "7 days", "-7d", "0d", "1.5y", "++7d", ".5h", "7.h",
        ] {
            let error = parse_duration_window(spec).unwrap_err();
            assert!(
                matches!(error, StorageError::InvalidArgument(_)),
                "unexpected error for {spec:?}: {error:?}"
            );
        }
        let error = parse_duration_window("0d").unwrap_err().to_string();
        assert!(error.contains("positive"), "{error}");
        let error = parse_duration_window("seven days").unwrap_err().to_string();
        assert!(error.contains("invalid duration spec"), "{error}");
    }

    #[test]
    fn schema_indexes_and_pragmas_on_file_database() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nested").join("sessions.db");
        let mut store = SessionStore::open(&path).unwrap();
        assert_eq!(store.db_path(), Some(path.as_path()));
        assert!(path.exists());

        {
            let conn = store.connection();
            let mode: String = conn
                .query_row("PRAGMA journal_mode", [], |row| row.get(0))
                .unwrap();
            assert_eq!(mode.to_lowercase(), "wal");
            let foreign_keys: i64 = conn
                .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
                .unwrap();
            assert_eq!(foreign_keys, 1);
            let synchronous: i64 = conn
                .query_row("PRAGMA synchronous", [], |row| row.get(0))
                .unwrap();
            assert_eq!(synchronous, 1);

            let mut stmt = conn
                .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
                .unwrap();
            let tables: std::collections::HashSet<String> = stmt
                .query_map([], |row| row.get(0))
                .unwrap()
                .map(|row| row.unwrap())
                .collect();
            for table in [
                "schema_meta",
                "sessions",
                "pad_stats",
                "drill_bars",
                "raw_events",
                "drill_hits",
                "charts",
            ] {
                assert!(tables.contains(table), "missing table {table}");
            }

            let mut stmt = conn
                .prepare("SELECT name FROM sqlite_master WHERE type = 'index'")
                .unwrap();
            let indexes: std::collections::HashSet<String> = stmt
                .query_map([], |row| row.get(0))
                .unwrap()
                .map(|row| row.unwrap())
                .collect();
            for index in [
                "idx_sessions_started_at",
                "idx_pad_stats_session_id",
                "idx_drill_bars_session_id",
                "idx_raw_events_session_id",
                "idx_drill_hits_session",
                "idx_charts_name",
            ] {
                assert!(indexes.contains(index), "missing index {index}");
            }

            let versions: Vec<String> = conn
                .prepare("SELECT value FROM schema_meta WHERE key = 'schema_version'")
                .unwrap()
                .query_map([], |row| row.get(0))
                .unwrap()
                .map(|row| row.unwrap())
                .collect();
            assert_eq!(versions, vec!["1".to_string()]);

            let user_version: i64 = conn
                .query_row("PRAGMA user_version", [], |row| row.get(0))
                .unwrap();
            assert_eq!(user_version, 4);
        }

        store.apply_schema().unwrap();
        let version: String = store
            .connection()
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(version, "1");
    }

    #[test]
    fn in_memory_store_schema_and_crud() {
        let mut store = SessionStore::open_in_memory().unwrap();
        assert_eq!(store.db_path(), None);
        let tables: Vec<String> = store
            .connection()
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert!(tables.contains(&"charts".to_string()));
        assert!(tables.contains(&"drill_hits".to_string()));

        let summary = make_summary("memory-1");
        assert_eq!(
            store
                .save_session(&summary, &[], &[], &[], &[])
                .unwrap(),
            "memory-1"
        );
        assert_eq!(store.get_session("memory-1").unwrap().unwrap().summary, summary);
    }

    #[test]
    fn old_database_migrates_additively() {
        const OLD_SCHEMA_SQL: &str = "
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL CHECK (mode IN ('monitor', 'drill')),
                profile TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                duration_s REAL NOT NULL,
                total_hits INTEGER NOT NULL,
                bpm_start REAL, bpm_peak REAL, mean_jitter_ms REAL, ghost_ratio REAL,
                hand_balance REAL, fatigue_onset_s REAL,
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE pad_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                pad TEXT NOT NULL, group_name TEXT NOT NULL, hit_count INTEGER NOT NULL,
                vel_min INTEGER NOT NULL, vel_avg REAL NOT NULL, vel_p10 REAL NOT NULL,
                vel_p90 REAL NOT NULL, vel_max INTEGER NOT NULL, histogram_json TEXT NOT NULL
            );
            CREATE TABLE drill_bars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                bar_index INTEGER NOT NULL, pattern_name TEXT NOT NULL, bpm REAL NOT NULL,
                level INTEGER NOT NULL, expected_count INTEGER NOT NULL,
                matched_count INTEGER NOT NULL, tight_count INTEGER NOT NULL,
                good_count INTEGER NOT NULL, miss_count INTEGER NOT NULL,
                extra_count INTEGER NOT NULL, accuracy_pct REAL NOT NULL,
                mean_offset_ms REAL NOT NULL, jitter_ms REAL NOT NULL, rmse_ms REAL NOT NULL,
                hand_balance_ratio REAL, left_offset_ms REAL, right_offset_ms REAL
            );
            CREATE TABLE raw_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                session_time_s REAL NOT NULL, event_type TEXT NOT NULL, note INTEGER,
                velocity INTEGER, control INTEGER, value INTEGER, pad TEXT,
                hihat_cc4 INTEGER, position_cc INTEGER
            );
            CREATE TABLE drill_hits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                bar_index INTEGER NOT NULL, slot_index INTEGER NOT NULL,
                pattern_name TEXT NOT NULL, expected_sticking TEXT NOT NULL,
                target_pad TEXT NOT NULL, target_group TEXT NOT NULL, pad TEXT,
                delta_ms REAL, velocity INTEGER, classification TEXT NOT NULL
            );
            INSERT INTO schema_meta (key, value) VALUES ('schema_version', '1');
        ";

        let dir = tempdir().unwrap();
        let path = dir.path().join("old.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(OLD_SCHEMA_SQL).unwrap();
            conn.execute(
                "INSERT INTO sessions (session_id, mode, profile, started_at, ended_at, \
                 duration_s, total_hits, notes) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    "legacy",
                    "drill",
                    "roland_default",
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:01:00+00:00",
                    60.0,
                    10,
                    "old note"
                ],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO drill_hits (session_id, bar_index, slot_index, pattern_name, \
                 expected_sticking, target_pad, target_group, classification) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    "legacy",
                    0,
                    0,
                    "paradiddle",
                    "R",
                    "snare_head",
                    "snare",
                    "miss"
                ],
            )
            .unwrap();
        }

        let mut store = SessionStore::open(&path).unwrap();
        let session_columns = table_columns(store.connection(), "sessions").unwrap();
        assert!(session_columns.contains(&"chart_id".to_string()));
        assert!(session_columns.contains(&"next_step".to_string()));
        let hit_columns = table_columns(store.connection(), "drill_hits").unwrap();
        assert!(hit_columns.contains(&"expected_offset_beats".to_string()));
        let tables: Vec<String> = store
            .connection()
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert!(tables.contains(&"charts".to_string()));

        let record = store.get_session("legacy").unwrap().unwrap();
        assert_eq!(record.summary.session_id, "legacy");
        assert_eq!(record.summary.chart_id, None);
        assert_eq!(record.summary.next_step, "");
        assert_eq!(record.summary.notes, "old note");
        let hits = store.load_drill_hits("legacy").unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].expected_offset_beats, None);

        store.apply_schema().unwrap();
        let version: String = store
            .connection()
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(version, "1");

        let chart = make_chart("Migrated");
        let mut chart = chart;
        chart.id = "migrated".to_string();
        assert_eq!(store.save_chart(&chart, false).unwrap(), chart);

        let mut new_summary = make_summary("new");
        new_summary.mode = "drill".to_string();
        new_summary.chart_id = Some("migrated".to_string());
        new_summary.next_step = "next".to_string();
        let hit = make_drill_hit("new", 0, Some(0.0));
        store
            .save_session(&new_summary, &[], &[], &[], &[hit.clone()])
            .unwrap();
        let reloaded = store.get_session("new").unwrap().unwrap();
        assert_eq!(reloaded.summary, new_summary);
        assert_eq!(store.load_drill_hits("new").unwrap(), vec![hit]);
    }

    #[test]
    fn timestamps_are_normalized_to_canonical_utc() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut summary = make_summary("norm");
        summary.started_at = "2026-01-01T12:00:00Z".to_string();
        summary.ended_at = "2026-01-01T14:00:00+02:00".to_string();
        store.save_session(&summary, &[], &[], &[], &[]).unwrap();
        let loaded = store.get_session("norm").unwrap().unwrap().summary;
        assert_eq!(loaded.started_at, "2026-01-01T12:00:00+00:00");
        assert_eq!(loaded.ended_at, "2026-01-01T12:00:00+00:00");

        let mut fractional = make_summary("fractional");
        fractional.started_at = "2026-01-01T12:00:00.500Z".to_string();
        fractional.ended_at = "2026-01-01T12:00:01.25+00:00".to_string();
        store
            .save_session(&fractional, &[], &[], &[], &[])
            .unwrap();
        let loaded = store
            .get_session("fractional")
            .unwrap()
            .unwrap()
            .summary;
        assert_eq!(loaded.started_at, "2026-01-01T12:00:00.500+00:00");
        assert!(loaded.ended_at.ends_with("+00:00"));

        let mut invalid = make_summary("invalid-ts");
        invalid.started_at = "not-a-date".to_string();
        store.save_session(&invalid, &[], &[], &[], &[]).unwrap();
        let loaded = store
            .get_session("invalid-ts")
            .unwrap()
            .unwrap()
            .summary;
        assert_eq!(loaded.started_at, "not-a-date");
        assert_eq!(normalize_timestamp("2026-01-01 12:00:00"), "2026-01-01T12:00:00+00:00");
        assert_eq!(normalize_timestamp("2026-01-01"), "2026-01-01T00:00:00+00:00");
    }

    #[test]
    fn monitor_session_roundtrip() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("monitor-1");
        let pad_stats = vec![
            make_pad_stats("kick", "kick", 200),
            make_pad_stats("snare_head", "snare", 150),
        ];
        let raw_events = make_raw_events();

        assert_eq!(
            store
                .save_session(&summary, &pad_stats, &[], &raw_events, &[])
                .unwrap(),
            "monitor-1"
        );

        let record = store.get_session("monitor-1").unwrap().unwrap();
        assert_eq!(record.summary, summary);
        assert_eq!(record.pad_stats, pad_stats);
        assert!(record.drill_bars.is_empty());
        assert_eq!(record.raw_event_count, raw_events.len());
        assert!(store.get_session("does-not-exist").unwrap().is_none());
    }

    type RawRowSnapshot = (
        i64,
        f64,
        String,
        Option<i32>,
        Option<i32>,
        Option<i32>,
        Option<i32>,
        Option<String>,
        Option<i32>,
        Option<i32>,
    );

    fn raw_event_snapshot(store: &SessionStore, session_id: &str) -> Vec<RawRowSnapshot> {
        let mut stmt = store
            .connection()
            .prepare(
                "SELECT id, session_time_s, event_type, note, velocity, control, value, \
                 pad, hihat_cc4, position_cc \
                 FROM raw_events WHERE session_id = ?1 ORDER BY id",
            )
            .unwrap();
        let rows = stmt
            .query_map(params![session_id], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                    row.get(8)?,
                    row.get(9)?,
                ))
            })
            .unwrap();
        rows.map(|row| row.unwrap()).collect()
    }

    #[test]
    fn checkpoint_monitor_session_upserts_metadata_and_appends_raw_events() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut summary = make_summary("check-monitor");
        summary.started_at = "2026-01-01T12:00:00Z".to_string();
        summary.ended_at = "2026-01-01T12:10:00Z".to_string();
        let initial_pads = vec![
            make_pad_stats("kick", "kick", 100),
            make_pad_stats("snare_head", "snare", 50),
        ];
        let initial_events = vec![
            MidiEvent::Hit(HitEvent {
                timestamp_ns: 1_000_000_000,
                session_time_s: 1.0,
                note: 38,
                velocity: 104,
                pad: "snare_head".to_string(),
                group: "snare".to_string(),
                zone: "head".to_string(),
                hihat_cc4: Some(70),
                position_cc: Some(64),
            }),
            MidiEvent::Pedal(PedalEvent {
                timestamp_ns: 1_500_000_000,
                session_time_s: 1.5,
                control: 4,
                value: 72,
            }),
        ];

        store
            .checkpoint_monitor_session(&summary, &initial_pads, &initial_events)
            .unwrap();
        let original_raw_rows = raw_event_snapshot(&store, "check-monitor");
        assert_eq!(original_raw_rows.len(), 2);

        // Update every mutable summary field and append new events.
        let mut updated = summary.clone();
        updated.profile = "yamaha_dtx".to_string();
        updated.ended_at = "2026-01-01T12:20:00Z".to_string();
        updated.duration_s = 1200.0;
        updated.total_hits = 3;
        updated.bpm_start = Some(101.0);
        updated.bpm_peak = Some(132.0);
        updated.mean_jitter_ms = Some(9.5);
        updated.ghost_ratio = Some(0.2);
        updated.hand_balance = Some(0.51);
        updated.fatigue_onset_s = Some(650.0);
        updated.notes = "updated monitor".to_string();
        updated.chart_id = Some("chart-x".to_string());
        updated.next_step = "slow down".to_string();
        let updated_pads = vec![
            make_pad_stats("snare_head", "snare", 150),
            make_pad_stats("hihat_closed", "hihat", 25),
        ];
        let appended_events = vec![
            MidiEvent::Choke(ChokeEvent {
                timestamp_ns: 3_000_000_000,
                session_time_s: 3.0,
                note: 49,
                pad: "crash1_bow".to_string(),
                pressure: 60,
            }),
            MidiEvent::Hit(HitEvent {
                timestamp_ns: 4_000_000_000,
                session_time_s: 4.0,
                note: 36,
                velocity: 110,
                pad: "kick".to_string(),
                group: "kick".to_string(),
                zone: "head".to_string(),
                hihat_cc4: None,
                position_cc: None,
            }),
        ];

        store
            .checkpoint_monitor_session(&updated, &updated_pads, &appended_events)
            .unwrap();

        assert_eq!(
            store.list_sessions(None, None, Some("monitor"), 100).unwrap().len(),
            1
        );
        let record = store.get_session("check-monitor").unwrap().unwrap();
        let mut expected_summary = updated;
        expected_summary.started_at = "2026-01-01T12:00:00+00:00".to_string();
        expected_summary.ended_at = "2026-01-01T12:20:00+00:00".to_string();
        assert_eq!(record.summary, expected_summary);
        assert_eq!(record.pad_stats, updated_pads);
        assert_eq!(record.raw_event_count, 4);

        let all_raw_rows = raw_event_snapshot(&store, "check-monitor");
        assert_eq!(all_raw_rows.len(), 4);
        // Original rows keep their ids and values untouched; new rows append.
        assert_eq!(&all_raw_rows[..2], original_raw_rows.as_slice());
        assert!(all_raw_rows[0].0 < all_raw_rows[2].0);
        assert_eq!(all_raw_rows[2].2, "choke");
        assert_eq!(all_raw_rows[2].3, Some(49));
        assert_eq!(all_raw_rows[2].6, Some(60));
        assert_eq!(all_raw_rows[2].7.as_deref(), Some("crash1_bow"));
        assert_eq!(all_raw_rows[3].2, "hit");
        assert_eq!(all_raw_rows[3].3, Some(36));
        assert_eq!(all_raw_rows[3].4, Some(110));
        assert_eq!(all_raw_rows[3].7.as_deref(), Some("kick"));

        let loaded = store.load_raw_events("check-monitor", None).unwrap();
        let kinds: Vec<&str> = loaded
            .iter()
            .map(|event| match event {
                MidiEvent::Hit(_) => "hit",
                MidiEvent::Pedal(_) => "pedal",
                MidiEvent::Choke(_) => "choke",
            })
            .collect();
        assert_eq!(kinds, vec!["hit", "pedal", "choke", "hit"]);
    }

    #[test]
    fn checkpoint_monitor_session_rolls_back_on_raw_event_failure() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("rollback-monitor");
        let initial_pads = vec![make_pad_stats("kick", "kick", 10)];
        let initial_events = vec![make_raw_events().remove(0)];
        store
            .checkpoint_monitor_session(&summary, &initial_pads, &initial_events)
            .unwrap();
        let original_rows = raw_event_snapshot(&store, "rollback-monitor");

        store
            .connection()
            .execute_batch(
                "CREATE TRIGGER fail_raw_insert BEFORE INSERT ON raw_events \
                 BEGIN SELECT RAISE(ABORT, 'forced raw failure'); END;",
            )
            .unwrap();

        let mut updated = summary.clone();
        updated.ended_at = "2026-01-01T12:30:00+00:00".to_string();
        updated.duration_s = 1800.0;
        updated.total_hits = 99;
        updated.notes = "should roll back".to_string();
        updated.next_step = "retry".to_string();
        let updated_pads = vec![make_pad_stats("snare_head", "snare", 99)];
        let new_events = make_raw_events();
        let error = store
            .checkpoint_monitor_session(&updated, &updated_pads, &new_events)
            .unwrap_err();
        assert!(matches!(error, StorageError::Sql(_)), "{error:?}");

        let after_failure = store.get_session("rollback-monitor").unwrap().unwrap();
        assert_eq!(after_failure.summary, summary);
        assert_eq!(after_failure.pad_stats, initial_pads);
        assert_eq!(after_failure.raw_event_count, initial_events.len());
        assert_eq!(
            raw_event_snapshot(&store, "rollback-monitor"),
            original_rows
        );
        assert_eq!(
            store.list_sessions(None, None, Some("monitor"), 100).unwrap().len(),
            1
        );

        store
            .connection()
            .execute_batch("DROP TRIGGER fail_raw_insert;")
            .unwrap();
        store
            .checkpoint_monitor_session(&updated, &updated_pads, &new_events)
            .unwrap();

        let recovered = store.get_session("rollback-monitor").unwrap().unwrap();
        assert_eq!(recovered.summary, updated);
        assert_eq!(recovered.pad_stats, updated_pads);
        assert_eq!(recovered.raw_event_count, initial_events.len() + new_events.len());
        assert_eq!(
            store.list_sessions(None, None, Some("monitor"), 100).unwrap().len(),
            1
        );
        let rows = raw_event_snapshot(&store, "rollback-monitor");
        assert_eq!(&rows[..original_rows.len()], original_rows.as_slice());
        assert_eq!(rows.len(), initial_events.len() + new_events.len());
        // Retry appended exactly once, no duplicates from the failed attempt.
        assert_eq!(rows.last().unwrap().2, "choke");
    }

    #[test]
    fn checkpoint_monitor_session_rejects_non_monitor_mode() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut drill = make_summary("not-monitor");
        drill.mode = "drill".to_string();
        let error = store
            .checkpoint_monitor_session(&drill, &[], &[])
            .unwrap_err();
        assert!(matches!(error, StorageError::InvalidArgument(_)), "{error:?}");

        let mut bogus = make_summary("bogus-mode");
        bogus.mode = "bogus".to_string();
        let error = store
            .checkpoint_monitor_session(&bogus, &[], &[])
            .unwrap_err();
        assert!(matches!(error, StorageError::InvalidArgument(_)), "{error:?}");
        assert!(store
            .get_session("not-monitor")
            .unwrap()
            .is_none());
        assert!(store.get_session("bogus-mode").unwrap().is_none());
        assert!(store
            .list_sessions(None, None, None, 100)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn checkpoint_monitor_session_refuses_to_overwrite_drill_session() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let drill_summary = make_summary("shared-id");
        let mut drill_summary = drill_summary;
        drill_summary.mode = "drill".to_string();
        drill_summary.notes = "original drill".to_string();
        let drill_pads = vec![make_pad_stats("snare_head", "snare", 32)];
        let drill_bars = vec![make_drill_bar(0)];
        store
            .save_session(&drill_summary, &drill_pads, &drill_bars, &[], &[])
            .unwrap();
        let before = store.get_session("shared-id").unwrap().unwrap();

        let monitor_summary = make_summary("shared-id");
        let monitor_pads = vec![make_pad_stats("kick", "kick", 99)];
        let error = store
            .checkpoint_monitor_session(&monitor_summary, &monitor_pads, &make_raw_events())
            .unwrap_err();
        assert!(matches!(error, StorageError::InvalidArgument(_)), "{error:?}");
        assert!(error.to_string().contains("drill"));

        let after = store.get_session("shared-id").unwrap().unwrap();
        assert_eq!(after, before);
        assert_eq!(after.summary.mode, "drill");
        assert_eq!(after.summary.notes, "original drill");
        assert_eq!(after.pad_stats, drill_pads);
        assert_eq!(after.drill_bars, drill_bars);
        assert_eq!(after.raw_event_count, 0);
    }

    #[test]
    fn checkpoint_monitor_session_persists_and_preserves_audio_path() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut summary = make_summary("audio-linked");
        summary.audio_path = Some("/tmp/recordings/audio-linked.wav".to_string());
        store
            .checkpoint_monitor_session(&summary, &[], &[])
            .unwrap();
        assert_eq!(
            store
                .get_session("audio-linked")
                .unwrap()
                .unwrap()
                .summary
                .audio_path
                .as_deref(),
            Some("/tmp/recordings/audio-linked.wav")
        );

        // Subsequent checkpoint with audio_path = None must NOT erase the link.
        let mut updated = summary.clone();
        updated.audio_path = None;
        updated.total_hits = 600;
        store
            .checkpoint_monitor_session(&updated, &[], &[])
            .unwrap();
        let loaded = store.get_session("audio-linked").unwrap().unwrap();
        assert_eq!(loaded.summary.total_hits, 600);
        assert_eq!(
            loaded.summary.audio_path.as_deref(),
            Some("/tmp/recordings/audio-linked.wav")
        );
    }

    #[test]
    fn song_library_fingerprints_and_takes_roundtrip_and_cascade() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let s1 = make_summary("song-s1");
        store.save_session(&s1, &[], &[], &[], &[]).unwrap();

        let song = SongRecord {
            song_id: "back-in-black".to_string(),
            title: "Back in Black".to_string(),
            artist: "AC/DC".to_string(),
            duration_s: Some(255.0),
            bpm: Some(92.0),
            source_path: Some("/tmp/bib.wav".to_string()),
            created_at: "2026-12-27T05:00:00Z".to_string(),
            updated_at: "2026-12-27T05:00:00Z".to_string(),
        };
        store.upsert_song(&song).unwrap();
        assert_eq!(store.list_songs().unwrap().len(), 1);

        // Re-upserting with an empty artist must preserve the stored artist.
        let mut blank_artist = song.clone();
        blank_artist.artist = String::new();
        store.upsert_song(&blank_artist).unwrap();
        assert_eq!(
            store.get_song("back-in-black").unwrap().unwrap().artist,
            "AC/DC"
        );

        let fp_id = store
            .add_song_fingerprint("back-in-black", "ref", 255.0, 2, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
            .unwrap();
        assert!(fp_id > 0);
        assert_eq!(store.list_song_fingerprints().unwrap().len(), 1);

        let take = SessionTakeRecord {
            take_index: 0,
            start_s: 0.0,
            end_s: 45.0,
            active_duration_s: 45.0,
            hit_count: 180,
            estimated_bpm: Some(92.5),
            ioi_jitter_ms: Some(11.0),
            mean_velocity: Some(78.0),
            ghost_ratio: Some(0.2),
            song_id: Some("back-in-black".to_string()),
            song_offset_s: Some(12.5),
            match_confidence: Some(0.45),
        };
        store.replace_session_takes("song-s1", &[take.clone()]).unwrap();
        assert_eq!(store.list_session_takes("song-s1").unwrap(), vec![take]);
        assert_eq!(store.list_takes_for_song("back-in-black").unwrap().len(), 1);

        // Deleting song cascades fingerprints and nulls out take.song_id (preserving take).
        assert!(store.delete_song("back-in-black").unwrap());
        assert!(store.list_song_fingerprints().unwrap().is_empty());
        let after = store.list_session_takes("song-s1").unwrap();
        assert_eq!(after.len(), 1);
        assert!(after[0].song_id.is_none());
    }

    #[test]
    fn drill_session_roundtrip_with_hits_and_cascade_delete() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut summary = make_summary("drill-1");
        summary.mode = "drill".to_string();
        summary.bpm_start = None;
        summary.bpm_peak = None;
        summary.mean_jitter_ms = None;
        summary.ghost_ratio = None;
        summary.hand_balance = None;
        summary.fatigue_onset_s = None;
        summary.notes = String::new();
        summary.chart_id = Some("rock-beat".to_string());
        summary.next_step = "slow down".to_string();

        let pad_stats = vec![make_pad_stats("snare_head", "snare", 64)];
        let mut bar0 = make_drill_bar(0);
        bar0.hand_balance_ratio = None;
        let drill_bars = vec![bar0, make_drill_bar(1)];
        let raw_events = vec![make_raw_events().remove(0)];
        let drill_hits = vec![
            make_drill_hit("drill-1", 1, Some(0.5)),
            make_drill_hit("drill-1", 0, Some(0.0)),
            make_drill_hit("drill-1", 2, None),
        ];

        store
            .save_session(
                &summary,
                &pad_stats,
                &drill_bars,
                &raw_events,
                &drill_hits,
            )
            .unwrap();

        let record = store.get_session("drill-1").unwrap().unwrap();
        assert_eq!(record.summary, summary);
        assert_eq!(record.pad_stats, pad_stats);
        assert_eq!(record.drill_bars, drill_bars);
        assert_eq!(record.drill_bars[0].hand_balance_ratio, None);
        assert_eq!(record.raw_event_count, 1);

        let loaded_hits = store.load_drill_hits("drill-1").unwrap();
        assert_eq!(
            loaded_hits
                .iter()
                .map(|hit| hit.slot_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(loaded_hits[1].expected_offset_beats, Some(0.5));
        assert_eq!(loaded_hits[2].expected_offset_beats, None);
        assert_eq!(store.load_sticking_samples().unwrap().len(), 3);

        assert!(store.delete_session("drill-1").unwrap());
        assert!(store.get_session("drill-1").unwrap().is_none());
        for table in ["pad_stats", "drill_bars", "raw_events", "drill_hits"] {
            let count: i64 = store
                .connection()
                .query_row(
                    &format!("SELECT COUNT(*) FROM {table} WHERE session_id = 'drill-1'"),
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 0, "child rows remained in {table}");
        }
        assert!(!store.delete_session("drill-1").unwrap());
    }

    #[test]
    fn duplicate_session_is_atomic_and_invalid_mode_is_rejected() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("duplicate");
        let pads = vec![make_pad_stats("kick", "kick", 120)];
        store
            .save_session(&summary, &pads, &[], &[], &[])
            .unwrap();

        let error = store
            .save_session(
                &summary,
                &[make_pad_stats("snare_head", "snare", 50)],
                &[make_drill_bar(0)],
                &make_raw_events(),
                &[make_drill_hit("duplicate", 0, Some(0.0))],
            )
            .unwrap_err();
        assert!(matches!(error, StorageError::Sql(_)), "{error:?}");

        let record = store.get_session("duplicate").unwrap().unwrap();
        assert_eq!(record.pad_stats.len(), 1);
        assert_eq!(record.pad_stats[0].pad, "kick");
        assert!(record.drill_bars.is_empty());
        assert_eq!(record.raw_event_count, 0);
        assert_eq!(store.list_sessions(None, None, None, 100).unwrap().len(), 1);

        let mut bogus = make_summary("bogus");
        bogus.mode = "bogus".to_string();
        let error = store
            .save_session(&bogus, &[], &[], &[], &[])
            .unwrap_err();
        assert!(matches!(error, StorageError::Sql(_)), "{error:?}");
        assert_eq!(store.list_sessions(None, None, None, 100).unwrap().len(), 1);
    }

    #[test]
    fn list_sessions_filters_windows_limit_and_modes() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let now = Utc::now();
        let base = now - Duration::hours(3);
        store
            .save_session(
                &summary_at("recent", "monitor", base),
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap();
        store
            .save_session(
                &summary_at("yesterday", "monitor", now - Duration::days(1)),
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap();
        store
            .save_session(
                &summary_at("old", "drill", now - Duration::days(10)),
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap();

        let ids = |sessions: Vec<SessionSummary>| -> Vec<String> {
            sessions.into_iter().map(|item| item.session_id).collect()
        };
        assert_eq!(
            ids(store.list_sessions(None, None, None, 100).unwrap()),
            vec!["recent", "yesterday", "old"]
        );
        assert_eq!(
            ids(store.list_sessions(None, Some("7d"), None, 100).unwrap()),
            vec!["recent", "yesterday"]
        );
        assert_eq!(
            ids(store.list_sessions(None, Some("24h"), None, 100).unwrap()),
            vec!["recent"]
        );
        assert_eq!(
            ids(store.list_sessions(None, Some("2w"), None, 100).unwrap()),
            vec!["recent", "yesterday", "old"]
        );
        assert!(store
            .list_sessions(None, Some("90m"), None, 100)
            .unwrap()
            .is_empty());

        assert_eq!(
            ids(store
                .list_sessions(Some(now - Duration::days(2)), None, None, 100)
                .unwrap()),
            vec!["recent", "yesterday"]
        );
        assert_eq!(
            store.list_sessions(None, None, None, 2).unwrap().len(),
            2
        );
        assert!(store
            .list_sessions(None, None, None, 0)
            .unwrap()
            .is_empty());

        assert_eq!(
            ids(store
                .list_sessions(None, None, Some("drill"), 100)
                .unwrap()),
            vec!["old"]
        );
        assert_eq!(
            ids(store
                .list_sessions(None, None, Some("monitor"), 100)
                .unwrap()),
            vec!["recent", "yesterday"]
        );

        let error = store
            .list_sessions(None, Some("seven days"), None, 100)
            .unwrap_err();
        assert!(matches!(error, StorageError::InvalidArgument(_)));
        let error = store
            .list_sessions(None, None, Some("bogus"), 100)
            .unwrap_err();
        assert!(error.to_string().contains("invalid mode"));
    }

    #[test]
    fn aggregate_stats_windows_modes_trends_and_top_pads() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let now = Utc::now();

        let mut s1 = summary_at("s1", "monitor", now - Duration::days(3));
        s1.duration_s = 60.0;
        s1.total_hits = 100;
        s1.bpm_peak = Some(90.0);
        s1.mean_jitter_ms = Some(5.0);
        s1.ghost_ratio = Some(0.1);
        s1.hand_balance = Some(0.5);
        store
            .save_session(
                &s1,
                &[
                    make_pad_stats("kick", "kick", 60),
                    make_pad_stats("snare_head", "snare", 40),
                ],
                &[],
                &[],
                &[],
            )
            .unwrap();

        let mut s2 = summary_at("s2", "monitor", now - Duration::days(2));
        s2.duration_s = 120.0;
        s2.total_hits = 200;
        s2.bpm_peak = Some(100.0);
        s2.mean_jitter_ms = Some(7.0);
        s2.ghost_ratio = Some(0.2);
        s2.hand_balance = Some(0.6);
        store
            .save_session(
                &s2,
                &[
                    make_pad_stats("kick", "kick", 100),
                    make_pad_stats("snare_head", "snare", 80),
                    make_pad_stats("hihat_closed", "hihat", 20),
                ],
                &[],
                &[],
                &[],
            )
            .unwrap();

        let mut s3 = summary_at("s3", "drill", now - Duration::days(1));
        s3.duration_s = 30.0;
        s3.total_hits = 50;
        s3.bpm_peak = None;
        s3.mean_jitter_ms = None;
        s3.ghost_ratio = None;
        s3.hand_balance = None;
        store
            .save_session(
                &s3,
                &[make_pad_stats("snare_head", "snare", 50)],
                &[make_drill_bar(0)],
                &[],
                &[],
            )
            .unwrap();

        let mut outside = summary_at("outside", "monitor", now - Duration::days(10));
        outside.total_hits = 999;
        outside.bpm_peak = Some(200.0);
        outside.mean_jitter_ms = Some(99.0);
        store
            .save_session(&outside, &[], &[], &[], &[])
            .unwrap();

        let stats = store.aggregate_stats(Some("7d"), None).unwrap();
        assert_eq!(stats.session_count, 3);
        assert_eq!(stats.total_hits, 350);
        assert!((stats.total_duration_s - 210.0).abs() < 1e-9);
        assert_eq!(stats.peak_bpm, Some(100.0));
        assert!((stats.avg_jitter_ms.unwrap() - 6.0).abs() < 1e-9);
        assert!((stats.avg_ghost_ratio.unwrap() - 0.15).abs() < 1e-9);
        assert!((stats.avg_hand_balance.unwrap() - 0.55).abs() < 1e-9);
        assert_eq!(stats.jitter_trend, vec![5.0, 7.0]);
        assert_eq!(stats.bpm_trend, vec![90.0, 100.0]);
        assert_eq!(
            stats
                .sessions
                .iter()
                .map(|item| item.session_id.as_str())
                .collect::<Vec<_>>(),
            vec!["s3", "s2", "s1"]
        );
        assert_eq!(
            stats.top_pads,
            vec![
                ("snare_head".to_string(), 170),
                ("kick".to_string(), 160),
                ("hihat_closed".to_string(), 20),
            ]
        );

        let monitor = store.aggregate_stats(Some("7d"), Some("monitor")).unwrap();
        assert_eq!(monitor.session_count, 2);
        assert_eq!(monitor.total_hits, 300);
        assert_eq!(monitor.peak_bpm, Some(100.0));
        assert_eq!(monitor.jitter_trend, vec![5.0, 7.0]);
        assert_eq!(
            monitor.top_pads,
            vec![
                ("kick".to_string(), 160),
                ("snare_head".to_string(), 120),
                ("hihat_closed".to_string(), 20),
            ]
        );
        assert!(monitor.sessions.iter().all(|item| item.mode == "monitor"));

        let all_time = store.aggregate_stats(None, None).unwrap();
        assert_eq!(all_time.session_count, 4);
        assert_eq!(all_time.total_hits, 1349);
        assert_eq!(all_time.peak_bpm, Some(200.0));

        let json = serde_json::to_value(&all_time).unwrap();
        for key in [
            "session_count",
            "total_hits",
            "total_duration_s",
            "peak_bpm",
            "avg_jitter_ms",
            "avg_ghost_ratio",
            "avg_hand_balance",
            "jitter_trend",
            "bpm_trend",
            "sessions",
            "top_pads",
        ] {
            assert!(json.get(key).is_some(), "missing aggregate key {key}");
        }

        assert!(store
            .aggregate_stats(Some("7d"), Some("bogus"))
            .is_err());
        assert!(store.aggregate_stats(Some("nope"), None).is_err());
    }

    #[test]
    fn aggregate_stats_empty_store() {
        let store = SessionStore::open_in_memory().unwrap();
        let stats = store.aggregate_stats(Some("7d"), None).unwrap();
        assert_eq!(stats.session_count, 0);
        assert_eq!(stats.total_hits, 0);
        assert_eq!(stats.total_duration_s, 0.0);
        assert_eq!(stats.peak_bpm, None);
        assert_eq!(stats.avg_jitter_ms, None);
        assert_eq!(stats.avg_ghost_ratio, None);
        assert_eq!(stats.avg_hand_balance, None);
        assert!(stats.jitter_trend.is_empty());
        assert!(stats.bpm_trend.is_empty());
        assert!(stats.sessions.is_empty());
        assert!(stats.top_pads.is_empty());
    }

    #[test]
    fn raw_events_persist_and_reconstruct_typed_events() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("raw");
        let mut raw_events = make_raw_events();
        raw_events.push(MidiEvent::Hit(HitEvent {
            timestamp_ns: 2_500_000_000,
            session_time_s: 2.5,
            note: 42,
            velocity: 80,
            pad: "custompad".to_string(),
            group: "ignored".to_string(),
            zone: "ignored".to_string(),
            hihat_cc4: Some(45),
            position_cc: None,
        }));
        raw_events.push(MidiEvent::Hit(HitEvent {
            timestamp_ns: 2_750_000_000,
            session_time_s: 2.75,
            note: 42,
            velocity: 81,
            pad: "hihat_closed_bow".to_string(),
            group: "ignored".to_string(),
            zone: "ignored".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }));
        store
            .save_session(&summary, &[], &[], &raw_events, &[])
            .unwrap();

        {
            let conn = store.connection();
            let mut stmt = conn
                .prepare(
                    "SELECT event_type, session_time_s, note, velocity, control, value, pad \
                     FROM raw_events WHERE session_id = ? ORDER BY id",
                )
                .unwrap();
            let rows: Vec<(String, f64, Option<i32>, Option<i32>, Option<i32>, Option<i32>, Option<String>)> = stmt
                .query_map(params!["raw"], |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                    ))
                })
                .unwrap()
                .map(|row| row.unwrap())
                .collect();
            assert_eq!(rows[0].0, "hit");
            assert_eq!(rows[0].1, 1.0);
            assert_eq!(rows[0].2, Some(38));
            assert_eq!(rows[0].3, Some(104));
            assert_eq!(rows[1].0, "pedal");
            assert_eq!(rows[1].4, Some(4));
            assert_eq!(rows[1].5, Some(72));
            assert_eq!(rows[2].0, "choke");
            assert_eq!(rows[2].5, Some(55));
            assert_eq!(rows[2].6.as_deref(), Some("crash"));
        }

        let loaded = store.load_raw_events("raw", None).unwrap();
        assert_eq!(loaded.len(), 5);
        match &loaded[0] {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.timestamp_ns, 1_000_000_000);
                assert_eq!(hit.session_time_s, 1.0);
                assert_eq!(hit.note, 38);
                assert_eq!(hit.velocity, 104);
                assert_eq!(hit.pad, "snare_head");
                assert_eq!(hit.group, "snare");
                assert_eq!(hit.zone, "head");
                assert_eq!(hit.hihat_cc4, None);
                assert_eq!(hit.position_cc, Some(64));
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match &loaded[1] {
            MidiEvent::Pedal(pedal) => {
                assert_eq!(pedal.timestamp_ns, 1_500_000_000);
                assert_eq!(pedal.session_time_s, 1.5);
                assert_eq!(pedal.control, 4);
                assert_eq!(pedal.value, 72);
            }
            other => panic!("expected pedal, got {other:?}"),
        }
        match &loaded[2] {
            MidiEvent::Choke(choke) => {
                assert_eq!(choke.timestamp_ns, 2_000_000_000);
                assert_eq!(choke.note, 49);
                assert_eq!(choke.pad, "crash");
                assert_eq!(choke.pressure, 55);
            }
            other => panic!("expected choke, got {other:?}"),
        }
        match &loaded[3] {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.pad, "custompad");
                assert_eq!(hit.group, "custompad");
                assert_eq!(hit.zone, "unknown");
                assert_eq!(hit.hihat_cc4, Some(45));
                assert_eq!(hit.position_cc, None);
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match &loaded[4] {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.group, "hihat");
                assert_eq!(hit.zone, "closed_bow");
            }
            other => panic!("expected hit, got {other:?}"),
        }

        let mut notes = BTreeMap::new();
        notes.insert(
            38,
            PadSpec {
                pad: "snare_head".to_string(),
                group: "snare".to_string(),
                zone: "head".to_string(),
                min_velocity: 0,
            },
        );
        notes.insert(
            42,
            PadSpec {
                pad: "hihat_closed_bow".to_string(),
                group: "hihat".to_string(),
                zone: "closed_bow".to_string(),
                min_velocity: 0,
            },
        );
        let profile = KitProfile {
            name: "test".to_string(),
            description: String::new(),
            device_match: vec![],
            hihat_cc: 4,
            hihat_invert: false,
            positional_cc: None,
            choke_aftertouch: true,
            notes,
            hihat_cc_max: 127,
        };
        let profiled = store.load_raw_events("raw", Some(&profile)).unwrap();
        match &profiled[3] {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.pad, "hihat_closed_bow");
                assert_eq!(hit.group, "hihat");
                assert_eq!(hit.zone, "closed_bow");
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match &profiled[4] {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.pad, "hihat_closed_bow");
                assert_eq!(hit.group, "hihat");
            }
            other => panic!("expected hit, got {other:?}"),
        }

        // Unknown event types are skipped during reconstruction.
        store
            .connection()
            .execute(
                "INSERT INTO raw_events (session_id, session_time_s, event_type, note) \
                 VALUES (?1, ?2, ?3, ?4)",
                params!["raw", 9.0, "unknown", 60],
            )
            .unwrap();
        let loaded = store.load_raw_events("raw", None).unwrap();
        assert_eq!(loaded.len(), 5);

        let mut empty = make_summary("empty-raw");
        empty.mode = "drill".to_string();
        store
            .save_session(&empty, &[], &[], &[], &[])
            .unwrap();
        assert!(store.load_raw_events("empty-raw", None).unwrap().is_empty());
    }

    #[test]
    fn chart_crud_overwrite_listing_and_delete() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let chart = make_chart("Rock Beat");
        let saved = store.save_chart(&chart, false).unwrap();
        assert_eq!(saved.id, "rock-beat");
        assert_eq!(saved.events, chart.events);
        assert_eq!(saved.tags, chart.tags);

        assert_eq!(store.get_chart("rock-beat").unwrap(), Some(saved.clone()));
        assert_eq!(store.get_chart("ROCK-BEAT").unwrap(), Some(saved.clone()));
        assert_eq!(store.get_chart("rock beat").unwrap(), Some(saved.clone()));
        assert_eq!(store.get_chart("missing").unwrap(), None);
        assert_eq!(
            store.resolve_chart_id("Rock Beat").unwrap(),
            Some("rock-beat".to_string())
        );
        assert_eq!(store.resolve_chart_id("missing").unwrap(), None);
        assert_eq!(store.get_chart("  ").unwrap(), None);

        let error = store.save_chart(&chart, false).unwrap_err();
        assert!(matches!(error, StorageError::AlreadyExists(_)), "{error:?}");
        assert!(error
            .to_string()
            .contains("chart already exists: rock-beat"));

        let mut updated = make_chart("Rock Beat");
        updated.description = "updated".to_string();
        updated.bars = 1;
        updated.events = vec![ChartEvent {
            bar: 0,
            beat_offset: 0.0,
            target_group: "snare".to_string(),
            target_pad: "snare_head".to_string(),
            sticking: "R".to_string(),
            accent: false,
            ghost: false,
            midi_note: 38,
            velocity: None,
            duration_beats: 0.25,
        }];
        let saved_again = store.save_chart(&updated, true).unwrap();
        assert_eq!(saved_again.id, "rock-beat");
        let loaded = store.get_chart("rock-beat").unwrap().unwrap();
        assert_eq!(loaded.description, "updated");
        assert_eq!(loaded.bars, 1);
        assert_eq!(loaded.events.len(), 1);
        let (created_at, updated_at): (String, String) = store
            .connection()
            .query_row(
                "SELECT created_at, updated_at FROM charts WHERE id = 'rock-beat'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert!(created_at <= updated_at);

        let mut explicit = make_chart("Zed");
        explicit.id = "custom-id".to_string();
        let explicit = store.save_chart(&explicit, false).unwrap();
        assert_eq!(explicit.id, "custom-id");
        let alpha = store.save_chart(&make_chart("Alpha"), false).unwrap();
        assert_eq!(alpha.id, "alpha");

        let charts = store.list_charts().unwrap();
        let names: Vec<String> = charts
            .iter()
            .map(|item| item.name.to_lowercase())
            .collect();
        let mut sorted_names = names.clone();
        sorted_names.sort();
        assert_eq!(names, sorted_names);
        assert_eq!(
            charts.iter().map(|item| item.id.as_str()).collect::<Vec<_>>(),
            vec!["alpha", "rock-beat", "custom-id"]
        );

        assert!(store.delete_chart("alpha").unwrap());
        assert!(!store.delete_chart("alpha").unwrap());
        assert!(!store.delete_chart("missing").unwrap());
        assert_eq!(store.get_chart("alpha").unwrap(), None);
        assert!(store.delete_chart("Zed").unwrap());
        assert_eq!(store.get_chart("custom-id").unwrap(), None);
    }

    #[test]
    fn chart_validation_roundtrip_and_json_fields() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut bad = make_chart("Bad");
        bad.bars = 0;
        let error = store.save_chart(&bad, false).unwrap_err();
        assert!(matches!(error, StorageError::Validation(_)), "{error:?}");
        assert!(error.to_string().contains("bars"));
        assert!(store.list_charts().unwrap().is_empty());

        let mut out_of_range = make_chart("Out");
        out_of_range.events[0].bar = 5;
        let error = store.save_chart(&out_of_range, false).unwrap_err();
        assert!(error.to_string().contains("out of range"));

        let mut chart = make_chart("Round Trip");
        chart.id = "round-trip".to_string();
        chart.tempo_bpm = Some(123.5);
        chart.page = Some(42);
        chart.source_path = Some("/tmp/song.musicxml".to_string());
        chart.tags = vec!["rock".to_string(), "odd-meter".to_string()];
        chart.notes = "keep me".to_string();
        let saved = store.save_chart(&chart, false).unwrap();
        assert_eq!(saved, chart);
        let loaded = store.get_chart("round-trip").unwrap().unwrap();
        assert_eq!(loaded, chart);
        assert_eq!(loaded.events[1].velocity, Some(80));
        assert_eq!(loaded.events[2].ghost, true);
        assert_eq!(loaded.tags, vec!["rock", "odd-meter"]);

        let mut nullable = make_chart("Nullable");
        nullable.tempo_bpm = None;
        nullable.page = None;
        nullable.source_path = None;
        nullable.events.clear();
        nullable.tags.clear();
        let saved = store.save_chart(&nullable, false).unwrap();
        assert_eq!(saved.id, "nullable");
        assert_eq!(store.get_chart("nullable").unwrap().unwrap(), saved);
    }

    #[test]
    fn chart_ambiguity_for_names_and_case_insensitive_ids() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let mut a = make_chart("Same");
        a.id = "chart-a".to_string();
        let mut b = make_chart("Same");
        b.id = "chart-b".to_string();
        store.save_chart(&a, false).unwrap();
        store.save_chart(&b, false).unwrap();

        let error = store.get_chart("same").unwrap_err();
        assert!(matches!(error, StorageError::AmbiguousChart(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("ambiguous"), "{message}");
        assert!(message.contains("chart-a"), "{message}");
        assert!(message.contains("chart-b"), "{message}");
        assert!(matches!(
            store.delete_chart("same").unwrap_err(),
            StorageError::AmbiguousChart(_)
        ));
        assert!(matches!(
            store.list_sessions_for_chart("same").unwrap_err(),
            StorageError::AmbiguousChart(_)
        ));
        assert!(store.get_chart("chart-a").unwrap().is_some());
        assert!(store.get_chart("chart-b").unwrap().is_some());

        let mut upper = make_chart("Upper Id");
        upper.id = "Dup".to_string();
        let mut lower = make_chart("Lower Id");
        lower.id = "dup".to_string();
        store.save_chart(&upper, false).unwrap();
        store.save_chart(&lower, false).unwrap();
        let error = store.get_chart("DUP").unwrap_err();
        assert!(matches!(error, StorageError::AmbiguousChart(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("chart id"), "{message}");
        assert!(message.contains("Dup"), "{message}");
        assert!(message.contains("dup"), "{message}");
    }

    #[test]
    fn list_sessions_for_chart_resolves_ids_names_and_orphans() {
        let mut store = SessionStore::open_in_memory().unwrap();
        store.save_chart(&make_chart("Rock Beat"), false).unwrap();
        let now = Utc::now();

        let mut older = summary_at("older", "drill", now - Duration::minutes(2));
        older.chart_id = Some("rock-beat".to_string());
        older.next_step = "slow down".to_string();
        store
            .save_session(&older, &[], &[], &[], &[])
            .unwrap();
        let mut newer = summary_at("newer", "drill", now - Duration::minutes(1));
        newer.chart_id = Some("rock-beat".to_string());
        store
            .save_session(&newer, &[], &[], &[], &[])
            .unwrap();
        let mut orphan = summary_at("orphan", "drill", now);
        orphan.chart_id = Some("ghost".to_string());
        store
            .save_session(&orphan, &[], &[], &[], &[])
            .unwrap();

        let ids = |sessions: Vec<SessionSummary>| -> Vec<String> {
            sessions.into_iter().map(|item| item.session_id).collect()
        };
        assert_eq!(
            ids(store.list_chart_sessions("rock-beat").unwrap()),
            vec!["newer", "older"]
        );
        assert!(store.list_chart_sessions("missing").unwrap().is_empty());
        assert_eq!(
            ids(store.list_sessions_for_chart("rock-beat").unwrap()),
            vec!["newer", "older"]
        );
        assert_eq!(
            ids(store.list_sessions_for_chart("Rock Beat").unwrap()),
            vec!["newer", "older"]
        );
        assert!(store
            .list_sessions_for_chart("missing")
            .unwrap()
            .is_empty());
        assert_eq!(
            ids(store.list_sessions_for_chart("ghost").unwrap()),
            vec!["orphan"]
        );

        let payload: serde_json::Value =
            serde_json::from_str(&store.export_session_json("older", None, true).unwrap())
                .unwrap();
        assert_eq!(payload["summary"]["chart_id"], "rock-beat");
        assert_eq!(payload["summary"]["next_step"], "slow down");
    }

    #[test]
    fn export_session_json_shapes_files_and_missing_errors() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("export");
        let pads = vec![make_pad_stats("kick", "kick", 120)];
        let bars = vec![make_drill_bar(0)];
        let raw_events = make_raw_events();
        store
            .save_session(&summary, &pads, &bars, &raw_events, &[])
            .unwrap();

        let text = store.export_session_json("export", None, true).unwrap();
        let payload: serde_json::Value = serde_json::from_str(&text).unwrap();
        let keys: std::collections::HashSet<String> =
            payload.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, chart_payload_keys().into_iter().collect());
        assert_eq!(
            payload["summary"],
            serde_json::to_value(&summary).unwrap()
        );
        assert_eq!(
            payload["pad_stats"],
            serde_json::to_value(&pads).unwrap()
        );
        assert_eq!(
            payload["drill_bars"],
            serde_json::to_value(&bars).unwrap()
        );
        let events = payload["raw_events"].as_array().unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["event_type"], "hit");
        assert_eq!(events[0]["session_time_s"], 1.0);
        assert_eq!(events[0]["note"], 38);
        assert_eq!(events[0]["velocity"], 104);
        assert_eq!(events[0]["pad"], "snare_head");
        assert_eq!(events[0]["position_cc"], 64);
        assert!(events[0].get("pressure").is_none());
        assert_eq!(events[1]["event_type"], "pedal");
        assert_eq!(events[1]["control"], 4);
        assert_eq!(events[1]["value"], 72);
        assert_eq!(events[2]["event_type"], "choke");
        assert_eq!(events[2]["note"], 49);
        assert_eq!(events[2]["pad"], "crash");
        assert_eq!(events[2]["pressure"], 55);
        assert!(events[2].get("velocity").is_none());

        let without_raw = store.export_session_json("export", None, false).unwrap();
        let payload: serde_json::Value = serde_json::from_str(&without_raw).unwrap();
        assert!(payload.get("raw_events").is_none());
        assert_eq!(payload["summary"]["session_id"], "export");

        let dir = tempdir().unwrap();
        let out_path = dir.path().join("nested").join("session.json");
        let text = store
            .export_session_json("export", Some(&out_path), true)
            .unwrap();
        assert!(out_path.exists());
        let written = fs::read_to_string(&out_path).unwrap();
        assert!(written.ends_with('\n'));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&written).unwrap(),
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        );

        let error = store
            .export_session_json("missing", None, true)
            .unwrap_err();
        assert!(matches!(error, StorageError::NotFound(_)), "{error:?}");
        assert!(error.to_string().contains("session not found: missing"));
    }

    #[test]
    fn export_session_jsonl_raw_events_fallback_bars_and_empty() {
        let mut store = SessionStore::open_in_memory().unwrap();
        let summary = make_summary("export");
        store
            .save_session(
                &summary,
                &[make_pad_stats("kick", "kick", 120)],
                &[make_drill_bar(0)],
                &make_raw_events(),
                &[],
            )
            .unwrap();

        let dir = tempdir().unwrap();
        let out_path = dir.path().join("nested").join("events.jsonl");
        let count = store
            .export_session_jsonl("export", &out_path)
            .unwrap();
        assert_eq!(count, 3);
        let text = fs::read_to_string(&out_path).unwrap();
        assert!(text.ends_with('\n'));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        let events: Vec<serde_json::Value> = lines
            .iter()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            events
                .iter()
                .map(|event| event["event_type"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["hit", "pedal", "choke"]
        );
        assert_eq!(events[0]["session_time_s"], 1.0);
        assert!(events[0].get("pressure").is_none());
        assert_eq!(events[1]["control"], 4);
        assert_eq!(events[2]["pressure"], 55);

        let mut bars_only = make_summary("bars-only");
        bars_only.mode = "drill".to_string();
        store
            .save_session(
                &bars_only,
                &[],
                &[make_drill_bar(0), make_drill_bar(1)],
                &[],
                &[],
            )
            .unwrap();
        let bars_path = dir.path().join("bars.jsonl");
        let count = store
            .export_session_jsonl("bars-only", &bars_path)
            .unwrap();
        assert_eq!(count, 2);
        let lines: Vec<serde_json::Value> = fs::read_to_string(&bars_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["bar_index"], 0);
        assert_eq!(lines[1]["bar_index"], 1);
        assert_eq!(lines[0]["pattern_name"], "single_stroke_16");

        let empty = make_summary("empty");
        store
            .save_session(&empty, &[], &[], &[], &[])
            .unwrap();
        let empty_path = dir.path().join("empty.jsonl");
        let count = store
            .export_session_jsonl("empty", &empty_path)
            .unwrap();
        assert_eq!(count, 0);
        assert!(empty_path.exists());
        assert_eq!(fs::read_to_string(&empty_path).unwrap(), "");

        let error = store
            .export_session_jsonl("missing", dir.path().join("missing.jsonl"))
            .unwrap_err();
        assert!(matches!(error, StorageError::NotFound(_)), "{error:?}");
    }
}
