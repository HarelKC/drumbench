//! SQLite persistence, historical queries and session exports.
//!
//! [`SessionStore`] keeps one row per completed session in `sessions` plus
//! child rows in `pad_stats`, `drill_bars`, `raw_events` and `drill_hits`.
//! Child rows cascade on delete. Timestamps are stored as canonical ISO-8601
//! UTC strings so they sort lexicographically and keep the
//! `sessions(started_at)` index usable for range queries.

mod error;
mod store;

pub use error::StorageError;
pub use store::{
    parse_duration_window, AggregateStats, SessionRecord, SessionStore, SessionTakeRecord,
    SessionTakeWithSession, SongRecord, StoredFingerprint, DEFAULT_SESSION_LIMIT,
};

/// The embedded schema file (schema_version = 1).
pub const SCHEMA_SQL: &str = include_str!("schema.sql");

/// The schema version recorded in `schema_meta`.
pub const SCHEMA_VERSION: &str = "1";
