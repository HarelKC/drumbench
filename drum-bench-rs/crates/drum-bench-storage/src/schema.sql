-- drum-bench session persistence schema (schema_version = 1).
--
-- All statements are idempotent so ``SessionStore`` can run this file on every
-- connection.  Timestamps are ISO-8601 UTC strings, which sort
-- lexicographically in chronological order and therefore support indexed
-- range scans.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id       TEXT PRIMARY KEY,
    mode             TEXT NOT NULL CHECK (mode IN ('monitor', 'drill')),
    profile          TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    ended_at         TEXT NOT NULL,
    duration_s       REAL NOT NULL,
    total_hits       INTEGER NOT NULL,
    bpm_start        REAL,
    bpm_peak         REAL,
    mean_jitter_ms   REAL,
    ghost_ratio      REAL,
    hand_balance     REAL,
    fatigue_onset_s  REAL,
    notes            TEXT NOT NULL DEFAULT '',
    chart_id         TEXT,
    next_step        TEXT NOT NULL DEFAULT '',
    audio_path       TEXT
);

CREATE TABLE IF NOT EXISTS pad_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    pad             TEXT NOT NULL,
    group_name      TEXT NOT NULL,
    hit_count       INTEGER NOT NULL,
    vel_min         INTEGER NOT NULL,
    vel_avg         REAL NOT NULL,
    vel_p10         REAL NOT NULL,
    vel_p90         REAL NOT NULL,
    vel_max         INTEGER NOT NULL,
    histogram_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drill_bars (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    bar_index           INTEGER NOT NULL,
    pattern_name        TEXT NOT NULL,
    bpm                 REAL NOT NULL,
    level               INTEGER NOT NULL,
    expected_count      INTEGER NOT NULL,
    matched_count       INTEGER NOT NULL,
    tight_count         INTEGER NOT NULL,
    good_count          INTEGER NOT NULL,
    miss_count          INTEGER NOT NULL,
    extra_count         INTEGER NOT NULL,
    accuracy_pct        REAL NOT NULL,
    mean_offset_ms      REAL NOT NULL,
    jitter_ms           REAL NOT NULL,
    rmse_ms             REAL NOT NULL,
    hand_balance_ratio  REAL,
    left_offset_ms      REAL,
    right_offset_ms     REAL
);

CREATE TABLE IF NOT EXISTS raw_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    session_time_s  REAL NOT NULL,
    event_type      TEXT NOT NULL,
    note            INTEGER,
    velocity        INTEGER,
    control         INTEGER,
    value           INTEGER,
    pad             TEXT,
    hihat_cc4       INTEGER,
    position_cc     INTEGER
);

-- Per-stroke ground truth for drill runs: every scored slot knows which hand
-- the pattern asked for, which makes these rows free training data for
-- sticking inference.
CREATE TABLE IF NOT EXISTS drill_hits (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    bar_index         INTEGER NOT NULL,
    slot_index        INTEGER NOT NULL,
    pattern_name      TEXT NOT NULL,
    expected_sticking TEXT NOT NULL,
    target_pad        TEXT NOT NULL,
    target_group      TEXT NOT NULL,
    pad               TEXT,
    delta_ms          REAL,
    velocity          INTEGER,
    classification    TEXT NOT NULL,
    expected_offset_beats REAL
);

CREATE INDEX IF NOT EXISTS idx_drill_hits_session ON drill_hits (session_id);

-- Practice charts (canonical JSON events) keyed by a slug/id.
CREATE TABLE IF NOT EXISTS charts (
    id                     TEXT PRIMARY KEY,
    name                   TEXT NOT NULL,
    description            TEXT NOT NULL DEFAULT '',
    time_sig_num           INTEGER NOT NULL,
    time_sig_den           INTEGER NOT NULL,
    bars                   INTEGER NOT NULL,
    subdivisions_per_beat  INTEGER NOT NULL,
    events_json            TEXT NOT NULL,
    tempo_bpm              REAL,
    book                   TEXT NOT NULL DEFAULT '',
    page                   INTEGER,
    source                 TEXT NOT NULL DEFAULT '',
    source_path            TEXT,
    tags_json              TEXT NOT NULL DEFAULT '[]',
    notes                  TEXT NOT NULL DEFAULT '',
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_pad_stats_session_id ON pad_stats(session_id);
CREATE INDEX IF NOT EXISTS idx_drill_bars_session_id ON drill_bars(session_id);
CREATE INDEX IF NOT EXISTS idx_raw_events_session_id ON raw_events(session_id);
CREATE INDEX IF NOT EXISTS idx_charts_name ON charts(name);

-- Local song library for audio fingerprint matching and per-song reports.
CREATE TABLE IF NOT EXISTS songs (
    song_id      TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    artist       TEXT NOT NULL DEFAULT '',
    duration_s   REAL,
    bpm          REAL,
    source_path  TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS song_fingerprints (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    song_id       TEXT NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    label         TEXT NOT NULL DEFAULT '',
    duration_s    REAL NOT NULL,
    sample_count  INTEGER NOT NULL,
    hashes_blob   BLOB NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_song_fingerprints_song_id ON song_fingerprints(song_id);

CREATE TABLE IF NOT EXISTS session_takes (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    take_index        INTEGER NOT NULL,
    start_s           REAL NOT NULL,
    end_s             REAL NOT NULL,
    active_duration_s REAL NOT NULL,
    hit_count         INTEGER NOT NULL,
    estimated_bpm     REAL,
    ioi_jitter_ms     REAL,
    mean_velocity     REAL,
    ghost_ratio       REAL,
    song_id           TEXT REFERENCES songs(song_id) ON DELETE SET NULL,
    song_offset_s     REAL,
    match_confidence  REAL,
    UNIQUE(session_id, take_index)
);

CREATE INDEX IF NOT EXISTS idx_session_takes_session_id ON session_takes(session_id);
CREATE INDEX IF NOT EXISTS idx_session_takes_song_id ON session_takes(song_id);

-- Record the schema version once; reopening an existing database must not
-- rewrite (or downgrade) the stored version.
INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', '1');
