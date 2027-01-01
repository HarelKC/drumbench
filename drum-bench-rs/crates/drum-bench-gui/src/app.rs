//! Application state and lifecycle for the drum-bench GUI.

use crate::demo::{self, ScheduledHit};
use crate::format;
use crate::settings::{validate_click_pattern, GuiSettings, PLAYALONG_LOOP_MAX_S};
use crate::theme;
use crate::views;
use drum_bench_audio::{
    clamp_volume, decode_audio_file, decode_hashes, encode_hashes, fingerprint_audio_file,
    fingerprint_samples, identify_with_acoustid, list_input_devices, match_fingerprint,
    AudioCapture, AudioOutput, AudioRecordingInfo, ChannelMixMode, FingerprintHash,
    IdentifiedTrack, OutputBackendStatus, PlaybackSnapshot, TrackInfo, WavStreamWriter,
    DEFAULT_MIN_MATCH_CONFIDENCE, DEFAULT_MIN_MATCH_SCORE, MAX_SPEED, MIN_SPEED,
};
use drum_bench_core::analysis::dynamics::{compute_dynamic_metrics, compute_pad_stats};
use drum_bench_core::analysis::report::build_drill_report;
use drum_bench_core::analysis::song_report::{
    build_song_report, SongPerformanceReport, SongTakeMetrics,
};
use drum_bench_core::analysis::take_segments::{segment_practice, SegmentedPractice, TakeOptions};
use drum_bench_core::analysis::tap_tempo::TapTempo;
use drum_bench_core::analysis::timing::estimate_bpm;
use drum_bench_core::charts::abc::emit_abc_chart;
use drum_bench_core::charts::ascii_tab::{
    emit_ascii_chart, parse_ascii_chart_with_options, AsciiChartOptions,
};
use drum_bench_core::charts::compile::{compile_chart, slice_pattern};
use drum_bench_core::charts::importers::{import_chart_file, ImportOptions};
use drum_bench_core::charts::midi_chart::emit_midi_chart;
use drum_bench_core::charts::model::Chart;
use drum_bench_core::charts::musicxml::emit_musicxml;
use drum_bench_core::engine::generator::generate_pattern;
use drum_bench_core::engine::{
    DrillConfig, DrillEngine, DrillPhase, RoutineAction, RoutineSession, RoutineTimerState,
    DEFAULT_ROUTINE_PLAN_ID, PATTERN_NAMES,
};
use drum_bench_core::models::{
    DrillBarResult, DrillPattern, HitEvent, KitProfile, MidiEvent, PadStats, SessionSummary,
    TimingHitResult,
};
use drum_bench_core::profiles::{list_builtin_profiles, load_builtin_profile};
use drum_bench_core::slugify_chart_id;
use drum_bench_midi::{
    build_cycle_cues, list_input_ports, list_output_ports, HybridCueScheduler, MidiListener,
    MidiNoteSender, MidiOutputSender,
};
use drum_bench_storage::{SessionStore, SessionTakeRecord, SongRecord};
use eframe::egui::{self, Align, Layout, Margin, RichText, Stroke};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// How long the EVALUATE phase stays on screen before the next cycle starts.
pub const EVAL_HOLD_NS: i64 = 1_100_000_000;
/// Extra wait after the response window so slightly late strokes still score.
pub const EVAL_GRACE_NS: i64 = 100_000_000;
/// Lifetime of an adaptive progression toast.
pub const TOAST_NS: i64 = 4_000_000_000;
/// Periodic checkpoint interval for live Monitor free-play sessions.
pub const MONITOR_AUTOSAVE_INTERVAL_NS: i64 = 15_000_000_000;
/// Idle delay after the last Monitor event before flushing dirty live state.
pub const MONITOR_IDLE_FLUSH_NS: i64 = 5_000_000_000;

/// Demo ASCII drum tab used by quick start.
pub const DEMO_ASCII_CHART: &str = "\
NAME: Demo rock groove
M: 4/4
BPM: 96
SUB: 4
BOOK: Built-in
PAGE: 1
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----X-------X---|----X-------X---|----X-------X---|----X---g---X---|
BD|o-------o-o-----|o-------o-o-----|o-------o-o-----|o-------o-o-----|
";

/// The seven top-level screens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Screen {
    Monitor,
    Drill,
    Routine,
    Library,
    Progress,
    Settings,
    PlayAlong,
}

impl Screen {
    pub const ALL: [Screen; 7] = [
        Screen::Monitor,
        Screen::Drill,
        Screen::Routine,
        Screen::Library,
        Screen::Progress,
        Screen::Settings,
        Screen::PlayAlong,
    ];

    pub fn index(self) -> usize {
        match self {
            Screen::Monitor => 1,
            Screen::Drill => 2,
            Screen::Routine => 3,
            Screen::Library => 4,
            Screen::Progress => 5,
            Screen::Settings => 6,
            Screen::PlayAlong => 7,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Screen::Monitor => "Monitor",
            Screen::Drill => "Drill",
            Screen::Routine => "Routine",
            Screen::Library => "Library",
            Screen::Progress => "Progress",
            Screen::Settings => "Settings",
            Screen::PlayAlong => "Play-Along",
        }
    }
}

/// Inline feedback message (never a modal).
#[derive(Debug, Clone, PartialEq)]
pub struct Flash {
    pub ok: bool,
    pub text: String,
}

impl Flash {
    pub fn ok(text: impl Into<String>) -> Self {
        Self {
            ok: true,
            text: text.into(),
        }
    }

    pub fn err(text: impl Into<String>) -> Self {
        Self {
            ok: false,
            text: text.into(),
        }
    }
}

/// Live monitor / free-play state.
pub struct MonitorState {
    pub demo_running: bool,
    pub demo_anchor_ns: i64,
    pub next_step: u64,
    pub hits: VecDeque<HitEvent>,
    /// Every monitor event (`Hit`, `Pedal`, `Choke`) in ingestion order.
    pub events: VecDeque<MidiEvent>,
    pub session_start_ns: Option<i64>,
    pub flash: Option<Flash>,
    pub saved_sessions: usize,
}

impl Default for MonitorState {
    fn default() -> Self {
        Self {
            demo_running: false,
            demo_anchor_ns: 0,
            next_step: 0,
            hits: VecDeque::new(),
            events: VecDeque::new(),
            session_start_ns: None,
            flash: None,
            saved_sessions: 0,
        }
    }
}

impl MonitorState {
    /// Append one semantic event to the current monitor session.
    ///
    /// Hits are also mirrored into `hits` so existing telemetry and summary
    /// code keeps operating on the hit stream while raw storage preserves the
    /// full event order (including pedal and choke gestures).
    pub fn push_event(&mut self, event: MidiEvent) {
        if let MidiEvent::Hit(hit) = &event {
            self.hits.push_back(hit.clone());
        }
        self.events.push_back(event);
    }

    /// Append one hit to the current monitor session.
    ///
    /// The full session is kept (no ring-buffer cap) so long free-play takes
    /// are saved intact as training data and metrics cover the whole take.
    pub fn push_hit(&mut self, hit: HitEvent) {
        self.push_event(MidiEvent::Hit(hit));
    }

    pub fn reset(&mut self, now_ns: i64) {
        self.hits.clear();
        self.events.clear();
        // Live sessions anchor to their first event timestamp instead; demo
        // callers explicitly set their anchor before advancing the groove.
        self.session_start_ns = None;
        self.demo_anchor_ns = now_ns - 2 * demo::DEMO_BEAT_NS;
        self.next_step = 0;
        self.flash = None;
    }

    /// Skip demo groove steps that are already in the past (used when the
    /// Monitor screen becomes visible again after being away).
    pub fn skip_to(&mut self, now_ns: i64) {
        if now_ns <= self.demo_anchor_ns {
            return;
        }
        let elapsed = now_ns - self.demo_anchor_ns;
        let next_due = (elapsed / demo::DEMO_GRID_NS).max(0) as u64;
        if next_due > self.next_step {
            self.next_step = next_due;
        }
    }
}

/// Input source for a drill.
#[derive(Debug, Clone, PartialEq)]
pub enum DrillSource {
    Pattern(String),
    Chart { id: String, name: String },
}

impl DrillSource {
    pub fn label(&self) -> String {
        match self {
            DrillSource::Pattern(name) => name.clone(),
            DrillSource::Chart { name, id } => {
                if name.trim().is_empty() {
                    id.clone()
                } else {
                    name.clone()
                }
            }
        }
    }

    pub fn is_chart(&self) -> bool {
        matches!(self, DrillSource::Chart { .. })
    }
}

/// Short-lived adaptive progression banner.
#[derive(Debug, Clone, PartialEq)]
pub struct Toast {
    pub message: String,
    pub expires_ns: i64,
}

/// One running drill engine plus mock/MIDI bookkeeping.
pub struct DrillRun {
    pub engine: DrillEngine,
    pub is_mock: bool,
    pub seed: u64,
    pub scheduled: Vec<ScheduledHit>,
    pub next_scheduled: usize,
    pub evaluated_cycle: i32,
    pub completed_cycles: usize,
    pub next_cycle_at_ns: Option<i64>,
    pub paused_at_ns: Option<i64>,
    pub last_feedback: Option<TimingHitResult>,
    pub toast: Option<Toast>,
}

impl DrillRun {
    /// Last timing deviation in milliseconds, if any.
    pub fn last_delta_ms(&self) -> Option<f64> {
        self.last_feedback
            .as_ref()
            .and_then(|result| result.delta_ms)
    }

    /// Last timing classification (`tight`/`good`/`loose`/`extra`).
    pub fn last_classification(&self) -> Option<&str> {
        self.last_feedback
            .as_ref()
            .map(|result| result.classification.as_str())
    }
}

/// Summary card shown after a drill finishes.
#[derive(Debug, Clone, PartialEq)]
pub struct DrillRecap {
    pub session_id: String,
    pub pattern_name: String,
    pub accuracy_pct: f64,
    pub expected_count: usize,
    pub matched_count: usize,
    pub tight_count: usize,
    pub good_count: usize,
    pub miss_count: usize,
    pub mean_offset_ms: Option<f64>,
    pub jitter_ms: Option<f64>,
    pub best_bar: Option<DrillBarResult>,
    pub worst_bar: Option<DrillBarResult>,
    pub next_step: String,
    pub saved: bool,
    pub save_error: Option<String>,
    pub total_hits: usize,
    pub bpm_start: f64,
    pub bpm_peak: f64,
    pub bpm_end: f64,
    pub completed_cycles: usize,
    pub duration_s: f64,
    pub bars: Vec<DrillBarResult>,
}

/// Drill setup + active run.
pub struct DrillState {
    pub source: DrillSource,
    pub bpm: f64,
    pub level: i32,
    pub bars: i32,
    pub adaptive: bool,
    pub play_along: bool,
    /// Adaptive tempo trainer controls (passed into `DrillConfig`).
    pub bpm_step: f64,
    pub promote_bars: i32,
    pub max_bpm: f64,
    /// Chart section looping (1-based inclusive bars).
    pub loop_section: bool,
    pub section_start_bar: usize,
    pub section_end_bar: usize,
    /// Recent tap timestamps for the tap-tempo helper.
    pub tap_tempo: TapTempo,
    pub run: Option<DrillRun>,
    pub recap: Option<DrillRecap>,
    pub error: Option<String>,
    /// Why audible cue playback is unavailable, if it was attempted and failed.
    pub cue_warning: Option<String>,
}

impl Default for DrillState {
    fn default() -> Self {
        Self {
            source: DrillSource::Pattern("paradiddle".to_string()),
            bpm: 100.0,
            level: 1,
            bars: 4,
            adaptive: true,
            play_along: false,
            bpm_step: 5.0,
            promote_bars: 4,
            max_bpm: 240.0,
            loop_section: false,
            section_start_bar: 1,
            section_end_bar: 4,
            tap_tempo: TapTempo::new(),
            run: None,
            recap: None,
            error: None,
            cue_warning: None,
        }
    }
}

impl DrillState {
    /// Clamp the loop section to `total_bars` (1-based inclusive) and ensure
    /// `start <= end`.
    pub fn normalized_section(&self, total_bars: usize) -> (usize, usize) {
        let max_bar = total_bars.max(1);
        let start = self.section_start_bar.clamp(1, max_bar);
        let end = self.section_end_bar.clamp(start, max_bar);
        (start, end)
    }
}

/// Inline edit fields for the selected library chart.
#[derive(Debug, Clone, PartialEq)]
pub struct ChartEditDraft {
    pub name: String,
    pub description: String,
    pub book: String,
    pub page: String,
    pub notes: String,
}

impl Default for ChartEditDraft {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            book: String::new(),
            page: String::new(),
            notes: String::new(),
        }
    }
}

impl ChartEditDraft {
    pub fn from_chart(chart: &Chart) -> Self {
        Self {
            name: chart.name.clone(),
            description: chart.description.clone(),
            book: chart.book.clone(),
            page: chart.page.map(|page| page.to_string()).unwrap_or_default(),
            notes: chart.notes.clone(),
        }
    }
}

/// Supported Library chart export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    AsciiTab,
    MusicXml,
    Midi,
    Abc,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 4] = [
        ExportFormat::AsciiTab,
        ExportFormat::MusicXml,
        ExportFormat::Midi,
        ExportFormat::Abc,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ExportFormat::AsciiTab => "ASCII tab",
            ExportFormat::MusicXml => "MusicXML",
            ExportFormat::Midi => "MIDI",
            ExportFormat::Abc => "ABC",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::AsciiTab => ".tab",
            ExportFormat::MusicXml => ".musicxml",
            ExportFormat::Midi => ".mid",
            ExportFormat::Abc => ".abc",
        }
    }
}

/// Library screen state.
pub struct LibraryState {
    pub charts: Vec<Chart>,
    pub selected_id: Option<String>,
    pub filter: String,
    pub favorites_only: bool,
    pub export_dir: String,
    pub export_flash: Option<Flash>,
    pub ascii_text: String,
    pub ascii_name: String,
    pub ascii_book: String,
    pub ascii_page: String,
    pub file_path: String,
    pub omr_download_rx: Option<std::sync::mpsc::Receiver<Result<String, String>>>,
    pub omr_download_status: Option<String>,
    pub edit: ChartEditDraft,
    pub edit_for: Option<String>,
    pub delete_armed: Option<String>,
    pub flash: Option<Flash>,
}

impl Default for LibraryState {
    fn default() -> Self {
        Self {
            charts: Vec::new(),
            selected_id: None,
            filter: String::new(),
            favorites_only: false,
            export_dir: format::env_exports_dir().to_string_lossy().into_owned(),
            export_flash: None,
            ascii_text: String::new(),
            ascii_name: String::new(),
            ascii_book: String::new(),
            ascii_page: String::new(),
            file_path: String::new(),
            omr_download_rx: None,
            omr_download_status: None,
            edit: ChartEditDraft::default(),
            edit_for: None,
            delete_armed: None,
            flash: None,
        }
    }
}

/// Summary returned after segmenting and fingerprint-matching a session's takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionMatchSummary {
    pub session_id: String,
    pub total_takes: usize,
    pub matched_takes: usize,
    pub unmatched_takes: usize,
}

/// Progress screen selection state.
#[derive(Debug, Clone, Default)]
pub struct ProgressState {
    pub selected_chart: Option<String>,
    /// Error from opening a session's linked WAV file in Play-Along.
    pub audio_error: Option<String>,
    /// Selected song in the Song Library & per-song report section.
    pub selected_song_id: Option<String>,
    /// Session currently expanded for take tagging / auto-matching.
    pub inspected_session_id: Option<String>,
    /// Inline draft title when naming an unknown take.
    pub song_title_draft: String,
    /// Inline draft artist when naming an unknown take.
    pub song_artist_draft: String,
    /// File path input when importing a clean backing-track reference.
    pub song_import_path: String,
    /// Separate draft title for importing a backing-track reference.
    pub import_title_draft: String,
    /// Separate draft artist for importing a backing-track reference.
    pub import_artist_draft: String,
    /// Status banner for song library / matching actions.
    pub song_flash: Option<Flash>,
}

/// Routine planner state: one deterministic timed session plus inline feedback.
pub struct RoutineState {
    pub session: RoutineSession,
    pub flash: Option<Flash>,
}

impl RoutineState {
    pub fn for_plan(plan_id: &str) -> Self {
        let session = RoutineSession::with_plan_id(plan_id)
            .or_else(|_| RoutineSession::with_plan_id(DEFAULT_ROUTINE_PLAN_ID))
            .expect("built-in default routine plan must be valid");
        Self {
            session,
            flash: None,
        }
    }
}

/// Settings screen feedback state.
#[derive(Debug, Clone, Default)]
pub struct SettingsUiState {
    pub flash: Option<Flash>,
    pub load_warning: Option<String>,
    /// Snapshot of the last saved/applied settings, used for the dirty badge.
    pub saved: GuiSettings,
}

/// MIDI ports and optional live listener.
pub struct MidiState {
    pub listener: Option<MidiListener>,
    pub input_ports: Vec<String>,
    pub output_ports: Vec<String>,
    pub selected_input: Option<String>,
    pub selected_output: Option<String>,
    pub error: Option<String>,
    pub flash: Option<Flash>,
}

impl Default for MidiState {
    fn default() -> Self {
        Self {
            listener: None,
            input_ports: Vec::new(),
            output_ports: Vec::new(),
            selected_input: None,
            selected_output: None,
            error: None,
            flash: None,
        }
    }
}

/// Play-Along (backing-track) screen state: editable path, decoded track
/// metadata and clamped playback controls mirrored into persistent settings.
pub struct PlayAlongState {
    pub output: AudioOutput,
    pub path_input: String,
    pub loaded_name: Option<String>,
    pub loaded_path: Option<String>,
    pub track: Option<TrackInfo>,
    pub speed: f64,
    pub volume: f32,
    pub loop_enabled: bool,
    pub loop_start_s: f64,
    pub loop_end_s: f64,
    pub flash: Option<Flash>,
    pub last_device_error: Option<String>,
}

impl PlayAlongState {
    pub fn from_settings(settings: &GuiSettings) -> Self {
        let speed = if settings.playalong_speed.is_finite()
            && settings.playalong_speed >= MIN_SPEED
            && settings.playalong_speed <= MAX_SPEED
        {
            settings.playalong_speed
        } else {
            1.0
        };
        let volume = if settings.playalong_volume.is_finite() {
            clamp_volume(settings.playalong_volume)
        } else {
            0.8
        };
        let start = settings.playalong_loop_start_s;
        let end = settings.playalong_loop_end_s;
        let (loop_start_s, loop_end_s) = if start.is_finite()
            && end.is_finite()
            && start >= 0.0
            && end >= start
            && start <= PLAYALONG_LOOP_MAX_S
            && end <= PLAYALONG_LOOP_MAX_S
        {
            (start, end)
        } else {
            (0.0, 0.0)
        };
        let loop_enabled =
            settings.playalong_loop_enabled && loop_end_s > loop_start_s && loop_end_s > 0.0;
        let mut output = AudioOutput::new();
        output.set_volume(volume);
        Self {
            output,
            path_input: settings.playalong_audio_path.clone(),
            loaded_name: None,
            loaded_path: None,
            track: None,
            speed,
            volume,
            loop_enabled,
            loop_start_s,
            loop_end_s,
            flash: None,
            last_device_error: None,
        }
    }

    pub fn duration_s(&self) -> Option<f64> {
        self.track.as_ref().map(|track| track.duration_s)
    }

    pub fn loop_max_s(&self) -> f64 {
        self.track
            .as_ref()
            .map(|track| track.duration_s)
            .filter(|duration| duration.is_finite() && *duration > 0.0)
            .unwrap_or(PLAYALONG_LOOP_MAX_S)
    }
}

fn clamp_loop_time(value: f64, max_s: f64) -> f64 {
    let max_s = max_s.max(0.0);
    if value.is_nan() {
        0.0
    } else if value.is_sign_negative() && value.is_infinite() {
        0.0
    } else if value.is_infinite() {
        max_s
    } else {
        value.clamp(0.0, max_s)
    }
}

/// Top-level drum-bench GUI application.
pub struct DrumBenchApp {
    pub screen: Screen,
    pub stage_mode: bool,
    pub store: SessionStore,
    pub store_warning: Option<String>,
    pub db_label: String,
    pub config_path: PathBuf,
    pub settings: GuiSettings,
    pub profile: KitProfile,
    pub settings_ui: SettingsUiState,
    pub midi: MidiState,
    pub monitor: MonitorState,
    pub drill: DrillState,
    pub routine: RoutineState,
    pub library: LibraryState,
    pub progress: ProgressState,
    pub play_along: PlayAlongState,
    pub clock_base_ns: i64,
    pub clock_instant: Instant,
    theme_applied: bool,
    pub applied_scale: f32,
    cue_scheduler: Option<HybridCueScheduler>,
    /// Session id of the in-progress or last checkpointed monitor epoch.
    pub monitor_active_session_id: Option<String>,
    /// Number of `monitor.events` already persisted for that session id.
    pub monitor_persisted_events: usize,
    /// Number of `monitor.hits` already persisted for that session id.
    pub monitor_persisted_hits: usize,
    /// Immutable wall-clock `started_at` anchor for the active monitor session.
    pub monitor_started_at_iso: Option<String>,
    /// App clock timestamp of the last successful monitor save.
    pub monitor_last_saved_ns: Option<i64>,
    /// App clock timestamp of the last automatic save attempt (for throttling).
    pub monitor_last_autosave_attempt_ns: Option<i64>,
    /// App clock timestamp when the most recent monitor event was ingested.
    pub monitor_last_activity_ns: Option<i64>,
    /// Error returned by the most recent failed monitor save, if any.
    pub monitor_last_save_error: Option<String>,
    /// True while the in-memory monitor stream belongs to the demo drummer.
    pub monitor_session_is_demo: bool,
    /// True once live MIDI events have been recorded in the current epoch.
    pub monitor_has_live_events: bool,
    /// App clock timestamp of the first live event in the current epoch.
    monitor_session_started_ns: Option<i64>,
    /// Directory where USB audio capture WAV files are stored.
    pub recordings_dir: PathBuf,
    /// Optional CPAL USB audio input capture (e.g. Roland TD-25 stereo mix).
    pub audio_capture: AudioCapture,
    /// Cached list of system audio input device names.
    pub audio_input_devices: Vec<String>,
    /// Path of the WAV file linked to the current monitor session epoch.
    pub audio_capture_path: Option<PathBuf>,
    /// Last user-facing audio capture error or status detail.
    pub audio_capture_error: Option<String>,
    /// Metadata from the most recently finalized audio recording.
    pub audio_capture_last_info: Option<AudioRecordingInfo>,
    /// Whether the current capture was started automatically on MIDI connect.
    audio_capture_auto_started: bool,
}

/// Case-insensitive library text filter over name, book, id, description, tags.
pub fn chart_matches_library_filter(chart: &Chart, filter: &str) -> bool {
    if filter.is_empty() {
        return true;
    }
    chart.name.to_lowercase().contains(filter)
        || chart.book.to_lowercase().contains(filter)
        || chart.id.to_lowercase().contains(filter)
        || chart.description.to_lowercase().contains(filter)
        || chart
            .tags
            .iter()
            .any(|tag| tag.to_lowercase().contains(filter))
}

/// Expand a leading `~/` in an export directory field.
pub fn expand_export_dir(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return Path::new(&home).join(rest);
            }
        }
    }
    PathBuf::from(trimmed)
}

/// Build a filesystem-safe stem from a chart name and id.
pub fn sanitize_export_stem(name: &str, id: &str) -> String {
    fn clean(raw: &str) -> String {
        let mut out = String::new();
        let mut pending_dash = false;
        for ch in raw.trim().chars() {
            if ch.is_ascii_alphanumeric() {
                if pending_dash && !out.is_empty() {
                    out.push('-');
                }
                pending_dash = false;
                out.push(ch.to_ascii_lowercase());
            } else if ch == '-' || ch == '_' {
                out.push(ch);
                pending_dash = false;
            } else if !out.is_empty() {
                pending_dash = true;
            }
        }
        out.trim_matches(|ch| ch == '-' || ch == '_').to_string()
    }
    let name_part = clean(name);
    let id_part = clean(id);
    let mut stem = match (name_part.is_empty(), id_part.is_empty()) {
        (false, false) if name_part == id_part => name_part,
        (false, false) => format!("{name_part}-{id_part}"),
        (false, true) => name_part,
        (true, false) => id_part,
        (true, true) => "chart".to_string(),
    };
    if stem.len() > 96 {
        stem.truncate(96);
        stem = stem
            .trim_end_matches(|ch| ch == '-' || ch == '_')
            .to_string();
    }
    if stem.is_empty() {
        "chart".to_string()
    } else {
        stem
    }
}

fn unique_export_path(dir: &Path, stem: &str, extension: &str) -> PathBuf {
    let first = dir.join(format!("{stem}{extension}"));
    if !first.exists() {
        return first;
    }
    for index in 2..=9999u32 {
        let candidate = dir.join(format!("{stem}-{index}{extension}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    dir.join(format!(
        "{stem}-{}{extension}",
        chrono::Utc::now().timestamp_millis()
    ))
}

fn fallback_profile() -> KitProfile {
    KitProfile {
        name: "roland_default".to_string(),
        description: String::new(),
        device_match: Vec::new(),
        hihat_cc: 4,
        hihat_invert: false,
        positional_cc: None,
        choke_aftertouch: false,
        notes: BTreeMap::new(),
        hihat_cc_max: 127,
    }
}

impl DrumBenchApp {
    /// Entry point used by `main` / eframe.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut app = Self::with_paths(format::env_db_path(), format::env_config_path());
        theme::apply_theme(&cc.egui_ctx);
        let _ = cc.egui_ctx.set_zoom_factor(app.settings.ui_scale);
        app.applied_scale = app.settings.ui_scale;
        app.theme_applied = true;
        app.refresh_midi_ports();
        // Live-first startup: if a kit (or any MIDI input) is plugged in, open
        // it immediately instead of showing the demo drummer.
        app.auto_connect_midi();
        app
    }

    /// Open the app against explicit SQLite and settings paths (used by tests).
    pub fn with_paths(db_path: impl AsRef<Path>, config_path: impl AsRef<Path>) -> Self {
        let db_path = db_path.as_ref();
        let config_path = config_path.as_ref().to_path_buf();
        let (store, store_warning, db_label) = match SessionStore::open(db_path) {
            Ok(store) => (store, None, db_path.display().to_string()),
            Err(error) => {
                let fallback = SessionStore::open_in_memory()
                    .expect("in-memory SQLite should always open after a file open failure");
                let warning = format!(
                    "Could not open {}: {error}. Using an in-memory database; sessions will not persist.",
                    db_path.display()
                );
                (
                    fallback,
                    Some(warning),
                    format!("in-memory (fallback for {})", db_path.display()),
                )
            }
        };

        let (settings, settings_warning) = GuiSettings::load(&config_path);
        let (profile, profile_warning) = match load_builtin_profile(&settings.profile) {
            Ok(profile) => (profile, None),
            Err(error) => (
                fallback_profile(),
                Some(format!(
                    "Could not load kit profile '{}': {error}. Using defaults.",
                    settings.profile
                )),
            ),
        };

        let mut midi = MidiState::default();
        midi.selected_input = settings.midi_input.clone();
        midi.selected_output = settings.midi_output.clone();

        let clock_base_ns = drum_bench_midi::monotonic_ns();
        // The demo drummer is strictly opt-in: start with the Monitor empty and
        // let `new` auto-connect a real kit when one is present.
        let monitor = MonitorState::default();

        let routine = RoutineState::for_plan(&settings.routine_plan_id);
        let play_along = PlayAlongState::from_settings(&settings);
        let mut load_warning = settings_warning;
        if let Some(warning) = profile_warning {
            load_warning = Some(match load_warning {
                Some(existing) => format!("{existing} {warning}"),
                None => warning,
            });
        }

        let recordings_dir = db_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join("recordings"))
            .unwrap_or_else(format::env_recordings_dir);
        let audio_input_devices = list_input_devices();

        let mut app = Self {
            screen: Screen::Monitor,
            stage_mode: false,
            store,
            store_warning,
            db_label,
            config_path,
            settings: settings.clone(),
            profile,
            settings_ui: SettingsUiState {
                flash: None,
                load_warning,
                saved: settings.clone(),
            },
            midi,
            monitor,
            drill: DrillState::default(),
            routine,
            library: LibraryState::default(),
            progress: ProgressState::default(),
            play_along,
            clock_base_ns,
            clock_instant: Instant::now(),
            theme_applied: false,
            applied_scale: 1.0,
            cue_scheduler: None,
            monitor_active_session_id: None,
            monitor_persisted_events: 0,
            monitor_persisted_hits: 0,
            monitor_started_at_iso: None,
            monitor_last_saved_ns: None,
            monitor_last_autosave_attempt_ns: None,
            monitor_last_activity_ns: None,
            monitor_last_save_error: None,
            monitor_session_is_demo: false,
            monitor_has_live_events: false,
            monitor_session_started_ns: None,
            recordings_dir,
            audio_capture: AudioCapture::new(),
            audio_input_devices,
            audio_capture_path: None,
            audio_capture_error: None,
            audio_capture_last_info: None,
            audio_capture_auto_started: false,
        };
        app.refresh_charts();
        app
    }

    /// Monotonic-ish realtime clock expressed in the same nanosecond domain
    /// as MIDI capture timestamps.
    pub fn now_ns(&self) -> i64 {
        self.clock_base_ns + self.clock_instant.elapsed().as_nanos() as i64
    }

    /// True when a live MIDI input listener is open.
    pub fn is_live(&self) -> bool {
        self.midi
            .listener
            .as_ref()
            .map_or(false, |listener| listener.running())
    }

    /// True when the mock drummer should stand in for hardware.
    pub fn mock_active(&self) -> bool {
        !self.is_live() && self.settings.mock_mode
    }

    pub fn profile_names(&self) -> &'static [&'static str] {
        list_builtin_profiles()
    }

    pub fn set_screen(&mut self, screen: Screen) {
        let leaving_play_along = self.screen == Screen::PlayAlong && screen != Screen::PlayAlong;
        self.screen = screen;
        if leaving_play_along {
            self.sync_play_along_settings();
            let _ = self.settings.save(&self.config_path);
        }
        if screen == Screen::Monitor {
            let now = self.now_ns();
            self.monitor.skip_to(now);
        }
        if screen == Screen::Library {
            self.refresh_charts();
        }
    }

    pub fn toggle_stage(&mut self) {
        self.set_stage(!self.stage_mode);
    }

    pub fn set_stage(&mut self, enabled: bool) {
        if enabled && !self.stage_mode && self.screen == Screen::Monitor {
            let now = self.now_ns();
            self.monitor.skip_to(now);
        }
        self.stage_mode = enabled;
    }

    fn ensure_theme(&mut self, ctx: &egui::Context) {
        if !self.theme_applied {
            theme::apply_theme(ctx);
            let _ = ctx.set_zoom_factor(self.settings.ui_scale);
            self.applied_scale = self.settings.ui_scale;
            self.theme_applied = true;
        }
    }

    // ------------------------------------------------------------------
    // Realtime tick / mock drivers
    // ------------------------------------------------------------------

    /// Advance live MIDI draining, the mock monitor groove and the active drill.
    pub fn tick(&mut self, now_ns: i64) {
        let events = match self.midi.listener.as_mut() {
            Some(listener) => listener.drain(),
            None => Vec::new(),
        };
        for event in events {
            self.record_live_event(event, now_ns);
        }
        // Only do realtime work for telemetry that is currently on screen;
        // background screens do not repaint and catch up when shown again.
        let monitor_visible =
            self.screen == Screen::Monitor || (self.stage_mode && !self.stage_shows_drill());
        let drill_visible = self.screen == Screen::Drill || self.stage_mode;
        if monitor_visible {
            self.advance_monitor(now_ns);
        }
        if drill_visible {
            self.advance_drill(now_ns);
        }
        self.advance_routine(now_ns);
        // Auto-save runs regardless of the visible screen so playing during
        // Play-Along still checkpoints live Monitor data.
        self.maybe_autosave_monitor(now_ns);
    }

    /// Record one live MIDI event into the Monitor stream. All variants are
    /// stored in ingestion order; only hits are forwarded to a live drill.
    pub fn record_live_event(&mut self, event: MidiEvent, now_ns: i64) {
        if self.monitor_session_is_demo
            && (!self.monitor.hits.is_empty() || !self.monitor.events.is_empty())
        {
            // Never mix synthetic demo hits into live telemetry.
            self.monitor.reset(now_ns);
            self.clear_monitor_session_tracking();
        }
        if self.monitor_session_started_ns.is_none() {
            self.monitor_session_started_ns = Some(now_ns);
        }
        let timestamp_ns = midi_event_timestamp_ns(&event);
        if self.monitor.session_start_ns.is_none() {
            // Anchor to the first event timestamp, not reset/drain time.
            self.monitor.session_start_ns = Some(timestamp_ns);
        }
        let normalized = normalized_event(&event, self.monitor.session_start_ns);
        let hit_for_drill = match &normalized {
            MidiEvent::Hit(hit) => Some(hit.clone()),
            _ => None,
        };
        self.monitor_has_live_events = true;
        self.monitor_session_is_demo = false;
        self.monitor.demo_running = false;
        self.monitor_last_activity_ns = Some(now_ns);
        self.monitor.push_event(normalized);
        if let Some(hit) = hit_for_drill {
            if let Some(run) = self.drill.run.as_mut() {
                if !run.is_mock {
                    let preview = run.engine.ingest(MidiEvent::Hit(hit));
                    if let Some(preview) = preview {
                        if preview.delta_ms.is_some() {
                            run.last_feedback = Some(preview);
                        }
                    }
                }
            }
        }
    }

    /// Advance the demo groove up to `now_ns`, emitting deterministic grid hits.
    pub fn advance_monitor(&mut self, now_ns: i64) {
        if self.is_live()
            || !self.monitor.demo_running
            || !self.settings.mock_mode
            || self.monitor.next_step > u64::MAX / 4
        {
            return;
        }
        let start = self
            .monitor
            .session_start_ns
            .unwrap_or(self.monitor.demo_anchor_ns);
        let mut emitted = 0usize;
        loop {
            let step = self.monitor.next_step;
            let base =
                self.monitor.demo_anchor_ns + (step as i64).saturating_mul(demo::DEMO_GRID_NS);
            if base > now_ns {
                break;
            }
            let mut hits = demo::demo_step_hits(&self.profile, step, base, start);
            hits.sort_by_key(|hit| hit.timestamp_ns);
            for hit in hits {
                if self.monitor.session_start_ns.is_none() {
                    self.monitor.session_start_ns = Some(hit.timestamp_ns);
                }
                for hit in normalize_hits(&[hit], self.monitor.session_start_ns) {
                    self.monitor.push_hit(hit);
                }
            }
            self.monitor.next_step += 1;
            emitted += 1;
            if emitted >= 512 {
                // The app was suspended: skip the backlog instead of bursting.
                let elapsed = now_ns.saturating_sub(self.monitor.demo_anchor_ns);
                if elapsed > 0 {
                    let target = (elapsed / demo::DEMO_GRID_NS + 1).max(0) as u64;
                    if target > self.monitor.next_step {
                        self.monitor.next_step = target;
                    }
                }
                break;
            }
        }
    }

    /// Start (or restart) the built-in monitor demo groove with explicit time.
    pub fn start_monitor_demo(&mut self, now_ns: i64) -> Result<(), String> {
        if self.is_live() {
            let message = "Live MIDI is connected — disconnect it to start the demo drummer.";
            self.monitor.flash = Some(Flash::err(message));
            return Err(message.to_string());
        }
        if self.monitor_live_dirty() {
            if let Err(message) = self.flush_monitor_session(now_ns, true, true) {
                self.monitor.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        }
        self.stop_audio_capture();
        self.settings.mock_mode = true;
        self.monitor.reset(now_ns);
        self.clear_monitor_session_tracking();
        self.monitor_session_is_demo = true;
        self.monitor.demo_running = true;
        self.advance_monitor(now_ns);
        Ok(())
    }

    pub fn stop_monitor_demo(&mut self) {
        self.monitor.demo_running = false;
    }

    pub fn toggle_monitor_demo(&mut self, now_ns: i64) {
        if self.is_live() {
            return;
        }
        if self.monitor.demo_running {
            self.stop_monitor_demo();
        } else {
            let _ = self.start_monitor_demo(now_ns);
        }
    }

    /// Clear the monitor feed and restart the demo groove clock.
    pub fn reset_monitor(&mut self, now_ns: i64) {
        if self.monitor_live_dirty() {
            if let Err(message) = self.flush_monitor_session(now_ns, true, true) {
                // Preserve the in-memory recording so the player can retry.
                self.monitor.flash = Some(Flash::err(message));
                return;
            }
        }
        self.stop_audio_capture();
        self.monitor.reset(now_ns);
        self.clear_monitor_session_tracking();
        if self.monitor.demo_running {
            self.monitor_session_is_demo = true;
            self.advance_monitor(now_ns);
        }
    }

    /// Persist the current monitor session summary.
    ///
    /// Every event is stored in `raw_events` alongside the summary and pad
    /// statistics so free play becomes local training data for future models.
    /// Pedal/choke-only epochs are valid sessions with zero hits.
    pub fn save_monitor_summary(&mut self) -> Result<String, String> {
        if self.monitor.hits.is_empty() && self.monitor.events.is_empty() {
            let message = "No hits to save yet — play or start the demo first.";
            self.monitor.flash = Some(Flash::err(message));
            return Err(message.to_string());
        }
        let now = self.now_ns();
        match self.flush_monitor_session(now, false, false)? {
            Some(session_id) => Ok(session_id),
            None => Err("No hits to save.".to_string()),
        }
    }

    /// Checkpoint the active monitor session using the active event cursor.
    ///
    /// `silent` suppresses the success/error flash (used by auto-save and
    /// lifecycle flushes). `finalize` closes the active session id so the next
    /// recording epoch starts fresh. Returns the session id when data was
    /// written, or `Ok(None)` when there are no events to persist.
    pub fn flush_monitor_session(
        &mut self,
        now_ns: i64,
        silent: bool,
        finalize: bool,
    ) -> Result<Option<String>, String> {
        if self.monitor.hits.is_empty() && self.monitor.events.is_empty() {
            return Ok(None);
        }
        let started_ns = match self.monitor.session_start_ns {
            Some(start) => start,
            None => {
                let start = self
                    .monitor
                    .events
                    .front()
                    .map(midi_event_timestamp_ns)
                    .or_else(|| self.monitor.hits.front().map(|hit| hit.timestamp_ns))
                    .unwrap_or(now_ns);
                self.monitor.session_start_ns = Some(start);
                start
            }
        };
        let hits: Vec<HitEvent> = self.monitor.hits.iter().cloned().collect();
        let normalized_hits = normalize_hits(&hits, Some(started_ns));
        let metrics = compute_dynamic_metrics(&normalized_hits, None, None, None);
        let pad_stats: Vec<PadStats> = compute_pad_stats(&normalized_hits, 8)
            .unwrap_or_default()
            .into_values()
            .collect();
        let whole_bpm = estimate_bpm(&normalized_hits, 60.0, 200.0).ok().flatten();
        let segmented = segment_practice(&normalized_hits, &TakeOptions::default());
        let last_event_ts = self
            .monitor
            .events
            .back()
            .map(midi_event_timestamp_ns)
            .or_else(|| self.monitor.hits.back().map(|hit| hit.timestamp_ns))
            .unwrap_or(now_ns);
        let wall_span_ns = now_ns.max(last_event_ts).saturating_sub(started_ns).max(0);
        let wall_duration = (wall_span_ns as f64) / 1_000_000_000.0;
        // Continuous sessions keep the historical wall-clock duration. When
        // long pauses or sustained tempo switches split the recording into
        // separate takes, store active practice time instead so breaks are
        // excluded from duration, timing and fatigue analysis.
        let duration = if segmented.break_count > 0 || segmented.tempo_change_count > 0 {
            segmented.active_duration_s.max(0.0)
        } else {
            wall_duration
        };
        let bpm_peak = segmented.peak_bpm.or(whole_bpm);
        // Guide the next session from the latest usable take rather than an
        // average contaminated by earlier songs or tempos.
        let guidance_bpm = segmented
            .latest_bpm
            .or(segmented.primary_bpm)
            .or(bpm_peak)
            .or(whole_bpm);
        let next_step = match guidance_bpm {
            Some(tempo) => format!(
                "Next: keep the groove relaxed around {} BPM and shape ghost notes for dynamics.",
                format::fmt_bpm(tempo)
            ),
            None => "Next: keep a steady pulse so the tempo estimate can lock on.".to_string(),
        };
        let notes = monitor_take_notes(&segmented);
        let now_utc = chrono::Utc::now();
        let ended_at = now_utc.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, false);
        let wall_ms = (wall_span_ns as f64 / 1_000_000.0).round() as i64;
        let started_at = self.monitor_started_at_iso.clone().unwrap_or_else(|| {
            (now_utc - chrono::Duration::milliseconds(wall_ms))
                .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, false)
        });
        let is_new_session =
            self.monitor_active_session_id.is_none() || self.monitor_last_saved_ns.is_none();
        let session_id = self
            .monitor_active_session_id
            .clone()
            .unwrap_or_else(format::new_session_id);
        let audio_path = self
            .audio_capture_path
            .as_ref()
            .map(|p| p.display().to_string());
        let summary = SessionSummary {
            session_id: session_id.clone(),
            mode: "monitor".to_string(),
            profile: self.profile.name.clone(),
            started_at,
            ended_at,
            duration_s: duration,
            total_hits: normalized_hits.len(),
            bpm_start: None,
            bpm_peak,
            mean_jitter_ms: None,
            ghost_ratio: Some(metrics.ghost_ratio),
            hand_balance: None,
            fatigue_onset_s: None,
            notes,
            chart_id: None,
            next_step,
            audio_path,
        };
        let start_index = self
            .monitor_persisted_events
            .min(self.monitor.events.len());
        let new_events: Vec<MidiEvent> = self
            .monitor
            .events
            .iter()
            .skip(start_index)
            .cloned()
            .collect();
        let raw_events = normalize_raw_events(&new_events, Some(started_ns));
        match self
            .store
            .checkpoint_monitor_session(&summary, &pad_stats, &raw_events)
        {
            Ok(()) => {
                if is_new_session {
                    self.monitor.saved_sessions += 1;
                }
                if self.monitor_started_at_iso.is_none() {
                    self.monitor_started_at_iso = Some(summary.started_at.clone());
                }
                self.monitor_persisted_events = self.monitor.events.len();
                self.monitor_persisted_hits = self.monitor.hits.len();
                self.monitor_last_saved_ns = Some(now_ns);
                self.monitor_last_save_error = None;
                self.monitor_active_session_id = if finalize {
                    None
                } else {
                    Some(session_id.clone())
                };
                if !silent {
                    let mut message = format!(
                        "Saved monitor session ({} hits, {} raw events for training).",
                        summary.total_hits, self.monitor_persisted_events
                    );
                    if segmented.take_count > 1 || segmented.break_count > 0 {
                        message.push_str(&format!(
                            " {} take{} segmented, {} break{} excluded from active time.",
                            segmented.take_count,
                            if segmented.take_count == 1 { "" } else { "s" },
                            segmented.break_count,
                            if segmented.break_count == 1 { "" } else { "s" }
                        ));
                    }
                    self.monitor.flash = Some(Flash::ok(message));
                }
                Ok(Some(session_id))
            }
            Err(error) => {
                let message = format!("Could not save session: {error}");
                self.monitor_last_save_error = Some(error.to_string());
                self.monitor_last_autosave_attempt_ns = Some(now_ns);
                if !silent {
                    self.monitor.flash = Some(Flash::err(message.clone()));
                }
                Err(message)
            }
        }
    }

    fn clear_monitor_session_tracking(&mut self) {
        self.monitor_active_session_id = None;
        self.monitor_persisted_events = 0;
        self.monitor_persisted_hits = 0;
        self.monitor_started_at_iso = None;
        self.monitor_last_saved_ns = None;
        self.monitor_last_autosave_attempt_ns = None;
        self.monitor_last_activity_ns = None;
        self.monitor_last_save_error = None;
        self.monitor_session_is_demo = false;
        self.monitor_has_live_events = false;
        self.monitor_session_started_ns = None;
        self.audio_capture_path = None;
        self.audio_capture_error = None;
    }

    // ------------------------------------------------------------------
    // USB audio capture
    // ------------------------------------------------------------------

    /// Refresh the list of available system audio input devices.
    pub fn refresh_audio_input_devices(&mut self) {
        self.audio_input_devices = list_input_devices();
    }

    /// Start recording USB audio (e.g. Roland TD-25 stereo mix) to a WAV file
    /// linked to the active monitor session epoch.
    ///
    /// When `auto` is true and no matching drum audio device is connected,
    /// this returns `Ok(None)` without setting an error flash so live MIDI
    /// still works seamlessly on audio-less setups.
    pub fn start_audio_capture(&mut self, auto: bool) -> Result<Option<String>, String> {
        if self.audio_capture.is_recording() {
            return Ok(self.audio_capture.device().map(str::to_string));
        }
        self.refresh_audio_input_devices();
        let preferred = self.settings.audio_input_device.as_deref();
        let midi_port = self.midi.selected_input.as_deref();
        let matched = drum_bench_audio::select_input_device(
            &self.audio_input_devices,
            preferred,
            midi_port,
        );
        if matched.is_none() {
            if auto {
                self.audio_capture_error = None;
                return Ok(None);
            }
            let msg = match preferred {
                Some(name) if !name.trim().is_empty() => {
                    format!("Audio input device '{name}' is not connected.")
                }
                _ => "No drum USB audio input found. Plug in your kit or pick a device in Settings.".to_string(),
            };
            self.audio_capture_error = Some(msg.clone());
            return Err(msg);
        }
        let session_id = self
            .monitor_active_session_id
            .clone()
            .unwrap_or_else(|| {
                let id = format::new_session_id();
                self.monitor_active_session_id = Some(id.clone());
                id
            });
        let wav_path = if self.audio_capture_path.is_some() {
            let ts = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
            self.recordings_dir.join(format!("{session_id}-{ts}.wav"))
        } else {
            self.recordings_dir.join(format!("{session_id}.wav"))
        };
        match self.audio_capture.start(&wav_path, preferred, midi_port) {
            Ok(device) => {
                self.audio_capture_path = Some(wav_path);
                self.audio_capture_error = None;
                self.audio_capture_auto_started = auto;
                Ok(Some(device))
            }
            Err(error) => {
                let msg = error.to_string();
                self.audio_capture_error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    /// Stop active audio capture and finalize the WAV header.
    pub fn stop_audio_capture(&mut self) -> Option<AudioRecordingInfo> {
        let result = self.audio_capture.stop()?;
        self.audio_capture_auto_started = false;
        match result {
            Ok(info) => {
                self.audio_capture_error = None;
                self.audio_capture_last_info = Some(info.clone());
                Some(info)
            }
            Err(error) => {
                self.audio_capture_error = Some(error.to_string());
                None
            }
        }
    }

    /// Load a recorded session WAV file in Play-Along and navigate there.
    pub fn open_session_audio_in_play_along(&mut self, path: &str) -> Result<(), String> {
        if let Err(err) = self.load_play_along_file(path) {
            self.progress.audio_error = Some(err.clone());
            return Err(err);
        }
        self.progress.audio_error = None;
        self.screen = Screen::PlayAlong;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Song library, audio fingerprinting & per-song reports
    // ------------------------------------------------------------------

    /// Segment a saved session into takes, fingerprint each take against the
    /// local Song Library (using MIDI-hit frame masking when audio exists),
    /// persist `session_takes`, and report matched vs unknown counts.
    pub fn analyze_and_match_session_takes(
        &mut self,
        session_id: &str,
    ) -> Result<SessionMatchSummary, String> {
        let session = self
            .store
            .get_session(session_id)
            .map_err(|e| format!("Could not load session: {e}"))?
            .ok_or_else(|| format!("Session '{session_id}' not found."))?;
        let raw_events = self
            .store
            .load_raw_events(session_id, Some(&self.profile))
            .map_err(|e| {
                let msg = format!("Could not load raw events: {e}");
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;
        // Filter finite timestamps and sort identically to `segment_practice`
        // so `seg.start_hit..seg.end_hit_exclusive` slices the exact right hits.
        let mut hits: Vec<HitEvent> = raw_events
            .into_iter()
            .filter_map(|e| match e {
                MidiEvent::Hit(h) if h.session_time_s.is_finite() => Some(h),
                _ => None,
            })
            .collect();
        if hits.is_empty() {
            let msg = "Session has no drum hits to segment into takes.".to_string();
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            return Err(msg);
        }
        hits.sort_by(|a, b| a.session_time_s.total_cmp(&b.session_time_s));

        let segmented = segment_practice(&hits, &TakeOptions::default());
        let existing_takes = self
            .store
            .list_session_takes(session_id)
            .map_err(|e| {
                let msg = format!("Could not load existing takes: {e}");
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;
        let existing_by_idx: BTreeMap<i32, SessionTakeRecord> = existing_takes
            .into_iter()
            .map(|t| (t.take_index, t))
            .collect();

        // Decode audio once if present; surface corrupt/unreadable WAV errors.
        let mut audio_warning: Option<String> = None;
        let decoded_audio = match session.summary.audio_path.as_deref() {
            Some(p) if Path::new(p).exists() => match decode_audio_file(p) {
                Ok(audio) => Some(audio),
                Err(err) => {
                    audio_warning = Some(format!("Audio could not be decoded ({err}); segmented MIDI takes only."));
                    None
                }
            },
            _ => None,
        };

        let stored_fps = self.store.list_song_fingerprints().map_err(|e| {
            let msg = format!("Could not load song fingerprints: {e}");
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            msg
        })?;
        let mut decoded_fps: Vec<(String, Vec<FingerprintHash>)> = Vec::with_capacity(stored_fps.len());
        for fp in &stored_fps {
            match decode_hashes(&fp.hashes_blob) {
                Ok(hashes) => decoded_fps.push((fp.song_id.clone(), hashes)),
                Err(err) => {
                    audio_warning.get_or_insert_with(|| {
                        format!("Skipped corrupt fingerprint for '{}': {err}", fp.song_id)
                    });
                }
            }
        }
        let candidates: Vec<(String, &[FingerprintHash])> = decoded_fps
            .iter()
            .map(|(id, hashes)| (id.clone(), hashes.as_slice()))
            .collect();

        let mut records = Vec::with_capacity(segmented.segments.len());
        let mut matched_takes = 0usize;

        for seg in &segmented.segments {
            let take_idx = seg.index as i32;
            let take_hits = &hits[seg.start_hit..seg.end_hit_exclusive.min(hits.len())];
            let ghost_ratio = Some(compute_dynamic_metrics(take_hits, None, None, None).ghost_ratio);

            // Preserve any manual tag already assigned to this take.
            let (mut song_id, mut song_offset_s, mut match_confidence) = existing_by_idx
                .get(&take_idx)
                .map(|t| (t.song_id.clone(), t.song_offset_s, t.match_confidence))
                .unwrap_or((None, None, None));

            if song_id.is_none() {
                if let (Some(audio), false) = (&decoded_audio, candidates.is_empty()) {
                    let sr = audio.sample_rate as f64;
                    let ch = audio.channels as usize;
                    let total_frames = audio.samples.len() / ch.max(1);
                    let s0 = (seg.start_s.max(0.0) * sr).floor() as usize;
                    let s1 = (seg.end_s.max(seg.start_s) * sr).ceil() as usize;
                    let s1 = s1.min(total_frames);
                    if s0 < s1 {
                        let slice = &audio.samples[(s0 * ch)..(s1 * ch)];
                        let mask_times: Vec<f64> = take_hits
                            .iter()
                            .map(|h| (h.session_time_s - seg.start_s).max(0.0))
                            .collect();
                        let fp = fingerprint_samples(
                            slice,
                            audio.sample_rate,
                            audio.channels,
                            &mask_times,
                            ChannelMixMode::Mono,
                        );
                        if let Some(m) = match_fingerprint(
                            &fp,
                            &candidates,
                            DEFAULT_MIN_MATCH_SCORE,
                            DEFAULT_MIN_MATCH_CONFIDENCE,
                        ) {
                            song_id = Some(m.song_id);
                            song_offset_s = Some(m.song_offset_s);
                            match_confidence = Some(m.confidence);
                        }
                    }
                }
            }

            if song_id.is_some() {
                matched_takes += 1;
            }
            records.push(SessionTakeRecord {
                take_index: take_idx,
                start_s: seg.start_s,
                end_s: seg.end_s,
                active_duration_s: seg.active_duration_s,
                hit_count: seg.hit_count,
                estimated_bpm: seg.estimated_bpm,
                ioi_jitter_ms: seg.ioi_jitter_ms,
                mean_velocity: seg.mean_velocity,
                ghost_ratio,
                song_id,
                song_offset_s,
                match_confidence,
            });
        }

        let total_takes = records.len();
        let unmatched_takes = total_takes.saturating_sub(matched_takes);
        self.store
            .replace_session_takes(session_id, &records)
            .map_err(|e| {
                let msg = format!("Could not save session takes: {e}");
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;
        self.progress.inspected_session_id = Some(session_id.to_string());
        let summary = SessionMatchSummary {
            session_id: session_id.to_string(),
            total_takes,
            matched_takes,
            unmatched_takes,
        };
        let flash_text = match audio_warning {
            Some(warn) => format!(
                "Scanned {total_takes} take(s): {matched_takes} matched, {unmatched_takes} unknown. {warn}"
            ),
            None => format!(
                "Scanned {total_takes} take(s): {matched_takes} matched, {unmatched_takes} unknown."
            ),
        };
        self.progress.song_flash = Some(Flash::ok(flash_text));
        Ok(summary)
    }

    /// Name/tag a take as a song, fingerprint its audio slice (with MIDI hit
    /// masking) if available, and immediately re-match other unknown takes in
    /// the same session.
    pub fn tag_take_as_song(
        &mut self,
        session_id: &str,
        take_index: i32,
        title: &str,
        artist: &str,
    ) -> Result<String, String> {
        let clean_title = title.trim();
        if clean_title.is_empty() {
            let msg = "Enter a song title first.".to_string();
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            return Err(msg);
        }
        let takes = self
            .store
            .list_session_takes(session_id)
            .map_err(|e| format!("Could not load takes: {e}"))?;
        let take = takes
            .iter()
            .find(|t| t.take_index == take_index)
            .ok_or_else(|| format!("Take #{take_index} not found in session '{session_id}'."))?
            .clone();
        let session = self
            .store
            .get_session(session_id)
            .map_err(|e| format!("Could not load session: {e}"))?
            .ok_or_else(|| format!("Session '{session_id}' not found."))?;

        let song_id = slugify_chart_id(clean_title);
        let now = format::now_iso();
        let existing_song = self.store.get_song(&song_id).ok().flatten();
        let song = SongRecord {
            song_id: song_id.clone(),
            title: clean_title.to_string(),
            artist: artist.trim().to_string(),
            duration_s: existing_song
                .as_ref()
                .and_then(|s| s.duration_s)
                .or(Some(take.active_duration_s)),
            bpm: existing_song
                .as_ref()
                .and_then(|s| s.bpm)
                .or(take.estimated_bpm),
            source_path: existing_song
                .as_ref()
                .and_then(|s| s.source_path.clone())
                .or_else(|| session.summary.audio_path.clone()),
            created_at: existing_song
                .map(|s| s.created_at)
                .unwrap_or_else(|| now.clone()),
            updated_at: now,
        };
        self.store
            .upsert_song(&song)
            .map_err(|e| format!("Could not save song: {e}"))?;

        let mut fingerprinted = false;
        let mut assigned_offset = take.song_offset_s.or(Some(0.0));
        let mut assigned_conf = take.match_confidence.or(Some(1.0));
        let existing_song_fps: Vec<(String, Vec<FingerprintHash>)> = self
            .store
            .list_song_fingerprints()
            .unwrap_or_default()
            .into_iter()
            .filter(|fp| fp.song_id == song_id)
            .filter_map(|fp| decode_hashes(&fp.hashes_blob).ok().map(|h| (fp.song_id, h)))
            .collect();

        if let Some(audio_path) = session.summary.audio_path.as_deref() {
            if Path::new(audio_path).exists() {
                let mask_times: Vec<f64> = self
                    .store
                    .load_raw_events(session_id, Some(&self.profile))
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|e| match e {
                        MidiEvent::Hit(h)
                            if h.session_time_s.is_finite()
                                && h.session_time_s >= take.start_s
                                && h.session_time_s <= take.end_s =>
                        {
                            Some((h.session_time_s - take.start_s).max(0.0))
                        }
                        _ => None,
                    })
                    .collect();
                if let Ok(fp) = fingerprint_audio_file(
                    audio_path,
                    take.start_s,
                    Some(take.end_s),
                    &mask_times,
                    ChannelMixMode::Mono,
                ) {
                    if !fp.hashes.is_empty() {
                        // Preserve real offset when tagging against an existing reference song.
                        if !existing_song_fps.is_empty() {
                            let refs: Vec<(String, &[FingerprintHash])> = existing_song_fps
                                .iter()
                                .map(|(id, h)| (id.clone(), h.as_slice()))
                                .collect();
                            if let Some(m) = match_fingerprint(
                                &fp,
                                &refs,
                                DEFAULT_MIN_MATCH_SCORE,
                                DEFAULT_MIN_MATCH_CONFIDENCE,
                            ) {
                                assigned_offset = Some(m.song_offset_s);
                                assigned_conf = Some(m.confidence);
                            }
                        } else {
                            let blob = encode_hashes(&fp.hashes);
                            self.store
                                .add_song_fingerprint(
                                    &song_id,
                                    &format!("take-{take_index}"),
                                    fp.duration_s,
                                    fp.hashes.len(),
                                    &blob,
                                )
                                .map_err(|e| {
                                    let msg = format!("Could not save fingerprint: {e}");
                                    self.progress.song_flash = Some(Flash::err(msg.clone()));
                                    msg
                                })?;
                            fingerprinted = true;
                        }
                    }
                }
            }
        }

        self.store
            .assign_take_song(
                session_id,
                take_index,
                Some(&song_id),
                assigned_offset,
                assigned_conf,
            )
            .map_err(|e| {
                let msg = format!("Could not link take to song: {e}");
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;

        // Re-scan so any other takes of the same song in this session auto-map.
        if fingerprinted {
            let _ = self.analyze_and_match_session_takes(session_id);
        }
        self.progress.selected_song_id = Some(song_id.clone());
        self.progress.song_title_draft.clear();
        self.progress.song_artist_draft.clear();
        self.progress.song_flash = Some(Flash::ok(if fingerprinted {
            format!("Saved '{clean_title}' and stored its audio fingerprint for future auto-matching.")
        } else {
            format!("Saved '{clean_title}' (no audio file linked — tag future takes manually or import a backing track).")
        }));
        Ok(song_id)
    }

    /// Import a clean backing-track audio file directly into the Song Library.
    pub fn import_song_reference(
        &mut self,
        audio_path: &str,
        title: &str,
        artist: &str,
    ) -> Result<String, String> {
        let trimmed_path = audio_path.trim();
        if trimmed_path.is_empty() {
            let msg = "Enter a path to an audio file (WAV/FLAC/MP3/OGG).".to_string();
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            return Err(msg);
        }
        let derived_title = if title.trim().is_empty() {
            Path::new(trimmed_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Untitled song")
                .to_string()
        } else {
            title.trim().to_string()
        };
        let fp = fingerprint_audio_file(trimmed_path, 0.0, None, &[], ChannelMixMode::Mono)
            .map_err(|e| {
                let msg = format!("Could not fingerprint audio: {e}");
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;
        if fp.hashes.is_empty() {
            let msg = "Audio file is too short or silent to fingerprint.".to_string();
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            return Err(msg);
        }
        let song_id = slugify_chart_id(&derived_title);
        let now = format::now_iso();
        let existing = self.store.get_song(&song_id).ok().flatten();
        let song = SongRecord {
            song_id: song_id.clone(),
            title: derived_title.clone(),
            artist: artist.trim().to_string(),
            duration_s: Some(fp.duration_s),
            bpm: existing.as_ref().and_then(|s| s.bpm),
            source_path: Some(trimmed_path.to_string()),
            created_at: existing
                .map(|s| s.created_at)
                .unwrap_or_else(|| now.clone()),
            updated_at: now,
        };
        self.store
            .upsert_song(&song)
            .map_err(|e| format!("Could not save song: {e}"))?;
        let blob = encode_hashes(&fp.hashes);
        self.store
            .add_song_fingerprint(
                &song_id,
                "reference",
                fp.duration_s,
                fp.hashes.len(),
                &blob,
            )
            .map_err(|e| format!("Could not store reference fingerprint: {e}"))?;
        self.progress.selected_song_id = Some(song_id.clone());
        self.progress.song_import_path.clear();
        self.progress.import_title_draft.clear();
        self.progress.import_artist_draft.clear();
        self.progress.song_flash = Some(Flash::ok(format!(
            "Imported '{derived_title}' ({} fingerprint hashes).",
            fp.hashes.len()
        )));
        Ok(song_id)
    }

    /// Optional AcoustID / MusicBrainz lookup for one take's audio slice.
    pub fn identify_take_with_acoustid(
        &mut self,
        session_id: &str,
        take_index: i32,
    ) -> Result<IdentifiedTrack, String> {
        let session = self
            .store
            .get_session(session_id)
            .map_err(|e| format!("Could not load session: {e}"))?
            .ok_or_else(|| format!("Session '{session_id}' not found."))?;
        let audio_path = session
            .summary
            .audio_path
            .as_deref()
            .ok_or_else(|| "Session has no recorded WAV file.".to_string())?;
        let takes = self
            .store
            .list_session_takes(session_id)
            .map_err(|e| format!("Could not load takes: {e}"))?;
        let take = takes
            .iter()
            .find(|t| t.take_index == take_index)
            .ok_or_else(|| format!("Take #{take_index} not found."))?;

        let decoded = decode_audio_file(audio_path)
            .map_err(|e| format!("Could not decode session audio: {e}"))?;
        let sr = decoded.sample_rate as f64;
        let ch = decoded.channels as usize;
        let total = decoded.samples.len() / ch.max(1);
        let s0 = (take.start_s.max(0.0) * sr).floor() as usize;
        let s1 = (take.end_s.max(take.start_s) * sr).ceil() as usize;
        let s1 = s1.min(total);
        if s0 >= s1 {
            return Err("Take audio slice is empty.".to_string());
        }
        let temp_path = self
            .recordings_dir
            .join(format!(".tmp-acoustid-{session_id}-{take_index}.wav"));
        struct TempCleanup(PathBuf);
        impl Drop for TempCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = TempCleanup(temp_path.clone());
        let mut writer =
            WavStreamWriter::create(&temp_path, "acoustid-clip", decoded.sample_rate, decoded.channels)
                .map_err(|e| {
                    let msg = e.to_string();
                    self.progress.song_flash = Some(Flash::err(msg.clone()));
                    msg
                })?;
        writer
            .write_interleaved_f32(&decoded.samples[(s0 * ch)..(s1 * ch)])
            .map_err(|e| {
                let msg = e.to_string();
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                msg
            })?;
        writer.finalize().map_err(|e| {
            let msg = e.to_string();
            self.progress.song_flash = Some(Flash::err(msg.clone()));
            msg
        })?;

        let result = identify_with_acoustid(&temp_path, &self.settings.acoustid_api_key)
            .map_err(|e| e.to_string());

        match result {
            Ok(track) => {
                self.progress.song_title_draft = track.title.clone();
                self.progress.song_artist_draft = track.artist.clone().unwrap_or_default();
                self.progress.song_flash = Some(Flash::ok(format!(
                    "AcoustID matched '{}' (score {:.0}%). Click Save song to confirm.",
                    track.title,
                    track.score * 100.0
                )));
                Ok(track)
            }
            Err(msg) => {
                self.progress.song_flash = Some(Flash::err(msg.clone()));
                Err(msg)
            }
        }
    }

    /// Build a full per-song performance report across every linked take.
    pub fn build_song_performance_report(
        &self,
        song_id: &str,
    ) -> Result<SongPerformanceReport, String> {
        let song = self
            .store
            .get_song(song_id)
            .map_err(|e| format!("Could not load song: {e}"))?
            .ok_or_else(|| format!("Song '{song_id}' not found."))?;
        let linked = self
            .store
            .list_takes_for_song(song_id)
            .map_err(|e| format!("Could not load song takes: {e}"))?;
        let metrics: Vec<SongTakeMetrics> = linked
            .into_iter()
            .map(|row| SongTakeMetrics {
                session_id: row.session_id,
                started_at: row.started_at,
                take_index: row.take.take_index,
                start_s: row.take.start_s,
                end_s: row.take.end_s,
                active_duration_s: row.take.active_duration_s,
                hit_count: row.take.hit_count,
                estimated_bpm: row.take.estimated_bpm,
                ioi_jitter_ms: row.take.ioi_jitter_ms,
                mean_velocity: row.take.mean_velocity,
                ghost_ratio: row.take.ghost_ratio,
                song_offset_s: row.take.song_offset_s,
                match_confidence: row.take.match_confidence,
            })
            .collect();
        Ok(build_song_report(
            &song.song_id,
            &song.title,
            &song.artist,
            &metrics,
            15.0,
        ))
    }

    /// Delete a song (and its fingerprints) from the local Song Library.
    pub fn delete_song(&mut self, song_id: &str) -> Result<(), String> {
        self.store
            .delete_song(song_id)
            .map_err(|e| format!("Could not delete song: {e}"))?;
        if self.progress.selected_song_id.as_deref() == Some(song_id) {
            self.progress.selected_song_id = None;
        }
        Ok(())
    }

    fn monitor_live_dirty(&self) -> bool {
        self.monitor_has_live_events
            && !self.monitor_session_is_demo
            && !self.monitor.events.is_empty()
            && self.monitor.events.len() > self.monitor_persisted_events
    }

    /// Periodically or after an idle pause flush dirty live monitor data.
    pub fn maybe_autosave_monitor(&mut self, now_ns: i64) {
        if !self.monitor_live_dirty() {
            return;
        }
        let periodic_ref = self
            .monitor_last_saved_ns
            .or(self.monitor_last_autosave_attempt_ns)
            .or(self.monitor_session_started_ns)
            .unwrap_or(now_ns);
        let periodic_due =
            now_ns.saturating_sub(periodic_ref) >= MONITOR_AUTOSAVE_INTERVAL_NS;
        let idle_due = self
            .monitor_last_activity_ns
            .map_or(false, |last| now_ns.saturating_sub(last) >= MONITOR_IDLE_FLUSH_NS);
        if !periodic_due && !idle_due {
            return;
        }
        if self.monitor_last_save_error.is_some() {
            if let Some(attempt) = self.monitor_last_autosave_attempt_ns {
                if now_ns.saturating_sub(attempt) < MONITOR_IDLE_FLUSH_NS {
                    return;
                }
            }
        }
        self.monitor_last_autosave_attempt_ns = Some(now_ns);
        let _ = self.flush_monitor_session(now_ns, true, false);
    }

    fn monitor_autosave_deadline_ns(&self, now_ns: i64) -> Option<i64> {
        if !self.monitor_live_dirty() {
            return None;
        }
        let periodic_ref = self
            .monitor_last_saved_ns
            .or(self.monitor_last_autosave_attempt_ns)
            .or(self.monitor_session_started_ns)
            .unwrap_or(now_ns);
        let periodic = periodic_ref.saturating_add(MONITOR_AUTOSAVE_INTERVAL_NS);
        let idle = self
            .monitor_last_activity_ns
            .map(|last| last.saturating_add(MONITOR_IDLE_FLUSH_NS))
            .unwrap_or(periodic);
        let mut deadline = periodic.min(idle);
        if self.monitor_last_save_error.is_some() {
            if let Some(attempt) = self.monitor_last_autosave_attempt_ns {
                deadline = deadline.max(attempt.saturating_add(MONITOR_IDLE_FLUSH_NS));
            }
        }
        Some(deadline)
    }

    // ------------------------------------------------------------------
    // MIDI
    // ------------------------------------------------------------------

    /// Re-probe available MIDI ports (gracefully empty on headless hosts).
    pub fn refresh_midi_ports(&mut self) {
        self.midi.input_ports = list_input_ports();
        self.midi.output_ports = list_output_ports();
        let keep_input = self
            .midi
            .selected_input
            .as_ref()
            .filter(|port| self.midi.input_ports.iter().any(|p| p == *port))
            .cloned()
            .or_else(|| {
                self.settings
                    .midi_input
                    .as_ref()
                    .filter(|port| self.midi.input_ports.iter().any(|p| p == *port))
                    .cloned()
            })
            .or_else(|| self.midi.input_ports.first().cloned());
        self.midi.selected_input = keep_input;
        let keep_output = self
            .midi
            .selected_output
            .as_ref()
            .filter(|port| self.midi.output_ports.iter().any(|p| p == *port))
            .cloned()
            .or_else(|| {
                self.settings
                    .midi_output
                    .as_ref()
                    .filter(|port| self.midi.output_ports.iter().any(|p| p == *port))
                    .cloned()
            })
            .or_else(|| self.midi.output_ports.first().cloned());
        self.midi.selected_output = keep_output;
    }

    /// Connect to the first available kit automatically.
    ///
    /// Prefers the saved input port, then a port matching the loaded profile's
    /// `device_match` fingerprints, then the first available input port.
    /// Returns true when a live listener is open. Does nothing (no error
    /// flash) when no MIDI input ports exist.
    pub fn auto_connect_midi(&mut self) -> bool {
        if self.is_live() {
            return true;
        }
        let ports = self.midi.input_ports.clone();
        let saved = self
            .settings
            .midi_input
            .clone()
            .filter(|port| ports.iter().any(|p| p == port));
        let by_profile = self.profile.device_match.iter().find_map(|needle| {
            let needle = needle.trim().to_lowercase();
            if needle.is_empty() {
                return None;
            }
            ports
                .iter()
                .find(|port| port.to_lowercase().contains(&needle))
                .cloned()
        });
        let chosen = saved
            .or(by_profile)
            .or_else(|| self.midi.selected_input.clone())
            .or_else(|| ports.first().cloned());
        let Some(port) = chosen else {
            return false;
        };
        self.connect_midi(Some(&port)).is_ok()
    }

    /// Open a live MIDI input listener on the selected/requested port.
    pub fn connect_midi(&mut self, port: Option<&str>) -> Result<(), String> {
        if self.midi.listener.is_some() {
            self.disconnect_midi();
        }
        let chosen = port
            .map(|value| value.to_string())
            .or_else(|| self.midi.selected_input.clone())
            .or_else(|| self.midi.input_ports.first().cloned());
        let Some(port) = chosen.filter(|value| !value.trim().is_empty()) else {
            let message =
                "No MIDI input ports found. Connect a drum module and press Refresh.".to_string();
            self.midi.error = Some(message.clone());
            self.midi.flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        let mut listener = MidiListener::new(self.profile.clone())
            .with_port(Some(port.clone()))
            .with_latency_offset_ms(self.settings.latency_offset_ms);
        match listener.start() {
            Ok(()) => {
                self.midi.listener = Some(listener);
                self.midi.selected_input = Some(port.clone());
                self.midi.error = None;
                self.midi.flash = Some(Flash::ok(format!("Connected to {port}")));
                if self.monitor_session_is_demo {
                    // Switching from demo to live: stop any manual demo capture
                    // and drop synthetic demo hits so they never contaminate a
                    // live training session.
                    self.stop_audio_capture();
                    let now_ns = self.now_ns();
                    if !self.monitor.hits.is_empty() || !self.monitor.events.is_empty() {
                        self.monitor.reset(now_ns);
                    }
                    self.clear_monitor_session_tracking();
                    self.monitor_session_is_demo = false;
                }
                self.monitor.demo_running = false;
                if self.settings.audio_capture_enabled && !self.audio_capture.is_recording() {
                    let _ = self.start_audio_capture(true);
                }
                Ok(())
            }
            Err(error) => {
                let message = format!("MIDI unavailable: {error}");
                self.midi.error = Some(message.clone());
                self.midi.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    /// Close any live MIDI listener.
    pub fn disconnect_midi(&mut self) {
        let now_ns = self.now_ns();
        if let Some(mut listener) = self.midi.listener.take() {
            // Stop the backend first so no callback can enqueue more frames,
            // then drain the receiver tail through the parser.
            let events = listener.stop_and_drain();
            for event in events {
                self.record_live_event(event, now_ns);
            }
            self.midi.flash = Some(Flash::ok("Disconnected."));
        }
        if self.audio_capture_auto_started && self.audio_capture.is_recording() {
            self.stop_audio_capture();
        }
        if self.monitor_live_dirty() {
            // Keep the active session open so a reconnect continues it.
            if let Err(message) = self.flush_monitor_session(now_ns, true, false) {
                self.monitor.flash = Some(Flash::err(message));
            }
        }
        self.midi.error = None;
    }

    // ------------------------------------------------------------------
    // Library
    // ------------------------------------------------------------------

    /// Reload charts from storage and keep selection/edit drafts consistent.
    pub fn refresh_charts(&mut self) {
        match self.store.list_charts() {
            Ok(charts) => {
                self.library.charts = charts;
                let selection_valid = self
                    .library
                    .selected_id
                    .as_ref()
                    .map_or(false, |id| self.library.charts.iter().any(|c| &c.id == id));
                if !selection_valid {
                    self.library.selected_id = self.library.charts.first().map(|c| c.id.clone());
                    self.library.delete_armed = None;
                }
                let progress_valid = self
                    .progress
                    .selected_chart
                    .as_ref()
                    .map_or(false, |id| self.library.charts.iter().any(|c| &c.id == id));
                if !progress_valid {
                    self.progress.selected_chart =
                        self.library.charts.first().map(|c| c.id.clone());
                }
                self.load_edit_from_selected();
                let existing: Vec<String> = self
                    .library
                    .charts
                    .iter()
                    .map(|chart| chart.id.clone())
                    .collect();
                let favorites_before = self.settings.favorite_chart_ids.clone();
                let queue_before = self.settings.practice_queue_ids.clone();
                if self.settings.prune_missing_chart_ids(&existing) {
                    if let Err(error) = self.persist_library_settings(None) {
                        self.restore_library_lists(favorites_before, queue_before);
                        self.library.flash = Some(Flash::err(error));
                    }
                }
            }
            Err(error) => {
                self.library.flash = Some(Flash::err(format!("Could not load charts: {error}")));
            }
        }
    }

    /// Selected chart in the library, if any.
    pub fn selected_chart(&self) -> Option<&Chart> {
        let id = self.library.selected_id.as_ref()?;
        self.library.charts.iter().find(|chart| &chart.id == id)
    }

    fn load_edit_from_selected(&mut self) {
        let draft = self
            .selected_chart()
            .map(|chart| (chart.id.clone(), ChartEditDraft::from_chart(chart)));
        if let Some((id, draft)) = draft {
            self.library.edit = draft;
            self.library.edit_for = Some(id);
        } else {
            self.library.edit = ChartEditDraft::default();
            self.library.edit_for = None;
        }
    }

    /// Select a chart in the library by id.
    pub fn select_chart(&mut self, id: &str) {
        if self.library.charts.iter().any(|chart| chart.id == id) {
            self.library.selected_id = Some(id.to_string());
            self.library.delete_armed = None;
            self.load_edit_from_selected();
        }
    }

    fn register_new_chart(&mut self, saved: Chart) -> String {
        let id = saved.id.clone();
        let name = saved.name.clone();
        self.refresh_charts();
        self.library.selected_id = Some(id.clone());
        self.library.delete_armed = None;
        self.load_edit_from_selected();
        self.library.flash = Some(Flash::ok(format!(
            "Saved chart '{name}' ({} notes).",
            saved.events.len()
        )));
        id
    }

    /// Charts visible in the Library list, honoring text filter and favorites.
    pub fn filtered_library_charts(&self) -> Vec<Chart> {
        let filter = self.library.filter.trim().to_lowercase();
        self.library
            .charts
            .iter()
            .filter(|chart| {
                (!self.library.favorites_only
                    || self
                        .settings
                        .favorite_chart_ids
                        .iter()
                        .any(|id| id == &chart.id))
                    && chart_matches_library_filter(chart, &filter)
            })
            .cloned()
            .collect()
    }

    /// Check whether a chart id is currently a favorite.
    pub fn is_favorite(&self, id: &str) -> bool {
        self.settings
            .favorite_chart_ids
            .iter()
            .any(|item| item == id)
    }

    fn library_chart_name(&self, id: &str) -> Option<(String, String)> {
        self.library
            .charts
            .iter()
            .find(|chart| chart.id == id)
            .map(|chart| (chart.id.clone(), chart.name.clone()))
    }

    fn restore_library_lists(&mut self, favorites: Vec<String>, queue: Vec<String>) {
        self.settings.favorite_chart_ids = favorites;
        self.settings.practice_queue_ids = queue;
    }

    fn persist_library_settings(&mut self, success: Option<String>) -> Result<(), String> {
        self.settings.normalize_library_ids();
        if let Err(error) = self.settings.validate() {
            let message = format!("Could not save library organization: {error}");
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        if let Err(error) = self.settings.save(&self.config_path) {
            let message = format!(
                "Could not save library organization to {}: {error}",
                self.config_path.display()
            );
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        self.settings_ui.saved = self.settings.clone();
        if let Some(text) = success {
            self.library.flash = Some(Flash::ok(text));
        }
        Ok(())
    }

    /// Toggle a chart's favorite state and persist it.
    pub fn toggle_favorite(&mut self, id: &str) -> Result<bool, String> {
        let Some((_, name)) = self.library_chart_name(id) else {
            let message = format!("Chart '{id}' was not found in your library.");
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        let favorites_before = self.settings.favorite_chart_ids.clone();
        let queue_before = self.settings.practice_queue_ids.clone();
        let now_favorite = if self.is_favorite(id) {
            self.settings.favorite_chart_ids.retain(|item| item != id);
            false
        } else {
            self.settings.favorite_chart_ids.push(id.to_string());
            true
        };
        self.settings.normalize_library_ids();
        let text = if now_favorite {
            format!("Added '{name}' to favorites.")
        } else {
            format!("Removed '{name}' from favorites.")
        };
        if let Err(error) = self.persist_library_settings(Some(text)) {
            self.restore_library_lists(favorites_before, queue_before);
            return Err(error);
        }
        Ok(now_favorite)
    }

    /// Toggle favorite state for the currently selected Library chart.
    pub fn toggle_selected_favorite(&mut self) -> Result<bool, String> {
        let Some(id) = self.library.selected_id.clone() else {
            let message = "Select a chart first to favorite it.".to_string();
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        self.toggle_favorite(&id)
    }

    /// Append a chart to the practice queue / setlist (ignores duplicates).
    pub fn add_to_practice_queue(&mut self, id: &str) -> Result<(), String> {
        let Some((_, name)) = self.library_chart_name(id) else {
            let message = format!("Chart '{id}' was not found in your library.");
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        if self
            .settings
            .practice_queue_ids
            .iter()
            .any(|item| item == id)
        {
            self.library.flash = Some(Flash::ok(format!(
                "'{name}' is already in the practice queue."
            )));
            return Ok(());
        }
        if self.settings.practice_queue_ids.len() >= crate::settings::MAX_PRACTICE_QUEUE {
            let message = format!(
                "Practice queue is full (max {} charts).",
                crate::settings::MAX_PRACTICE_QUEUE
            );
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        let favorites_before = self.settings.favorite_chart_ids.clone();
        let queue_before = self.settings.practice_queue_ids.clone();
        self.settings.practice_queue_ids.push(id.to_string());
        self.settings.normalize_library_ids();
        if let Err(error) = self.persist_library_settings(Some(format!(
            "Added '{name}' to the practice queue ({} queued).",
            self.settings.practice_queue_ids.len()
        ))) {
            self.restore_library_lists(favorites_before, queue_before);
            return Err(error);
        }
        Ok(())
    }

    /// Add the selected Library chart to the practice queue.
    pub fn add_selected_to_practice_queue(&mut self) -> Result<(), String> {
        let Some(id) = self.library.selected_id.clone() else {
            let message = "Select a chart first to add it to the practice queue.".to_string();
            self.library.flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        self.add_to_practice_queue(&id)
    }

    /// Remove the queue entry at `index`.
    pub fn remove_practice_queue_at(&mut self, index: usize) -> Result<(), String> {
        let Some(id) = self.settings.practice_queue_ids.get(index).cloned() else {
            return Err("Practice queue item index out of range.".to_string());
        };
        let name = self
            .library_chart_name(&id)
            .map(|(_, name)| name)
            .unwrap_or_else(|| id.clone());
        let favorites_before = self.settings.favorite_chart_ids.clone();
        let queue_before = self.settings.practice_queue_ids.clone();
        self.settings.practice_queue_ids.remove(index);
        if let Err(error) = self
            .persist_library_settings(Some(format!("Removed '{name}' from the practice queue.")))
        {
            self.restore_library_lists(favorites_before, queue_before);
            return Err(error);
        }
        Ok(())
    }

    /// Remove a chart id from the practice queue wherever it appears.
    pub fn remove_from_practice_queue(&mut self, id: &str) -> Result<(), String> {
        let Some(index) = self
            .settings
            .practice_queue_ids
            .iter()
            .position(|item| item == id)
        else {
            return Ok(());
        };
        self.remove_practice_queue_at(index)
    }

    fn move_practice_queue_item(&mut self, index: usize, up: bool) -> Result<(), String> {
        let len = self.settings.practice_queue_ids.len();
        if index >= len {
            return Err("Practice queue item index out of range.".to_string());
        }
        let target = if up {
            if index == 0 {
                return Ok(());
            }
            index - 1
        } else {
            if index + 1 >= len {
                return Ok(());
            }
            index + 1
        };
        let favorites_before = self.settings.favorite_chart_ids.clone();
        let queue_before = self.settings.practice_queue_ids.clone();
        self.settings.practice_queue_ids.swap(index, target);
        if let Err(error) =
            self.persist_library_settings(Some("Reordered practice queue.".to_string()))
        {
            self.restore_library_lists(favorites_before, queue_before);
            return Err(error);
        }
        Ok(())
    }

    pub fn move_practice_queue_up(&mut self, index: usize) -> Result<(), String> {
        self.move_practice_queue_item(index, true)
    }

    pub fn move_practice_queue_down(&mut self, index: usize) -> Result<(), String> {
        self.move_practice_queue_item(index, false)
    }

    /// Clear all entries from the practice queue.
    pub fn clear_practice_queue(&mut self) -> Result<(), String> {
        if self.settings.practice_queue_ids.is_empty() {
            return Ok(());
        }
        let favorites_before = self.settings.favorite_chart_ids.clone();
        let queue_before = self.settings.practice_queue_ids.clone();
        self.settings.practice_queue_ids.clear();
        if let Err(error) =
            self.persist_library_settings(Some("Cleared practice queue.".to_string()))
        {
            self.restore_library_lists(favorites_before, queue_before);
            return Err(error);
        }
        Ok(())
    }

    /// Queue position progress as `(position_1_based, total)`; position is 0
    /// when the active drill chart is not part of the queue.
    pub fn practice_queue_progress(&self) -> (usize, usize) {
        let total = self.settings.practice_queue_ids.len();
        if total == 0 {
            return (0, 0);
        }
        if let DrillSource::Chart { id, .. } = &self.drill.source {
            if let Some(index) = self
                .settings
                .practice_queue_ids
                .iter()
                .position(|item| item == id)
            {
                return (index + 1, total);
            }
        }
        (0, total)
    }

    /// Send the first available queued chart to Drill.
    pub fn start_first_queued_chart(&mut self) -> Result<(), String> {
        let mut first: Option<(String, String)> = None;
        for id in &self.settings.practice_queue_ids {
            if let Some((chart_id, name)) = self.library_chart_name(id) {
                first = Some((chart_id, name));
                break;
            }
        }
        match first {
            Some((id, name)) => {
                self.set_chart_for_drill(&id, &name);
                self.library.flash = Some(Flash::ok(format!(
                    "Drill source set to queued chart '{name}'."
                )));
                Ok(())
            }
            None => {
                let message = "Practice queue is empty — add a chart first.".to_string();
                self.library.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    /// Export the selected Library chart in `format` to `app.library.export_dir`.
    pub fn export_selected_chart(&mut self, format: ExportFormat) -> Result<PathBuf, String> {
        let Some(chart) = self.selected_chart().cloned() else {
            let message = "Select a chart to export first.".to_string();
            self.library.flash = Some(Flash::err(message.clone()));
            self.library.export_flash = Some(Flash::err(message.clone()));
            return Err(message);
        };
        let dest_text = self.library.export_dir.clone();
        let result = self.export_chart_to_dir(&chart, format, &dest_text);
        match &result {
            Ok(path) => {
                let bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
                let message = format!(
                    "Exported {} · {} byte(s) · {}",
                    format.label(),
                    bytes,
                    path.display()
                );
                self.library.flash = Some(Flash::ok(message.clone()));
                self.library.export_flash = Some(Flash::ok(message));
            }
            Err(error) => {
                self.library.flash = Some(Flash::err(error.clone()));
                self.library.export_flash = Some(Flash::err(error.clone()));
            }
        }
        result
    }

    fn export_chart_to_dir(
        &self,
        chart: &Chart,
        format: ExportFormat,
        dest_text: &str,
    ) -> Result<PathBuf, String> {
        let trimmed = dest_text.trim();
        if trimmed.is_empty() {
            return Err("Enter an export directory first.".to_string());
        }
        let dir = expand_export_dir(trimmed);
        if dir.exists() && !dir.is_dir() {
            return Err(format!(
                "Export destination is not a directory: {}",
                dir.display()
            ));
        }
        std::fs::create_dir_all(&dir).map_err(|error| {
            format!(
                "Could not create export directory {}: {error}",
                dir.display()
            )
        })?;
        let bytes: Vec<u8> = match format {
            ExportFormat::AsciiTab => emit_ascii_chart(chart)
                .map(|text| text.into_bytes())
                .map_err(|error| format!("Could not export ASCII tab: {error}"))?,
            ExportFormat::MusicXml => emit_musicxml(chart)
                .map(|text| text.into_bytes())
                .map_err(|error| format!("Could not export MusicXML: {error}"))?,
            ExportFormat::Midi => {
                emit_midi_chart(chart).map_err(|error| format!("Could not export MIDI: {error}"))?
            }
            ExportFormat::Abc => emit_abc_chart(chart)
                .map(|text| text.into_bytes())
                .map_err(|error| format!("Could not export ABC: {error}"))?,
        };
        if bytes.is_empty() {
            return Err(format!("{} export produced no data.", format.label()));
        }
        let stem = sanitize_export_stem(&chart.name, &chart.id);
        let path = unique_export_path(&dir, &stem, format.extension());
        std::fs::write(&path, bytes)
            .map_err(|error| format!("Could not write export file {}: {error}", path.display()))?;
        Ok(path)
    }

    fn save_new_chart(&mut self, chart: Chart) -> Result<String, String> {
        match self.store.save_chart(&chart, false) {
            Ok(saved) => Ok(self.register_new_chart(saved)),
            Err(error) => {
                let message = format!("Could not save chart: {error}");
                self.library.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    /// Parse ASCII drum tab text and save it as a new chart.
    pub fn import_ascii_chart(
        &mut self,
        text: &str,
        name: &str,
        book: &str,
        page: Option<i32>,
        notes: &str,
    ) -> Result<String, String> {
        if text.trim().is_empty() {
            let message = "Paste or load ASCII drum tab first.";
            self.library.flash = Some(Flash::err(message));
            return Err(message.to_string());
        }
        let options = AsciiChartOptions {
            name: name.trim().to_string(),
            book: book.trim().to_string(),
            page,
            notes: notes.trim().to_string(),
            ..AsciiChartOptions::default()
        };
        let chart = match parse_ascii_chart_with_options(text, &options) {
            Ok(chart) => chart,
            Err(error) => {
                let message = format!("ASCII import failed: {error}");
                self.library.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        };
        let id = self.save_new_chart(chart)?;
        if let Some(chart) = self.selected_chart() {
            let notes_count = chart.events.len();
            let source = chart.source.clone();
            let flash = format!(
                "Saved chart '{}' from {} ({} notes).",
                chart.name,
                if source.is_empty() { "text" } else { &source },
                notes_count
            );
            self.library.flash = Some(Flash::ok(flash));
        }
        Ok(id)
    }

    /// Import the built-in demo rock groove once and select it.
    pub fn quick_start_demo_chart(&mut self) -> Result<String, String> {
        const DEMO_ID: &str = "demo-rock-groove";
        if let Ok(Some(_)) = self.store.get_chart(DEMO_ID) {
            self.refresh_charts();
            self.select_chart(DEMO_ID);
            self.library.flash = Some(Flash::ok("Demo chart is ready in your library."));
            return Ok(DEMO_ID.to_string());
        }
        self.import_ascii_chart(
            DEMO_ASCII_CHART,
            "Demo rock groove",
            "Built-in",
            Some(1),
            "Quick-start demo groove",
        )
    }

    /// Import a chart from a supported file path (or run OMR on an image/PDF).
    pub fn import_chart_file_from_path(&mut self, path: &str) -> Result<String, String> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            let message = "Enter a chart file path first.";
            self.library.flash = Some(Flash::err(message));
            return Err(message.to_string());
        }

        let (import_path, omr_cleanup, omr_note) = if is_omr_image_path(trimmed) {
            match run_omr_scan(trimmed) {
                Ok((xml_path, tmp_dir, model_label)) => (
                    xml_path.to_string_lossy().to_string(),
                    Some(tmp_dir),
                    Some(model_label),
                ),
                Err(message) => {
                    self.library.flash = Some(Flash::err(message.clone()));
                    return Err(message);
                }
            }
        } else {
            (trimmed.to_string(), None, None)
        };

        let options = ImportOptions::default();
        let result = match import_chart_file(&import_path, &self.profile, &options) {
            Ok(result) => result,
            Err(error) => {
                if let Some(dir) = omr_cleanup {
                    let _ = std::fs::remove_dir_all(dir);
                }
                let message = format!("Import failed: {error}");
                self.library.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        };
        if let Some(dir) = omr_cleanup {
            let _ = std::fs::remove_dir_all(dir);
        }

        let warnings = result.warnings.clone();
        let format = result.source_format.clone();
        let event_count = result.chart.events.len();
        let id = self.save_new_chart(result.chart)?;
        let mut flash = match omr_note {
            Some(model_label) => {
                format!("Scanned with OMR ({model_label}) and imported {event_count} notes.")
            }
            None => format!("Imported {format} chart ({event_count} notes)."),
        };
        if !warnings.is_empty() {
            flash.push_str(&format!(
                " {} warning(s): {}",
                warnings.len(),
                warnings.join("; ")
            ));
        }
        self.library.flash = Some(Flash::ok(flash));
        Ok(id)
    }

    /// Save inline edits for the selected chart.
    pub fn update_selected_chart(&mut self, draft: &ChartEditDraft) -> Result<(), String> {
        let Some(mut chart) = self.selected_chart().cloned() else {
            let message = "Select a chart to edit first.";
            self.library.flash = Some(Flash::err(message));
            return Err(message.to_string());
        };
        let name = draft.name.trim();
        if name.is_empty() {
            let message = "Chart name must not be empty.";
            self.library.flash = Some(Flash::err(message));
            return Err(message.to_string());
        }
        let page = match format::parse_optional_page(&draft.page) {
            Ok(page) => page,
            Err(error) => {
                self.library.flash = Some(Flash::err(error.clone()));
                return Err(error);
            }
        };
        chart.name = name.to_string();
        chart.description = draft.description.trim().to_string();
        chart.book = draft.book.trim().to_string();
        chart.page = page;
        chart.notes = draft.notes.trim().to_string();
        match self.store.save_chart(&chart, true) {
            Ok(saved) => {
                self.refresh_charts();
                self.library.selected_id = Some(saved.id.clone());
                self.load_edit_from_selected();
                self.library.flash = Some(Flash::ok(format!("Saved changes to '{}'.", saved.name)));
                Ok(())
            }
            Err(error) => {
                let message = format!("Could not save chart: {error}");
                self.library.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    /// Delete the selected chart (the UI calls this on the second click).
    pub fn delete_selected_chart(&mut self) -> Result<String, String> {
        let Some(id) = self.library.selected_id.clone() else {
            let message = "No chart selected.";
            self.library.flash = Some(Flash::err(message));
            return Err(message.to_string());
        };
        let name = self
            .selected_chart()
            .map(|chart| chart.name.clone())
            .unwrap_or_else(|| id.clone());
        match self.store.delete_chart(&id) {
            Ok(deleted) => {
                self.library.delete_armed = None;
                self.refresh_charts();
                let chart_removed = !self.library.charts.iter().any(|chart| chart.id == id);
                if deleted || chart_removed {
                    self.library.flash = Some(Flash::ok(format!("Deleted chart '{name}'.")));
                    Ok(name)
                } else {
                    let message = format!("Chart '{name}' was not found.");
                    self.library.flash = Some(Flash::err(message.clone()));
                    Err(message)
                }
            }
            Err(error) => {
                let message = format!("Could not delete chart: {error}");
                self.library.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    /// Point the Drill screen at a library chart and switch to it.
    pub fn set_chart_for_drill(&mut self, id: &str, name: &str) {
        self.drill.source = DrillSource::Chart {
            id: id.to_string(),
            name: name.to_string(),
        };
        if self.drill.run.is_none() {
            self.drill.recap = None;
        }
        self.drill.error = None;
        self.screen = Screen::Drill;
    }

    /// Point the Drill screen at a built-in pattern.
    pub fn set_pattern_for_drill(&mut self, name: &str) {
        self.drill.source = DrillSource::Pattern(name.to_string());
        if self.drill.run.is_none() {
            self.drill.recap = None;
        }
        self.drill.error = None;
    }

    // ------------------------------------------------------------------
    // Drill
    // ------------------------------------------------------------------

    /// Pattern that would be played with the current setup (for previews).
    pub fn drill_preview_pattern(&self) -> Result<DrillPattern, String> {
        match &self.drill.source {
            DrillSource::Pattern(name) => generate_pattern(
                name,
                self.drill.bars.clamp(1, 8),
                self.drill.level.clamp(1, 5),
                Some(0x00D5_0BEE),
            ),
            DrillSource::Chart { id, .. } => {
                let Some(chart) = self.store.get_chart(id).map_err(|e| e.to_string())? else {
                    return Err("Chart not found in the library.".to_string());
                };
                let pattern = compile_chart(&chart, self.drill.level.clamp(1, 5), None)?;
                if self.drill.loop_section {
                    let (start, end) = self.drill.normalized_section(chart.bars.max(1) as usize);
                    slice_pattern(&pattern, start as i32, Some(end as i32), None)
                } else {
                    Ok(pattern)
                }
            }
        }
    }

    /// Record one tap against the drill's tap-tempo helper at explicit time.
    ///
    /// Updates `drill.bpm` when a valid interval produces an estimate and
    /// resets the tap sequence after inactivity. Returns the new BPM, if any.
    pub fn tap_tempo(&mut self, now_ns: i64) -> Option<f64> {
        let bpm = self.drill.tap_tempo.tap_ns(now_ns)?;
        let clamped = bpm.clamp(40.0, 240.0);
        self.drill.bpm = clamped;
        Some(clamped)
    }

    // ------------------------------------------------------------------
    // Drill cue playback (audible clicks + call phrase via MIDI out)
    // ------------------------------------------------------------------

    /// Preferred MIDI output port for cue playback.
    fn cue_output_port(&self) -> Option<String> {
        let ports = &self.midi.output_ports;
        let saved = self
            .settings
            .midi_output
            .clone()
            .filter(|port| ports.iter().any(|p| p == port));
        let by_profile = self.profile.device_match.iter().find_map(|needle| {
            let needle = needle.trim().to_lowercase();
            if needle.is_empty() {
                return None;
            }
            ports
                .iter()
                .find(|port| port.to_lowercase().contains(&needle))
                .cloned()
        });
        saved
            .or(by_profile)
            .or_else(|| {
                self.midi
                    .selected_output
                    .clone()
                    .filter(|port| ports.iter().any(|p| p == port))
            })
            .or_else(|| ports.first().cloned())
    }

    /// Open the MIDI output port and cue scheduler on first use.
    fn ensure_cue_scheduler(&mut self) -> bool {
        if self.cue_scheduler.is_some() {
            return true;
        }
        let Some(port) = self.cue_output_port() else {
            self.drill.cue_warning = Some(
                "No MIDI output port found for click/call cues. Connect your kit and press Refresh ports in Settings."
                    .to_string(),
            );
            return false;
        };
        let sender = MidiOutputSender::new(Some(port.clone()), true);
        if !sender.available() {
            let detail = sender
                .last_error()
                .unwrap_or_else(|| format!("could not open MIDI output '{port}'"));
            self.drill.cue_warning = Some(format!("MIDI cue output unavailable: {detail}"));
            return false;
        }
        self.midi.selected_output = Some(port);
        let sender: Arc<dyn MidiNoteSender> = Arc::new(sender);
        self.cue_scheduler = Some(HybridCueScheduler::new(Some(sender)));
        self.drill.cue_warning = None;
        true
    }

    /// Drop pending cues and close the output port (used when cue settings change).
    fn close_cue_scheduler(&mut self) {
        if let Some(scheduler) = self.cue_scheduler.take() {
            scheduler.stop();
        }
    }

    /// Cancel pending cues but keep the output port open.
    pub fn cancel_drill_cues(&self) {
        if let Some(scheduler) = &self.cue_scheduler {
            scheduler.cancel();
        }
    }

    /// Build and schedule count-in, call and response-click cues for the
    /// current live cycle. On resume, cues already in the past are dropped.
    fn schedule_live_cycle_cues(&mut self, now_ns: i64) {
        if !self.settings.click_cues {
            return;
        }
        let built = {
            let Some(run) = self.drill.run.as_ref() else {
                return;
            };
            if run.is_mock {
                return;
            }
            let engine = &run.engine;
            let (Some(start_ns), Some(response_start)) =
                (engine.cycle_start_ns, engine.response_start_ns)
            else {
                return;
            };
            let bars = engine.pattern.bars.max(1);
            let den = if engine.pattern.time_sig_den != 0 {
                engine.pattern.time_sig_den
            } else {
                4
            };
            let beats_per_bar = engine.pattern.time_sig_num as f64 * (4.0 / den as f64);
            let beat_ns = 60_000_000_000.0 / engine.cycle_bpm.max(1.0);
            build_cycle_cues(
                start_ns,
                beat_ns,
                bars,
                beats_per_bar,
                engine.call_slots(),
                response_start,
                1,
                drum_bench_midi::CLICK_NOTE,
                Some(&engine.config.click),
            )
        };
        match built {
            Ok(mut cues) => {
                cues.retain(|cue| cue.due_ns >= now_ns);
                if cues.is_empty() || !self.ensure_cue_scheduler() {
                    return;
                }
                if let Some(scheduler) = &self.cue_scheduler {
                    if let Err(error) = scheduler.schedule(cues) {
                        self.drill.cue_warning =
                            Some(format!("Could not start cue playback: {error}"));
                    }
                }
            }
            Err(error) => {
                self.drill.cue_warning = Some(format!("Could not build cue playback: {error}"));
            }
        }
    }

    /// Start a drill at explicit time `now_ns`. Uses mock hits unless live MIDI
    /// input is connected.
    pub fn start_drill(&mut self, now_ns: i64) -> Result<(), String> {
        if self.drill.run.is_some() {
            let message = "A drill is already running — stop it first.".to_string();
            self.drill.error = Some(message.clone());
            return Err(message);
        }
        let live = self.is_live();
        if !live && !self.settings.mock_mode {
            let message = "No MIDI input connected and the demo drummer is off. Connect your kit or enable the demo drummer in Settings."
                .to_string();
            self.drill.error = Some(message.clone());
            return Err(message);
        }
        if let Err(error) = validate_click_pattern(&self.settings.click_pattern) {
            let message = format!("Click pattern: {error}");
            self.drill.error = Some(message.clone());
            return Err(message);
        }
        let mut config = DrillConfig::default();
        config.bpm = self.drill.bpm.clamp(40.0, 240.0);
        config.level = self.drill.level.clamp(1, 5);
        config.adaptive = self.drill.adaptive;
        config.play_along = self.drill.play_along;
        config.bpm_step = self.drill.bpm_step.clamp(1.0, 20.0);
        config.promote_bars = self.drill.promote_bars.clamp(1, 8);
        config.max_bpm = self.drill.max_bpm.clamp(40.0, 240.0);
        config.click = self.settings.click_pattern.clone();
        // Always keep raw events + per-stroke drill_hits so live sessions are
        // stored as local training data for future models.
        config.record_raw = true;
        config.seed = Some(0x00D5_0BEE);
        let label = match &self.drill.source {
            DrillSource::Pattern(name) => {
                config.pattern_name = name.clone();
                config.bars = self.drill.bars.clamp(1, 8);
                name.clone()
            }
            DrillSource::Chart { id, name } => {
                let chart = match self.store.get_chart(id) {
                    Ok(Some(chart)) => chart,
                    Ok(None) => {
                        let message = "Chart not found in the library.".to_string();
                        self.drill.error = Some(message.clone());
                        return Err(message);
                    }
                    Err(error) => {
                        let message = format!("Could not load chart: {error}");
                        self.drill.error = Some(message.clone());
                        return Err(message);
                    }
                };
                let chart_bars = chart.bars.max(1) as usize;
                if self.drill.loop_section {
                    let (start, end) = self.drill.normalized_section(chart_bars);
                    self.drill.section_start_bar = start;
                    self.drill.section_end_bar = end;
                    config.section_start_bar = Some(start);
                    config.section_end_bar = Some(end);
                }
                config.pattern_name = chart.name.clone();
                config.bars = chart.bars.clamp(1, 8);
                config.chart = Some(chart);
                config.chart_id = Some(id.clone());
                if name.trim().is_empty() {
                    id.clone()
                } else {
                    name.clone()
                }
            }
        };
        let mut engine =
            match DrillEngine::with_session(self.profile.clone(), config, None, label, "") {
                Ok(engine) => engine,
                Err(error) => {
                    self.drill.error = Some(error.clone());
                    return Err(error);
                }
            };
        if let Err(error) = engine.start_cycle(now_ns, true) {
            self.drill.error = Some(error.clone());
            return Err(error);
        }
        if engine.response_slots().is_empty() {
            let message =
                "This pattern has no hits to score. Add notes to the chart or pick another pattern."
                    .to_string();
            self.drill.error = Some(message.clone());
            return Err(message);
        }
        let seed = (now_ns as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED_1234;
        let scheduled = if live {
            Vec::new()
        } else {
            let slots = engine.response_slots().to_vec();
            demo::generate_drill_hits(
                &slots,
                engine.cycle_index,
                seed,
                engine.session_start_ns.unwrap_or(now_ns),
            )
        };
        self.drill.run = Some(DrillRun {
            engine,
            is_mock: !live,
            seed,
            scheduled,
            next_scheduled: 0,
            evaluated_cycle: 0,
            completed_cycles: 0,
            next_cycle_at_ns: None,
            paused_at_ns: None,
            last_feedback: None,
            toast: None,
        });
        self.drill.recap = None;
        self.drill.error = None;
        self.drill.cue_warning = None;
        if live {
            self.schedule_live_cycle_cues(now_ns);
        } else {
            self.cancel_drill_cues();
        }
        Ok(())
    }

    /// Pause or resume the active drill, shifting the timeline so playback
    /// continues exactly where it stopped.
    pub fn toggle_drill_pause(&mut self, now_ns: i64) {
        let Some(run) = self.drill.run.as_mut() else {
            return;
        };
        let is_live = !run.is_mock;
        let now_paused;
        if run.engine.paused {
            let paused_at = run.paused_at_ns.take().unwrap_or(now_ns);
            let delta = (now_ns - paused_at).max(0);
            run.engine.toggle_pause();
            run.engine.shift_schedule(delta);
            let next = run.next_scheduled;
            for scheduled in run.scheduled.iter_mut().skip(next) {
                scheduled.at_ns += delta;
                scheduled.hit.timestamp_ns += delta;
            }
            if let Some(at) = run.next_cycle_at_ns.as_mut() {
                *at += delta;
            }
            if let Some(toast) = run.toast.as_mut() {
                toast.expires_ns += delta;
            }
            now_paused = false;
        } else {
            run.engine.toggle_pause();
            run.paused_at_ns = Some(now_ns);
            now_paused = true;
        }
        if is_live {
            if now_paused {
                self.cancel_drill_cues();
            } else {
                // Engine timeline has shifted; rebuild and schedule the
                // remaining cues from the new position.
                self.schedule_live_cycle_cues(now_ns);
            }
        }
    }

    /// Advance the active drill to `now_ns` with explicit timestamps.
    ///
    /// Injects due mock hits, advances the phase machine, evaluates a finished
    /// response, and starts the next cycle after the short evaluate hold.
    pub fn advance_drill(&mut self, now_ns: i64) {
        let Some(run) = self.drill.run.as_mut() else {
            return;
        };
        if run.engine.paused {
            return;
        }
        if run.is_mock {
            let session_start = run.engine.session_start_ns.unwrap_or(now_ns);
            while run.next_scheduled < run.scheduled.len()
                && run.scheduled[run.next_scheduled].at_ns <= now_ns
            {
                let mut hit = run.scheduled[run.next_scheduled].hit.clone();
                hit.session_time_s = (hit.timestamp_ns - session_start) as f64 / 1_000_000_000.0;
                let preview = run.engine.ingest(MidiEvent::Hit(hit));
                if let Some(preview) = preview {
                    if preview.delta_ms.is_some() {
                        run.last_feedback = Some(preview);
                    }
                }
                run.next_scheduled += 1;
            }
        }
        let phase = run.engine.advance_phase(now_ns);
        if phase == DrillPhase::Evaluate && run.evaluated_cycle < run.engine.cycle_index {
            let response_end = run.engine.response_end_ns.unwrap_or(now_ns);
            if now_ns >= response_end.saturating_add(EVAL_GRACE_NS) {
                let (new_bars, progression) = run.engine.evaluate_response(None);
                if !new_bars.is_empty() {
                    run.evaluated_cycle = run.engine.cycle_index;
                    run.completed_cycles += 1;
                }
                if let Some(event) = progression {
                    run.toast = Some(Toast {
                        message: event.message,
                        expires_ns: now_ns.saturating_add(TOAST_NS),
                    });
                }
                run.next_cycle_at_ns = Some(now_ns.saturating_add(EVAL_HOLD_NS));
            }
        }
        if let Some(toast) = &run.toast {
            if now_ns >= toast.expires_ns {
                run.toast = None;
            }
        }
        let should_start_next = run.engine.phase == DrillPhase::Evaluate
            && run.engine.cycle_index > 0
            && run.evaluated_cycle >= run.engine.cycle_index
            && run.next_cycle_at_ns.map_or(false, |at| now_ns >= at);
        let mut started_live_cycle = false;
        if should_start_next {
            match run.engine.start_cycle(now_ns, true) {
                Ok(slots) => {
                    run.next_cycle_at_ns = None;
                    run.last_feedback = None;
                    if run.is_mock {
                        let session_start = run.engine.session_start_ns.unwrap_or(now_ns);
                        run.scheduled = demo::generate_drill_hits(
                            &slots,
                            run.engine.cycle_index,
                            run.seed,
                            session_start,
                        );
                        run.next_scheduled = 0;
                    } else {
                        started_live_cycle = true;
                    }
                }
                Err(error) => {
                    let message = format!("Could not start next cycle: {error}");
                    self.drill.error = Some(message);
                    run.next_cycle_at_ns = None;
                }
            }
        }
        if started_live_cycle {
            self.schedule_live_cycle_cues(now_ns);
        }
    }

    /// Finish the active drill: finalize, persist and build the recap card.
    pub fn stop_drill(&mut self) -> Option<DrillRecap> {
        self.cancel_drill_cues();
        let mut run = self.drill.run.take()?;
        let bpm_start = run.engine.bpm_start;
        let bpm_peak = run.engine.bpm_peak;
        let bpm_end = run.engine.bpm;
        let pattern_name = run.engine.pattern.name.clone();
        let (mut summary, pad_stats, drill_bars) = run.engine.finalize();
        let report = build_drill_report(
            &run.engine.session_id,
            &drill_bars,
            &run.engine.drill_hits,
            2,
        );
        let next_step = format::next_step_sentence(&report, bpm_end);
        summary.next_step = next_step.clone();
        let raw_events = normalize_raw_events(&run.engine.raw_events, run.engine.session_start_ns);
        let save_result = self.store.save_session(
            &summary,
            &pad_stats,
            &drill_bars,
            &raw_events,
            &run.engine.drill_hits,
        );
        let (saved, save_error) = match save_result {
            Ok(_) => (true, None),
            Err(error) => (false, Some(format!("Could not save session: {error}"))),
        };
        let recap = DrillRecap {
            session_id: summary.session_id.clone(),
            pattern_name,
            accuracy_pct: report.overall_accuracy_pct,
            expected_count: report.expected_count,
            matched_count: report.matched_count,
            tight_count: report.tight_count,
            good_count: report.good_count,
            miss_count: report.miss_count,
            mean_offset_ms: report.mean_offset_ms,
            jitter_ms: report.jitter_ms,
            best_bar: report.best_bar.clone(),
            worst_bar: report.worst_bar.clone(),
            next_step,
            saved,
            save_error: save_error.clone(),
            total_hits: summary.total_hits,
            bpm_start,
            bpm_peak,
            bpm_end,
            completed_cycles: run.completed_cycles,
            duration_s: summary.duration_s,
            bars: drill_bars,
        };
        self.drill.recap = Some(recap.clone());
        self.drill.error = save_error;
        Some(recap)
    }

    /// Clear the recap card and return to the drill setup.
    pub fn clear_drill_recap(&mut self) {
        self.drill.recap = None;
        self.drill.error = None;
    }

    /// Space-bar action on the Drill screen (start, pause/resume, or start again).
    pub fn toggle_drill_or_pause(&mut self, now_ns: i64) {
        if self.drill.run.is_some() {
            self.toggle_drill_pause(now_ns);
        } else {
            let _ = self.start_drill(now_ns);
        }
    }

    // ------------------------------------------------------------------
    // Routine
    // ------------------------------------------------------------------

    /// Select a built-in routine plan, reset the session and persist the id.
    pub fn select_routine_plan(&mut self, plan_id: &str) -> Result<(), String> {
        if self.routine.session.plan_id() == plan_id {
            self.settings.routine_plan_id = plan_id.to_string();
            return Ok(());
        }
        match self.routine.session.select_plan_by_id(plan_id) {
            Ok(()) => {
                self.settings.routine_plan_id = plan_id.to_string();
                self.persist_routine_plan_id();
                self.routine.flash = Some(Flash::ok(format!(
                    "Selected routine '{}' ({} min · {} blocks).",
                    self.routine.session.plan().title,
                    self.routine.session.plan().total_duration_minutes(),
                    self.routine.session.plan().block_count(),
                )));
                Ok(())
            }
            Err(error) => {
                self.routine.flash = Some(Flash::err(error.clone()));
                Err(error)
            }
        }
    }

    fn persist_routine_plan_id(&mut self) {
        if self.settings.validate().is_ok() && self.settings.save(&self.config_path).is_ok() {
            self.settings_ui.saved = self.settings.clone();
        }
    }

    /// Advance the routine timer to explicit timestamp `now_ns`.
    pub fn advance_routine(&mut self, now_ns: i64) {
        let was_finished = self.routine.session.is_finished();
        self.routine.session.advance(now_ns);
        if !was_finished && self.routine.session.is_finished() {
            let title = self.routine.session.plan().title.clone();
            self.routine.flash = Some(Flash::ok(format!("Routine complete: {title}.")));
        }
    }

    pub fn routine_start(&mut self, now_ns: i64) -> Result<(), String> {
        match self.routine.session.start(now_ns) {
            Ok(()) => {
                self.routine.flash = None;
                Ok(())
            }
            Err(error) => {
                self.routine.flash = Some(Flash::err(error.clone()));
                Err(error)
            }
        }
    }

    pub fn routine_pause(&mut self, now_ns: i64) -> Result<(), String> {
        match self.routine.session.pause(now_ns) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.routine.flash = Some(Flash::err(error.clone()));
                Err(error)
            }
        }
    }

    pub fn routine_resume(&mut self, now_ns: i64) -> Result<(), String> {
        match self.routine.session.resume(now_ns) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.routine.flash = Some(Flash::err(error.clone()));
                Err(error)
            }
        }
    }

    /// Start, pause/resume, or restart the routine from the current state.
    pub fn toggle_routine_start_pause(&mut self, now_ns: i64) {
        if let Err(error) = self.routine.session.toggle_start_pause(now_ns) {
            self.routine.flash = Some(Flash::err(error));
        } else if self.routine.session.is_finished() {
            let title = self.routine.session.plan().title.clone();
            self.routine.flash = Some(Flash::ok(format!("Routine complete: {title}.")));
        }
    }

    /// Space-bar action on the Routine screen.
    pub fn toggle_routine_or_pause(&mut self, now_ns: i64) {
        self.toggle_routine_start_pause(now_ns);
    }

    pub fn routine_restart(&mut self, now_ns: i64) {
        self.routine.session.restart(now_ns);
        self.routine.flash = None;
    }

    pub fn routine_next(&mut self, now_ns: i64) {
        if let Err(error) = self.routine.session.next_block(now_ns) {
            self.routine.flash = Some(Flash::err(error));
        } else if self.routine.session.is_finished() {
            let title = self.routine.session.plan().title.clone();
            self.routine.flash = Some(Flash::ok(format!("Routine complete: {title}.")));
        }
    }

    pub fn routine_skip(&mut self, now_ns: i64) {
        if let Err(error) = self.routine.session.skip_block(now_ns) {
            self.routine.flash = Some(Flash::err(error));
        } else if self.routine.session.is_finished() {
            let title = self.routine.session.plan().title.clone();
            self.routine.flash = Some(Flash::ok(format!("Routine complete: {title}.")));
        }
    }

    pub fn routine_previous(&mut self, now_ns: i64) {
        if let Err(error) = self.routine.session.previous_block(now_ns) {
            self.routine.flash = Some(Flash::err(error));
        }
    }

    pub fn routine_goto(&mut self, index: usize, now_ns: i64) {
        if let Err(error) = self.routine.session.go_to_block(index, now_ns) {
            self.routine.flash = Some(Flash::err(error));
        }
    }

    pub fn routine_mark_complete(&mut self, now_ns: i64) {
        if let Err(error) = self.routine.session.mark_complete(now_ns) {
            self.routine.flash = Some(Flash::err(error));
        } else if self.routine.session.is_finished() {
            let title = self.routine.session.plan().title.clone();
            self.routine.flash = Some(Flash::ok(format!("Routine complete: {title}.")));
        }
    }

    /// Execute a routine block's optional quick-jump hint using existing
    /// screen selection and drill-source methods. Missing charts fall back to
    /// the Library with an inline message instead of failing.
    pub fn apply_routine_action(&mut self, action: &RoutineAction) {
        match action {
            RoutineAction::OpenDrill {
                pattern: Some(pattern),
            } => {
                if PATTERN_NAMES.contains(&pattern.as_str()) {
                    self.set_pattern_for_drill(pattern);
                    self.set_screen(Screen::Drill);
                    self.routine.flash = None;
                } else {
                    self.routine.flash = Some(Flash::err(format!(
                        "Routine suggested unknown pattern '{pattern}'."
                    )));
                }
            }
            RoutineAction::OpenDrill { pattern: None } => {
                let chart = self
                    .library
                    .charts
                    .iter()
                    .find(|chart| Some(&chart.id) == self.library.selected_id.as_ref())
                    .or_else(|| self.library.charts.first())
                    .map(|chart| (chart.id.clone(), chart.name.clone()));
                match chart {
                    Some((id, name)) if self.store.get_chart(&id).ok().flatten().is_some() => {
                        self.set_chart_for_drill(&id, &name);
                        self.routine.flash = None;
                    }
                    _ => {
                        self.set_screen(Screen::Library);
                        self.routine.flash = Some(Flash::err(
                            "No chart in your library yet — import one, then return to drill weak bars.",
                        ));
                    }
                }
            }
            RoutineAction::OpenProgress => {
                self.set_screen(Screen::Progress);
                self.routine.flash = None;
            }
            RoutineAction::OpenSettings => {
                self.set_screen(Screen::Settings);
                self.routine.flash = None;
            }
            RoutineAction::OpenLibrary => {
                self.set_screen(Screen::Library);
                self.routine.flash = None;
            }
        }
    }

    /// True when the selected routine's plan id is valid.
    pub fn routine_status(&self) -> String {
        let plan = self.routine.session.plan();
        match self.routine.session.state() {
            RoutineTimerState::Idle => {
                format!(
                    "Routine · ready · {} · {} min",
                    plan.title,
                    plan.total_duration_minutes()
                )
            }
            RoutineTimerState::Running => {
                let block = self
                    .routine
                    .session
                    .current_block()
                    .map(|block| block.title.clone())
                    .unwrap_or_else(|| "Complete".to_string());
                format!(
                    "Routine · RUNNING · {block} · {} left",
                    format::fmt_clock(
                        self.routine.session.remaining_total_ns() as f64 / 1_000_000_000.0
                    )
                )
            }
            RoutineTimerState::Paused => {
                let block = self
                    .routine
                    .session
                    .current_block()
                    .map(|block| block.title.clone())
                    .unwrap_or_else(|| "Complete".to_string());
                format!("Routine · PAUSED · {block}")
            }
            RoutineTimerState::Finished => format!("Routine · DONE · {}", plan.title),
        }
    }

    // ------------------------------------------------------------------
    // Play-Along (backing-track audio)
    // ------------------------------------------------------------------

    /// Snapshot of the shared playback controller.
    pub fn play_along_snapshot(&self) -> PlaybackSnapshot {
        self.play_along.output.snapshot()
    }

    /// User-facing output device/backend status line.
    pub fn play_along_output_status(&self) -> String {
        let base = match self.play_along.output.status() {
            OutputBackendStatus::NotOpened => {
                "Output: not opened yet — press Play to open the default device.".to_string()
            }
            OutputBackendStatus::Ready(info) => format!(
                "Output ready: {} · {} Hz · {} ch",
                info.device, info.sample_rate, info.channels
            ),
            OutputBackendStatus::Unavailable(message) => {
                format!("Output unavailable: {message}")
            }
        };
        if let Some(runtime_error) = self.play_along.output.runtime_error() {
            format!("{base} · {runtime_error}")
        } else {
            base
        }
    }

    /// Copy current Play-Along controls into persistent GUI settings (in memory).
    pub fn sync_play_along_settings(&mut self) {
        let path = self.play_along.path_input.trim().to_string();
        self.settings.playalong_audio_path = path;
        self.settings.playalong_speed = self.play_along.speed;
        self.settings.playalong_volume = self.play_along.volume;
        self.settings.playalong_loop_enabled = self.play_along.loop_enabled
            && self.play_along.loop_end_s > self.play_along.loop_start_s;
        self.settings.playalong_loop_start_s = self.play_along.loop_start_s;
        self.settings.playalong_loop_end_s = self.play_along.loop_end_s;
    }

    /// Persist Play-Along defaults (and the rest of the validated settings).
    pub fn save_play_along_settings(&mut self) -> Result<(), String> {
        self.sync_play_along_settings();
        match self.settings.save(&self.config_path) {
            Ok(()) => {
                self.settings_ui.saved = self.settings.clone();
                self.play_along.flash = Some(Flash::ok(format!(
                    "Saved Play-Along defaults to {}",
                    self.config_path.display()
                )));
                Ok(())
            }
            Err(error) => {
                self.play_along.flash = Some(Flash::err(error.clone()));
                Err(error)
            }
        }
    }

    /// Decode and load a backing track. Decoding works without an audio
    /// device; device errors are reported only when playback is requested.
    pub fn load_play_along_file(&mut self, path: &str) -> Result<(), String> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            let message =
                "Enter an audio file path or drop a WAV, FLAC, MP3 or OGG file here.".to_string();
            self.play_along.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        self.play_along.path_input = trimmed.to_string();
        let decoded = match decode_audio_file(trimmed) {
            Ok(audio) => audio,
            Err(error) => {
                let message = error.to_string();
                self.play_along.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        };
        let info = decoded.info();
        let duration = info.duration_s;
        let same_track = self.play_along.loaded_path.as_deref() == Some(trimmed);
        let (start, end) = if same_track {
            let start = clamp_loop_time(self.play_along.loop_start_s, duration);
            let end = clamp_loop_time(self.play_along.loop_end_s, duration);
            if end > start {
                (start, end)
            } else {
                (0.0, duration)
            }
        } else {
            let start = clamp_loop_time(self.play_along.loop_start_s, duration);
            let end = clamp_loop_time(self.play_along.loop_end_s, duration);
            if end > start {
                (start, end)
            } else {
                (0.0, duration)
            }
        };
        let speed = if self.play_along.speed.is_finite() {
            self.play_along.speed.clamp(MIN_SPEED, MAX_SPEED)
        } else {
            1.0
        };
        self.play_along.speed = speed;
        if let Err(error) = self.play_along.output.load_audio(decoded, speed) {
            let message = error.to_string();
            self.play_along.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        let loop_enabled = self.play_along.loop_enabled && end > start;
        self.play_along.output.set_volume(self.play_along.volume);
        self.play_along.output.set_loop_range(start, end);
        self.play_along.output.set_loop_enabled(loop_enabled);
        self.play_along.track = Some(info.clone());
        self.play_along.loaded_path = Some(trimmed.to_string());
        self.play_along.loaded_name = Path::new(trimmed)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .or_else(|| Some(trimmed.to_string()));
        self.play_along.loop_start_s = start;
        self.play_along.loop_end_s = end;
        self.play_along.loop_enabled = loop_enabled;
        self.play_along.last_device_error = None;
        let channel_label = if info.channels == 1 {
            "mono".to_string()
        } else if info.channels == 2 {
            "stereo".to_string()
        } else {
            format!("{} ch", info.channels)
        };
        let name = self
            .play_along
            .loaded_name
            .clone()
            .unwrap_or_else(|| trimmed.to_string());
        self.play_along.flash = Some(Flash::ok(format!(
            "Loaded {name} · {:.2}s · {channel_label} · {} Hz · {:.2}x",
            info.duration_s, info.sample_rate, speed
        )));
        self.sync_play_along_settings();
        let _ = self.settings.save(&self.config_path);
        Ok(())
    }

    /// Load using the current editable path field.
    pub fn load_play_along_from_input(&mut self) -> Result<(), String> {
        let path = self.play_along.path_input.clone();
        self.load_play_along_file(&path)
    }

    pub fn play_along_play(&mut self) -> Result<(), String> {
        if !self.play_along_snapshot().has_audio {
            let message = "Load an audio file before playing.".to_string();
            self.play_along.flash = Some(Flash::err(message.clone()));
            return Err(message);
        }
        match self.play_along.output.play() {
            Ok(()) => {
                self.play_along.last_device_error = None;
                self.play_along.flash = Some(Flash::ok(format!(
                    "Playing at {:.2}x",
                    self.play_along.speed
                )));
                Ok(())
            }
            Err(error) => {
                let message = error.to_string();
                self.play_along.last_device_error = Some(message.clone());
                self.play_along.flash = Some(Flash::err(message.clone()));
                Err(message)
            }
        }
    }

    pub fn play_along_pause(&mut self) {
        self.play_along.output.pause();
        self.play_along.flash = Some(Flash::ok("Paused."));
        self.sync_play_along_settings();
        let _ = self.settings.save(&self.config_path);
    }

    pub fn play_along_toggle(&mut self) -> Result<(), String> {
        if self.play_along_snapshot().playing {
            self.play_along_pause();
            Ok(())
        } else {
            self.play_along_play()
        }
    }

    pub fn play_along_stop(&mut self) {
        self.play_along.output.stop();
        self.play_along.flash = Some(Flash::ok("Stopped."));
        self.sync_play_along_settings();
        let _ = self.settings.save(&self.config_path);
    }

    pub fn play_along_seek(&mut self, seconds: f64) {
        if !seconds.is_finite() {
            return;
        }
        self.play_along.output.seek_s(seconds);
    }

    /// Clamp and apply speed; recomputes the stretched buffer when loaded.
    pub fn set_play_along_speed(&mut self, speed: f64) -> Result<(), String> {
        let clamped = if speed.is_finite() {
            speed.clamp(MIN_SPEED, MAX_SPEED)
        } else {
            1.0
        };
        if self.play_along_snapshot().has_audio {
            if let Err(error) = self.play_along.output.set_speed(clamped) {
                let message = error.to_string();
                self.play_along.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        }
        self.play_along.speed = clamped;
        self.sync_play_along_settings();
        Ok(())
    }

    pub fn set_play_along_volume(&mut self, volume: f32) {
        let clamped = clamp_volume(volume);
        self.play_along.volume = clamped;
        self.play_along.output.set_volume(clamped);
        self.sync_play_along_settings();
    }

    pub fn set_play_along_loop_enabled(&mut self, enabled: bool) {
        if enabled {
            let max_s = self.play_along.loop_max_s();
            if self.play_along.loop_end_s <= self.play_along.loop_start_s {
                if let Some(duration) = self.play_along.duration_s() {
                    self.play_along.loop_start_s = 0.0;
                    self.play_along.loop_end_s = duration;
                } else {
                    self.play_along.loop_start_s = 0.0;
                    self.play_along.loop_end_s = clamp_loop_time(self.play_along.loop_end_s, max_s);
                }
            }
        }
        self.play_along.loop_enabled =
            enabled && self.play_along.loop_end_s > self.play_along.loop_start_s;
        if self.play_along_snapshot().has_audio {
            self.play_along
                .output
                .set_loop_range(self.play_along.loop_start_s, self.play_along.loop_end_s);
            self.play_along
                .output
                .set_loop_enabled(self.play_along.loop_enabled);
        }
        self.sync_play_along_settings();
    }

    pub fn set_play_along_loop_range(&mut self, start_s: f64, end_s: f64) {
        let max_s = self.play_along.loop_max_s();
        let a = clamp_loop_time(start_s, max_s);
        let b = clamp_loop_time(end_s, max_s);
        let (start, end) = if a <= b { (a, b) } else { (b, a) };
        self.play_along.loop_start_s = start;
        self.play_along.loop_end_s = end;
        if self.play_along_snapshot().has_audio {
            self.play_along.output.set_loop_range(start, end);
            self.play_along
                .output
                .set_loop_enabled(self.play_along.loop_enabled && end > start);
        }
        if end <= start {
            self.play_along.loop_enabled = false;
        }
        self.sync_play_along_settings();
    }

    pub fn set_play_along_loop_start(&mut self, start_s: f64) {
        let max_s = self.play_along.loop_max_s();
        let start = clamp_loop_time(start_s, max_s);
        self.play_along.loop_start_s = start;
        if self.play_along.loop_end_s < start {
            self.play_along.loop_end_s = max_s.max(start);
        }
        if self.play_along_snapshot().has_audio {
            self.play_along
                .output
                .set_loop_range(self.play_along.loop_start_s, self.play_along.loop_end_s);
            self.play_along.output.set_loop_enabled(
                self.play_along.loop_enabled
                    && self.play_along.loop_end_s > self.play_along.loop_start_s,
            );
        }
        self.sync_play_along_settings();
    }

    pub fn set_play_along_loop_end(&mut self, end_s: f64) {
        let max_s = self.play_along.loop_max_s();
        let end = clamp_loop_time(end_s, max_s);
        self.play_along.loop_end_s = end;
        if self.play_along.loop_start_s > end {
            self.play_along.loop_start_s = 0.0;
        }
        if self.play_along_snapshot().has_audio {
            self.play_along
                .output
                .set_loop_range(self.play_along.loop_start_s, self.play_along.loop_end_s);
            self.play_along.output.set_loop_enabled(
                self.play_along.loop_enabled
                    && self.play_along.loop_end_s > self.play_along.loop_start_s,
            );
        }
        if self.play_along.loop_end_s <= self.play_along.loop_start_s {
            self.play_along.loop_enabled = false;
        }
        self.sync_play_along_settings();
    }

    /// Convenience: set loop start to the current playback position.
    pub fn set_play_along_loop_start_to_position(&mut self) {
        let snapshot = self.play_along_snapshot();
        let mut position = if snapshot.has_audio {
            snapshot.position_s
        } else {
            0.0
        };
        if let Some(duration) = self.play_along.duration_s() {
            if position >= duration {
                position = 0.0;
            }
        }
        self.set_play_along_loop_start(position);
    }

    /// Convenience: set loop end to the current playback position.
    pub fn set_play_along_loop_end_to_position(&mut self) {
        let snapshot = self.play_along_snapshot();
        let position = if snapshot.has_audio {
            snapshot.position_s
        } else {
            0.0
        };
        self.set_play_along_loop_end(position);
    }

    // ------------------------------------------------------------------
    // Settings
    // ------------------------------------------------------------------

    /// Validate, apply and persist the settings draft.
    pub fn save_settings(&mut self, ctx: Option<&egui::Context>) -> Result<(), String> {
        if let Err(error) = self.settings.validate() {
            self.settings_ui.flash = Some(Flash::err(error.clone()));
            return Err(error);
        }
        let profile = match load_builtin_profile(&self.settings.profile) {
            Ok(profile) => profile,
            Err(error) => {
                let message = format!("Could not load kit profile: {error}");
                self.settings_ui.flash = Some(Flash::err(message.clone()));
                return Err(message);
            }
        };
        if let Err(error) = self.settings.save(&self.config_path) {
            self.settings_ui.flash = Some(Flash::err(error.clone()));
            return Err(error);
        }
        let profile_changed = self.profile.name != profile.name;
        let input_changed = self.midi.selected_input != self.settings.midi_input;
        let cue_settings_changed = self.settings_ui.saved.midi_output != self.settings.midi_output
            || self.settings_ui.saved.click_cues != self.settings.click_cues;
        self.profile = profile;
        self.settings_ui.saved = self.settings.clone();
        self.midi.selected_input = self.settings.midi_input.clone();
        self.midi.selected_output = self.settings.midi_output.clone();
        if cue_settings_changed {
            self.close_cue_scheduler();
            let live_running = self
                .drill
                .run
                .as_ref()
                .is_some_and(|run| !run.is_mock && !run.engine.paused);
            if self.settings.click_cues && live_running {
                let now = self.now_ns();
                self.schedule_live_cycle_cues(now);
            }
        }
        if let Some(listener) = self.midi.listener.as_mut() {
            listener.set_latency_offset_ms(self.settings.latency_offset_ms);
        }
        if (profile_changed || input_changed) && self.midi.listener.is_some() {
            self.disconnect_midi();
            self.settings_ui.flash = Some(Flash::ok(
                "Saved settings. MIDI disconnected — reconnect to use the updated input settings.",
            ));
        } else {
            self.settings_ui.flash = Some(Flash::ok(format!(
                "Saved settings to {}",
                self.config_path.display()
            )));
        }
        if !self.settings.mock_mode {
            self.monitor.demo_running = false;
        }
        if let Some(ctx) = ctx {
            let _ = ctx.set_zoom_factor(self.settings.ui_scale);
            self.applied_scale = self.settings.ui_scale;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Rendering
    // ------------------------------------------------------------------

    fn handle_shortcuts(&mut self, ctx: &egui::Context, now_ns: i64) {
        let (k1, k2, k3, k4, k5, k6, k7, space, s_key, esc) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::Num2),
                i.key_pressed(egui::Key::Num3),
                i.key_pressed(egui::Key::Num4),
                i.key_pressed(egui::Key::Num5),
                i.key_pressed(egui::Key::Num6),
                i.key_pressed(egui::Key::Num7),
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::S),
                i.key_pressed(egui::Key::Escape),
            )
        });
        let typing = ctx.text_edit_focused();
        if self.stage_mode {
            if esc || (!typing && s_key) {
                self.stage_mode = false;
                return;
            }
            if !typing && space {
                if self.stage_shows_drill() {
                    self.toggle_drill_or_pause(now_ns);
                } else {
                    self.toggle_monitor_demo(now_ns);
                }
            }
            return;
        }
        if typing {
            return;
        }
        if k1 {
            self.set_screen(Screen::Monitor);
        } else if k2 {
            self.set_screen(Screen::Drill);
        } else if k3 {
            self.set_screen(Screen::Routine);
        } else if k4 {
            self.set_screen(Screen::Library);
        } else if k5 {
            self.set_screen(Screen::Progress);
        } else if k6 {
            self.set_screen(Screen::Settings);
        } else if k7 {
            self.set_screen(Screen::PlayAlong);
        } else if s_key {
            self.stage_mode = true;
        } else if space {
            match self.screen {
                Screen::Monitor => self.toggle_monitor_demo(now_ns),
                Screen::Drill => self.toggle_drill_or_pause(now_ns),
                Screen::Routine => self.toggle_routine_or_pause(now_ns),
                Screen::PlayAlong => {
                    let _ = self.play_along_toggle();
                }
                _ => {}
            }
        }
    }

    /// Whether stage mode should show drill telemetry.
    pub fn stage_shows_drill(&self) -> bool {
        self.drill.run.is_some() || self.screen == Screen::Drill
    }

    /// Whether the current screen wants continuous repaints.
    pub fn needs_animation(&self) -> bool {
        let live = self.is_live();
        let demo = self.monitor.demo_running && self.settings.mock_mode && !live;
        // A live listener needs continuous frames to drain and paint hits even
        // while the kit is being played without touching mouse or keyboard.
        let monitor_anim = live || demo || self.audio_capture.is_recording();
        let drill = self
            .drill
            .run
            .as_ref()
            .map_or(false, |run| !run.engine.paused);
        if self.stage_mode {
            if self.stage_shows_drill() {
                drill
            } else {
                monitor_anim
            }
        } else {
            match self.screen {
                Screen::Monitor => monitor_anim,
                Screen::Drill => drill,
                Screen::Routine => self.routine.session.is_running(),
                Screen::PlayAlong => self.play_along_snapshot().playing,
                _ => false,
            }
        }
    }

    /// Short phase/status summary for the bottom status bar.
    pub fn status_line(&self) -> String {
        if self.stage_mode {
            return "Stage mode — Esc or S to leave".to_string();
        }
        match self.screen {
            Screen::Monitor => {
                if self.is_live() {
                    "Monitor · Live MIDI input".to_string()
                } else if self.monitor.demo_running {
                    "Monitor · demo drummer playing".to_string()
                } else {
                    "Monitor · waiting for MIDI input".to_string()
                }
            }
            Screen::Drill => {
                if let Some(run) = &self.drill.run {
                    let phase = match run.engine.phase {
                        DrillPhase::CountIn => "COUNT IN",
                        DrillPhase::Call => "LISTEN",
                        DrillPhase::Response => "PLAY",
                        DrillPhase::Evaluate => "EVALUATE",
                        DrillPhase::Paused => "PAUSED",
                        DrillPhase::Finished => "DONE",
                        DrillPhase::Idle => "READY",
                    };
                    format!(
                        "Drill · {phase} · {} BPM · Cycle {}",
                        format::fmt_bpm(run.engine.bpm),
                        run.engine.cycle_index.max(1)
                    )
                } else if self.drill.recap.is_some() {
                    "Drill · DONE".to_string()
                } else {
                    format!(
                        "Drill · ready · {}",
                        match &self.drill.source {
                            DrillSource::Pattern(name) => name.clone(),
                            DrillSource::Chart { name, id } => {
                                if name.trim().is_empty() {
                                    id.clone()
                                } else {
                                    name.clone()
                                }
                            }
                        }
                    )
                }
            }
            Screen::Routine => self.routine_status(),
            Screen::Library => format!("Library · {} chart(s)", self.library.charts.len()),
            Screen::Progress => "Progress · session history".to_string(),
            Screen::Settings => "Settings · saved on Save".to_string(),
            Screen::PlayAlong => {
                let snapshot = self.play_along_snapshot();
                if !snapshot.has_audio {
                    if self.play_along.path_input.trim().is_empty() {
                        "Play-Along · load a backing track".to_string()
                    } else {
                        "Play-Along · ready to load".to_string()
                    }
                } else {
                    let transport = if snapshot.playing {
                        "playing"
                    } else if snapshot.finished {
                        "finished"
                    } else if snapshot.position_s > 0.0 {
                        "paused"
                    } else {
                        "ready"
                    };
                    format!(
                        "Play-Along · {transport} · {:.2}/{:.2}s · {:.2}x{}",
                        snapshot.position_s,
                        snapshot.duration_s,
                        snapshot.speed,
                        if snapshot.loop_active { " · loop" } else { "" }
                    )
                }
            }
        }
    }

    fn draw_nav(&mut self, ui: &mut egui::Ui) {
        let now_ns = self.now_ns();
        let wide = ui.available_width() >= 1000.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(
                RichText::new("drum-bench")
                    .size(theme::FONT_SECTION)
                    .strong()
                    .color(theme::AMBER),
            );
            if wide {
                ui.label(
                    RichText::new("practice studio")
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT_MUTED),
                );
            }
            ui.add_space(if wide { 16.0 } else { 8.0 });
            for screen in Screen::ALL {
                let label = format!("{}  {}", screen.index(), screen.title());
                if theme::selected_button(ui, label, self.screen == screen).clicked() {
                    self.set_screen(screen);
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                if theme::subtle_button(ui, "Stage  (S)").clicked() {
                    self.toggle_stage();
                }
                let live = self.is_live();
                let (chip_text, chip_color) = if live {
                    ("● Live".to_string(), theme::GREEN)
                } else {
                    ("○ No MIDI".to_string(), theme::TEXT_MUTED)
                };
                theme::badge(ui, &chip_text, chip_color);
                if wide {
                    ui.label(
                        RichText::new(self.profile.name.clone())
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });
        });
        let _ = now_ns;
    }

    fn draw_status_bar(&mut self, ui: &mut egui::Ui) {
        let wide = ui.available_width() >= 1000.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let db_text = if self.store_warning.is_some() {
                format!("DB: {} (in-memory fallback)", self.db_label)
            } else {
                format!("DB: {}", self.db_label)
            };
            let db_color = if self.store_warning.is_some() {
                theme::YELLOW
            } else {
                theme::TEXT_MUTED
            };
            ui.label(
                RichText::new(format::shorten_path(&db_text, 70))
                    .size(theme::FONT_CAPTION)
                    .color(db_color)
                    .monospace(),
            )
            .on_hover_text(
                self.store_warning
                    .clone()
                    .unwrap_or_else(|| self.db_label.clone()),
            );
            ui.label(
                RichText::new("·")
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_MUTED),
            );
            ui.label(
                RichText::new(self.status_line())
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_SECONDARY),
            );
            if wide {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("1–7 screens · Space start/pause · S stage · Esc exit stage")
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_MUTED),
                    );
                });
            }
        });
    }

    /// Render one complete frame using only a root `Ui` (no `eframe::Frame`).
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        self.ensure_theme(ui.ctx());
        let now_ns = self.now_ns();
        self.handle_shortcuts(ui.ctx(), now_ns);

        if self.stage_mode {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::BG))
                .show(ui, |ui| {
                    views::stage::show(self, ui, now_ns);
                });
        } else {
            let nav_frame = egui::Frame::new()
                .fill(theme::SURFACE)
                .inner_margin(Margin::symmetric(24, 10))
                .stroke(Stroke::new(1.0, theme::BORDER));
            let status_frame = egui::Frame::new()
                .fill(theme::SURFACE)
                .inner_margin(Margin::symmetric(24, 6))
                .stroke(Stroke::new(1.0, theme::BORDER));
            egui::Panel::top("db_nav_bar")
                .frame(nav_frame)
                .resizable(false)
                .show(ui, |ui| self.draw_nav(ui));
            egui::Panel::bottom("db_status_bar")
                .frame(status_frame)
                .resizable(false)
                .show(ui, |ui| self.draw_status_bar(ui));
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::BG))
                .show(ui, |ui| match self.screen {
                    Screen::Monitor => views::monitor::show(self, ui, now_ns),
                    Screen::Drill => views::drill::show(self, ui, now_ns),
                    Screen::Routine => views::routine::show(self, ui, now_ns),
                    Screen::Library => views::library::show(self, ui),
                    Screen::Progress => views::progress::show(self, ui),
                    Screen::Settings => views::settings::show(self, ui),
                    Screen::PlayAlong => views::play_along::show(self, ui),
                });
        }

        if self.needs_animation() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(33));
        } else if let Some(deadline_ns) = self.monitor_autosave_deadline_ns(now_ns) {
            let delay_ns = deadline_ns.saturating_sub(now_ns).max(0) as u64;
            ui.ctx().request_repaint_after(std::time::Duration::from_nanos(delay_ns));
        }
    }
}

impl Drop for DrumBenchApp {
    fn drop(&mut self) {
        let now_ns = self.now_ns();
        // Stop the live backend first, then drain the receiver tail so no new
        // frame can race in while we ingest the final events.
        if let Some(mut listener) = self.midi.listener.take() {
            let events = listener.stop_and_drain();
            for event in events {
                self.record_live_event(event, now_ns);
            }
        }
        if self.audio_capture.is_recording() {
            self.stop_audio_capture();
        }
        self.sync_play_along_settings();
        let _ = self.settings.save(&self.config_path);
        // Free play is auto-saved on exit when pending live events remain.
        // Best effort: never panic while closing, and never auto-save demo runs.
        if self.monitor_live_dirty() {
            let _ = self.flush_monitor_session(now_ns, true, true);
        }
    }
}

impl eframe::App for DrumBenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now_ns = self.now_ns();
        self.tick(now_ns);
        self.draw(ui);
    }
}

/// Short human-readable take/break summary stored in monitor session notes.
fn monitor_take_notes(segmented: &SegmentedPractice) -> String {
    if segmented.take_count <= 1 && segmented.break_count == 0 && segmented.tempo_change_count == 0
    {
        return "Free play".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if segmented.break_count > 0 {
        parts.push(format!(
            "{} break{} ({})",
            segmented.break_count,
            if segmented.break_count == 1 { "" } else { "s" },
            format::fmt_duration(segmented.break_duration_s)
        ));
    }
    if segmented.tempo_change_count > 0 {
        parts.push(format!(
            "{} tempo switch{}",
            segmented.tempo_change_count,
            if segmented.tempo_change_count == 1 {
                ""
            } else {
                "es"
            }
        ));
    }
    if parts.is_empty() {
        format!(
            "Free play — {} takes ({} active)",
            segmented.take_count,
            format::fmt_duration(segmented.active_duration_s)
        )
    } else {
        format!(
            "Free play — {} take{} ({} active), {}",
            segmented.take_count,
            if segmented.take_count == 1 { "" } else { "s" },
            format::fmt_duration(segmented.active_duration_s),
            parts.join(", ")
        )
    }
}

/// Timestamp of any semantic MIDI event.
fn midi_event_timestamp_ns(event: &MidiEvent) -> i64 {
    match event {
        MidiEvent::Hit(hit) => hit.timestamp_ns,
        MidiEvent::Pedal(pedal) => pedal.timestamp_ns,
        MidiEvent::Choke(choke) => choke.timestamp_ns,
    }
}

/// Rewrite one event's `session_time_s` relative to the session's start.
fn normalized_event(event: &MidiEvent, session_start_ns: Option<i64>) -> MidiEvent {
    let Some(start) = session_start_ns else {
        return event.clone();
    };
    let rel = |timestamp_ns: i64| {
        ((timestamp_ns.saturating_sub(start)) as f64 / 1_000_000_000.0).max(0.0)
    };
    match event {
        MidiEvent::Hit(hit) => {
            let mut hit = hit.clone();
            hit.session_time_s = rel(hit.timestamp_ns);
            MidiEvent::Hit(hit)
        }
        MidiEvent::Pedal(pedal) => {
            let mut pedal = pedal.clone();
            pedal.session_time_s = rel(pedal.timestamp_ns);
            MidiEvent::Pedal(pedal)
        }
        MidiEvent::Choke(choke) => {
            let mut choke = choke.clone();
            choke.session_time_s = rel(choke.timestamp_ns);
            MidiEvent::Choke(choke)
        }
    }
}

/// Rewrite raw-event `session_time_s` relative to the session's start.
fn normalize_raw_events(events: &[MidiEvent], session_start_ns: Option<i64>) -> Vec<MidiEvent> {
    events
        .iter()
        .map(|event| normalized_event(event, session_start_ns))
        .collect()
}

/// Rewrite hit `session_time_s` relative to the session's start.
fn normalize_hits(hits: &[HitEvent], session_start_ns: Option<i64>) -> Vec<HitEvent> {
    let Some(start) = session_start_ns else {
        return hits.to_vec();
    };
    let rel = |timestamp_ns: i64| {
        ((timestamp_ns.saturating_sub(start)) as f64 / 1_000_000_000.0).max(0.0)
    };
    hits.iter()
        .map(|hit| {
            let mut hit = hit.clone();
            hit.session_time_s = rel(hit.timestamp_ns);
            hit
        })
        .collect()
}

/// Returns true when a file path is a drum-sheet image or PDF that should run through OMR.
fn is_omr_image_path(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    matches!(
        ext.as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" | "pdf")
    )
}

/// Locate the repository root (containing `omr/`) and the best available OMR model file.
fn resolve_omr_root_and_model() -> Result<(PathBuf, PathBuf), String> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(5) {
            if ancestor.join("omr").is_dir() {
                roots.push(ancestor.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(6) {
            if ancestor.join("omr").is_dir() && !roots.iter().any(|r| r == ancestor) {
                roots.push(ancestor.to_path_buf());
            }
        }
    }
    let Some(root) = roots.into_iter().next() else {
        return Err(
            "OMR pipeline folder (`omr/`) not found. Launch from the drumbench repo or set DRUM_BENCH_OMR_MODEL.".to_string(),
        );
    };

    if let Ok(explicit) = std::env::var("DRUM_BENCH_OMR_MODEL") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Ok((root, p));
        }
        return Err(format!("DRUM_BENCH_OMR_MODEL file not found: {}", p.display()));
    }

    let candidates = [
        "drum_yolo11l_a100_final.pt",
        "best.onnx",
        "drum_yolo11s_fast.onnx",
        "best.pt",
    ];
    let models_dir = root.join("omr").join("models");
    for name in candidates {
        let p = models_dir.join(name);
        if p.is_file() {
            return Ok((root, p));
        }
    }
    Err(format!(
        "No OMR model found in {}. Place best.onnx / drum_yolo11l_a100_final.pt there or set DRUM_BENCH_OMR_MODEL.",
        models_dir.display()
    ))
}

/// Run `python3 -m omr.scan_page` on an image/PDF and return `(musicxml_path, temp_dir, model_name)`.
fn run_omr_scan(input_path: &str) -> Result<(PathBuf, PathBuf, String), String> {
    let input = Path::new(input_path);
    if !input.is_file() {
        return Err(format!("OMR input file not found: {}", input.display()));
    }
    let (repo_root, model_path) = resolve_omr_root_and_model()?;
    let model_label = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_dir = std::env::temp_dir().join(format!("drum-bench-omr-{stamp}"));
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Could not create temp OMR folder: {e}"))?;

    let python = std::env::var("DRUM_BENCH_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "python3".to_string());

    let output = std::process::Command::new(&python)
        .current_dir(&repo_root)
        .args([
            "-m",
            "omr.scan_page",
            input_path,
            "--model",
            &model_path.to_string_lossy(),
            "--page",
            "1",
            "--time-sig",
            "auto",
            "--out",
            &out_dir.to_string_lossy(),
        ])
        .output()
        .map_err(|e| {
            let _ = std::fs::remove_dir_all(&out_dir);
            format!("Failed to start `{python} -m omr.scan_page`: {e}")
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.lines().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ");
        let _ = std::fs::remove_dir_all(&out_dir);
        return Err(if detail.is_empty() {
            format!("OMR scan failed with exit code {}.", output.status)
        } else {
            format!("OMR scan failed: {detail}")
        });
    }

    let xml_path = std::fs::read_dir(&out_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("musicxml"))
                .unwrap_or(false)
        });

    match xml_path {
        Some(path) => Ok((path, out_dir, model_label)),
        None => {
            let _ = std::fs::remove_dir_all(&out_dir);
            Err("OMR scan completed but produced no .musicxml file.".to_string())
        }
    }
}

/// Pre-trained OMR model presets hosted on GitHub Releases (`v0.1.0-omr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OmrModelPreset {
    Accurate,
    Fast,
}

impl OmrModelPreset {
    pub fn filename(self) -> &'static str {
        match self {
            Self::Accurate => "drum_yolo11l_a100_final.pt",
            Self::Fast => "drum_yolo11s_fast.onnx",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Accurate => "Best accuracy (146 MB · mAP50 0.918)",
            Self::Fast => "Fast / lightweight (36 MB · ONNX)",
        }
    }

    pub fn url(self) -> &'static str {
        match self {
            Self::Accurate => "https://github.com/HarelKC/drumbench/releases/download/v0.1.0-omr/drum_yolo11l_a100_final.pt",
            Self::Fast => "https://github.com/HarelKC/drumbench/releases/download/v0.1.0-omr/drum_yolo11s_fast.onnx",
        }
    }
}

/// Best-effort system RAM detection in whole GiB (zero extra dependencies).
fn detect_system_ram_gib() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let bytes: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        return Some(bytes / (1024 * 1024 * 1024));
    }
    if cfg!(target_os = "linux") {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kib / (1024 * 1024));
            }
        }
    }
    None
}

/// Recommend the best OMR model for this machine's hardware specs.
pub fn detect_recommended_omr_model() -> (OmrModelPreset, String) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let ram_gib = detect_system_ram_gib();
    let is_apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));

    let preset = if is_apple_silicon && ram_gib.unwrap_or(16) >= 12 {
        OmrModelPreset::Accurate
    } else if ram_gib.unwrap_or(0) >= 16 && cores >= 6 {
        OmrModelPreset::Accurate
    } else {
        OmrModelPreset::Fast
    };

    let spec = match ram_gib {
        Some(gb) if is_apple_silicon => format!("Apple Silicon · {gb} GB RAM · {cores} cores"),
        Some(gb) => format!("{gb} GB RAM · {cores} cores"),
        None => format!("{cores} CPU cores"),
    };
    let note = match preset {
        OmrModelPreset::Accurate => format!("{spec} — Best accuracy recommended"),
        OmrModelPreset::Fast => format!("{spec} — Fast ONNX recommended"),
    };
    (preset, note)
}

/// Locate the `omr/models` directory (or fallback to `omr/models` relative to cwd).
fn resolve_omr_models_dir() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(5) {
            if ancestor.join("omr").is_dir() {
                return ancestor.join("omr").join("models");
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(6) {
            if ancestor.join("omr").is_dir() {
                return ancestor.join("omr").join("models");
            }
        }
    }
    PathBuf::from("omr").join("models")
}

impl DrumBenchApp {
    /// Return the filename of the currently active/installed OMR model, if any.
    pub fn installed_omr_model_label(&self) -> Option<String> {
        resolve_omr_root_and_model().ok().map(|(_, path)| {
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string()
        })
    }

    /// Check whether a preset model file is already downloaded locally.
    pub fn is_omr_preset_installed(&self, preset: OmrModelPreset) -> bool {
        resolve_omr_models_dir().join(preset.filename()).is_file()
    }

    /// Poll any in-flight background OMR model download.
    pub fn poll_omr_download(&mut self) {
        let Some(rx) = &self.library.omr_download_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(msg)) => {
                self.library.omr_download_rx = None;
                self.library.omr_download_status = None;
                self.library.flash = Some(Flash::ok(msg));
            }
            Ok(Err(err)) => {
                self.library.omr_download_rx = None;
                self.library.omr_download_status = None;
                self.library.flash = Some(Flash::err(err));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.library.omr_download_rx = None;
                self.library.omr_download_status = None;
                self.library.flash = Some(Flash::err("Model download stopped unexpectedly."));
            }
        }
    }

    /// Download an OMR model preset from GitHub Releases in a background thread.
    pub fn start_omr_model_download(&mut self, preset: OmrModelPreset) {
        if self.library.omr_download_rx.is_some() {
            return;
        }
        let models_dir = resolve_omr_models_dir();
        let target = models_dir.join(preset.filename());
        let tmp = models_dir.join(format!("{}.part", preset.filename()));
        let url = preset.url().to_string();
        let name = preset.filename().to_string();

        self.library.omr_download_status = Some(format!("Downloading {name}..."));
        let (tx, rx) = std::sync::mpsc::channel();
        self.library.omr_download_rx = Some(rx);

        std::thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                std::fs::create_dir_all(&models_dir)
                    .map_err(|e| format!("Could not create {}: {e}", models_dir.display()))?;
                let status = std::process::Command::new("curl")
                    .args(["-fsSL", "-o", &tmp.to_string_lossy(), &url])
                    .status()
                    .map_err(|e| format!("Failed to run curl: {e}"))?;
                if !status.success() {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(format!("Download failed for {name} (exit {status})."));
                }
                std::fs::rename(&tmp, &target).map_err(|e| {
                    let _ = std::fs::remove_file(&tmp);
                    format!("Could not save {name}: {e}")
                })?;
                Ok(format!("Downloaded OMR model {name} — ready to scan images & PDFs."))
            })();
            let _ = tx.send(result);
        });
    }
}
