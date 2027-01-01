//! Persistent GUI settings stored as JSON.

use drum_bench_audio::{MAX_SPEED, MIN_SPEED, VOLUME_MAX, VOLUME_MIN};
use drum_bench_core::engine::{routine_plan_exists, DEFAULT_ROUTINE_PLAN_ID};
use drum_bench_core::models::ClickPattern;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const UI_SCALE_MIN: f32 = 0.85;
pub const UI_SCALE_MAX: f32 = 1.35;
pub const LATENCY_LIMIT_MS: f64 = 500.0;
/// Largest pattern-local beat position offered in the settings UI (1-based).
pub const CLICK_BEATS_MAX: usize = 8;
/// Largest click-bar run offered in the settings UI.
pub const CLICK_BARS_MAX: i32 = 8;
/// Largest gap-bar run offered in the settings UI.
pub const GAP_BARS_MAX: i32 = 8;
/// Maximum number of favorite chart ids persisted in GUI settings.
pub const MAX_FAVORITE_CHARTS: usize = 500;
/// Maximum number of practice-queue / setlist chart ids persisted in GUI settings.
pub const MAX_PRACTICE_QUEUE: usize = 200;
/// Largest accepted saved Play-Along loop point in original seconds (24 h).
pub const PLAYALONG_LOOP_MAX_S: f64 = 86_400.0;

fn default_playalong_audio_path() -> String {
    String::new()
}

fn default_playalong_speed() -> f64 {
    1.0
}

fn default_playalong_volume() -> f32 {
    0.8
}

fn default_audio_capture_enabled() -> bool {
    true
}

/// Trim, drop empty entries, deduplicate and cap a persistent chart-id list.
///
/// Order is preserved (first occurrence wins), which keeps queue ordering
/// stable while making hand-edited or corrupted settings harmless.
pub fn normalize_chart_ids(ids: &[String], cap: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in ids {
        let trimmed = raw.trim();
        if trimmed.is_empty() || out.iter().any(|id| id == trimmed) {
            continue;
        }
        out.push(trimmed.to_string());
        if out.len() >= cap {
            break;
        }
    }
    out
}

fn validate_chart_id_list(name: &str, ids: &[String], cap: usize) -> Result<(), String> {
    if ids.len() > cap {
        return Err(format!(
            "{name} can hold at most {cap} chart(s), got {}.",
            ids.len()
        ));
    }
    for (index, raw) in ids.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!("{name} entry {} must not be empty.", index + 1));
        }
        if trimmed != raw {
            return Err(format!(
                "{name} entry {} has leading or trailing whitespace.",
                index + 1
            ));
        }
        if ids[..index].iter().any(|other| other == raw) {
            return Err(format!("{name} contains duplicate chart id '{raw}'."));
        }
    }
    Ok(())
}

/// Validate the GUI's click/gap trainer pattern.
///
/// Core [`ClickPattern::validate`] semantics are preserved (subdivisions,
/// bars, velocities and note). The GUI additionally requires at least one
/// selected beat and bounds the pattern-local beat/bar counts to the ranges
/// exposed in Settings.
pub fn validate_click_pattern(pattern: &ClickPattern) -> Result<(), String> {
    pattern.validate()?;
    if pattern.beats.is_empty() {
        return Err("Click pattern must select at least one beat.".to_string());
    }
    if pattern
        .beats
        .iter()
        .any(|beat| !(0..CLICK_BEATS_MAX as i32).contains(beat))
    {
        return Err(format!(
            "Click beats must be between Beat 1 and Beat {CLICK_BEATS_MAX}, got {:?}.",
            pattern.beats
        ));
    }
    if pattern.click_bars > CLICK_BARS_MAX {
        return Err(format!(
            "Click bars must be between 1 and {CLICK_BARS_MAX}, got {}.",
            pattern.click_bars
        ));
    }
    if pattern.gap_bars > GAP_BARS_MAX {
        return Err(format!(
            "Gap bars must be between 0 and {GAP_BARS_MAX}, got {}.",
            pattern.gap_bars
        ));
    }
    Ok(())
}

/// User-adjustable settings persisted to `gui_settings.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GuiSettings {
    /// Kit profile name used for MIDI mapping and mock hits.
    pub profile: String,
    /// Preferred MIDI input port (also the last connected port).
    pub midi_input: Option<String>,
    /// Preferred MIDI output port for cue/click routing.
    pub midi_output: Option<String>,
    /// When true (default), a built-in mock drummer stands in when no MIDI
    /// input is connected.
    pub mock_mode: bool,
    /// Latency compensation applied to incoming MIDI timestamps.
    pub latency_offset_ms: f64,
    /// Whole-UI zoom factor.
    pub ui_scale: f32,
    /// Metronome click cues preference.
    pub click_cues: bool,
    /// Click/gap trainer pattern passed into drill cue playback.
    #[serde(default)]
    pub click_pattern: ClickPattern,
    /// Selected built-in practice routine plan id.
    #[serde(default = "default_routine_plan_id")]
    pub routine_plan_id: String,
    /// Favorite library chart ids, in the order they were starred.
    #[serde(default)]
    pub favorite_chart_ids: Vec<String>,
    /// Ordered practice queue / setlist of library chart ids.
    #[serde(default)]
    pub practice_queue_ids: Vec<String>,
    /// Last Play-Along backing-track path (may be empty).
    #[serde(default = "default_playalong_audio_path")]
    pub playalong_audio_path: String,
    /// Play-Along speed multiplier (0.5x–1.5x).
    #[serde(default = "default_playalong_speed")]
    pub playalong_speed: f64,
    /// Play-Along volume (0.0–1.0).
    #[serde(default = "default_playalong_volume")]
    pub playalong_volume: f32,
    /// Whether Play-Along looping is enabled.
    #[serde(default)]
    pub playalong_loop_enabled: bool,
    /// Play-Along loop start in original seconds.
    #[serde(default)]
    pub playalong_loop_start_s: f64,
    /// Play-Along loop end in original seconds.
    #[serde(default)]
    pub playalong_loop_end_s: f64,
    /// When true (default), auto-record USB audio when a matching drum module
    /// input device (e.g. Roland TD-25) is connected alongside live MIDI.
    #[serde(default = "default_audio_capture_enabled")]
    pub audio_capture_enabled: bool,
    /// Optional explicit audio input device name (`None` = auto-match drum kit).
    #[serde(default)]
    pub audio_input_device: Option<String>,
    /// Optional AcoustID API key for opt-in commercial song lookup.
    #[serde(default)]
    pub acoustid_api_key: String,
}

fn default_routine_plan_id() -> String {
    DEFAULT_ROUTINE_PLAN_ID.to_string()
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            profile: "roland_default".to_string(),
            midi_input: None,
            midi_output: None,
            mock_mode: true,
            latency_offset_ms: 0.0,
            ui_scale: 1.0,
            click_cues: true,
            click_pattern: ClickPattern::default(),
            routine_plan_id: default_routine_plan_id(),
            favorite_chart_ids: Vec::new(),
            practice_queue_ids: Vec::new(),
            playalong_audio_path: default_playalong_audio_path(),
            playalong_speed: default_playalong_speed(),
            playalong_volume: default_playalong_volume(),
            playalong_loop_enabled: false,
            playalong_loop_start_s: 0.0,
            playalong_loop_end_s: 0.0,
            audio_capture_enabled: default_audio_capture_enabled(),
            audio_input_device: None,
            acoustid_api_key: String::new(),
        }
    }
}

impl GuiSettings {
    /// Validate field ranges; returns a user-facing message on failure.
    pub fn validate(&self) -> Result<(), String> {
        if self.profile.trim().is_empty() {
            return Err("Kit profile must not be empty.".to_string());
        }
        if !self.latency_offset_ms.is_finite() || self.latency_offset_ms.abs() > LATENCY_LIMIT_MS {
            return Err(format!(
                "Latency offset must be between -{LATENCY_LIMIT_MS:.0} and +{LATENCY_LIMIT_MS:.0} ms."
            ));
        }
        if !self.ui_scale.is_finite()
            || self.ui_scale < UI_SCALE_MIN
            || self.ui_scale > UI_SCALE_MAX
        {
            return Err(format!(
                "UI scale must be between {UI_SCALE_MIN:.2} and {UI_SCALE_MAX:.2}."
            ));
        }
        validate_click_pattern(&self.click_pattern)?;
        if !routine_plan_exists(&self.routine_plan_id) {
            return Err(format!(
                "Unknown routine plan '{}'; choose one from the built-in catalog.",
                self.routine_plan_id
            ));
        }
        validate_chart_id_list(
            "Favorite charts",
            &self.favorite_chart_ids,
            MAX_FAVORITE_CHARTS,
        )?;
        validate_chart_id_list(
            "Practice queue",
            &self.practice_queue_ids,
            MAX_PRACTICE_QUEUE,
        )?;
        if !self.playalong_speed.is_finite()
            || self.playalong_speed < MIN_SPEED
            || self.playalong_speed > MAX_SPEED
        {
            return Err(format!(
                "Play-Along speed must be between {MIN_SPEED:.2}x and {MAX_SPEED:.2}x."
            ));
        }
        if !self.playalong_volume.is_finite()
            || self.playalong_volume < VOLUME_MIN
            || self.playalong_volume > VOLUME_MAX
        {
            return Err(format!(
                "Play-Along volume must be between {VOLUME_MIN:.1} and {VOLUME_MAX:.1}."
            ));
        }
        if !self.playalong_loop_start_s.is_finite()
            || self.playalong_loop_start_s < 0.0
            || self.playalong_loop_start_s > PLAYALONG_LOOP_MAX_S
        {
            return Err(format!(
                "Play-Along loop start must be between 0 and {PLAYALONG_LOOP_MAX_S:.0} seconds."
            ));
        }
        if !self.playalong_loop_end_s.is_finite()
            || self.playalong_loop_end_s < 0.0
            || self.playalong_loop_end_s > PLAYALONG_LOOP_MAX_S
        {
            return Err(format!(
                "Play-Along loop end must be between 0 and {PLAYALONG_LOOP_MAX_S:.0} seconds."
            ));
        }
        if self.playalong_loop_end_s < self.playalong_loop_start_s {
            return Err(format!(
                "Play-Along loop end ({:.2}s) must be at or after loop start ({:.2}s).",
                self.playalong_loop_end_s, self.playalong_loop_start_s
            ));
        }
        Ok(())
    }

    /// Repair out-of-range Play-Along fields in place. Returns true when any
    /// field changed.
    pub fn repair_playalong_settings(&mut self) -> bool {
        let defaults = GuiSettings::default();
        let mut changed = false;
        if !self.playalong_speed.is_finite()
            || self.playalong_speed < MIN_SPEED
            || self.playalong_speed > MAX_SPEED
        {
            self.playalong_speed = defaults.playalong_speed;
            changed = true;
        }
        if !self.playalong_volume.is_finite()
            || self.playalong_volume < VOLUME_MIN
            || self.playalong_volume > VOLUME_MAX
        {
            self.playalong_volume = defaults.playalong_volume;
            changed = true;
        }
        let loop_invalid = !self.playalong_loop_start_s.is_finite()
            || !self.playalong_loop_end_s.is_finite()
            || self.playalong_loop_start_s < 0.0
            || self.playalong_loop_start_s > PLAYALONG_LOOP_MAX_S
            || self.playalong_loop_end_s < 0.0
            || self.playalong_loop_end_s > PLAYALONG_LOOP_MAX_S
            || self.playalong_loop_end_s < self.playalong_loop_start_s;
        if loop_invalid {
            self.playalong_loop_start_s = defaults.playalong_loop_start_s;
            self.playalong_loop_end_s = defaults.playalong_loop_end_s;
            self.playalong_loop_enabled = false;
            changed = true;
        }
        changed
    }

    /// Normalize favorite and queue id lists in place.
    ///
    /// Returns true when anything changed (trimmed, dropped, deduped or
    /// capped) so callers can warn or persist the repair.
    pub fn normalize_library_ids(&mut self) -> bool {
        let favorites = normalize_chart_ids(&self.favorite_chart_ids, MAX_FAVORITE_CHARTS);
        let queue = normalize_chart_ids(&self.practice_queue_ids, MAX_PRACTICE_QUEUE);
        let changed = favorites != self.favorite_chart_ids || queue != self.practice_queue_ids;
        self.favorite_chart_ids = favorites;
        self.practice_queue_ids = queue;
        changed
    }

    /// Remove favorite and queue entries whose chart id is no longer present.
    ///
    /// Returns true when at least one stale id was removed.
    pub fn prune_missing_chart_ids(&mut self, existing_ids: &[String]) -> bool {
        let before_favorites = self.favorite_chart_ids.len();
        let before_queue = self.practice_queue_ids.len();
        self.favorite_chart_ids
            .retain(|id| existing_ids.iter().any(|existing| existing == id));
        self.practice_queue_ids
            .retain(|id| existing_ids.iter().any(|existing| existing == id));
        self.favorite_chart_ids.len() != before_favorites
            || self.practice_queue_ids.len() != before_queue
    }

    /// Load settings from `path`. Missing files return defaults; malformed
    /// files return defaults together with a warning message.
    pub fn load(path: &Path) -> (Self, Option<String>) {
        match std::fs::read_to_string(path) {
            Ok(text) => match serde_json::from_str::<GuiSettings>(&text) {
                Ok(mut settings) => {
                    // Normalize library lists first: old files simply lack the
                    // fields (defaults), while malformed lists are repaired.
                    let library_repaired = settings.normalize_library_ids();
                    // Repair out-of-range values gracefully so a hand-edited
                    // file cannot lock the app out of its own settings screen.
                    if settings.validate().is_err() {
                        let defaults = GuiSettings::default();
                        let warning = format!(
                            "Some saved settings were out of range; reset them to defaults (profile kept)."
                        );
                        if !settings.latency_offset_ms.is_finite()
                            || settings.latency_offset_ms.abs() > LATENCY_LIMIT_MS
                        {
                            settings.latency_offset_ms = defaults.latency_offset_ms;
                        }
                        if !settings.ui_scale.is_finite()
                            || settings.ui_scale < UI_SCALE_MIN
                            || settings.ui_scale > UI_SCALE_MAX
                        {
                            settings.ui_scale = defaults.ui_scale;
                        }
                        if settings.profile.trim().is_empty() {
                            settings.profile = defaults.profile;
                        }
                        if validate_click_pattern(&settings.click_pattern).is_err() {
                            settings.click_pattern = defaults.click_pattern;
                        }
                        if !routine_plan_exists(&settings.routine_plan_id) {
                            settings.routine_plan_id = defaults.routine_plan_id;
                        }
                        settings.repair_playalong_settings();
                        settings.normalize_library_ids();
                        return (settings, Some(warning));
                    }
                    if library_repaired {
                        return (
                            settings,
                            Some(
                                "Saved favorite/queue entries were normalized (trimmed, deduplicated or capped)."
                                    .to_string(),
                            ),
                        );
                    }
                    (settings, None)
                }
                Err(error) => (
                    GuiSettings::default(),
                    Some(format!(
                        "Could not parse settings file {}: {error}. Using defaults.",
                        path.display()
                    )),
                ),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (Self::default(), None),
            Err(error) => (
                GuiSettings::default(),
                Some(format!(
                    "Could not read settings file {}: {error}. Using defaults.",
                    path.display()
                )),
            ),
        }
    }

    /// Persist settings to `path`, creating parent directories as needed.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("Could not create config directory: {error}"))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|error| format!("Could not encode settings: {error}"))?;
        std::fs::write(path, json)
            .map_err(|error| format!("Could not write settings file: {error}"))
    }
}
