//! Shared, framework-independent data models for drum-bench.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const HIHAT_CC_MIN: i32 = 0;
pub const HIHAT_CC_MAX: i32 = 127;

pub const TIMING_TIGHT: &str = "tight";
pub const TIMING_GOOD: &str = "good";
pub const TIMING_LOOSE: &str = "loose";
pub const TIMING_MISS: &str = "miss";
pub const TIMING_EXTRA: &str = "extra";

pub const TIMING_CLASSIFICATIONS: [&str; 5] = [
    TIMING_TIGHT,
    TIMING_GOOD,
    TIMING_LOOSE,
    TIMING_MISS,
    TIMING_EXTRA,
];

pub const DEFAULT_MIDI_CHANNEL: i32 = 9;

fn default_hihat_cc() -> i32 {
    4
}

fn default_hihat_cc_max() -> i32 {
    127
}

fn default_true() -> bool {
    true
}

fn default_midi_channel() -> i32 {
    DEFAULT_MIDI_CHANNEL
}

fn default_ghost_threshold() -> i32 {
    35
}

fn default_backbeat_min() -> i32 {
    90
}

fn default_backbeat_max() -> i32 {
    120
}

/// A single pad/zone on a kit, as mapped by a profile.
///
/// `min_velocity` is the noise floor for this pad: hits quieter than it are
/// dropped at parse time instead of polluting dynamics and ghost counts.
/// `0` keeps every hit. It exists because crosstalk and bleed show up as very
/// quiet events on pads that are otherwise played hard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadSpec {
    pub pad: String,
    pub group: String,
    pub zone: String,
    #[serde(default)]
    pub min_velocity: i32,
}

impl PadSpec {
    /// Lowest velocity this pad accepts (inclusive).
    pub fn accepts(&self) -> i32 {
        self.min_velocity.max(0)
    }
}

/// A drum module note map used to translate MIDI into semantic pads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KitProfile {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub device_match: Vec<String>,
    #[serde(default = "default_hihat_cc")]
    pub hihat_cc: i32,
    #[serde(default)]
    pub hihat_invert: bool,
    #[serde(default)]
    pub positional_cc: Option<i32>,
    #[serde(default = "default_true")]
    pub choke_aftertouch: bool,
    #[serde(default)]
    pub notes: BTreeMap<i32, PadSpec>,
    /// Highest CC value the hi-hat pedal actually reports. The TD-25 caps it
    /// at 90 rather than 127, so comparing against a hardcoded 127 produces a
    /// false "pedal never opens" warning on every session.
    #[serde(default = "default_hihat_cc_max")]
    pub hihat_cc_max: i32,
}

impl KitProfile {
    /// Return the mapped pad for *note*, or a synthetic unmapped spec.
    pub fn lookup_note(&self, note: i32) -> PadSpec {
        if let Some(spec) = self.notes.get(&note) {
            return spec.clone();
        }
        PadSpec {
            pad: format!("note_{note}"),
            group: "unmapped".to_string(),
            zone: "unknown".to_string(),
            min_velocity: 0,
        }
    }

    /// Normalize a hi-hat CC value to 0..127, honoring `hihat_invert`.
    pub fn normalize_hihat_cc(&self, value: i32) -> i32 {
        let normalized = if self.hihat_invert {
            HIHAT_CC_MAX - value
        } else {
            value
        };
        normalized.clamp(HIHAT_CC_MIN, HIHAT_CC_MAX)
    }
}

/// A raw MIDI message captured from the input port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawMidiFrame {
    pub timestamp_ns: i64,
    pub msg_type: String,
    #[serde(default)]
    pub note: Option<i32>,
    #[serde(default)]
    pub velocity: Option<i32>,
    #[serde(default)]
    pub control: Option<i32>,
    #[serde(default)]
    pub value: Option<i32>,
    #[serde(default = "default_midi_channel")]
    pub channel: i32,
}

/// A note-on translated into a semantic pad hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitEvent {
    pub timestamp_ns: i64,
    pub session_time_s: f64,
    pub note: i32,
    pub velocity: i32,
    pub pad: String,
    pub group: String,
    pub zone: String,
    #[serde(default)]
    pub hihat_cc4: Option<i32>,
    #[serde(default)]
    pub position_cc: Option<i32>,
}

/// A continuous-controller (hi-hat pedal, position) event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PedalEvent {
    pub timestamp_ns: i64,
    pub session_time_s: f64,
    pub control: i32,
    pub value: i32,
}

/// A cymbal/pad choke gesture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChokeEvent {
    pub timestamp_ns: i64,
    pub session_time_s: f64,
    pub note: i32,
    pub pad: String,
    pub pressure: i32,
}

/// A semantic MIDI event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MidiEvent {
    Hit(HitEvent),
    Pedal(PedalEvent),
    Choke(ChokeEvent),
}

/// Aggregated velocity statistics for one pad.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PadStats {
    pub pad: String,
    pub group: String,
    pub hit_count: usize,
    pub vel_min: i32,
    pub vel_avg: f64,
    pub vel_p10: f64,
    pub vel_p90: f64,
    pub vel_max: i32,
    pub histogram: Vec<usize>,
}

/// Snare/limb dynamics derived from a session window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicMetrics {
    pub snare_hits: usize,
    pub ghost_hits: usize,
    pub soft_hits: usize,
    pub backbeat_hits: usize,
    pub accent_hits: usize,
    pub ghost_ratio: f64,
    pub dynamic_spread: f64,
    pub hand_balance_ratio: Option<f64>,
    pub left_avg_vel: Option<f64>,
    pub right_avg_vel: Option<f64>,
    #[serde(default)]
    pub alternating_runs: usize,
    /// Trailing-stroke velocity divided by leading-stroke velocity within
    /// detected single-pad runs. Not hand assignment; only "is the second
    /// stroke of a pair softer than the first".
    #[serde(default)]
    pub stroke_symmetry: Option<f64>,
    /// Number of strokes that took part in detected alternating runs.
    #[serde(default)]
    pub alternating_strokes: usize,
    /// Velocity boundaries actually used for the ghost/soft/backbeat/accent
    /// bands, after per-kit calibration.
    #[serde(default = "default_ghost_threshold")]
    pub ghost_threshold: i32,
    #[serde(default = "default_backbeat_min")]
    pub backbeat_min: i32,
    #[serde(default = "default_backbeat_max")]
    pub backbeat_max: i32,
}

/// Accent-versus-tap velocity separation for one pad.
///
/// `threshold` is `None` when no split was found; in that case every hit is
/// reported as a tap so `accent_count + tap_count` still equals the pad's hit
/// count. `bimodal` is `True` only when the split sits in a real valley
/// between two velocity populations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccentTapSplit {
    pub pad: String,
    pub threshold: Option<i32>,
    pub accent_count: usize,
    pub tap_count: usize,
    pub accent_avg: Option<f64>,
    pub tap_avg: Option<f64>,
    pub ratio: Option<f64>,
    pub spread: Option<f64>,
    pub bimodal: bool,
}

/// A single fatigue warning emitted for one limb group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FatigueAlert {
    pub timestamp_s: f64,
    pub group: String,
    pub velocity_drop_pct: f64,
    pub jitter_increase_pct: f64,
    pub message: String,
}

/// Current vs. baseline state for one limb group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FatigueGroupState {
    pub group: String,
    pub baseline_vel: Option<f64>,
    pub baseline_jitter_ms: Option<f64>,
    pub current_vel: f64,
    pub current_jitter_ms: f64,
    pub velocity_drop_pct: f64,
    pub jitter_increase_pct: f64,
    pub fatigued: bool,
}

/// Full fatigue picture at a point in time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FatigueSnapshot {
    pub baseline_ready: bool,
    pub group_states: BTreeMap<String, FatigueGroupState>,
    pub alerts: Vec<FatigueAlert>,
}

/// One step in a drill pattern.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternStep {
    pub bar_offset_beats: f64,
    pub subdivision_index: i32,
    pub target_group: String,
    pub target_pad: String,
    pub sticking: String,
    pub accent: bool,
    pub midi_note: i32,
    pub cue_velocity: i32,
}

/// A practice pattern definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillPattern {
    pub name: String,
    pub description: String,
    pub time_sig_num: i32,
    pub time_sig_den: i32,
    pub subdivisions_per_beat: i32,
    pub bars: i32,
    pub level: i32,
    pub steps: Vec<PatternStep>,
}

/// A configurable metronome click pattern for drill cycles.
///
/// `beats` lists the zero-based beats inside a bar that receive a click;
/// `subdivisions_per_beat` adds evenly spaced sub-clicks between them.
/// `click_bars` and `gap_bars` define a repeating cycle: the first
/// `click_bars` bars are clicked and the following `gap_bars` bars stay
/// silent (gap-click practice). The velocities are deliberately musical: the
/// first beat of an active bar is accented, other beats are normal, and
/// sub-beat clicks are quieter still.
///
/// The default pattern (all four beats, one click per beat, no gaps) matches
/// the classic drill metronome exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClickPattern {
    #[serde(default = "default_click_beats")]
    pub beats: Vec<i32>,
    #[serde(default = "default_click_subdivisions")]
    pub subdivisions_per_beat: i32,
    #[serde(default = "default_click_bars")]
    pub click_bars: i32,
    #[serde(default)]
    pub gap_bars: i32,
    #[serde(default = "default_accent_velocity")]
    pub accent_velocity: i32,
    #[serde(default = "default_normal_velocity")]
    pub normal_velocity: i32,
    #[serde(default = "default_subdivision_velocity")]
    pub subdivision_velocity: i32,
    #[serde(default = "default_click_note")]
    pub click_note: i32,
}

fn default_click_beats() -> Vec<i32> {
    vec![0, 1, 2, 3]
}
fn default_click_subdivisions() -> i32 {
    1
}
fn default_click_bars() -> i32 {
    1
}
fn default_accent_velocity() -> i32 {
    104
}
fn default_normal_velocity() -> i32 {
    72
}
fn default_subdivision_velocity() -> i32 {
    60
}
fn default_click_note() -> i32 {
    37
}

impl Default for ClickPattern {
    fn default() -> Self {
        Self {
            beats: default_click_beats(),
            subdivisions_per_beat: default_click_subdivisions(),
            click_bars: default_click_bars(),
            gap_bars: 0,
            accent_velocity: default_accent_velocity(),
            normal_velocity: default_normal_velocity(),
            subdivision_velocity: default_subdivision_velocity(),
            click_note: default_click_note(),
        }
    }
}

impl ClickPattern {
    /// Validate the click pattern configuration.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=8).contains(&self.subdivisions_per_beat) {
            return Err(format!(
                "click subdivisions_per_beat must be an integer between 1 and 8, got {}",
                self.subdivisions_per_beat
            ));
        }
        if self.click_bars < 1 {
            return Err(format!(
                "click_bars must be an integer >= 1, got {}",
                self.click_bars
            ));
        }
        if self.gap_bars < 0 {
            return Err(format!(
                "gap_bars must be an integer >= 0, got {}",
                self.gap_bars
            ));
        }
        for beat in &self.beats {
            if *beat < 0 {
                return Err(format!(
                    "click beats must be non-negative integers, got {beat}"
                ));
            }
        }
        for (name, value) in [
            ("accent_velocity", self.accent_velocity),
            ("normal_velocity", self.normal_velocity),
            ("subdivision_velocity", self.subdivision_velocity),
        ] {
            if !(1..=127).contains(&value) {
                return Err(format!(
                    "click {name} must be an integer between 1 and 127, got {value}"
                ));
            }
        }
        if !(0..=127).contains(&self.click_note) {
            return Err(format!(
                "click_note must be an integer between 0 and 127, got {}",
                self.click_note
            ));
        }
        Ok(())
    }

    /// Return whether *bar_index* (zero-based, phase-local) gets clicks.
    ///
    /// With no gap bars every bar is active. Otherwise the cycle restarts at
    /// bar 0, so callers can restart the pattern at each drill phase by
    /// passing phase-local bar indices.
    pub fn bar_is_active(&self, bar_index: i32) -> bool {
        if self.gap_bars == 0 {
            return true;
        }
        let cycle = self.click_bars + self.gap_bars;
        (bar_index % cycle) < self.click_bars
    }
}

/// An expected hit position on the drill timing grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSlot {
    pub slot_index: i32,
    pub bar_index: i32,
    pub expected_ns: i64,
    pub step: PatternStep,
}

/// Matching result of one grid slot against actual hits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingHitResult {
    pub slot: Option<GridSlot>,
    pub hit: Option<HitEvent>,
    pub delta_ms: Option<f64>,
    pub classification: String,
}

/// Per-bar timing/dynamics summary for a drill run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillBarResult {
    pub bar_index: i32,
    pub pattern_name: String,
    pub bpm: f64,
    pub level: i32,
    pub expected_count: usize,
    pub matched_count: usize,
    pub tight_count: usize,
    pub good_count: usize,
    pub miss_count: usize,
    pub extra_count: usize,
    pub accuracy_pct: f64,
    pub mean_offset_ms: f64,
    pub jitter_ms: f64,
    pub rmse_ms: f64,
    pub hand_balance_ratio: Option<f64>,
    pub left_offset_ms: Option<f64>,
    pub right_offset_ms: Option<f64>,
}

/// One ground-truth-labelled stroke from a drill bar.
///
/// Drill patterns already know which hand should play each stroke, so every
/// scored slot is a free training example for sticking inference. `pad` and
/// `velocity` are `None` when the stroke was missed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillHitRecord {
    pub session_id: String,
    pub bar_index: i32,
    pub slot_index: i32,
    pub pattern_name: String,
    pub expected_sticking: String,
    pub target_pad: String,
    pub target_group: String,
    #[serde(default)]
    pub pad: Option<String>,
    #[serde(default)]
    pub delta_ms: Option<f64>,
    #[serde(default)]
    pub velocity: Option<i32>,
    pub classification: String,
    /// Expected beat offset of the scored slot within the drilled pattern.
    #[serde(default)]
    pub expected_offset_beats: Option<f64>,
}

/// Persisted summary of a completed practice session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub mode: String,
    pub profile: String,
    pub started_at: String,
    pub ended_at: String,
    pub duration_s: f64,
    pub total_hits: usize,
    #[serde(default)]
    pub bpm_start: Option<f64>,
    #[serde(default)]
    pub bpm_peak: Option<f64>,
    #[serde(default)]
    pub mean_jitter_ms: Option<f64>,
    #[serde(default)]
    pub ghost_ratio: Option<f64>,
    #[serde(default)]
    pub hand_balance: Option<f64>,
    #[serde(default)]
    pub fatigue_onset_s: Option<f64>,
    #[serde(default)]
    pub notes: String,
    /// Chart identifier when the session drilled a stored chart.
    #[serde(default)]
    pub chart_id: Option<String>,
    /// Free-form handoff note for the next practice session.
    #[serde(default)]
    pub next_step: String,
    /// Optional path to a recorded audio file (e.g. TD-25 USB audio WAV).
    #[serde(default)]
    pub audio_path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_spec_accepts_clamps_negative_floor() {
        let spec = PadSpec {
            pad: "snare_head".into(),
            group: "snare".into(),
            zone: "head".into(),
            min_velocity: -5,
        };
        assert_eq!(spec.accepts(), 0);
        let spec = PadSpec {
            min_velocity: 20,
            ..spec
        };
        assert_eq!(spec.accepts(), 20);
    }

    #[test]
    fn kit_profile_realistic_helpers() {
        let mut notes = BTreeMap::new();
        notes.insert(
            38,
            PadSpec {
                pad: "snare_head".into(),
                group: "snare".into(),
                zone: "head".into(),
                min_velocity: 0,
            },
        );
        let profile = KitProfile {
            name: "test".into(),
            description: String::new(),
            device_match: vec![],
            hihat_cc: 4,
            hihat_invert: false,
            positional_cc: None,
            choke_aftertouch: true,
            notes,
            hihat_cc_max: 127,
        };
        assert_eq!(profile.lookup_note(38).pad, "snare_head");
        let missing = profile.lookup_note(99);
        assert_eq!(missing.pad, "note_99");
        assert_eq!(missing.group, "unmapped");
        assert_eq!(missing.zone, "unknown");
        assert_eq!(profile.normalize_hihat_cc(-10), 0);
        assert_eq!(profile.normalize_hihat_cc(200), 127);
    }

    #[test]
    fn default_dynamic_metrics_boundaries() {
        let m = DynamicMetrics {
            snare_hits: 0,
            ghost_hits: 0,
            soft_hits: 0,
            backbeat_hits: 0,
            accent_hits: 0,
            ghost_ratio: 0.0,
            dynamic_spread: 0.0,
            hand_balance_ratio: None,
            left_avg_vel: None,
            right_avg_vel: None,
            alternating_runs: 0,
            stroke_symmetry: None,
            alternating_strokes: 0,
            ghost_threshold: 35,
            backbeat_min: 90,
            backbeat_max: 120,
        };
        assert_eq!(m.ghost_threshold, 35);
        assert_eq!(m.backbeat_min, 90);
        assert_eq!(m.backbeat_max, 120);
    }

    #[test]
    fn click_pattern_defaults_and_activity() {
        let click = ClickPattern::default();
        click.validate().unwrap();
        assert_eq!(click.beats, vec![0, 1, 2, 3]);
        assert!(click.bar_is_active(99));
        let gapped = ClickPattern {
            click_bars: 1,
            gap_bars: 2,
            ..ClickPattern::default()
        };
        assert!(gapped.bar_is_active(0));
        assert!(!gapped.bar_is_active(1));
        assert!(!gapped.bar_is_active(2));
        assert!(gapped.bar_is_active(3));
    }
}
