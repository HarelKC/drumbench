//! Adaptive call/response drill engine.
//!
//! The drill engine drives one practice pattern at a time. A cycle is laid out
//! on an absolute nanosecond grid:
//!
//! `COUNT_IN` -> `CALL` (cue) -> `RESPONSE` (player) -> `EVALUATE`
//!
//! Every grid position from [`build_grid_slots`] is shared between the cueing
//! phase and the scoring phase, but the response grid is shifted later in time
//! by the count-in and call length. The engine can be stepped deterministically
//! (offline tests) or driven from a real-time loop, which is why all phase
//! transitions are expressed against caller-supplied timestamps rather than
//! internal sleeping.
//!
//! Adaptive progression looks at every completed bar: consistently tight bars
//! build a streak that eventually raises the tempo (and, every second bump, the
//! difficulty level). Consistently poor bars demote the tempo again.

use crate::analysis::dynamics::{compute_dynamic_metrics, compute_pad_stats};
use crate::analysis::timing::{align_hits_to_grid, score_bar};
use crate::charts::compile::{compile_chart, slice_pattern};
use crate::charts::model::Chart;
use crate::engine::generator::{build_grid_slots, generate_pattern};
use crate::models::{
    ClickPattern, DrillBarResult, DrillHitRecord, DrillPattern, GridSlot, HitEvent, KitProfile,
    MidiEvent, PadStats, SessionSummary, TimingHitResult, TIMING_EXTRA, TIMING_GOOD, TIMING_LOOSE,
    TIMING_TIGHT,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Number of bars used for the pre-roll click.
pub const COUNT_IN_BARS: i32 = 1;

/// Hits this far outside the nominal response window are still buffered so an
/// early beat-1 attack is never discarded at a phase boundary.
pub const BOUNDARY_GRACE_NS: i64 = 65_000_000;

/// Live-preview search radius: hits further than this from every slot are
/// reported as `extra` rather than being forced onto a far-away slot.
pub const PREVIEW_RADIUS_MS: f64 = 150.0;

/// Classification boundary for a `tight` hit.
pub const TIGHT_MS: f64 = 15.0;
/// Classification boundary for a `good` hit.
pub const GOOD_MS: f64 = 30.0;

fn clamp(value: f64, low: f64, high: f64) -> f64 {
    low.max(high.min(value))
}

/// Lifecycle phase of a drill cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrillPhase {
    #[default]
    Idle,
    CountIn,
    Call,
    Response,
    Evaluate,
    Paused,
    Finished,
}

impl DrillPhase {
    /// Stable snake_case name of this phase.
    pub fn as_str(&self) -> &'static str {
        match self {
            DrillPhase::Idle => "idle",
            DrillPhase::CountIn => "count_in",
            DrillPhase::Call => "call",
            DrillPhase::Response => "response",
            DrillPhase::Evaluate => "evaluate",
            DrillPhase::Paused => "paused",
            DrillPhase::Finished => "finished",
        }
    }
}

impl std::fmt::Display for DrillPhase {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Tunable drill settings for one practice session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DrillConfig {
    pub pattern_name: String,
    pub bpm: f64,
    pub min_bpm: f64,
    pub max_bpm: f64,
    pub bars: i32,
    pub level: i32,
    pub max_level: i32,
    pub adaptive: bool,
    pub play_along: bool,
    pub bpm_step: f64,
    pub promote_bars: i32,
    pub promote_accuracy_pct: f64,
    pub promote_max_abs_offset_ms: f64,
    pub promote_max_jitter_ms: f64,
    pub demote_bars: i32,
    pub demote_accuracy_pct: f64,
    pub record_raw: bool,
    pub seed: Option<u64>,
    pub click: ClickPattern,
    /// Optional practice chart to compile instead of a built-in pattern.
    pub chart: Option<Chart>,
    /// Stored chart id linked to the persisted session summary.
    pub chart_id: Option<String>,
    /// Optional 1-based inclusive bar section to drill.
    pub section_start_bar: Option<usize>,
    /// Optional 1-based inclusive bar section to drill.
    pub section_end_bar: Option<usize>,
}

impl Default for DrillConfig {
    fn default() -> Self {
        Self {
            pattern_name: "paradiddle".to_string(),
            bpm: 100.0,
            min_bpm: 40.0,
            max_bpm: 240.0,
            bars: 4,
            level: 1,
            max_level: 5,
            adaptive: true,
            play_along: false,
            bpm_step: 5.0,
            promote_bars: 4,
            promote_accuracy_pct: 90.0,
            promote_max_abs_offset_ms: 15.0,
            promote_max_jitter_ms: 18.0,
            demote_bars: 2,
            demote_accuracy_pct: 65.0,
            record_raw: false,
            seed: None,
            click: ClickPattern::default(),
            chart: None,
            chart_id: None,
            section_start_bar: None,
            section_end_bar: None,
        }
    }
}

/// An adaptive difficulty change emitted after a bar streak.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressionEvent {
    pub kind: String,
    pub old_bpm: f64,
    pub new_bpm: f64,
    pub old_level: i32,
    pub new_level: i32,
    pub message: String,
}

/// Live drill state consumed by the practice view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillSnapshot {
    pub session_id: String,
    pub phase: DrillPhase,
    pub pattern: DrillPattern,
    pub bpm: f64,
    pub bpm_start: f64,
    pub bpm_peak: f64,
    pub level: i32,
    pub current_bar: i32,
    pub cycle_index: i32,
    pub last_bar_result: Option<DrillBarResult>,
    pub recent_deltas_ms: Vec<f64>,
    pub bar_results: Vec<DrillBarResult>,
    pub streak_good_bars: i32,
    pub last_progression: Option<ProgressionEvent>,
    pub total_hits: usize,
    pub paused: bool,
    pub click_muted: bool,
}

fn build_pattern_for(config: &DrillConfig, level: i32) -> Result<DrillPattern, String> {
    let pattern = if let Some(chart) = &config.chart {
        compile_chart(chart, level, None)?
    } else {
        generate_pattern(
            &config.pattern_name,
            config.bars.max(1),
            level,
            config.seed,
        )?
    };

    if config.section_start_bar.is_none() && config.section_end_bar.is_none() {
        return Ok(pattern);
    }

    let start_usize = config.section_start_bar.unwrap_or(1);
    let start = i32::try_from(start_usize)
        .map_err(|_| format!("section_start_bar is out of range: {start_usize}"))?;
    let end = match config.section_end_bar {
        Some(value) => Some(
            i32::try_from(value)
                .map_err(|_| format!("section_end_bar is out of range: {value}"))?,
        ),
        None => None,
    };
    slice_pattern(&pattern, start, end, None)
}

/// Call/response drill state machine with adaptive difficulty.
#[derive(Debug, Clone)]
pub struct DrillEngine {
    pub profile: KitProfile,
    pub config: DrillConfig,
    pub session_id: String,
    pub notes: String,
    pub next_step: String,
    pub started_at: String,
    started_instant: Instant,

    pub bpm_start: f64,
    pub bpm: f64,
    pub bpm_peak: f64,
    pub level: i32,

    pub phase: DrillPhase,
    pub paused: bool,
    pub click_muted: bool,
    pub current_bar: i32,
    pub cycle_index: i32,

    pub last_bar_result: Option<DrillBarResult>,
    pub last_progression: Option<ProgressionEvent>,
    pub streak_good_bars: i32,
    poor_streak: i32,
    bump_count: i32,

    pub bar_results: Vec<DrillBarResult>,
    pub drill_hits: Vec<DrillHitRecord>,
    recent_deltas: VecDeque<f64>,
    hits: Vec<HitEvent>,
    cycle_hits: Vec<HitEvent>,
    pub raw_events: Vec<MidiEvent>,
    pub total_hits: usize,

    pub pattern: DrillPattern,

    // Cycle timing (absolute nanoseconds).
    pub session_start_ns: Option<i64>,
    pub cycle_start_ns: Option<i64>,
    pub call_start_ns: Option<i64>,
    pub call_end_ns: Option<i64>,
    pub response_start_ns: Option<i64>,
    pub response_end_ns: Option<i64>,
    pub cycle_bar_ns: Option<i64>,
    pub last_end_ns: Option<i64>,
    pub cycle_bpm: f64,
    pub cycle_level: i32,
    pub cycle_start_bar_index: i32,

    pub call_slots: Vec<GridSlot>,
    pub response_slots: Vec<GridSlot>,
    phase_before_pause: Option<DrillPhase>,
}

impl DrillEngine {
    /// Construct an engine using default session metadata.
    pub fn new(profile: KitProfile, config: DrillConfig) -> Result<Self, String> {
        Self::with_session(profile, config, None, "", "")
    }

    /// Construct an engine with explicit session metadata.
    ///
    /// `session_id` of `None` or an empty string generates a unique 32-hex
    /// identifier.
    pub fn with_session(
        profile: KitProfile,
        config: DrillConfig,
        session_id: Option<String>,
        notes: impl Into<String>,
        next_step: impl Into<String>,
    ) -> Result<Self, String> {
        let session_id = session_id
            .filter(|value| !value.is_empty())
            .unwrap_or_else(default_session_id);
        let bpm_start = clamp(config.bpm, config.min_bpm, config.max_bpm);
        let level = 1.max(config.max_level.min(config.level));
        let pattern = build_pattern_for(&config, level)?;

        Ok(Self {
            profile,
            config,
            session_id,
            notes: notes.into(),
            next_step: next_step.into(),
            started_at: now_iso_utc(),
            started_instant: Instant::now(),
            bpm_start,
            bpm: bpm_start,
            bpm_peak: bpm_start,
            level,
            phase: DrillPhase::Idle,
            paused: false,
            click_muted: false,
            current_bar: 0,
            cycle_index: 0,
            last_bar_result: None,
            last_progression: None,
            streak_good_bars: 0,
            poor_streak: 0,
            bump_count: 0,
            bar_results: Vec::new(),
            drill_hits: Vec::new(),
            recent_deltas: VecDeque::new(),
            hits: Vec::new(),
            cycle_hits: Vec::new(),
            raw_events: Vec::new(),
            total_hits: 0,
            pattern,
            session_start_ns: None,
            cycle_start_ns: None,
            call_start_ns: None,
            call_end_ns: None,
            response_start_ns: None,
            response_end_ns: None,
            cycle_bar_ns: None,
            last_end_ns: None,
            cycle_bpm: bpm_start,
            cycle_level: level,
            cycle_start_bar_index: 0,
            call_slots: Vec::new(),
            response_slots: Vec::new(),
            phase_before_pause: None,
        })
    }

    /// Build the current pattern from config, chart and section settings.
    pub fn build_pattern(&self) -> Result<DrillPattern, String> {
        build_pattern_for(&self.config, self.level)
    }

    /// Return the number of nanoseconds in one bar at *bpm* (default current).
    pub fn bar_ns(&self, bpm: Option<f64>) -> i64 {
        let tempo = bpm.unwrap_or(self.bpm);
        let time_sig_den = if self.pattern.time_sig_den != 0 {
            self.pattern.time_sig_den
        } else {
            4
        };
        let beats_per_bar = self.pattern.time_sig_num as f64 * (4.0 / time_sig_den as f64);
        ((60_000_000_000.0 / tempo) * beats_per_bar).round_ties_even() as i64
    }

    fn bar_at(&self, now_ns: i64, origin_ns: Option<i64>) -> i32 {
        let Some(bar_ns) = self.cycle_bar_ns else {
            return 0;
        };
        let Some(origin_ns) = origin_ns else {
            return 0;
        };
        if bar_ns == 0 {
            return 0;
        }
        let bars = self.pattern.bars.max(1);
        let index = (now_ns - origin_ns).div_euclid(bar_ns.max(1));
        index.clamp(0, (bars - 1) as i64) as i32
    }

    /// The current cycle's cue grid (empty in play-along mode).
    pub fn call_slots(&self) -> &[GridSlot] {
        &self.call_slots
    }

    /// The current cycle's scoring grid.
    pub fn response_slots(&self) -> &[GridSlot] {
        &self.response_slots
    }

    /// All ingested hit events regardless of response-window membership.
    pub fn hits(&self) -> &[HitEvent] {
        &self.hits
    }

    /// Hits currently buffered for the active cycle's response window.
    pub fn cycle_hits(&self) -> &[HitEvent] {
        &self.cycle_hits
    }

    /// Begin a fresh cycle and return the response grid to score against.
    ///
    /// `start_ns` is the absolute nanosecond timestamp of the first count-in
    /// click (or the first call click when `include_count_in` is false).
    pub fn start_cycle(
        &mut self,
        start_ns: i64,
        include_count_in: bool,
    ) -> Result<Vec<GridSlot>, String> {
        let new_pattern = self.build_pattern()?;
        let start = start_ns;
        let cycle_bpm = self.bpm;
        let cycle_level = self.level;
        let cycle_start_bar_index = self.bar_results.len() as i32;
        let bar_ns = {
            let pattern = &new_pattern;
            let time_sig_den = if pattern.time_sig_den != 0 {
                pattern.time_sig_den
            } else {
                4
            };
            let beats_per_bar =
                pattern.time_sig_num as f64 * (4.0 / time_sig_den as f64);
            ((60_000_000_000.0 / cycle_bpm) * beats_per_bar).round_ties_even() as i64
        };

        let count_in_bars = if include_count_in { COUNT_IN_BARS } else { 0 };
        let call_start = start + count_in_bars as i64 * bar_ns;
        let call_end = if self.config.play_along {
            call_start
        } else {
            call_start + new_pattern.bars as i64 * bar_ns
        };
        let response_start = call_end;
        let response_end = response_start + new_pattern.bars as i64 * bar_ns;

        let call_slots = if self.config.play_along {
            Vec::new()
        } else {
            build_grid_slots(&new_pattern, call_start, cycle_bpm, cycle_start_bar_index)?
        };
        let response_slots =
            build_grid_slots(&new_pattern, response_start, cycle_bpm, cycle_start_bar_index)?;

        self.pattern = new_pattern;
        self.current_bar = 0;
        self.cycle_index += 1;
        self.cycle_hits.clear();
        self.cycle_bpm = cycle_bpm;
        self.cycle_level = cycle_level;
        self.cycle_start_bar_index = cycle_start_bar_index;

        self.cycle_bar_ns = Some(bar_ns);
        if self.session_start_ns.is_none() {
            self.session_start_ns = Some(start);
        }
        self.cycle_start_ns = Some(start);
        self.call_start_ns = Some(call_start);
        self.call_end_ns = Some(call_end);
        self.response_start_ns = Some(response_start);
        self.response_end_ns = Some(response_end);
        self.last_end_ns = Some(response_end);

        self.call_slots = call_slots;
        self.response_slots = response_slots;

        if include_count_in {
            self.phase = DrillPhase::CountIn;
        } else if self.config.play_along {
            self.phase = DrillPhase::Response;
        } else {
            self.phase = DrillPhase::Call;
        }

        Ok(self.response_slots.clone())
    }

    /// Shift the active cycle's absolute timeline by *delta_ns*.
    ///
    /// Used when resuming from a pause so the engine's grid stays aligned with
    /// real monotonic timestamps produced by live MIDI input.
    pub fn shift_schedule(&mut self, delta_ns: i64) {
        let shift = delta_ns;
        if shift == 0 {
            return;
        }
        if let Some(value) = self.cycle_start_ns.as_mut() {
            *value += shift;
        }
        if let Some(value) = self.call_start_ns.as_mut() {
            *value += shift;
        }
        if let Some(value) = self.call_end_ns.as_mut() {
            *value += shift;
        }
        if let Some(value) = self.response_start_ns.as_mut() {
            *value += shift;
        }
        if let Some(value) = self.response_end_ns.as_mut() {
            *value += shift;
        }
        if let Some(value) = self.last_end_ns.as_mut() {
            *value += shift;
        }
        for slot in &mut self.call_slots {
            slot.expected_ns += shift;
        }
        for slot in &mut self.response_slots {
            slot.expected_ns += shift;
        }
        for hit in &mut self.cycle_hits {
            hit.timestamp_ns += shift;
        }
    }

    /// Advance the phase machine to reflect *now_ns* and return the phase.
    pub fn advance_phase(&mut self, now_ns: i64) -> DrillPhase {
        if self.response_end_ns.is_none() || self.phase == DrillPhase::Idle {
            return self.phase;
        }
        if self.paused {
            return DrillPhase::Paused;
        }
        if self.phase == DrillPhase::Finished {
            return self.phase;
        }

        for _ in 0..4 {
            let previous = self.phase;
            if self.phase == DrillPhase::CountIn
                && self
                    .call_start_ns
                    .map_or(false, |boundary| now_ns >= boundary)
            {
                self.phase = if self.config.play_along {
                    DrillPhase::Response
                } else {
                    DrillPhase::Call
                };
            } else if self.phase == DrillPhase::Call
                && self
                    .response_start_ns
                    .map_or(false, |boundary| now_ns >= boundary)
            {
                self.phase = DrillPhase::Response;
            } else if self.phase == DrillPhase::Response
                && self
                    .response_end_ns
                    .map_or(false, |boundary| now_ns >= boundary)
            {
                self.phase = DrillPhase::Evaluate;
            }
            if self.phase == previous {
                break;
            }
        }

        self.current_bar = if self.phase == DrillPhase::Call {
            self.bar_at(now_ns, self.call_start_ns)
        } else if self.phase == DrillPhase::Response {
            self.bar_at(now_ns, self.response_start_ns)
        } else if matches!(self.phase, DrillPhase::Evaluate | DrillPhase::Finished) {
            self.pattern.bars.saturating_sub(1).max(0)
        } else {
            0
        };

        self.phase
    }

    /// Find the closest response slot to *hit*.
    ///
    /// Slots matching the hit's target group are preferred; when the group has
    /// no slots the full response grid is searched. Returns the slot and signed
    /// delta in milliseconds (`hit - slot`).
    pub fn nearest_slot(&self, hit: &HitEvent) -> Option<(&GridSlot, f64)> {
        if self.response_slots.is_empty() {
            return None;
        }
        let has_same_group = self
            .response_slots
            .iter()
            .any(|slot| slot.step.target_group == hit.group);
        let mut best: Option<(&GridSlot, f64)> = None;
        for slot in &self.response_slots {
            if has_same_group && slot.step.target_group != hit.group {
                continue;
            }
            let delta_ms = (hit.timestamp_ns - slot.expected_ns) as f64 / 1_000_000.0;
            let better = match best {
                None => true,
                Some((_, best_delta_ms)) => delta_ms.abs() < best_delta_ms.abs(),
            };
            if better {
                best = Some((slot, delta_ms));
            }
        }
        best
    }

    /// Classify *hit* against the response grid for instant live feedback.
    pub fn preview(&self, hit: &HitEvent) -> TimingHitResult {
        match self.nearest_slot(hit) {
            Some((slot, delta_ms)) if delta_ms.abs() <= PREVIEW_RADIUS_MS => {
                let abs_delta = delta_ms.abs();
                let classification = if abs_delta <= TIGHT_MS {
                    TIMING_TIGHT
                } else if abs_delta <= GOOD_MS {
                    TIMING_GOOD
                } else {
                    TIMING_LOOSE
                };
                TimingHitResult {
                    slot: Some(slot.clone()),
                    hit: Some(hit.clone()),
                    delta_ms: Some(delta_ms),
                    classification: classification.to_string(),
                }
            }
            _ => TimingHitResult {
                slot: None,
                hit: Some(hit.clone()),
                delta_ms: None,
                classification: TIMING_EXTRA.to_string(),
            },
        }
    }

    /// Ingest one event, returning the live timing preview for hits.
    ///
    /// Hits are buffered whenever they fall inside the response window (plus a
    /// small boundary grace) so remembered evaluation never loses an early
    /// downbeat. The returned preview is only for instant UI feedback; the
    /// authoritative score comes from [`DrillEngine::evaluate_response`].
    pub fn ingest(&mut self, event: MidiEvent) -> Option<TimingHitResult> {
        match event {
            MidiEvent::Hit(hit) => {
                self.total_hits += 1;
                self.hits.push(hit.clone());
                if self.config.record_raw {
                    self.raw_events.push(MidiEvent::Hit(hit.clone()));
                }
                if let (Some(start), Some(end)) =
                    (self.response_start_ns, self.response_end_ns)
                {
                    if hit.timestamp_ns >= start.saturating_sub(BOUNDARY_GRACE_NS)
                        && hit.timestamp_ns <= end.saturating_add(BOUNDARY_GRACE_NS)
                    {
                        self.cycle_hits.push(hit.clone());
                    }
                }
                if self.paused || self.response_slots.is_empty() {
                    return None;
                }
                let preview = self.preview(&hit);
                if let Some(delta_ms) = preview.delta_ms {
                    if self.recent_deltas.len() >= 64 {
                        self.recent_deltas.pop_front();
                    }
                    self.recent_deltas.push_back(delta_ms);
                }
                Some(preview)
            }
            other => {
                if self.config.record_raw {
                    self.raw_events.push(other);
                }
                None
            }
        }
    }

    fn bar_for_hit(&self, hit: Option<&HitEvent>) -> i32 {
        let bars = self.pattern.bars.max(1);
        let base = self.cycle_start_bar_index;
        let Some(hit) = hit else {
            return base + bars - 1;
        };
        let Some(response_start_ns) = self.response_start_ns else {
            return base + bars - 1;
        };
        let Some(cycle_bar_ns) = self.cycle_bar_ns else {
            return base + bars - 1;
        };
        if cycle_bar_ns == 0 {
            return base + bars - 1;
        }
        let index = (hit.timestamp_ns - response_start_ns).div_euclid(cycle_bar_ns.max(1));
        base + index.clamp(0, (bars - 1) as i64) as i32
    }

    /// Score the current (or a supplied) response and update difficulty.
    ///
    /// Returns `(bar_results, progression)` where *progression* is the first
    /// adaptive change triggered while processing the bars.
    pub fn evaluate_response(
        &mut self,
        hits: Option<&[HitEvent]>,
    ) -> (Vec<DrillBarResult>, Option<ProgressionEvent>) {
        if self.response_slots.is_empty() {
            return (Vec::new(), None);
        }

        let mut source: Vec<HitEvent> = match hits {
            Some(slice) => slice.to_vec(),
            None => self.cycle_hits.clone(),
        };
        source.sort_by_key(|hit| hit.timestamp_ns);

        let results = align_hits_to_grid(
            &self.response_slots,
            &source,
            None,
            TIGHT_MS,
            GOOD_MS,
            true,
        );

        // Every scored slot carries its pattern sticking, which makes these
        // rows a labelled answer key for hand inference.
        for result in &results {
            let Some(slot) = result.slot.as_ref() else {
                continue;
            };
            self.drill_hits.push(DrillHitRecord {
                session_id: self.session_id.clone(),
                bar_index: slot.bar_index,
                slot_index: slot.slot_index,
                pattern_name: self.pattern.name.clone(),
                expected_sticking: slot.step.sticking.clone(),
                target_pad: slot.step.target_pad.clone(),
                target_group: slot.step.target_group.clone(),
                pad: result.hit.as_ref().map(|hit| hit.pad.clone()),
                delta_ms: result.delta_ms,
                velocity: result.hit.as_ref().map(|hit| hit.velocity),
                classification: result.classification.clone(),
                expected_offset_beats: Some(slot.step.bar_offset_beats),
            });
        }

        let mut slots_by_bar: BTreeMap<i32, Vec<GridSlot>> = BTreeMap::new();
        for slot in &self.response_slots {
            slots_by_bar
                .entry(slot.bar_index)
                .or_default()
                .push(slot.clone());
        }

        let mut results_by_bar: BTreeMap<i32, Vec<TimingHitResult>> = BTreeMap::new();
        for result in &results {
            let bar_index = match result.slot.as_ref() {
                Some(slot) => slot.bar_index,
                None => self.bar_for_hit(result.hit.as_ref()),
            };
            results_by_bar
                .entry(bar_index)
                .or_default()
                .push(result.clone());
        }

        let scoring_bpm = self.cycle_bpm;
        let scoring_level = self.cycle_level;
        let pattern_name = self.pattern.name.clone();

        let mut new_results: Vec<DrillBarResult> = Vec::new();
        let mut progression: Option<ProgressionEvent> = None;

        let bar_indices: Vec<i32> = slots_by_bar.keys().copied().collect();
        for bar_index in bar_indices {
            let bar_slots = slots_by_bar.get(&bar_index).cloned().unwrap_or_default();
            let bar_results = results_by_bar.get(&bar_index).cloned().unwrap_or_default();
            let bar_result = score_bar(
                bar_index.max(0) as usize,
                &pattern_name,
                scoring_bpm,
                scoring_level,
                &bar_slots,
                &bar_results,
            );
            self.bar_results.push(bar_result.clone());
            self.last_bar_result = Some(bar_result.clone());
            new_results.push(bar_result.clone());

            let event = self.record_streak(&bar_result);
            if progression.is_none() && event.is_some() {
                progression = event;
            }
        }

        self.current_bar = self.pattern.bars.saturating_sub(1).max(0);
        if !self.paused && self.phase != DrillPhase::Finished {
            self.phase = DrillPhase::Evaluate;
        }

        self.cycle_hits.clear();
        (new_results, progression)
    }

    fn record_streak(&mut self, bar: &DrillBarResult) -> Option<ProgressionEvent> {
        if !self.config.adaptive {
            return None;
        }
        let promote_bars = self.config.promote_bars;
        let promote_accuracy_pct = self.config.promote_accuracy_pct;
        let promote_max_abs_offset_ms = self.config.promote_max_abs_offset_ms;
        let promote_max_jitter_ms = self.config.promote_max_jitter_ms;
        let demote_bars = self.config.demote_bars;
        let demote_accuracy_pct = self.config.demote_accuracy_pct;
        let min_bpm = self.config.min_bpm;

        let good = bar.accuracy_pct >= promote_accuracy_pct
            && bar.mean_offset_ms.abs() <= promote_max_abs_offset_ms
            && bar.jitter_ms <= promote_max_jitter_ms;

        if good {
            self.streak_good_bars += 1;
            self.poor_streak = 0;
            if self.streak_good_bars >= promote_bars.max(1) {
                self.streak_good_bars = 0;
                return Some(self.promote());
            }
            return None;
        }

        self.streak_good_bars = 0;
        if bar.accuracy_pct < demote_accuracy_pct {
            self.poor_streak += 1;
            if self.poor_streak >= demote_bars.max(1) && self.bpm > min_bpm {
                self.poor_streak = 0;
                return Some(self.demote());
            }
        } else {
            self.poor_streak = 0;
        }
        None
    }

    fn promote(&mut self) -> ProgressionEvent {
        let bpm_step = self.config.bpm_step;
        let max_bpm = self.config.max_bpm;
        let max_level = self.config.max_level;
        let old_bpm = self.bpm;
        let old_level = self.level;
        let at_max_bpm = old_bpm >= max_bpm - 1e-9;

        let (new_bpm, new_level, kind, message) = if at_max_bpm {
            let new_bpm = old_bpm;
            let new_level = if old_level < max_level {
                (old_level + 1).min(max_level)
            } else {
                old_level
            };
            let kind = if new_level > old_level {
                "level_up"
            } else {
                "bpm_up"
            };
            let message = if new_level > old_level {
                format!("Level {new_level} at max tempo {new_bpm:.0} BPM")
            } else {
                format!("Already at maximum ({old_level}, {old_bpm:.0} BPM)")
            };
            (new_bpm, new_level, kind, message)
        } else {
            let new_bpm = max_bpm.min(old_bpm + bpm_step);
            self.bump_count += 1;
            if self.bump_count % 2 == 0 && old_level < max_level {
                let new_level = old_level + 1;
                let message = format!(
                    "Level {new_level} at {new_bpm:.0} BPM (+{bpm_step:.0} BPM)"
                );
                (new_bpm, new_level, "level_up", message)
            } else {
                let message = format!("Tempo up to {new_bpm:.0} BPM (+{bpm_step:.0})");
                (new_bpm, old_level, "bpm_up", message)
            }
        };

        self.bpm = new_bpm;
        self.level = new_level;
        self.bpm_peak = self.bpm_peak.max(new_bpm);
        if new_level != old_level {
            if let Ok(pattern) = self.build_pattern() {
                self.pattern = pattern;
            }
        }

        let event = ProgressionEvent {
            kind: kind.to_string(),
            old_bpm,
            new_bpm,
            old_level,
            new_level,
            message,
        };
        self.last_progression = Some(event.clone());
        event
    }

    fn demote(&mut self) -> ProgressionEvent {
        let bpm_step = self.config.bpm_step;
        let min_bpm = self.config.min_bpm;
        let old_bpm = self.bpm;
        let old_level = self.level;
        let new_bpm = min_bpm.max(old_bpm - bpm_step);
        self.bpm = new_bpm;
        self.poor_streak = 0;

        let event = ProgressionEvent {
            kind: "bpm_down".to_string(),
            old_bpm,
            new_bpm,
            old_level,
            new_level: old_level,
            message: format!("Tempo down to {new_bpm:.0} BPM (-{bpm_step:.0})"),
        };
        self.last_progression = Some(event.clone());
        event
    }

    /// Nudge the tempo by *delta*, clamped to `[min_bpm, max_bpm]`.
    pub fn adjust_bpm(&mut self, delta: f64) -> f64 {
        let cfg = &self.config;
        self.bpm = clamp(self.bpm + delta, cfg.min_bpm, cfg.max_bpm);
        self.bpm_peak = self.bpm_peak.max(self.bpm);
        self.bpm
    }

    /// Pause or resume the drill; returns the new paused state.
    pub fn toggle_pause(&mut self) -> bool {
        if self.paused {
            self.paused = false;
            self.phase = self.phase_before_pause.unwrap_or(DrillPhase::Idle);
            self.phase_before_pause = None;
        } else {
            self.phase_before_pause = Some(self.phase);
            self.paused = true;
            self.phase = DrillPhase::Paused;
        }
        self.paused
    }

    /// Toggle the metronome click; returns the new muted state.
    pub fn toggle_mute(&mut self) -> bool {
        self.click_muted = !self.click_muted;
        self.click_muted
    }

    /// Return the current drill state for rendering.
    pub fn snapshot(&self) -> DrillSnapshot {
        DrillSnapshot {
            session_id: self.session_id.clone(),
            phase: self.phase,
            pattern: self.pattern.clone(),
            bpm: self.bpm,
            bpm_start: self.bpm_start,
            bpm_peak: self.bpm_peak,
            level: self.level,
            current_bar: self.current_bar,
            cycle_index: self.cycle_index,
            last_bar_result: self.last_bar_result.clone(),
            recent_deltas_ms: self.recent_deltas.iter().copied().collect(),
            bar_results: self.bar_results.clone(),
            streak_good_bars: self.streak_good_bars,
            last_progression: self.last_progression.clone(),
            total_hits: self.total_hits,
            paused: self.paused,
            click_muted: self.click_muted,
        }
    }

    /// Build the session summary, pad stats and bar results for this drill.
    ///
    /// This method is pure with respect to persistence (no DB access). Use
    /// [`DrillEngine::finalize_with_ended_at`] to supply an explicit end
    /// timestamp.
    pub fn finalize(
        &mut self,
    ) -> (SessionSummary, Vec<PadStats>, Vec<DrillBarResult>) {
        self.finalize_with_ended_at(None)
    }

    /// Build the session summary using an optional explicit *ended_at* string.
    pub fn finalize_with_ended_at(
        &mut self,
        ended_at: Option<&str>,
    ) -> (SessionSummary, Vec<PadStats>, Vec<DrillBarResult>) {
        let wall_elapsed = self.started_instant.elapsed().as_secs_f64().max(0.0);
        let scheduled = match (self.session_start_ns, self.last_end_ns) {
            (Some(start), Some(end)) => (end.saturating_sub(start) as f64) / 1_000_000_000.0,
            _ => 0.0,
        }
        .max(0.0);
        let duration = wall_elapsed.max(scheduled);

        let metrics = compute_dynamic_metrics(&self.hits, None, None, None);
        let pad_stats_map = compute_pad_stats(&self.hits, 8).unwrap_or_default();
        let pad_stats: Vec<PadStats> = pad_stats_map.into_values().collect();

        let jitters: Vec<f64> = self.bar_results.iter().map(|bar| bar.jitter_ms).collect();
        let mean_jitter = if jitters.is_empty() {
            None
        } else {
            Some(jitters.iter().sum::<f64>() / jitters.len() as f64)
        };

        let bar_ratios: Vec<f64> = self
            .bar_results
            .iter()
            .filter_map(|bar| bar.hand_balance_ratio)
            .collect();
        let hand_balance = if bar_ratios.is_empty() {
            metrics.hand_balance_ratio
        } else {
            Some(bar_ratios.iter().sum::<f64>() / bar_ratios.len() as f64)
        };

        let drill_bars = self.bar_results.clone();

        let chart_id = self
            .config
            .chart_id
            .as_deref()
            .filter(|value| !value.is_empty())
            .map(|value| value.to_string())
            .or_else(|| {
                self.config
                    .chart
                    .as_ref()
                    .map(|chart| chart.id.clone())
                    .filter(|value| !value.is_empty())
            });

        let summary = SessionSummary {
            session_id: self.session_id.clone(),
            mode: "drill".to_string(),
            profile: self.profile.name.clone(),
            started_at: self.started_at.clone(),
            ended_at: ended_at
                .map(|value| value.to_string())
                .unwrap_or_else(now_iso_utc),
            duration_s: duration,
            total_hits: self.total_hits,
            bpm_start: Some(self.bpm_start),
            bpm_peak: Some(self.bpm_peak),
            mean_jitter_ms: mean_jitter,
            ghost_ratio: Some(metrics.ghost_ratio),
            hand_balance,
            fatigue_onset_s: None,
            notes: self.notes.clone(),
            chart_id,
            next_step: self.next_step.clone(),
            audio_path: None,
        };

        if self.phase != DrillPhase::Paused {
            self.phase = DrillPhase::Finished;
        }

        (summary, pad_stats, drill_bars)
    }
}

// ---------------------------------------------------------------------------
// Timestamp / id helpers (std-only)
// ---------------------------------------------------------------------------

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn default_session_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let nanos = now.as_nanos() as u64;
    let seq = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let seed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((std::process::id() as u64) << 32)
        ^ seq;
    let first = mix64(seed);
    let second = mix64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    format!("{first:016x}{second:016x}")
}

fn now_iso_utc() -> String {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    iso_from_unix(duration.as_secs() as i64, duration.subsec_micros())
}

fn iso_from_unix(seconds: i64, micros: u32) -> String {
    let days = seconds.div_euclid(86_400);
    let seconds_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = seconds_of_day / 3600;
    let minute = (seconds_of_day % 3600) / 60;
    let second = seconds_of_day % 60;
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{micros:06}+00:00"
    )
}

/// Convert days since 1970-01-01 into a proleptic Gregorian calendar date.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::model::ChartEvent;
    use crate::engine::generator::{generate_pattern, NOTE_SNARE};
    use crate::models::{ChokeEvent, PedalEvent, TIMING_MISS};
    use crate::profiles::load_builtin_profile;
    use std::collections::{BTreeSet, HashSet};

    fn profile() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn hit_at_slot(slot: &GridSlot, offset_ms: f64) -> HitEvent {
        let timestamp_ns =
            slot.expected_ns + (offset_ms * 1_000_000.0).round_ties_even() as i64;
        HitEvent {
            timestamp_ns,
            session_time_s: timestamp_ns as f64 / 1_000_000_000.0,
            note: slot.step.midi_note,
            velocity: slot.step.cue_velocity,
            pad: slot.step.target_pad.clone(),
            group: slot.step.target_group.clone(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }
    }

    fn hits_for_slots(slots: &[GridSlot]) -> Vec<HitEvent> {
        slots.iter().map(|slot| hit_at_slot(slot, 0.0)).collect()
    }

    fn make_hit_at(timestamp_ns: i64, group: &str, pad: &str, velocity: i32) -> HitEvent {
        HitEvent {
            timestamp_ns,
            session_time_s: timestamp_ns as f64 / 1_000_000_000.0,
            note: NOTE_SNARE,
            velocity,
            pad: pad.to_string(),
            group: group.to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }
    }

    fn make_engine(config: DrillConfig) -> DrillEngine {
        DrillEngine::new(profile(), config).unwrap()
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected} +- {tolerance}, got {actual}"
        );
    }

    fn sample_chart(bars: i32, id: &str) -> Chart {
        let mut events = Vec::new();
        for bar in 0..bars {
            for beat in 0..4 {
                events.push(ChartEvent {
                    bar,
                    beat_offset: beat as f64,
                    target_group: "snare".to_string(),
                    target_pad: "snare_head".to_string(),
                    sticking: if beat % 2 == 0 { "R" } else { "L" }.to_string(),
                    accent: beat % 2 == 0,
                    ghost: false,
                    midi_note: NOTE_SNARE,
                    velocity: None,
                    duration_beats: 0.25,
                });
            }
        }
        Chart {
            name: "Sample Chart".to_string(),
            description: "desc".to_string(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars,
            subdivisions_per_beat: 4,
            events,
            tempo_bpm: Some(100.0),
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: id.to_string(),
        }
    }

    #[test]
    fn iso_timestamp_helpers_are_utc() {
        assert_eq!(
            iso_from_unix(0, 0),
            "1970-01-01T00:00:00.000000+00:00"
        );
        assert_eq!(
            iso_from_unix(1_700_000_000, 123_456),
            "2023-11-14T22:13:20.123456+00:00"
        );
        let now = now_iso_utc();
        assert!(now.ends_with("+00:00"), "{now}");
        assert!(now.contains('T'), "{now}");
    }

    #[test]
    fn default_session_ids_are_unique_hex() {
        let first = default_session_id();
        let second = default_session_id();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|ch| ch.is_ascii_hexdigit()));
        assert_ne!(first, second);
        let engine = make_engine(DrillConfig::default());
        assert_eq!(engine.session_id.len(), 32);
    }

    #[test]
    fn drill_config_defaults_match_python() {
        let config = DrillConfig::default();
        assert_eq!(config.pattern_name, "paradiddle");
        assert_eq!(config.bpm, 100.0);
        assert_eq!(config.min_bpm, 40.0);
        assert_eq!(config.max_bpm, 240.0);
        assert_eq!(config.bars, 4);
        assert_eq!(config.level, 1);
        assert_eq!(config.max_level, 5);
        assert!(config.adaptive);
        assert!(!config.play_along);
        assert_eq!(config.bpm_step, 5.0);
        assert_eq!(config.promote_bars, 4);
        assert_eq!(config.promote_accuracy_pct, 90.0);
        assert_eq!(config.promote_max_abs_offset_ms, 15.0);
        assert_eq!(config.promote_max_jitter_ms, 18.0);
        assert_eq!(config.demote_bars, 2);
        assert_eq!(config.demote_accuracy_pct, 65.0);
        assert!(!config.record_raw);
        assert_eq!(config.seed, None);
        assert_eq!(config.click, ClickPattern::default());
        assert!(config.chart.is_none());
        assert_eq!(config.chart_id, None);
        assert_eq!(config.section_start_bar, None);
        assert_eq!(config.section_end_bar, None);
    }

    #[test]
    fn full_call_response_lifecycle() {
        let bar_ns = 2_400_000_000i64; // 4 beats at 100 BPM
        let start_ns = 5_000_000_000i64;
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 4,
            level: 1,
            adaptive: false,
            seed: Some(5),
            ..DrillConfig::default()
        });

        let slots = engine.start_cycle(start_ns, true).unwrap();
        assert_eq!(engine.phase, DrillPhase::CountIn);
        assert_eq!(engine.bar_ns(None), bar_ns);
        assert_eq!(slots.len(), engine.pattern.steps.len());
        assert_eq!(engine.call_slots.len(), slots.len());
        assert_eq!(engine.call_slots(), engine.call_slots.as_slice());
        assert_eq!(engine.response_slots(), slots.as_slice());
        // One count-in bar + four call bars before the response downbeat.
        assert_eq!(slots[0].expected_ns, start_ns + 5 * bar_ns);

        assert_eq!(
            engine.advance_phase(start_ns + bar_ns / 2),
            DrillPhase::CountIn
        );
        assert_eq!(
            engine.advance_phase(start_ns + bar_ns + 10),
            DrillPhase::Call
        );
        assert_eq!(
            engine.advance_phase(slots[0].expected_ns - 1),
            DrillPhase::Call
        );
        assert_eq!(
            engine.advance_phase(slots[0].expected_ns + 1),
            DrillPhase::Response
        );
        assert_eq!(
            engine.advance_phase(slots[0].expected_ns + 4 * bar_ns + 1),
            DrillPhase::Evaluate
        );

        let (bars, progression) = engine.evaluate_response(Some(&hits_for_slots(&slots)));
        assert!(progression.is_none());
        assert_eq!(
            bars.iter().map(|bar| bar.bar_index).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        for bar in &bars {
            assert_eq!(bar.expected_count, 16);
            assert_eq!(bar.matched_count, 16);
            assert_eq!(bar.tight_count, 16);
            assert_eq!(bar.accuracy_pct, 100.0);
            assert_eq!(bar.miss_count, 0);
            assert_eq!(bar.extra_count, 0);
        }
        assert_eq!(engine.bar_results.len(), 4);
        assert_eq!(engine.snapshot().phase, DrillPhase::Evaluate);
        assert_eq!(engine.current_bar, 3);
        assert_eq!(engine.cycle_index, 1);
    }

    #[test]
    fn bar_boundary_early_hits_stay_in_their_bar() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 4,
            level: 1,
            adaptive: false,
            seed: Some(11),
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, true).unwrap();
        assert_eq!(slots.len(), 64);

        let mut hits = Vec::new();
        let mut seen_bars: HashSet<i32> = HashSet::new();
        for slot in &slots {
            let mut offset_ms = -10.0;
            if slot.bar_index > 0 && !seen_bars.contains(&slot.bar_index) {
                offset_ms = -60.0;
            }
            seen_bars.insert(slot.bar_index);
            hits.push(hit_at_slot(slot, offset_ms));
        }

        let (bars, _) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 4);
        for bar in &bars {
            assert!((0..4).contains(&bar.bar_index));
            assert_eq!(bar.expected_count, 16);
            assert_eq!(bar.matched_count, 16);
            assert_eq!(bar.miss_count, 0);
            assert_eq!(bar.extra_count, 0);
        }
        assert_eq!(bars[0].tight_count, 16);
        assert_eq!(bars[0].accuracy_pct, 100.0);
        for bar in &bars[1..] {
            assert_eq!(bar.tight_count, 15);
            assert_eq!(bar.good_count, 0);
            assert_close(bar.accuracy_pct, 93.75, 1e-9);
        }
    }

    #[test]
    fn adaptive_bpm_promotion_and_level_up() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 4,
            level: 1,
            max_level: 5,
            adaptive: true,
            bpm_step: 5.0,
            promote_bars: 4,
            ..DrillConfig::default()
        });

        let slots = engine.start_cycle(0, true).unwrap();
        let hits = hits_for_slots(&slots);
        let (bars, event) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 4);
        let event = event.expect("expected promotion event");
        assert_eq!(event.kind, "bpm_up");
        assert_eq!(event.old_bpm, 100.0);
        assert_eq!(event.new_bpm, 105.0);
        assert_eq!(event.old_level, 1);
        assert_eq!(event.new_level, 1);
        assert_eq!(event.message, "Tempo up to 105 BPM (+5)");
        assert_eq!(engine.bpm, 105.0);
        assert_eq!(engine.bpm_peak, 105.0);
        assert_eq!(engine.level, 1);
        assert_eq!(engine.streak_good_bars, 0);
        assert!(bars.iter().all(|bar| (bar.bpm - 100.0).abs() < 1e-9));

        let slots = engine.start_cycle(100_000_000_000, true).unwrap();
        let hits = hits_for_slots(&slots);
        let (bars, event) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 4);
        let event = event.expect("expected level up event");
        assert_eq!(event.kind, "level_up");
        assert_eq!(event.old_bpm, 105.0);
        assert_eq!(event.new_bpm, 110.0);
        assert_eq!(event.old_level, 1);
        assert_eq!(event.new_level, 2);
        assert_eq!(event.message, "Level 2 at 110 BPM (+5 BPM)");
        assert_eq!(engine.bpm, 110.0);
        assert_eq!(engine.bpm_peak, 110.0);
        assert_eq!(engine.level, 2);
        assert_eq!(engine.pattern.level, 2);
        assert_eq!(
            engine.last_progression.as_ref().unwrap().kind,
            "level_up"
        );
    }

    #[test]
    fn adaptive_demotion_on_poor_accuracy() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 2,
            adaptive: true,
            bpm_step: 5.0,
            demote_bars: 2,
            demote_accuracy_pct: 65.0,
            ..DrillConfig::default()
        });
        engine.start_cycle(0, true).unwrap();

        let no_hits: Vec<HitEvent> = Vec::new();
        let (bars, event) = engine.evaluate_response(Some(&no_hits));
        assert_eq!(bars.len(), 2);
        assert!(bars.iter().all(|bar| bar.accuracy_pct == 0.0));
        let event = event.expect("expected demotion");
        assert_eq!(event.kind, "bpm_down");
        assert_eq!(event.old_bpm, 100.0);
        assert_eq!(event.new_bpm, 95.0);
        assert_eq!(event.message, "Tempo down to 95 BPM (-5)");
        assert_eq!(engine.bpm, 95.0);
        assert_eq!(engine.bpm_peak, 100.0);
        assert_eq!(engine.level, 1);
    }

    #[test]
    fn adaptive_progression_climbs_to_caps_and_demotes_to_floor() {
        let mut climbing = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 40.0,
            min_bpm: 40.0,
            max_bpm: 60.0,
            bars: 1,
            level: 1,
            max_level: 3,
            adaptive: true,
            promote_bars: 1,
            bpm_step: 5.0,
            seed: Some(3),
            ..DrillConfig::default()
        });
        let mut cursor = 0i64;
        for _ in 0..14 {
            let slots = climbing.start_cycle(cursor, true).unwrap();
            let hits = hits_for_slots(&slots);
            climbing.evaluate_response(Some(&hits));
            cursor = climbing.response_end_ns.unwrap();
        }
        assert_eq!(climbing.bpm, 60.0);
        assert_eq!(climbing.bpm_peak, 60.0);
        assert_eq!(climbing.level, 3);
        assert!(climbing
            .bar_results
            .iter()
            .all(|bar| (40.0..=60.0).contains(&bar.bpm)));
        assert!(climbing
            .bar_results
            .iter()
            .all(|bar| (1..=3).contains(&bar.level)));
        assert_eq!(climbing.pattern.level, 3);

        let mut descending = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 60.0,
            min_bpm: 40.0,
            max_bpm: 80.0,
            bars: 1,
            adaptive: true,
            promote_bars: 99,
            demote_bars: 1,
            bpm_step: 5.0,
            seed: Some(5),
            ..DrillConfig::default()
        });
        let mut cursor = 0i64;
        let mut new_bpms = Vec::new();
        let empty: Vec<HitEvent> = Vec::new();
        for _ in 0..8 {
            descending.start_cycle(cursor, true).unwrap();
            cursor = descending.response_end_ns.unwrap();
            descending.advance_phase(cursor);
            let (_, progression) = descending.evaluate_response(Some(&empty));
            if let Some(event) = progression {
                new_bpms.push(event.new_bpm);
            }
        }
        assert_eq!(descending.bpm, 40.0);
        assert_eq!(new_bpms, vec![55.0, 50.0, 45.0, 40.0]);
        assert!(new_bpms.iter().all(|value| *value >= 40.0));
    }

    #[test]
    fn alternating_good_and_bad_bars_never_promote_early() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            min_bpm: 40.0,
            max_bpm: 240.0,
            bars: 1,
            adaptive: true,
            promote_bars: 2,
            demote_bars: 5,
            seed: Some(6),
            ..DrillConfig::default()
        });
        let good = DrillBarResult {
            bar_index: 0,
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            level: 1,
            expected_count: 16,
            matched_count: 16,
            tight_count: 16,
            good_count: 0,
            miss_count: 0,
            extra_count: 0,
            accuracy_pct: 100.0,
            mean_offset_ms: 0.0,
            jitter_ms: 0.0,
            rmse_ms: 0.0,
            hand_balance_ratio: None,
            left_offset_ms: None,
            right_offset_ms: None,
        };
        let bad = DrillBarResult {
            accuracy_pct: 0.0,
            matched_count: 0,
            tight_count: 0,
            good_count: 0,
            miss_count: 16,
            ..good.clone()
        };

        assert!(engine.record_streak(&good).is_none());
        assert_eq!(engine.streak_good_bars, 1);
        assert!(engine.record_streak(&bad).is_none());
        assert_eq!(engine.streak_good_bars, 0);
        assert!(engine.record_streak(&good).is_none());
        assert_eq!(engine.streak_good_bars, 1);
        assert_eq!(engine.bpm, 100.0);
        assert_eq!(engine.level, 1);
        let promoted = engine.record_streak(&good).expect("second good bar");
        assert_eq!(promoted.new_bpm, 105.0);
        assert_eq!(engine.bpm, 105.0);
    }

    #[test]
    fn non_adaptive_mode_holds_steady() {
        let mut engine = make_engine(DrillConfig {
            bpm: 112.0,
            bars: 4,
            adaptive: false,
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, true).unwrap();
        let hits = hits_for_slots(&slots);
        let (bars, event) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 4);
        assert!(event.is_none());
        assert_eq!(engine.bpm, 112.0);
        assert_eq!(engine.level, 1);
        assert!(engine.last_progression.is_none());
        let snapshot = engine.snapshot();
        assert_eq!(snapshot.bpm, 112.0);
        assert!(snapshot.last_progression.is_none());
    }

    #[test]
    fn interactive_controls_pause_mute_and_bpm_clamp() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            min_bpm: 90.0,
            max_bpm: 110.0,
            ..DrillConfig::default()
        });
        assert_eq!(engine.adjust_bpm(5.0), 105.0);
        assert_eq!(engine.snapshot().bpm_peak, 105.0);
        assert_eq!(engine.adjust_bpm(50.0), 110.0);
        assert_eq!(engine.adjust_bpm(-100.0), 90.0);
        assert_eq!(engine.snapshot().bpm_peak, 110.0);

        engine.start_cycle(0, true).unwrap();
        assert!(engine.toggle_pause());
        let snapshot = engine.snapshot();
        assert!(snapshot.paused);
        assert_eq!(snapshot.phase, DrillPhase::Paused);
        assert_eq!(engine.advance_phase(1_000_000_000_000), DrillPhase::Paused);

        assert!(!engine.toggle_pause());
        assert!(!engine.snapshot().paused);
        assert_eq!(engine.snapshot().phase, DrillPhase::CountIn);

        // Pausing mid-call resumes back into CALL.
        let call_start = engine.call_start_ns.unwrap();
        assert_eq!(engine.advance_phase(call_start), DrillPhase::Call);
        assert!(engine.toggle_pause());
        assert_eq!(engine.advance_phase(call_start + 10_000_000_000), DrillPhase::Paused);
        assert!(!engine.toggle_pause());
        assert_eq!(engine.phase, DrillPhase::Call);

        assert!(engine.toggle_mute());
        assert!(engine.snapshot().click_muted);
        assert!(!engine.toggle_mute());
        assert!(!engine.snapshot().click_muted);
    }

    #[test]
    fn play_along_skips_silent_call() {
        let mut engine = make_engine(DrillConfig {
            bpm: 120.0,
            bars: 2,
            play_along: true,
            adaptive: false,
            ..DrillConfig::default()
        });
        let bar_ns = 2_000_000_000i64;

        let slots = engine.start_cycle(0, true).unwrap();
        assert_eq!(engine.phase, DrillPhase::CountIn);
        assert!(engine.call_slots.is_empty());
        assert_eq!(slots[0].expected_ns, bar_ns);
        assert_eq!(engine.advance_phase(bar_ns), DrillPhase::Response);

        // No count-in: response (with click) starts immediately.
        let start_ns = 10_000_000_000i64;
        let slots = engine.start_cycle(start_ns, false).unwrap();
        assert_eq!(engine.phase, DrillPhase::Response);
        assert_eq!(slots[0].expected_ns, start_ns);

        let hits = hits_for_slots(&slots);
        let (bars, event) = engine.evaluate_response(Some(&hits));
        assert!(event.is_none());
        assert_eq!(bars.len(), 2);
        assert!(bars.iter().all(|bar| bar.accuracy_pct == 100.0));
    }

    #[test]
    fn polyrhythm_5_4_scoring() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "polyrhythm_5_4".to_string(),
            bpm: 90.0,
            bars: 1,
            adaptive: false,
            seed: Some(3),
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, true).unwrap();
        assert_eq!(slots.len(), 9); // 5 ride pulses + 2 kicks + 2 snares
        let hits = hits_for_slots(&slots);
        let (bars, _) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 1);
        let bar = &bars[0];
        assert_eq!(bar.expected_count, 9);
        assert_eq!(bar.matched_count, 9);
        assert_eq!(bar.tight_count, 9);
        assert_eq!(bar.accuracy_pct, 100.0);
        assert_eq!(bar.extra_count, 0);
    }

    #[test]
    fn live_preview_recent_deltas_and_nearest_slot() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 4,
            adaptive: false,
            seed: Some(7),
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, true).unwrap();
        let target = hit_at_slot(&slots[0], 5.0);
        let preview = engine.ingest(MidiEvent::Hit(target.clone())).unwrap();
        assert_close(preview.delta_ms.unwrap(), 5.0, 1e-6);
        assert_eq!(preview.classification, TIMING_TIGHT);
        assert_eq!(preview.slot.as_ref().unwrap().slot_index, 0);
        assert_eq!(preview.hit.as_ref().unwrap(), &target);

        let snapshot = engine.snapshot();
        assert_eq!(snapshot.total_hits, 1);
        assert_eq!(snapshot.recent_deltas_ms.len(), 1);
        assert_close(snapshot.recent_deltas_ms[0], 5.0, 1e-6);

        // 20 ms later => good.
        let good_hit = hit_at_slot(&slots[1], 20.0);
        let preview = engine.ingest(MidiEvent::Hit(good_hit)).unwrap();
        assert_eq!(preview.classification, TIMING_GOOD);
        assert_close(preview.delta_ms.unwrap(), 20.0, 1e-6);

        // 40 ms later => loose.
        let loose_hit = hit_at_slot(&slots[2], 40.0);
        let preview = engine.preview(&loose_hit);
        assert_eq!(preview.classification, TIMING_LOOSE);

        // Outside the preview radius => extra with no delta.
        let far_ns = slots.last().unwrap().expected_ns + 200_000_000;
        let far_hit = make_hit_at(far_ns, "snare", "snare_head", 80);
        let preview = engine.preview(&far_hit);
        assert_eq!(preview.classification, TIMING_EXTRA);
        assert!(preview.slot.is_none());
        assert!(preview.delta_ms.is_none());

        // Snare hits prefer snare slots even when a kick slot is closer.
        let pattern = generate_pattern("single_stroke", 1, 3, Some(1)).unwrap();
        let mut kick_engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            level: 3,
            adaptive: false,
            ..DrillConfig::default()
        });
        let kick_slots = kick_engine.start_cycle(0, false).unwrap();
        assert_eq!(kick_slots[0].step.target_group, pattern.steps[0].target_group);
        let snare_slot = kick_slots
            .iter()
            .find(|slot| slot.step.target_group == "snare")
            .unwrap();
        let snare_hit = make_hit_at(snare_slot.expected_ns + 10_000_000, "snare", "snare_head", 80);
        let (nearest, delta) = kick_engine.nearest_slot(&snare_hit).unwrap();
        assert_eq!(nearest.step.target_group, "snare");
        assert_close(delta, 10.0, 1e-6);
        // Unknown group falls back to the full grid.
        let unknown_hit = make_hit_at(snare_slot.expected_ns, "tom1", "tom1_head", 80);
        let (nearest, _) = kick_engine.nearest_slot(&unknown_hit).unwrap();
        assert_eq!(nearest.expected_ns, snare_slot.expected_ns);

        // No response grid yet -> nearest_slot is None and preview is extra.
        let fresh = make_engine(DrillConfig::default());
        assert!(fresh.nearest_slot(&far_hit).is_none());
        assert_eq!(fresh.preview(&far_hit).classification, TIMING_EXTRA);
    }

    #[test]
    fn ingest_buffers_boundary_hits_and_records_raw_events() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            record_raw: true,
            ..DrillConfig::default()
        });
        engine.start_cycle(0, false).unwrap();
        let start = engine.response_start_ns.unwrap();
        let end = engine.response_end_ns.unwrap();

        // A hit just before response start (within grace) is buffered.
        let early = make_hit_at(start - 1_000_000, "snare", "snare_head", 90);
        assert!(engine.ingest(MidiEvent::Hit(early)).is_some());
        // A hit far outside the response window is counted but not buffered.
        let stray = make_hit_at(end + BOUNDARY_GRACE_NS + 1, "snare", "snare_head", 90);
        engine.ingest(MidiEvent::Hit(stray));
        assert_eq!(engine.total_hits, 2);
        assert_eq!(engine.cycle_hits().len(), 1);

        let pedal = PedalEvent {
            timestamp_ns: 123,
            session_time_s: 0.000000123,
            control: 4,
            value: 100,
        };
        assert!(engine.ingest(MidiEvent::Pedal(pedal)).is_none());
        let choke = ChokeEvent {
            timestamp_ns: 456,
            session_time_s: 0.000000456,
            note: 49,
            pad: "crash1_bow".to_string(),
            pressure: 80,
        };
        assert!(engine.ingest(MidiEvent::Choke(choke)).is_none());
        assert_eq!(engine.raw_events.len(), 4);
        assert_eq!(engine.total_hits, 2);

        let mut plain = engine_from_config_no_raw();
        plain.start_cycle(0, false).unwrap();
        plain.ingest(MidiEvent::Hit(make_hit_at(start, "snare", "snare_head", 90)));
        plain.ingest(MidiEvent::Pedal(PedalEvent {
            timestamp_ns: 1,
            session_time_s: 0.0,
            control: 4,
            value: 10,
        }));
        assert!(plain.raw_events.is_empty());
    }

    fn engine_from_config_no_raw() -> DrillEngine {
        make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            record_raw: false,
            ..DrillConfig::default()
        })
    }

    #[test]
    fn paused_ingest_counts_hits_but_returns_no_preview() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, false).unwrap();
        engine.toggle_pause();
        let hit = hit_at_slot(&slots[0], 5.0);
        assert!(engine.ingest(MidiEvent::Hit(hit)).is_none());
        assert_eq!(engine.total_hits, 1);
        assert_eq!(engine.snapshot().recent_deltas_ms.len(), 0);
        assert_eq!(engine.cycle_hits().len(), 1);
    }

    #[test]
    fn scoring_missing_extra_hits_and_drill_records() {
        let mut engine = DrillEngine::with_session(
            profile(),
            DrillConfig {
                pattern_name: "single_stroke".to_string(),
                bpm: 120.0,
                bars: 1,
                adaptive: false,
                seed: Some(13),
                ..DrillConfig::default()
            },
            Some("scoring-session".to_string()),
            "",
            "",
        )
        .unwrap();
        let slots = engine.start_cycle(0, true).unwrap();
        for (index, slot) in slots.iter().enumerate() {
            if index % 2 == 0 {
                engine.ingest(MidiEvent::Hit(hit_at_slot(slot, 8.0)));
            }
        }
        let response_start = engine.response_start_ns.unwrap();
        engine.ingest(MidiEvent::Hit(make_hit_at(
            response_start + 50_000_000,
            "tom1",
            "tom1_head",
            60,
        )));
        engine.ingest(MidiEvent::Hit(make_hit_at(
            response_start + 900_000_000,
            "tom1",
            "tom1_head",
            60,
        )));
        engine.advance_phase(engine.response_end_ns.unwrap());
        let (results, _) = engine.evaluate_response(None);

        assert_eq!(results.len(), 1);
        let bar = &results[0];
        assert_eq!(bar.expected_count, slots.len());
        assert_eq!(bar.matched_count + bar.miss_count, bar.expected_count);
        assert!(bar.tight_count + bar.good_count <= bar.matched_count);
        assert!(bar.extra_count >= 2);
        let expected_accuracy =
            100.0 * (bar.tight_count + bar.good_count) as f64 / bar.expected_count as f64;
        assert_close(bar.accuracy_pct, expected_accuracy, 1e-9);

        assert_eq!(engine.drill_hits.len(), slots.len());
        let record = &engine.drill_hits[0];
        assert_eq!(record.session_id, "scoring-session");
        assert_eq!(record.bar_index, 0);
        assert_eq!(record.slot_index, 0);
        assert_eq!(record.pattern_name, "single_stroke");
        assert_eq!(record.expected_offset_beats, Some(0.0));
        assert_eq!(record.classification, TIMING_TIGHT);
        assert_eq!(record.velocity, Some(slots[0].step.cue_velocity));
        let missed = &engine.drill_hits[1];
        assert_eq!(missed.classification, TIMING_MISS);
        assert!(missed.pad.is_none());
        assert!(missed.velocity.is_none());
        assert!(missed.expected_sticking == "L");
        let offsets: BTreeSet<i64> = engine
            .drill_hits
            .iter()
            .map(|row| (row.expected_offset_beats.unwrap() * 4.0).round() as i64)
            .collect();
        assert_eq!(offsets, (0..16).collect());
    }

    #[test]
    fn evaluate_without_response_grid_is_empty() {
        let mut engine = make_engine(DrillConfig::default());
        let (bars, progression) = engine.evaluate_response(None);
        assert!(bars.is_empty());
        assert!(progression.is_none());
        // Snapshot before start_cycle.
        let snapshot = engine.snapshot();
        assert_eq!(snapshot.phase, DrillPhase::Idle);
        assert_eq!(snapshot.cycle_index, 0);
        assert_eq!(snapshot.bpm, 100.0);
        assert!(!snapshot.paused);
        assert!(!snapshot.click_muted);
        assert_eq!(engine.advance_phase(10_000), DrillPhase::Idle);
    }

    #[test]
    fn chart_compile_records_metadata_and_section_slicing() {
        let chart = sample_chart(3, "stored-chart");
        let compiled = compile_chart(&chart, 1, None).unwrap();
        let expected = slice_pattern(&compiled, 2, Some(2), None).unwrap();

        let mut engine = DrillEngine::with_session(
            profile(),
            DrillConfig {
                chart: Some(chart.clone()),
                chart_id: Some("saved-chart".to_string()),
                bpm: 100.0,
                bars: 4,
                adaptive: false,
                play_along: true,
                section_start_bar: Some(2),
                section_end_bar: Some(2),
                seed: Some(1),
                ..DrillConfig::default()
            },
            Some("chart-session".to_string()),
            "handoff note",
            "start slow",
        )
        .unwrap();
        assert_eq!(engine.pattern.name, "Sample Chart");
        assert_eq!(engine.pattern.bars, 1);
        assert_eq!(engine.pattern.steps, expected.steps);
        assert!(engine
            .pattern
            .steps
            .iter()
            .all(|step| step.bar_offset_beats < 4.0));

        let slots = engine.start_cycle(1_000_000_000, false).unwrap();
        assert_eq!(slots.len(), 4);
        for hit in hits_for_slots(&slots) {
            engine.ingest(MidiEvent::Hit(hit));
        }
        let (bars, _) = engine.evaluate_response(None);
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].expected_count, 4);
        assert_eq!(bars[0].tight_count, 4);
        assert_eq!(engine.drill_hits.len(), 4);
        let offsets: BTreeSet<i64> = engine
            .drill_hits
            .iter()
            .map(|row| {
                assert!(row.expected_offset_beats.is_some());
                (row.expected_offset_beats.unwrap() * 4.0).round() as i64
            })
            .collect();
        assert_eq!(offsets, [0, 4, 8, 12].into_iter().collect());
        assert_eq!(engine.drill_hits[0].expected_offset_beats, Some(0.0));
        assert_eq!(engine.drill_hits[0].pattern_name, "Sample Chart");

        let (summary, pad_stats, drill_bars) = engine.finalize();
        assert_eq!(summary.chart_id.as_deref(), Some("saved-chart"));
        assert_eq!(summary.notes, "handoff note");
        assert_eq!(summary.next_step, "start slow");
        assert_eq!(drill_bars.len(), 1);
        assert!(!pad_stats.is_empty());
        assert_eq!(engine.phase, DrillPhase::Finished);
        // Re-evaluating after chart cycle keeps offsets relative to the slice.
        assert!(engine
            .drill_hits
            .iter()
            .all(|row| row.expected_offset_beats.unwrap() < 4.0));
    }

    #[test]
    fn chart_id_fallback_and_empty_chart_behavior() {
        let chart = sample_chart(1, "stored-id");
        let mut engine = make_engine(DrillConfig {
            chart: Some(chart),
            bpm: 100.0,
            adaptive: false,
            play_along: true,
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, false).unwrap();
        let hits = hits_for_slots(&slots);
        engine.evaluate_response(Some(&hits));
        let (summary, _, _) = engine.finalize();
        assert_eq!(summary.chart_id.as_deref(), Some("stored-id"));

        let fresh_chart = sample_chart(1, "");
        let mut fresh = make_engine(DrillConfig {
            chart: Some(fresh_chart),
            bpm: 100.0,
            adaptive: false,
            play_along: true,
            ..DrillConfig::default()
        });
        let slots = fresh.start_cycle(0, false).unwrap();
        let hits = hits_for_slots(&slots);
        fresh.evaluate_response(Some(&hits));
        let (summary, _, drill_bars) = fresh.finalize();
        assert_eq!(summary.chart_id, None);
        assert_eq!(summary.next_step, "");
        assert_eq!(drill_bars.len(), 1);

        // Empty chart yields no bars even though pattern metadata is kept.
        let empty_chart = sample_chart(1, "");
        let mut empty_chart = empty_chart;
        empty_chart.events.clear();
        let mut empty = make_engine(DrillConfig {
            chart: Some(empty_chart),
            adaptive: false,
            play_along: true,
            ..DrillConfig::default()
        });
        let slots = empty.start_cycle(0, true).unwrap();
        assert!(slots.is_empty());
        let (bars, _) = empty.evaluate_response(Some(&[]));
        assert!(bars.is_empty());
        assert_eq!(empty.pattern.name, "Sample Chart");
        assert!(empty.pattern.steps.is_empty());
    }

    #[test]
    fn section_slicing_for_builtin_patterns_and_errors() {
        let mut builtin = make_engine(DrillConfig {
            pattern_name: "paradiddle".to_string(),
            bars: 2,
            adaptive: false,
            play_along: true,
            section_start_bar: Some(2),
            section_end_bar: Some(2),
            ..DrillConfig::default()
        });
        assert_eq!(builtin.pattern.bars, 1);
        assert_eq!(builtin.pattern.steps.len(), 16);
        assert!(builtin
            .pattern
            .steps
            .iter()
            .all(|step| step.bar_offset_beats < 4.0));
        let slots = builtin.start_cycle(0, false).unwrap();
        assert_eq!(slots.len(), 16);

        let start_only = make_engine(DrillConfig {
            pattern_name: "paradiddle".to_string(),
            bars: 2,
            adaptive: false,
            section_start_bar: Some(2),
            ..DrillConfig::default()
        });
        assert_eq!(start_only.pattern.bars, 1);

        let end_only = make_engine(DrillConfig {
            pattern_name: "paradiddle".to_string(),
            bars: 2,
            adaptive: false,
            section_end_bar: Some(1),
            ..DrillConfig::default()
        });
        assert_eq!(end_only.pattern.bars, 1);

        let chart = sample_chart(2, "");
        let err = DrillEngine::new(
            profile(),
            DrillConfig {
                chart: Some(chart),
                section_start_bar: Some(3),
                ..DrillConfig::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("start_bar"), "{err}");

        let err = DrillEngine::new(
            profile(),
            DrillConfig {
                pattern_name: "nope".to_string(),
                ..DrillConfig::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("unknown pattern"), "{err}");
    }

    #[test]
    fn shift_schedule_moves_grid_and_buffered_hits() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            seed: Some(2),
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, false).unwrap();
        let original_call_start = engine.call_start_ns.unwrap();
        let original_response_start = engine.response_start_ns.unwrap();
        let original_response_end = engine.response_end_ns.unwrap();
        let original_slot_ns = slots[0].expected_ns;

        // Buffer perfect hits before the pause shift.
        let hits = hits_for_slots(&slots);
        for hit in &hits {
            engine.ingest(MidiEvent::Hit(hit.clone()));
        }
        let delta = 5_000_000_000i64;
        engine.shift_schedule(delta);

        assert_eq!(engine.call_start_ns, Some(original_call_start + delta));
        assert_eq!(
            engine.response_start_ns,
            Some(original_response_start + delta)
        );
        assert_eq!(engine.response_end_ns, Some(original_response_end + delta));
        assert_eq!(engine.last_end_ns, Some(original_response_end + delta));
        assert_eq!(engine.session_start_ns, Some(0));
        assert_eq!(engine.response_slots[0].expected_ns, original_slot_ns + delta);
        assert_eq!(engine.call_slots[0].expected_ns, delta);
        assert_eq!(engine.cycle_hits().len(), hits.len());
        assert_eq!(
            engine.cycle_hits()[0].timestamp_ns,
            hits[0].timestamp_ns + delta
        );

        engine.advance_phase(engine.response_end_ns.unwrap());
        let (bars, _) = engine.evaluate_response(None);
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].tight_count, 16);
        assert_eq!(bars[0].accuracy_pct, 100.0);

        // Zero shift is a no-op.
        let before = engine.response_slots[0].expected_ns;
        engine.shift_schedule(0);
        assert_eq!(engine.response_slots[0].expected_ns, before);
    }

    #[test]
    fn mid_cycle_bpm_change_does_not_mislabel_scored_bar() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, false).unwrap();
        engine.adjust_bpm(15.0);
        assert_eq!(engine.bpm, 115.0);
        let hits = hits_for_slots(&slots);
        let (bars, _) = engine.evaluate_response(Some(&hits));
        assert_eq!(bars.len(), 1);
        assert_close(bars[0].bpm, 100.0, 1e-9);
        assert_eq!(bars[0].level, 1);
    }

    #[test]
    fn finalize_builds_summary_pad_stats_and_bars() {
        let mut engine = DrillEngine::with_session(
            profile(),
            DrillConfig {
                pattern_name: "single_stroke".to_string(),
                bpm: 100.0,
                bars: 1,
                adaptive: false,
                record_raw: true,
                chart_id: Some("chart-x".to_string()),
                seed: Some(9),
                ..DrillConfig::default()
            },
            Some("sess-1".to_string()),
            "notes here",
            "next step here",
        )
        .unwrap();
        let slots = engine.start_cycle(1_000_000_000, false).unwrap();
        for slot in &slots {
            engine.ingest(MidiEvent::Hit(hit_at_slot(slot, 0.0)));
        }
        engine.ingest(MidiEvent::Pedal(PedalEvent {
            timestamp_ns: 2_000_000_000,
            session_time_s: 1.0,
            control: 4,
            value: 64,
        }));
        engine.advance_phase(engine.response_end_ns.unwrap());
        let (bars, _) = engine.evaluate_response(None);
        assert_eq!(bars.len(), 1);

        let ended_at = "2026-01-01T00:20:00+00:00";
        let (summary, pad_stats, drill_bars) =
            engine.finalize_with_ended_at(Some(ended_at));
        assert_eq!(summary.session_id, "sess-1");
        assert_eq!(summary.mode, "drill");
        assert_eq!(summary.profile, "roland_default");
        assert_eq!(summary.ended_at, ended_at);
        assert!(summary.started_at.ends_with("+00:00"));
        assert!(lexicographic_timestamp(&summary.started_at));
        assert_eq!(summary.total_hits, 16);
        assert_eq!(summary.bpm_start, Some(100.0));
        assert_eq!(summary.bpm_peak, Some(100.0));
        assert_eq!(summary.mean_jitter_ms, Some(0.0));
        assert_eq!(summary.ghost_ratio, Some(0.0));
        assert!(summary.hand_balance.is_some());
        assert_eq!(summary.fatigue_onset_s, None);
        assert_eq!(summary.notes, "notes here");
        assert_eq!(summary.chart_id.as_deref(), Some("chart-x"));
        assert_eq!(summary.next_step, "next step here");
        assert!(summary.duration_s > 0.0);
        let scheduled = (engine.response_end_ns.unwrap() - engine.session_start_ns.unwrap())
            as f64
            / 1_000_000_000.0;
        assert!(summary.duration_s >= scheduled - 1e-9);

        assert_eq!(pad_stats.len(), 1);
        assert_eq!(pad_stats[0].pad, "snare_head");
        assert_eq!(pad_stats[0].hit_count, 16);
        assert_eq!(drill_bars.len(), 1);
        assert_eq!(drill_bars[0].expected_count, 16);
        assert_eq!(drill_bars[0].tight_count, 16);
        assert_eq!(engine.bar_results.len(), 1);
        assert_eq!(engine.drill_hits.len(), 16);
        assert_eq!(engine.raw_events.len(), 17);
        assert_eq!(engine.phase, DrillPhase::Finished);
    }

    fn lexicographic_timestamp(value: &str) -> bool {
        value.len() >= 20
            && value.as_bytes().get(4) == Some(&b'-')
            && value.as_bytes().get(10) == Some(&b'T')
    }

    #[test]
    fn finalize_defaults_and_paused_phase() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, false).unwrap();
        let hits = hits_for_slots(&slots);
        engine.ingest(MidiEvent::Pedal(PedalEvent {
            timestamp_ns: 0,
            session_time_s: 0.0,
            control: 4,
            value: 1,
        }));
        engine.evaluate_response(Some(&hits));
        engine.toggle_pause();
        let (summary, pad_stats, drill_bars) = engine.finalize();
        assert_eq!(engine.phase, DrillPhase::Paused);
        assert_eq!(summary.notes, "");
        assert_eq!(summary.next_step, "");
        assert_eq!(summary.chart_id, None);
        assert!(summary.ended_at.ends_with("+00:00"));
        assert_eq!(summary.total_hits, 0);
        assert!(pad_stats.is_empty());
        assert_eq!(drill_bars.len(), 1);
        assert!(summary.duration_s >= 0.0);
    }

    #[test]
    fn snapshot_reflects_live_state_and_recent_deltas() {
        let mut engine = make_engine(DrillConfig {
            bpm: 100.0,
            bars: 1,
            adaptive: false,
            seed: Some(7),
            ..DrillConfig::default()
        });
        let slots = engine.start_cycle(0, true).unwrap();
        for offset in 1..=3 {
            let hit = hit_at_slot(&slots[0], offset as f64);
            engine.ingest(MidiEvent::Hit(hit));
        }
        let snapshot = engine.snapshot();
        assert_eq!(snapshot.session_id, engine.session_id);
        assert_eq!(snapshot.phase, DrillPhase::CountIn);
        assert_eq!(snapshot.pattern, engine.pattern);
        assert_eq!(snapshot.bpm, 100.0);
        assert_eq!(snapshot.bpm_start, 100.0);
        assert_eq!(snapshot.bpm_peak, 100.0);
        assert_eq!(snapshot.level, 1);
        assert_eq!(snapshot.current_bar, 0);
        assert_eq!(snapshot.cycle_index, 1);
        assert!(snapshot.last_bar_result.is_none());
        assert_eq!(snapshot.recent_deltas_ms.len(), 3);
        assert_close(snapshot.recent_deltas_ms[0], 1.0, 1e-6);
        assert_close(snapshot.recent_deltas_ms[2], 3.0, 1e-6);
        assert!(snapshot.bar_results.is_empty());
        assert_eq!(snapshot.streak_good_bars, 0);
        assert!(snapshot.last_progression.is_none());
        assert_eq!(snapshot.total_hits, 3);
        assert!(!snapshot.paused);
        assert!(!snapshot.click_muted);
    }

    #[test]
    fn score_bar_indices_and_session_start_across_cycles() {
        let mut engine = make_engine(DrillConfig {
            pattern_name: "single_stroke".to_string(),
            bpm: 120.0,
            bars: 1,
            adaptive: false,
            ..DrillConfig::default()
        });
        let first = engine.start_cycle(0, false).unwrap();
        let first_hits = hits_for_slots(&first);
        engine.evaluate_response(Some(&first_hits));
        let second = engine.start_cycle(10_000_000_000, false).unwrap();
        assert_eq!(second[0].bar_index, 1);
        assert_eq!(engine.session_start_ns, Some(0));
        let second_hits = hits_for_slots(&second);
        let (bars, _) = engine.evaluate_response(Some(&second_hits));
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].bar_index, 1);
        assert_eq!(engine.bar_results.len(), 2);
        assert_eq!(
            engine
                .drill_hits
                .iter()
                .map(|row| row.bar_index)
                .collect::<BTreeSet<_>>(),
            [0, 1].into_iter().collect()
        );
    }
}
