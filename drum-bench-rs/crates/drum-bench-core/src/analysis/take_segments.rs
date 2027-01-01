//! Deterministic free-play take segmentation.
//!
//! Long free-play recordings are not one continuous performance: players stop
//! to switch songs, change tempo, take breaks, or play fills. Treating those
//! gaps and tempo regimes as timing errors or fatigue contaminates the session
//! summary. This module splits a raw hit stream into separate takes using:
//!
//! 1. **Idle breaks** — consecutive hits separated by more than
//!    [`TakeOptions::break_gap_s`] seconds start a new take. Break time is
//!    excluded from active practice duration.
//! 2. **Sustained tempo changes** — within a continuous run, hit onsets are
//!    grouped into fixed windows of [`TakeOptions::tempo_window_s`] seconds and
//!    estimated with [`crate::analysis::timing::estimate_tempo`]. A new tempo
//!    regime is only confirmed after
//!    [`TakeOptions::tempo_change_ratio`] are sustained for
//!    [`TakeOptions::tempo_confirm_windows`] consecutive windows. A single
//!    fill or outlier window therefore never splits a take.
//!
//! Around each confirmed tempo boundary a transition guard range of
//! +-[`TakeOptions::transition_guard_s`] seconds is reported so callers can
//! exclude the transition hits and any IOIs overlapping them from error,
//! timing and fatigue analysis. No cross-segment IOIs are computed.
//!
//! All analysis is pure and deterministic; input hits are sorted by
//! `HitEvent.session_time_s` (stable for equal timestamps) and non-finite
//! timestamps are ignored.

use crate::analysis::timing::estimate_tempo;
use crate::models::HitEvent;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Gaps longer than this (in seconds) are treated as breaks between takes.
pub const DEFAULT_BREAK_GAP_S: f64 = 5.0;
/// Window length used to estimate local tempo for change detection.
pub const DEFAULT_TEMPO_WINDOW_S: f64 = 20.0;
/// Minimum hits in a tempo window before an estimate is attempted.
pub const DEFAULT_TEMPO_MIN_HITS: usize = 8;
/// Relative BPM difference that counts as a tempo change.
pub const DEFAULT_TEMPO_CHANGE_RATIO: f64 = 0.13;
/// Consecutive differing windows required to confirm a new tempo regime.
pub const DEFAULT_TEMPO_CONFIRM_WINDOWS: usize = 2;
/// Half-width of the guard range marked around each tempo boundary.
pub const DEFAULT_TRANSITION_GUARD_S: f64 = 2.0;
/// Minimum hits on each side of a tempo boundary for it to split takes.
pub const DEFAULT_MIN_TAKE_HITS: usize = 4;
/// Lowest BPM passed to the tempo estimator.
pub const DEFAULT_MIN_BPM: f64 = 40.0;
/// Highest BPM passed to the tempo estimator.
pub const DEFAULT_MAX_BPM: f64 = 240.0;

/// Tunable parameters for [`segment_practice`].
///
/// Invalid, non-finite or out-of-range values are repaired by
/// [`TakeOptions::sanitized`] before analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TakeOptions {
    /// Gap strictly greater than this many seconds splits a continuous take.
    pub break_gap_s: f64,
    /// Length in seconds of each non-overlapping tempo analysis window.
    pub tempo_window_s: f64,
    /// Minimum hits in a window before a tempo estimate is made.
    pub tempo_min_hits: usize,
    /// Relative BPM difference (`|bpm - reference| / reference`) required to
    /// treat a window as a tempo change candidate.
    pub tempo_change_ratio: f64,
    /// Consecutive candidate windows required before splitting a tempo regime.
    pub tempo_confirm_windows: usize,
    /// Half-width in seconds of the transition guard around tempo boundaries.
    pub transition_guard_s: f64,
    /// Minimum hits required on each side of a tempo boundary when splitting.
    pub min_take_hits: usize,
    /// Lowest BPM accepted by the underlying tempo estimator.
    pub min_bpm: f64,
    /// Highest BPM accepted by the underlying tempo estimator.
    pub max_bpm: f64,
}

impl Default for TakeOptions {
    fn default() -> Self {
        Self {
            break_gap_s: DEFAULT_BREAK_GAP_S,
            tempo_window_s: DEFAULT_TEMPO_WINDOW_S,
            tempo_min_hits: DEFAULT_TEMPO_MIN_HITS,
            tempo_change_ratio: DEFAULT_TEMPO_CHANGE_RATIO,
            tempo_confirm_windows: DEFAULT_TEMPO_CONFIRM_WINDOWS,
            transition_guard_s: DEFAULT_TRANSITION_GUARD_S,
            min_take_hits: DEFAULT_MIN_TAKE_HITS,
            min_bpm: DEFAULT_MIN_BPM,
            max_bpm: DEFAULT_MAX_BPM,
        }
    }
}

impl TakeOptions {
    /// Return a copy with non-finite or out-of-range values clamped to sane
    /// defaults. This never panics and always satisfies `min_bpm < max_bpm`.
    pub fn sanitized(&self) -> Self {
        let defaults = Self::default();
        let finite = |value: f64, fallback: f64| {
            if value.is_finite() {
                value
            } else {
                fallback
            }
        };

        let break_gap_s = finite(self.break_gap_s, defaults.break_gap_s).clamp(0.5, 3600.0);
        let tempo_window_s = finite(self.tempo_window_s, defaults.tempo_window_s).clamp(2.0, 600.0);
        let tempo_min_hits = if self.tempo_min_hits == 0 {
            defaults.tempo_min_hits
        } else {
            self.tempo_min_hits.clamp(1, 100_000)
        };
        let raw_ratio = finite(self.tempo_change_ratio, defaults.tempo_change_ratio);
        let tempo_change_ratio = if raw_ratio <= 0.0 {
            defaults.tempo_change_ratio
        } else {
            raw_ratio.clamp(0.02, 1.0)
        };
        let tempo_confirm_windows = if self.tempo_confirm_windows == 0 {
            defaults.tempo_confirm_windows
        } else {
            self.tempo_confirm_windows.clamp(1, 64)
        };
        let transition_guard_s =
            finite(self.transition_guard_s, defaults.transition_guard_s).clamp(0.0, 120.0);
        let min_take_hits = self.min_take_hits.clamp(1, 100_000);

        let mut min_bpm = finite(self.min_bpm, defaults.min_bpm).clamp(10.0, 400.0);
        let mut max_bpm = finite(self.max_bpm, defaults.max_bpm).clamp(20.0, 600.0);
        if max_bpm <= min_bpm + 1e-6 {
            min_bpm = defaults.min_bpm;
            max_bpm = defaults.max_bpm;
        }

        Self {
            break_gap_s,
            tempo_window_s,
            tempo_min_hits,
            tempo_change_ratio,
            tempo_confirm_windows,
            transition_guard_s,
            min_take_hits,
            min_bpm,
            max_bpm,
        }
    }
}

/// One contiguous take of free play.
///
/// `start_hit`/`end_hit_exclusive` are indices into the valid hits sorted by
/// `session_time_s` (including duplicate timestamps), so `hit_count` is
/// `end_hit_exclusive - start_hit`. Segment ranges partition every valid hit.
/// `excluded_transition_hit_count` counts hits inside transition guards that
/// callers should exclude from timing/error analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TakeSegment {
    pub index: usize,
    pub start_s: f64,
    pub end_s: f64,
    pub start_hit: usize,
    pub end_hit_exclusive: usize,
    pub hit_count: usize,
    /// Span from first to last hit in this take (`end_s - start_s`).
    pub active_duration_s: f64,
    pub estimated_bpm: Option<f64>,
    pub tempo_confidence: f64,
    pub stable: bool,
    pub median_ioi_ms: Option<f64>,
    /// Median absolute deviation of intra-take IOIs around `median_ioi_ms`.
    pub ioi_jitter_ms: Option<f64>,
    pub mean_velocity: Option<f64>,
    /// Hits in this take whose onsets fall inside a transition guard.
    pub excluded_transition_hit_count: usize,
}

/// A confirmed sustained tempo change that splits two takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempoBoundary {
    /// Midpoint between the last old-tempo hit and the first new-tempo hit.
    pub boundary_s: f64,
    /// Previously established regime BPM.
    pub from_bpm: f64,
    /// New confirmed regime BPM.
    pub to_bpm: f64,
    /// First hit index belonging to the new take.
    pub split_hit: usize,
}

/// Interval around a tempo boundary whose hits and overlapping IOIs should be
/// excluded from timing, error and fatigue analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionRange {
    pub start_s: f64,
    pub end_s: f64,
    pub boundary_s: f64,
    pub from_bpm: f64,
    pub to_bpm: f64,
}

/// Complete deterministic take segmentation of a free-play hit stream.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SegmentedPractice {
    pub segments: Vec<TakeSegment>,
    pub tempo_boundaries: Vec<TempoBoundary>,
    pub transition_ranges: Vec<TransitionRange>,
    pub take_count: usize,
    /// Number of gaps longer than `break_gap_s` that split takes.
    pub break_count: usize,
    /// Wall span minus the sum of take spans: long breaks plus any elapsed
    /// time between takes (for example at tempo transitions).
    pub break_duration_s: f64,
    /// Sum of `end_s - start_s` over all takes; excludes idle breaks.
    pub active_duration_s: f64,
    /// Last valid hit time minus first valid hit time.
    pub wall_span_s: f64,
    pub tempo_change_count: usize,
    /// Hits inside any transition guard (each hit counted once).
    pub excluded_transition_hit_count: usize,
    /// Maximum BPM among usable takes (stable takes preferred).
    pub peak_bpm: Option<f64>,
    /// Chronologically last usable take BPM (stable takes preferred).
    pub latest_bpm: Option<f64>,
    /// Hit-weighted median of usable take BPMs (stable takes preferred).
    pub primary_bpm: Option<f64>,
    pub total_hits: usize,
    /// Hits dropped because `session_time_s` was not finite.
    pub skipped_invalid_hits: usize,
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        ordered[mid]
    } else {
        (ordered[mid - 1] + ordered[mid]) / 2.0
    }
}

fn ratio_close(value: f64, reference: f64, ratio: f64) -> bool {
    if reference <= 0.0 || !reference.is_finite() || !value.is_finite() {
        return false;
    }
    ((value - reference) / reference).abs() <= ratio
}

fn in_any_range(time_s: f64, ranges: &[TransitionRange]) -> bool {
    ranges
        .iter()
        .any(|range| time_s >= range.start_s && time_s <= range.end_s)
}

#[derive(Debug, Clone)]
struct WindowTempo {
    first_hit: usize,
    end_hit_exclusive: usize,
    start_s: f64,
    end_s: f64,
    bpm: f64,
    #[allow(dead_code)]
    confidence: f64,
    #[allow(dead_code)]
    stable: bool,
}

#[derive(Debug, Clone)]
struct RegimeSplit {
    old_bpm: f64,
    new_bpm: f64,
    search_lo_hit: usize,
    search_hi_hit_exclusive: usize,
    old_last_window_end_s: f64,
    new_first_window_start_s: f64,
}

#[derive(Debug, Clone)]
struct RawBoundary {
    split_hit: usize,
    boundary_s: f64,
    from_bpm: f64,
    to_bpm: f64,
}

#[derive(Debug, Clone, Copy)]
struct RawSegment {
    start: usize,
    end: usize,
}

fn window_tempos(
    ordered: &[&HitEvent],
    times: &[f64],
    run_start: usize,
    run_end: usize,
    options: &TakeOptions,
) -> Vec<WindowTempo> {
    let mut windows = Vec::new();
    if run_end <= run_start {
        return windows;
    }
    let first_time = times[run_start];
    let window_s = options.tempo_window_s;
    let mut pos = run_start;
    let mut grid: usize = 0;

    while pos < run_end {
        // Jump straight to the grid window containing `times[pos]`.
        let shift = ((times[pos] - first_time) / window_s).max(0.0);
        let needed_grid = shift.floor() as usize;
        if needed_grid > grid {
            grid = needed_grid;
        }
        let grid_start = first_time + grid as f64 * window_s;
        let grid_end = grid_start + window_s;
        if times[pos] >= grid_end {
            grid += 1;
            continue;
        }
        let mut end = pos;
        while end < run_end && times[end] < grid_end {
            end += 1;
        }
        if end > pos {
            let count = end - pos;
            if count >= options.tempo_min_hits && count >= 2 {
                let window_hits: Vec<HitEvent> = ordered[pos..end]
                    .iter()
                    .map(|event| (*event).clone())
                    .collect();
                if let Ok(estimate) = estimate_tempo(&window_hits, options.min_bpm, options.max_bpm)
                {
                    if let Some(bpm) = estimate
                        .bpm
                        .filter(|value| value.is_finite() && *value > 0.0)
                    {
                        windows.push(WindowTempo {
                            first_hit: pos,
                            end_hit_exclusive: end,
                            start_s: grid_start,
                            end_s: grid_end,
                            bpm,
                            confidence: estimate.confidence,
                            stable: estimate.stable,
                        });
                    }
                }
            }
            pos = end;
        }
        grid += 1;
    }
    windows
}

fn detect_regime_splits(usable: &[WindowTempo], options: &TakeOptions) -> Vec<RegimeSplit> {
    let mut splits = Vec::new();
    if usable.is_empty() {
        return splits;
    }
    let confirm = options.tempo_confirm_windows.max(1);
    let ratio = options.tempo_change_ratio;

    let mut current_windows: Vec<usize> = vec![0];
    let mut current_bpms: Vec<f64> = vec![usable[0].bpm];
    let mut index = 1usize;

    while index < usable.len() {
        let reference_bpm = median(&current_bpms);
        if ratio_close(usable[index].bpm, reference_bpm, ratio) {
            current_windows.push(index);
            current_bpms.push(usable[index].bpm);
            index += 1;
            continue;
        }

        // Accumulate a mutually consistent run of windows that all differ from
        // the established regime. Inconsistent/noisy windows restart the
        // candidate; returning to the old regime abandons it as an outlier.
        let mut candidate_windows: Vec<usize> = Vec::new();
        let mut candidate_bpms: Vec<f64> = Vec::new();
        let mut cursor = index;
        while cursor < usable.len() {
            let bpm = usable[cursor].bpm;
            if ratio_close(bpm, reference_bpm, ratio) {
                break;
            }
            if !candidate_bpms.is_empty() {
                let candidate_ref = median(&candidate_bpms);
                if !ratio_close(bpm, candidate_ref, ratio) {
                    candidate_windows.clear();
                    candidate_bpms.clear();
                }
            }
            candidate_windows.push(cursor);
            candidate_bpms.push(bpm);
            cursor += 1;
            if candidate_windows.len() >= confirm {
                break;
            }
        }

        if candidate_windows.len() >= confirm {
            let old_bpm = median(&current_bpms);
            let new_bpm = median(&candidate_bpms);
            let established = current_windows.len() >= confirm || !splits.is_empty();
            if established {
                let last_old = *current_windows.last().expect("regime has windows");
                let first_new = candidate_windows[0];
                splits.push(RegimeSplit {
                    old_bpm,
                    new_bpm,
                    search_lo_hit: usable[last_old].first_hit,
                    search_hi_hit_exclusive: usable[first_new].end_hit_exclusive,
                    old_last_window_end_s: usable[last_old].end_s,
                    new_first_window_start_s: usable[first_new].start_s,
                });
            }
            // Whether the candidate corrected an unestablished initial regime
            // or replaced the confirmed regime, it becomes the new reference.
            current_windows = candidate_windows;
            current_bpms = candidate_bpms;
            index = cursor;
        } else {
            index = if cursor > index { cursor } else { index + 1 };
        }
    }
    splits
}

fn refine_split_hit(
    split: &RegimeSplit,
    ordered: &[&HitEvent],
    times: &[f64],
    run_start: usize,
    run_end: usize,
    options: &TakeOptions,
) -> usize {
    if run_end <= run_start + 1 {
        return run_end;
    }
    let min_required = options.tempo_min_hits.max(8);
    let refine_count = min_required.max(12).min(run_end - run_start);
    let search_lo = split
        .search_lo_hit
        .max(run_start)
        .min(run_end.saturating_sub(1));
    let search_hi = split
        .search_hi_hit_exclusive
        .max(search_lo + 1)
        .min(run_end);

    let partition_to_hit = |time_s: f64| -> usize {
        let relative = times[run_start..run_end].partition_point(|value| *value < time_s);
        (run_start + relative).clamp(run_start + 1, run_end.saturating_sub(1))
    };

    #[derive(Debug, Clone, Copy)]
    struct Sample {
        mid_s: f64,
        bpm: f64,
    }
    let mut samples: Vec<Sample> = Vec::new();
    if refine_count >= min_required && search_hi > search_lo {
        let hop = (refine_count / 4).max(1);
        let mut center = search_lo;
        let mut last_center = usize::MAX;
        while center < search_hi {
            let half = refine_count / 2;
            let mut start = center.saturating_sub(half).max(run_start);
            let mut end = (start + refine_count).min(run_end);
            if end - start < refine_count {
                start = end.saturating_sub(refine_count).max(run_start);
                end = (start + refine_count).min(run_end);
            }
            if end - start >= min_required {
                let window_hits: Vec<HitEvent> = ordered[start..end]
                    .iter()
                    .map(|event| (*event).clone())
                    .collect();
                if let Ok(estimate) = estimate_tempo(&window_hits, options.min_bpm, options.max_bpm)
                {
                    if let Some(bpm) = estimate
                        .bpm
                        .filter(|value| value.is_finite() && *value > 0.0)
                    {
                        samples.push(Sample {
                            mid_s: times[center],
                            bpm,
                        });
                    }
                }
            }
            last_center = center;
            center += hop;
        }
        let final_center = search_hi.saturating_sub(1);
        if final_center != last_center && final_center >= search_lo {
            let half = refine_count / 2;
            let mut start = final_center.saturating_sub(half).max(run_start);
            let mut end = (start + refine_count).min(run_end);
            if end - start < refine_count {
                start = end.saturating_sub(refine_count).max(run_start);
                end = (start + refine_count).min(run_end);
            }
            if end - start >= min_required {
                let window_hits: Vec<HitEvent> = ordered[start..end]
                    .iter()
                    .map(|event| (*event).clone())
                    .collect();
                if let Ok(estimate) = estimate_tempo(&window_hits, options.min_bpm, options.max_bpm)
                {
                    if let Some(bpm) = estimate
                        .bpm
                        .filter(|value| value.is_finite() && *value > 0.0)
                    {
                        samples.push(Sample {
                            mid_s: times[final_center],
                            bpm,
                        });
                    }
                }
            }
        }
    }

    let coarse_time = (split.old_last_window_end_s + split.new_first_window_start_s) / 2.0;
    let coarse_split = partition_to_hit(coarse_time);

    if samples.is_empty() {
        return coarse_split;
    }

    let log_cost = |bpm: f64, reference: f64| -> f64 {
        if bpm <= 0.0 || reference <= 0.0 {
            return 1e6;
        }
        let diff = (bpm / reference).ln();
        diff * diff
    };
    let costs_old: Vec<f64> = samples
        .iter()
        .map(|sample| log_cost(sample.bpm, split.old_bpm))
        .collect();
    let costs_new: Vec<f64> = samples
        .iter()
        .map(|sample| log_cost(sample.bpm, split.new_bpm))
        .collect();
    let total_new: f64 = costs_new.iter().sum();

    let mut best_cut = 0usize;
    let mut best_cost = f64::INFINITY;
    let mut prefix_new = 0.0;
    for cut in 0..=samples.len() {
        let left_old: f64 = costs_old[..cut].iter().sum();
        let right_new = total_new - prefix_new;
        let cost = left_old + right_new;
        if cost < best_cost {
            best_cost = cost;
            best_cut = cut;
        }
        if cut < samples.len() {
            prefix_new += costs_new[cut];
        }
    }

    let cut_time = match best_cut {
        0 => samples[0].mid_s,
        cut if cut >= samples.len() => samples[samples.len() - 1].mid_s,
        cut => (samples[cut - 1].mid_s + samples[cut].mid_s) / 2.0,
    };
    let coarse_lo_s = times[search_lo];
    let coarse_hi_s = times[search_hi - 1];
    let clamped_time = cut_time.clamp(coarse_lo_s, coarse_hi_s);
    let refined = partition_to_hit(clamped_time);
    refined.clamp(
        search_lo.max(run_start + 1),
        (search_hi.min(run_end))
            .saturating_sub(1)
            .max(run_start + 1),
    )
}

fn empty_segmented(skipped_invalid_hits: usize) -> SegmentedPractice {
    SegmentedPractice {
        skipped_invalid_hits,
        total_hits: 0,
        ..SegmentedPractice::default()
    }
}

fn build_segment(
    index: usize,
    raw: RawSegment,
    ordered: &[&HitEvent],
    times: &[f64],
    options: &TakeOptions,
    transition_ranges: &[TransitionRange],
) -> TakeSegment {
    let start_hit = raw.start;
    let end_hit_exclusive = raw.end;
    let hit_count = end_hit_exclusive.saturating_sub(start_hit);
    let start_s = times[start_hit];
    let end_s = times[end_hit_exclusive - 1];
    let active_duration_s = (end_s - start_s).max(0.0);

    let all_indices: Vec<usize> = (start_hit..end_hit_exclusive).collect();
    let unguarded: Vec<usize> = all_indices
        .iter()
        .copied()
        .filter(|&position| !in_any_range(times[position], transition_ranges))
        .collect();
    let excluded_transition_hit_count = hit_count.saturating_sub(unguarded.len());

    let velocity_indices = if unguarded.is_empty() {
        &all_indices
    } else {
        &unguarded
    };
    let mean_velocity = if velocity_indices.is_empty() {
        None
    } else {
        let total: f64 = velocity_indices
            .iter()
            .map(|&position| ordered[position].velocity as f64)
            .sum();
        Some(total / velocity_indices.len() as f64)
    };

    // IOIs are computed only between unguarded hits of this take. No pair
    // crosses a segment boundary or a transition guard.
    let mut iois_ms: Vec<f64> = Vec::new();
    let max_active_ioi_ms = options.break_gap_s * 1000.0;
    for pair in unguarded.windows(2) {
        let delta_ms = (times[pair[1]] - times[pair[0]]) * 1000.0;
        if delta_ms <= 0.0 || !delta_ms.is_finite() || delta_ms >= max_active_ioi_ms {
            continue;
        }
        iois_ms.push(delta_ms);
    }
    let (median_ioi_ms, ioi_jitter_ms) = if iois_ms.is_empty() {
        (None, None)
    } else {
        let center = median(&iois_ms);
        let deviations: Vec<f64> = iois_ms.iter().map(|value| (value - center).abs()).collect();
        (Some(center), Some(median(&deviations)))
    };

    let tempo_indices = if unguarded.len() >= 8 {
        &unguarded
    } else {
        &all_indices
    };
    let (estimated_bpm, tempo_confidence, stable) = if tempo_indices.is_empty() {
        (None, 0.0, false)
    } else {
        let tempo_hits: Vec<HitEvent> = tempo_indices
            .iter()
            .map(|&position| ordered[position].clone())
            .collect();
        match estimate_tempo(&tempo_hits, options.min_bpm, options.max_bpm) {
            Ok(estimate) => {
                let bpm = estimate
                    .bpm
                    .filter(|value| value.is_finite() && *value > 0.0);
                let confidence = if bpm.is_some() {
                    estimate.confidence.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (bpm, confidence, bpm.is_some() && estimate.stable)
            }
            Err(_) => (None, 0.0, false),
        }
    };

    TakeSegment {
        index,
        start_s,
        end_s,
        start_hit,
        end_hit_exclusive,
        hit_count,
        active_duration_s,
        estimated_bpm,
        tempo_confidence,
        stable,
        median_ioi_ms,
        ioi_jitter_ms,
        mean_velocity,
        excluded_transition_hit_count,
    }
}

fn summary_tempos(segments: &[TakeSegment]) -> (Option<f64>, Option<f64>, Option<f64>) {
    let usable: Vec<&TakeSegment> = segments
        .iter()
        .filter(|segment| {
            segment
                .estimated_bpm
                .map_or(false, |bpm| bpm.is_finite() && bpm > 0.0)
        })
        .collect();
    if usable.is_empty() {
        return (None, None, None);
    }
    let stable: Vec<&TakeSegment> = usable
        .iter()
        .copied()
        .filter(|segment| segment.stable)
        .collect();
    let selected: Vec<&TakeSegment> = if stable.is_empty() { usable } else { stable };

    let peak_bpm = selected
        .iter()
        .filter_map(|segment| segment.estimated_bpm)
        .fold(None, |current: Option<f64>, bpm| {
            Some(current.map_or(bpm, |value| value.max(bpm)))
        });
    let latest_bpm = selected.last().and_then(|segment| segment.estimated_bpm);

    let mut weighted: Vec<(f64, usize)> = selected
        .iter()
        .map(|segment| {
            (
                segment.estimated_bpm.unwrap_or(0.0),
                segment.hit_count.max(1),
            )
        })
        .collect();
    weighted.sort_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(Ordering::Equal));
    let total_weight: usize = weighted.iter().map(|(_, weight)| *weight).sum();
    let mut accumulated = 0usize;
    let mut primary_bpm = weighted.last().map(|(bpm, _)| *bpm).unwrap_or(0.0);
    for (bpm, weight) in &weighted {
        accumulated += *weight;
        if accumulated.saturating_mul(2) >= total_weight {
            primary_bpm = *bpm;
            break;
        }
    }
    (peak_bpm, latest_bpm, Some(primary_bpm))
}

/// Segment a free-play hit stream into takes.
///
/// Hits are sorted by `session_time_s`; non-finite timestamps are dropped.
/// The resulting segments partition all valid sorted hits. See the module
/// documentation for the break, sustained-tempo, guard and summary rules.
pub fn segment_practice(hits: &[HitEvent], options: &TakeOptions) -> SegmentedPractice {
    let options = options.sanitized();
    let mut ordered: Vec<&HitEvent> = hits
        .iter()
        .filter(|hit| hit.session_time_s.is_finite())
        .collect();
    let skipped_invalid_hits = hits.len().saturating_sub(ordered.len());
    if ordered.is_empty() {
        return empty_segmented(skipped_invalid_hits);
    }
    ordered.sort_by(|left, right| {
        left.session_time_s
            .partial_cmp(&right.session_time_s)
            .unwrap_or(Ordering::Equal)
    });
    let times: Vec<f64> = ordered.iter().map(|hit| hit.session_time_s).collect();
    let total_hits = ordered.len();
    let wall_span_s = if total_hits >= 2 {
        (times[total_hits - 1] - times[0]).max(0.0)
    } else {
        0.0
    };

    // Split into continuous runs at gaps strictly greater than break_gap_s.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut break_count = 0usize;
    let mut run_start = 0usize;
    for position in 1..total_hits {
        let gap = times[position] - times[position - 1];
        if gap > options.break_gap_s {
            runs.push((run_start, position));
            run_start = position;
            break_count += 1;
        }
    }
    runs.push((run_start, total_hits));

    let mut raw_segments: Vec<RawSegment> = Vec::new();
    let mut raw_boundaries: Vec<RawBoundary> = Vec::new();

    for (run_start, run_end) in runs {
        if run_end <= run_start + 1 {
            raw_segments.push(RawSegment {
                start: run_start,
                end: run_end,
            });
            continue;
        }
        let windows = window_tempos(&ordered, &times, run_start, run_end, &options);
        let regime_splits = detect_regime_splits(&windows, &options);
        let mut refined: Vec<RawBoundary> = regime_splits
            .iter()
            .map(|split| {
                let split_hit =
                    refine_split_hit(split, &ordered, &times, run_start, run_end, &options);
                let split_hit = split_hit.clamp(run_start + 1, run_end - 1);
                let boundary_s = (times[split_hit - 1] + times[split_hit]) / 2.0;
                RawBoundary {
                    split_hit,
                    boundary_s,
                    from_bpm: split.old_bpm,
                    to_bpm: split.new_bpm,
                }
            })
            .collect();
        refined.sort_by_key(|boundary| boundary.split_hit);

        let mut accepted: Vec<RawBoundary> = Vec::new();
        let mut previous_split = run_start;
        for mut boundary in refined {
            let split_hit = boundary.split_hit.clamp(run_start + 1, run_end - 1);
            if split_hit <= previous_split {
                continue;
            }
            if accepted
                .last()
                .map_or(false, |last: &RawBoundary| last.split_hit == split_hit)
            {
                continue;
            }
            let left_hits = split_hit - previous_split;
            let right_hits = run_end - split_hit;
            if left_hits < options.min_take_hits || right_hits < options.min_take_hits {
                continue;
            }
            boundary.split_hit = split_hit;
            boundary.boundary_s = (times[split_hit - 1] + times[split_hit]) / 2.0;
            accepted.push(boundary);
            previous_split = split_hit;
        }

        let mut segment_start = run_start;
        for boundary in &accepted {
            raw_segments.push(RawSegment {
                start: segment_start,
                end: boundary.split_hit,
            });
            raw_boundaries.push(boundary.clone());
            segment_start = boundary.split_hit;
        }
        raw_segments.push(RawSegment {
            start: segment_start,
            end: run_end,
        });
    }

    let tempo_boundaries: Vec<TempoBoundary> = raw_boundaries
        .iter()
        .map(|boundary| TempoBoundary {
            boundary_s: boundary.boundary_s,
            from_bpm: boundary.from_bpm,
            to_bpm: boundary.to_bpm,
            split_hit: boundary.split_hit,
        })
        .collect();
    let transition_ranges: Vec<TransitionRange> = raw_boundaries
        .iter()
        .map(|boundary| TransitionRange {
            start_s: boundary.boundary_s - options.transition_guard_s,
            end_s: boundary.boundary_s + options.transition_guard_s,
            boundary_s: boundary.boundary_s,
            from_bpm: boundary.from_bpm,
            to_bpm: boundary.to_bpm,
        })
        .collect();

    let segments: Vec<TakeSegment> = raw_segments
        .iter()
        .enumerate()
        .map(|(index, raw)| {
            build_segment(index, *raw, &ordered, &times, &options, &transition_ranges)
        })
        .collect();

    let active_duration_s: f64 = segments
        .iter()
        .map(|segment| segment.active_duration_s)
        .sum();
    let break_duration_s = (wall_span_s - active_duration_s).max(0.0);
    let excluded_transition_hit_count = times
        .iter()
        .filter(|&&time_s| in_any_range(time_s, &transition_ranges))
        .count();
    let (peak_bpm, latest_bpm, primary_bpm) = summary_tempos(&segments);

    SegmentedPractice {
        take_count: segments.len(),
        segments,
        tempo_boundaries,
        transition_ranges,
        break_count,
        break_duration_s,
        active_duration_s,
        wall_span_s,
        tempo_change_count: raw_boundaries.len(),
        excluded_transition_hit_count,
        peak_bpm,
        latest_bpm,
        primary_bpm,
        total_hits,
        skipped_invalid_hits,
    }
}

/// Alias for [`segment_practice`] for callers that prefer the verb-first name.
pub fn analyze_takes(hits: &[HitEvent], options: &TakeOptions) -> SegmentedPractice {
    segment_practice(hits, options)
}

/// Alias for [`segment_practice`] with default options.
pub fn analyze_practice_takes(hits: &[HitEvent]) -> SegmentedPractice {
    segment_practice(hits, &TakeOptions::default())
}

/// Alias for [`segment_practice`].
pub fn segment_takes(hits: &[HitEvent], options: &TakeOptions) -> SegmentedPractice {
    segment_practice(hits, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit_at(time_s: f64, velocity: i32, group: &str) -> HitEvent {
        let note = match group {
            "kick" => 36,
            "hihat" => 42,
            _ => 38,
        };
        HitEvent {
            timestamp_ns: (time_s * 1_000_000_000.0).round() as i64,
            session_time_s: time_s,
            note,
            velocity,
            pad: format!("{group}_head"),
            group: group.to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }
    }

    /// Steady beat hits cycling kick/snare/hi-hat (same pattern as the timing
    /// tests' `tempo_hits` helper).
    fn tempo_hits(start_s: f64, bpm: f64, count: usize) -> Vec<HitEvent> {
        let interval_s = 60.0 / bpm;
        let groups = ["kick", "snare", "hihat"];
        (0..count)
            .map(|index| hit_at(start_s + index as f64 * interval_s, 100, groups[index % 3]))
            .collect()
    }

    fn assert_close(left: f64, right: f64, tolerance: f64) {
        assert!(
            (left - right).abs() <= tolerance,
            "expected {right} +- {tolerance}, got {left}"
        );
    }

    #[test]
    fn empty_and_invalid_inputs_are_safe() {
        let empty = analyze_practice_takes(&[]);
        assert_eq!(empty.take_count, 0);
        assert_eq!(empty.total_hits, 0);
        assert_eq!(empty.wall_span_s, 0.0);
        assert_eq!(empty.active_duration_s, 0.0);
        assert_eq!(empty.break_duration_s, 0.0);
        assert_eq!(empty.peak_bpm, None);
        assert_eq!(empty.latest_bpm, None);
        assert_eq!(empty.primary_bpm, None);
        assert!(empty.transition_ranges.is_empty());

        let invalid = vec![
            HitEvent {
                session_time_s: f64::NAN,
                ..hit_at(0.0, 100, "kick")
            },
            HitEvent {
                session_time_s: f64::INFINITY,
                ..hit_at(1.0, 100, "snare")
            },
        ];
        let result = analyze_practice_takes(&invalid);
        assert_eq!(result.total_hits, 0);
        assert_eq!(result.skipped_invalid_hits, 2);
        assert_eq!(result.take_count, 0);
    }

    #[test]
    fn single_hit_and_single_take_bounds() {
        let one = analyze_practice_takes(&[hit_at(2.0, 90, "snare")]);
        assert_eq!(one.take_count, 1);
        assert_eq!(one.total_hits, 1);
        assert_eq!(one.segments[0].start_hit, 0);
        assert_eq!(one.segments[0].end_hit_exclusive, 1);
        assert_eq!(one.segments[0].hit_count, 1);
        assert_eq!(one.segments[0].active_duration_s, 0.0);
        assert_eq!(one.segments[0].median_ioi_ms, None);
        assert_eq!(one.segments[0].ioi_jitter_ms, None);
        assert_close(one.segments[0].mean_velocity.unwrap(), 90.0, 1e-9);
        assert_eq!(one.peak_bpm, None);
        assert_eq!(one.latest_bpm, None);
        assert_eq!(one.primary_bpm, None);
        assert_eq!(one.break_count, 0);
        assert_eq!(one.wall_span_s, 0.0);
        assert_eq!(one.active_duration_s, 0.0);
        assert_eq!(one.break_duration_s, 0.0);
    }

    #[test]
    fn unsorted_duplicates_and_non_finite_are_handled() {
        let hits = vec![
            hit_at(2.0, 80, "snare"),
            HitEvent {
                session_time_s: f64::NAN,
                ..hit_at(9.0, 80, "snare")
            },
            hit_at(0.0, 70, "kick"),
            hit_at(1.0, 60, "hihat"),
            hit_at(1.0, 65, "hihat"),
            hit_at(3.0, 90, "kick"),
        ];
        let result = analyze_practice_takes(&hits);
        assert_eq!(result.total_hits, 5);
        assert_eq!(result.skipped_invalid_hits, 1);
        assert_eq!(result.take_count, 1);
        assert_eq!(result.segments[0].hit_count, 5);
        assert_eq!(result.segments[0].start_hit, 0);
        assert_eq!(result.segments[0].end_hit_exclusive, 5);
        assert_eq!(result.segments[0].start_s, 0.0);
        assert_eq!(result.segments[0].end_s, 3.0);
        // Duplicate timestamp contributes no zero-length IOI.
        let expected_median = median(&[1000.0, 1000.0, 1000.0, 1000.0]);
        assert_close(
            result.segments[0].median_ioi_ms.unwrap(),
            expected_median,
            1e-9,
        );
        assert_close(result.segments[0].ioi_jitter_ms.unwrap(), 0.0, 1e-9);
        assert_close(
            result.segments[0].mean_velocity.unwrap(),
            (80.0 + 70.0 + 60.0 + 65.0 + 90.0) / 5.0,
            1e-9,
        );
    }

    #[test]
    fn gap_threshold_is_strict_and_durations_are_exact() {
        let mut hits = Vec::new();
        // Run 1: 0..2s with hits every 0.5s.
        for index in 0..5 {
            hits.push(hit_at(index as f64 * 0.5, 100, "hihat"));
        }
        // Gap of exactly 5.0s must NOT split (threshold is strictly > 5.0).
        let mut exact = hits.clone();
        exact.push(hit_at(2.0 + 5.0, 100, "hihat"));
        let exact_result = analyze_practice_takes(&exact);
        assert_eq!(exact_result.take_count, 1);
        assert_eq!(exact_result.break_count, 0);
        assert_close(exact_result.wall_span_s, 7.0, 1e-9);
        assert_close(exact_result.active_duration_s, 7.0, 1e-9);
        assert_close(exact_result.break_duration_s, 0.0, 1e-9);

        // Gap of 5.5s splits.
        let mut split = hits.clone();
        split.push(hit_at(2.0 + 5.5, 100, "hihat"));
        let split_result = analyze_practice_takes(&split);
        assert_eq!(split_result.take_count, 2);
        assert_eq!(split_result.break_count, 1);
        assert_close(split_result.segments[0].start_s, 0.0, 1e-9);
        assert_close(split_result.segments[0].end_s, 2.0, 1e-9);
        assert_close(split_result.segments[1].start_s, 7.5, 1e-9);
        assert_close(split_result.segments[1].end_s, 7.5, 1e-9);
        assert_close(split_result.segments[0].active_duration_s, 2.0, 1e-9);
        assert_close(split_result.segments[1].active_duration_s, 0.0, 1e-9);
        assert_close(split_result.wall_span_s, 7.5, 1e-9);
        assert_close(split_result.active_duration_s, 2.0, 1e-9);
        assert_close(split_result.break_duration_s, 5.5, 1e-9);
    }

    #[test]
    fn short_pauses_do_not_split_takes() {
        // A 3s pause (below the 5s threshold) keeps one take, but active
        // duration only counts the take span including that in-take pause.
        let hits = vec![
            hit_at(0.0, 100, "kick"),
            hit_at(0.5, 100, "snare"),
            hit_at(1.0, 100, "hihat"),
            hit_at(4.0, 100, "kick"),
            hit_at(4.5, 100, "snare"),
            hit_at(5.0, 100, "hihat"),
        ];
        let result = analyze_practice_takes(&hits);
        assert_eq!(result.take_count, 1);
        assert_eq!(result.break_count, 0);
        assert_close(result.wall_span_s, 5.0, 1e-9);
        assert_close(result.active_duration_s, 5.0, 1e-9);
        assert_close(result.break_duration_s, 0.0, 1e-9);
    }

    #[test]
    fn sustained_abrupt_tempo_switch_splits_without_silence() {
        let mut hits = tempo_hits(0.0, 120.0, 121); // 0..60s
                                                    // Continue seamlessly at 150 BPM from the next beat after 60s.
        hits.extend(tempo_hits(60.0 + 60.0 / 150.0, 150.0, 151)); // ~60s..120.4s
        let options = TakeOptions::default();
        let result = segment_practice(&hits, &options);

        assert_eq!(result.break_count, 0);
        assert!(result.take_count >= 2, "takes: {}", result.take_count);
        assert!(result.tempo_change_count >= 1);
        assert_eq!(result.tempo_change_count, result.tempo_boundaries.len());
        assert_eq!(result.transition_ranges.len(), result.tempo_change_count);

        let first = &result.segments[0];
        let last = result.segments.last().unwrap();
        let first_bpm = first.estimated_bpm.expect("first take tempo");
        let last_bpm = last.estimated_bpm.expect("last take tempo");
        assert_close(first_bpm, 120.0, 6.0);
        assert_close(last_bpm, 150.0, 8.0);
        assert!(first.stable);
        assert!(last.stable);

        let boundary = &result.tempo_boundaries[0];
        assert_close(boundary.boundary_s, 60.0, 4.0);
        assert_close(boundary.from_bpm, 120.0, 6.0);
        assert_close(boundary.to_bpm, 150.0, 8.0);
        let range = &result.transition_ranges[0];
        assert_close(range.start_s, boundary.boundary_s - 2.0, 1e-9);
        assert_close(range.end_s, boundary.boundary_s + 2.0, 1e-9);
        assert!(result.excluded_transition_hit_count > 0);

        // All hits are partitioned, segments are ordered and non-overlapping.
        let total_segment_hits: usize = result.segments.iter().map(|s| s.hit_count).sum();
        assert_eq!(total_segment_hits, result.total_hits);
        for pair in result.segments.windows(2) {
            assert_eq!(pair[0].end_hit_exclusive, pair[1].start_hit);
            assert!(pair[0].end_s <= pair[1].start_s);
        }
        assert_close(
            result.active_duration_s,
            result.segments.iter().map(|s| s.active_duration_s).sum(),
            1e-9,
        );
        assert_close(
            result.break_duration_s,
            result.wall_span_s - result.active_duration_s,
            1e-9,
        );

        // Guard-excluded transition hits lie in the reported range.
        for segment in &result.segments {
            assert_close(
                segment.active_duration_s,
                segment.end_s - segment.start_s,
                1e-9,
            );
            // No cross-segment IOI exists; jitter is finite and small on the
            // steady synthetic grid even after excluding transition hits.
            if let Some(jitter) = segment.ioi_jitter_ms {
                assert!(jitter.is_finite());
                assert!(jitter < 25.0, "jitter was {jitter}");
            }
        }
    }

    #[test]
    fn single_outlier_fill_window_is_not_a_tempo_split() {
        // 120 BPM for 60s, one 20s window played at 200 BPM, then 120 BPM.
        let mut hits = tempo_hits(0.0, 120.0, 121); // beat every 0.5s, 0..60
        hits.extend(tempo_hits(60.0, 200.0, 66)); // 0.3s grid, 60..79.5
        hits.extend(tempo_hits(80.0, 120.0, 121)); // 80..140
                                                   // Remove any accidental overlap around boundaries and keep order.
        hits.sort_by(|a, b| a.session_time_s.partial_cmp(&b.session_time_s).unwrap());

        let result = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(result.take_count, 1, "single fill window must not split");
        assert_eq!(result.tempo_change_count, 0);
        assert!(result.transition_ranges.is_empty());
        assert_close(result.segments[0].estimated_bpm.unwrap(), 120.0, 5.0);
    }

    #[test]
    fn first_window_outlier_is_absorbed_without_a_split() {
        // A stray fast first window followed by the established 120 BPM.
        let mut hits = tempo_hits(0.0, 200.0, 67); // 0..19.8s
        hits.extend(tempo_hits(20.1, 120.0, 101)); // 20.1..70.1s
        hits.sort_by(|a, b| a.session_time_s.partial_cmp(&b.session_time_s).unwrap());
        let result = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(result.take_count, 1);
        assert_eq!(result.tempo_change_count, 0);
    }

    #[test]
    fn combined_break_and_tempo_switch_segments_both() {
        // Run 1: 120 BPM for 0..40s, then 150 BPM for ~40..80s (no silence).
        let mut hits = tempo_hits(0.0, 120.0, 81); // 0..40s at 120
        hits.extend(tempo_hits(40.0 + 60.0 / 150.0, 150.0, 101)); // ~40..80.4s
                                                                  // 20s break, then 120 BPM again.
        hits.extend(tempo_hits(100.0, 120.0, 81)); // 100..140s
        let result = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(result.break_count, 1);
        assert!(result.take_count >= 3);
        assert!(result.tempo_change_count >= 1);
        let first = &result.segments[0];
        let last = result.segments.last().unwrap();
        assert_close(first.estimated_bpm.unwrap(), 120.0, 6.0);
        assert_close(last.estimated_bpm.unwrap(), 120.0, 6.0);
        assert!(result.segments.iter().any(|segment| segment
            .estimated_bpm
            .map_or(false, |bpm| (bpm - 150.0).abs() <= 8.0)));
        // Break gap is excluded from active duration.
        assert_close(
            result.active_duration_s,
            result.segments.iter().map(|s| s.active_duration_s).sum(),
            1e-9,
        );
        assert!(result.break_duration_s >= 15.0);
        assert!(result.break_duration_s < result.wall_span_s);
    }

    #[test]
    fn sparse_windows_do_not_trigger_splits_and_stay_bounded() {
        // Steady 120 BPM, then a sparse stretch (one hit every 4s, below the
        // window hit minimum) that still stays under break_gap_s, then 120.
        let mut hits = tempo_hits(0.0, 120.0, 61); // 0..30s
        for index in 0..10 {
            hits.push(hit_at(33.0 + index as f64 * 4.0, 80, "kick"));
        }
        hits.extend(tempo_hits(70.5, 120.0, 81));
        hits.sort_by(|a, b| a.session_time_s.partial_cmp(&b.session_time_s).unwrap());
        let result = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(result.break_count, 0);
        assert_eq!(result.tempo_change_count, 0);
        assert_eq!(result.take_count, 1);
        for segment in &result.segments {
            assert!(segment.start_s.is_finite());
            assert!(segment.end_s.is_finite());
            assert!(segment.start_s <= segment.end_s);
            assert!(segment.tempo_confidence.is_finite());
            assert!(segment.tempo_confidence >= 0.0 && segment.tempo_confidence <= 1.0);
        }
        assert!(result.wall_span_s >= result.active_duration_s);
        assert!(result.break_duration_s >= 0.0);
    }

    #[test]
    fn min_take_hits_suppresses_tiny_fragments() {
        // 120 BPM for 16s, then a sustained 200 BPM tail of ~7.5s. With 4s
        // windows that is two confirming windows on the tail (~27 hits).
        let mut hits = tempo_hits(0.0, 120.0, 33); // 0..16s
        hits.extend(tempo_hits(16.3, 200.0, 27)); // 16.3..24.1s
        let permissive = TakeOptions {
            tempo_window_s: 4.0,
            ..TakeOptions::default()
        };
        let split = segment_practice(&hits, &permissive);
        assert!(split.take_count >= 2);
        assert!(split.tempo_change_count >= 1);
        let tail_hits = split.segments.last().unwrap().hit_count;
        assert!(tail_hits >= 20, "tail hits {tail_hits}");

        let strict = TakeOptions {
            tempo_window_s: 4.0,
            min_take_hits: tail_hits + 1,
            ..TakeOptions::default()
        };
        let result = segment_practice(&hits, &strict);
        assert_eq!(result.take_count, 1);
        assert_eq!(result.tempo_change_count, 0);
    }

    #[test]
    fn peak_latest_and_primary_use_stable_takes() {
        // Three gap-separated takes at 100, 150 and 120 BPM.
        let mut hits = tempo_hits(0.0, 100.0, 121); // 121 hits
        hits.extend(tempo_hits(90.0, 150.0, 201)); // 18s gap; 201 hits
        hits.extend(tempo_hits(190.0, 120.0, 41)); // 20s gap; 41 hits
        let result = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(result.break_count, 2);
        assert_eq!(result.take_count, 3);
        let bpms: Vec<f64> = result
            .segments
            .iter()
            .map(|segment| segment.estimated_bpm.unwrap())
            .collect();
        assert_close(bpms[0], 100.0, 4.0);
        assert_close(bpms[1], 150.0, 5.0);
        assert_close(bpms[2], 120.0, 4.0);
        assert_close(result.peak_bpm.unwrap(), bpms[1], 1e-9);
        assert_close(result.latest_bpm.unwrap(), bpms[2], 1e-9);
        // Hit-weighted median: total weight 363, half 181.5; sorted weights
        // 100 BPM -> 121, 120 BPM -> 162, 150 BPM -> 363 => 150 BPM.
        assert_close(result.primary_bpm.unwrap(), bpms[1], 1e-9);
    }

    #[test]
    fn deterministic_for_shuffled_and_repeated_inputs() {
        let mut hits = tempo_hits(0.0, 130.0, 101);
        hits.extend(tempo_hits(70.0, 170.0, 101));
        let first = segment_practice(&hits, &TakeOptions::default());
        let second = segment_practice(&hits, &TakeOptions::default());
        assert_eq!(first, second);

        let mut reversed = hits.clone();
        reversed.reverse();
        let reversed_result = analyze_takes(&reversed, &TakeOptions::default());
        assert_eq!(first, reversed_result);

        // Shuffle deterministically with a simple LCG and verify sorted order
        // still yields the same result.
        let mut shuffled = hits.clone();
        let mut state: u64 = 7;
        for index in (1..shuffled.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let swap_index = (state >> 33) as usize % (index + 1);
            shuffled.swap(index, swap_index);
        }
        let shuffled_result = segment_practice(&shuffled, &TakeOptions::default());
        assert_eq!(first, shuffled_result);
    }

    #[test]
    fn options_are_sanitized() {
        let defaults = TakeOptions::default();
        let broken = TakeOptions {
            break_gap_s: f64::NAN,
            tempo_window_s: -3.0,
            tempo_min_hits: 0,
            tempo_change_ratio: f64::INFINITY,
            tempo_confirm_windows: 0,
            transition_guard_s: -1.0,
            min_take_hits: 0,
            min_bpm: 500.0,
            max_bpm: 10.0,
        };
        let clean = broken.sanitized();
        assert_eq!(clean.break_gap_s, defaults.break_gap_s);
        assert_eq!(clean.tempo_window_s, 2.0);
        assert_eq!(clean.tempo_min_hits, defaults.tempo_min_hits);
        assert_eq!(clean.tempo_change_ratio, defaults.tempo_change_ratio);
        assert_eq!(clean.tempo_confirm_windows, defaults.tempo_confirm_windows);
        assert_eq!(clean.transition_guard_s, 0.0);
        assert_eq!(clean.min_take_hits, 1);
        assert!(clean.min_bpm < clean.max_bpm);
        assert_eq!(clean.min_bpm, defaults.min_bpm);
        assert_eq!(clean.max_bpm, defaults.max_bpm);

        let extreme = TakeOptions {
            break_gap_s: 1e12,
            tempo_window_s: 1e12,
            tempo_min_hits: usize::MAX,
            tempo_change_ratio: 5.0,
            tempo_confirm_windows: 1000,
            transition_guard_s: 1e12,
            min_take_hits: usize::MAX,
            min_bpm: -100.0,
            max_bpm: f64::NAN,
        }
        .sanitized();
        assert_eq!(extreme.break_gap_s, 3600.0);
        assert_eq!(extreme.tempo_window_s, 600.0);
        assert_eq!(extreme.tempo_min_hits, 100_000);
        assert_eq!(extreme.tempo_change_ratio, 1.0);
        assert_eq!(extreme.tempo_confirm_windows, 64);
        assert_eq!(extreme.transition_guard_s, 120.0);
        assert_eq!(extreme.min_take_hits, 100_000);
        assert!(extreme.min_bpm < extreme.max_bpm);
    }
}
