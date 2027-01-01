//! Dynamics analysis: velocity statistics, ghost notes and hand symmetry.
//!
//! Everything in this module is pure and deterministic. It mirrors the
//! Python `drum_bench.analysis.dynamics` module.

use crate::models::{AccentTapSplit, DynamicMetrics, HitEvent, PadStats, TimingHitResult};
use std::collections::BTreeMap;

pub const VELOCITY_MIN: i32 = 1;
pub const VELOCITY_MAX: i32 = 127;

/// Minimum per-pad hits before an automatic accent/tap split is attempted.
pub const MIN_SPLIT_HITS: i32 = 8;

/// Minimum snare hits before velocity bands are calibrated from the data.
pub const MIN_CALIBRATION_HITS: usize = 16;

/// Minimum share of hits each side of an automatic split must hold.
pub const MIN_CLUSTER_SHARE: f64 = 0.20;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn population_std(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let avg = mean(values);
    let variance = values
        .iter()
        .map(|value| {
            let diff = value - avg;
            diff * diff
        })
        .sum::<f64>()
        / values.len() as f64;
    variance.sqrt()
}

fn percentile_sorted(data: &[f64], p: f64) -> f64 {
    if p <= 0.0 {
        return data[0];
    }
    if p >= 100.0 {
        return data[data.len() - 1];
    }
    let rank = (data.len() - 1) as f64 * p / 100.0;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    if lower == upper {
        return data[lower];
    }
    let fraction = rank - lower as f64;
    data[lower] + (data[upper] - data[lower]) * fraction
}

/// Return the *p*-th percentile (0..100) using linear interpolation.
///
/// Values outside `0..=100` are clamped by returning the minimum or maximum.
/// Returns an error when `values` is empty.
pub fn percentile(values: &[f64], p: f64) -> Result<f64, String> {
    if values.is_empty() {
        return Err("percentile() requires at least one value".to_string());
    }
    let mut data: Vec<f64> = values.iter().map(|value| *value as f64).collect();
    data.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    Ok(percentile_sorted(&data, p))
}

/// Return the raw Otsu boundary (highest velocity of the quiet cluster).
///
/// No sample-count or cluster-share guards are applied here; callers add the
/// guards appropriate for their use case.
pub fn otsu_candidate(values: &[i32]) -> Option<i32> {
    let mut histogram = vec![0usize; (VELOCITY_MAX + 1) as usize];
    for value in values {
        let clamped = (*value).clamp(VELOCITY_MIN, VELOCITY_MAX);
        histogram[clamped as usize] += 1;
    }

    let total = values.len() as f64;
    let sum_all: f64 = histogram
        .iter()
        .enumerate()
        .map(|(index, count)| index as f64 * *count as f64)
        .sum();
    let mut sum_background = 0.0;
    let mut weight_background = 0usize;
    let mut best_variance = -1.0;
    let mut best_threshold: Option<i32> = None;

    for threshold in VELOCITY_MIN..VELOCITY_MAX {
        weight_background += histogram[threshold as usize];
        if weight_background == 0 {
            continue;
        }
        let weight_foreground = values.len() - weight_background;
        if weight_foreground == 0 {
            break;
        }
        sum_background += threshold as f64 * histogram[threshold as usize] as f64;
        let weight_background_f = weight_background as f64;
        let weight_foreground_f = weight_foreground as f64;
        let mean_background = sum_background / weight_background_f;
        let mean_foreground = (sum_all - sum_background) / weight_foreground_f;
        let between = weight_background_f
            * weight_foreground_f
            * (mean_background - mean_foreground).powi(2);
        if between > best_variance {
            best_variance = between;
            best_threshold = Some(threshold);
        }
    }

    if total <= 0.0 {
        return None;
    }
    best_threshold
}

/// Return the velocity that best splits *velocities* into two clusters.
///
/// Ghost notes and backbeats are two populations on the same pad, so the
/// boundary between them belongs on the player's own velocity curve rather
/// than at a fixed MIDI velocity. Returns `None` when the sample is too small
/// or too lopsided for a split to mean anything.
pub fn otsu_threshold(velocities: &[i32]) -> Option<i32> {
    let values: Vec<i32> = velocities
        .iter()
        .map(|value| (*value).clamp(VELOCITY_MIN, VELOCITY_MAX))
        .collect();
    if values.len() < MIN_CALIBRATION_HITS {
        return None;
    }

    let best_threshold = otsu_candidate(&values)?;
    let below = values
        .iter()
        .filter(|value| **value < best_threshold)
        .count();
    let above = values.len() - below;
    let minimum = values.len() as f64 * MIN_CLUSTER_SHARE;
    if (below as f64) < minimum || (above as f64) < minimum {
        return None;
    }
    Some(best_threshold)
}

/// True when *split* sits in a real valley between two separated peaks.
///
/// Otsu always returns *a* threshold, even for a single hump, and a unimodal
/// session then gets ~70% of its hits labelled "ghost". Require the two sides
/// to have distinct peaks separated by a sustained gap before trusting it.
pub fn is_bimodal(values: &[i32], split: i32) -> bool {
    let mut histogram = vec![0usize; (VELOCITY_MAX + 1) as usize];
    for value in values {
        let clamped = (*value).clamp(VELOCITY_MIN, VELOCITY_MAX);
        histogram[clamped as usize] += 1;
    }

    let left_start = VELOCITY_MIN;
    let left_end = split.min(VELOCITY_MAX - 1);
    let right_start = (split + 1).max(VELOCITY_MIN + 1);
    let right_end = VELOCITY_MAX;

    if left_end < left_start || right_start > right_end {
        return false;
    }

    // Python's `max` keeps the first maximum in ascending order (lowest
    // velocity), so pick peaks explicitly rather than using a last-wins max.
    let mut left_peak = left_start;
    let mut left_count = histogram[left_peak as usize];
    for index in left_start..=left_end {
        let count = histogram[index as usize];
        if count > left_count {
            left_count = count;
            left_peak = index;
        }
    }

    let mut right_peak = right_start;
    let mut right_count = histogram[right_peak as usize];
    for index in right_start..=right_end {
        let count = histogram[index as usize];
        if count > right_count {
            right_count = count;
            right_peak = index;
        }
    }

    if left_count == 0 || right_count == 0 {
        return false;
    }
    // The louder cluster must be clearly louder, not a shoulder of the same hump.
    if (right_peak as f64) < (left_peak as f64) * 1.5 {
        return false;
    }
    let valley = histogram[left_peak as usize..=right_peak as usize]
        .iter()
        .copied()
        .min()
        .unwrap_or(0);
    let peak_min = left_count.min(right_count) as f64;
    (valley as f64) <= 0.20 * peak_min
}

/// Public wrapper around the internal valley test for a split point.
pub fn is_bimodal_split(velocities: &[i32], split: i32) -> bool {
    is_bimodal(velocities, split)
}

/// Return `(ghost, backbeat_min, backbeat_max)` for a kit/player.
///
/// Explicit arguments always win. When the player's snare velocities form two
/// clear clusters (ghosts plus backbeats) the boundary comes from an Otsu
/// split. A single-hump distribution has no ghost population to find, so the
/// bands are placed relative to the player's own 90th percentile instead:
/// ghost below `0.60 x p90`, backbeat from `0.85 x p90`, accent above. The
/// GM-style defaults are used when there are too few hits to calibrate.
pub fn calibrate_velocity_bands(
    snare_velocities: &[i32],
    ghost_threshold: Option<i32>,
    backbeat_min: Option<i32>,
    backbeat_max: Option<i32>,
) -> (i32, i32, i32) {
    let values: Vec<i32> = snare_velocities.to_vec();
    let split = if ghost_threshold.is_none() {
        otsu_threshold(&values)
    } else {
        None
    };
    if let Some(split) = split {
        if is_bimodal(&values, split) {
            let loud: Vec<f64> = values
                .iter()
                .filter(|value| **value >= split)
                .map(|value| *value as f64)
                .collect();
            let ghost = split;
            let mut low = match backbeat_min {
                Some(value) => value,
                None => {
                    let p25 = percentile_sorted(&sorted_copy(&loud), 25.0);
                    p25.round_ties_even() as i32
                }
            };
            let mut high = match backbeat_max {
                Some(value) => value,
                None => {
                    let p90 = percentile_sorted(&sorted_copy(&loud), 90.0);
                    p90.round_ties_even() as i32
                }
            };
            low = low.max(ghost + 1);
            high = high.max(low);
            return (ghost, low, high);
        }
    }

    if values.is_empty() || values.len() < MIN_CALIBRATION_HITS {
        let ghost = ghost_threshold.unwrap_or(35);
        let low = backbeat_min.unwrap_or(90);
        let high = backbeat_max.unwrap_or(120);
        return (ghost, low, high);
    }

    let velocity_floats: Vec<f64> = values.iter().map(|value| *value as f64).collect();
    let reference = percentile(&velocity_floats, 90.0).unwrap_or(0.0);
    let ghost = match ghost_threshold {
        Some(value) => value,
        None => (0.60 * reference).round_ties_even().max((VELOCITY_MIN + 1) as f64) as i32,
    };
    let low = match backbeat_min {
        Some(value) => value,
        None => (0.85 * reference)
            .round_ties_even()
            .max((ghost + 1) as f64) as i32,
    };
    let high = match backbeat_max {
        Some(value) => value,
        None => ((1.10 * reference).round_ties_even().min(VELOCITY_MAX as f64))
            .max(low as f64) as i32,
    };
    (ghost, low, high)
}

fn sorted_copy(values: &[f64]) -> Vec<f64> {
    let mut data = values.to_vec();
    data.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    data
}

fn unsplit(pad: &str, count: usize) -> AccentTapSplit {
    AccentTapSplit {
        pad: pad.to_string(),
        threshold: None,
        accent_count: 0,
        tap_count: count,
        accent_avg: None,
        tap_avg: None,
        ratio: None,
        spread: None,
        bimodal: false,
    }
}

/// Separate one pad's velocities into accent and tap populations.
///
/// Velocities are clamped to the MIDI range `1..=127`. With no explicit
/// *threshold*, an Otsu split is accepted only when it is genuinely bimodal;
/// otherwise the pad is returned unsplit. An explicit threshold is always
/// used for classification, but `bimodal` still reports whether that
/// boundary lies in a real valley.
///
/// The returned `pad` is empty; [`compute_accent_tap_by_pad`] fills it in.
/// When either side would be empty, the result is the canonical unsplit
/// shape (`threshold=None`, all taps) so callers never see a one-sided
/// "split".
///
/// Returns an error if `min_count` is below 1 or `threshold` is outside
/// `0..=127`.
pub fn split_accent_tap(
    velocities: &[i32],
    threshold: Option<i32>,
    min_count: i32,
) -> Result<AccentTapSplit, String> {
    if min_count < 1 {
        return Err(format!(
            "min_count must be an integer >= 1, got {min_count}"
        ));
    }

    let values: Vec<i32> = velocities
        .iter()
        .map(|value| (*value).clamp(VELOCITY_MIN, VELOCITY_MAX))
        .collect();
    if values.len() < min_count as usize {
        return Ok(unsplit("", values.len()));
    }

    let (split, bimodal) = if let Some(threshold) = threshold {
        if !(0..=VELOCITY_MAX).contains(&threshold) {
            return Err(format!(
                "threshold must be in 0..127, got {threshold}"
            ));
        }
        let split = threshold;
        let bimodal = is_bimodal_split(&values, split);
        (split, bimodal)
    } else {
        // Use the raw Otsu boundary: the public `otsu_threshold` also requires
        // 20% of samples on each side, which rejects a clean two-population pad
        // where no hit sits below the quiet cluster's peak.
        let Some(candidate) = otsu_candidate(&values) else {
            return Ok(unsplit("", values.len()));
        };
        // Otsu in this module returns the highest velocity of the quieter
        // cluster (its between-class score plateaus through the gap). Shift by
        // one so the split is the first accent velocity, matching the
        // documented `accent = velocity >= threshold` rule.
        let split = candidate + 1;
        if split > VELOCITY_MAX || !is_bimodal_split(&values, split) {
            return Ok(unsplit("", values.len()));
        }
        (split, true)
    };

    let accents: Vec<f64> = values
        .iter()
        .filter(|value| **value >= split)
        .map(|value| *value as f64)
        .collect();
    let taps: Vec<f64> = values
        .iter()
        .filter(|value| **value < split)
        .map(|value| *value as f64)
        .collect();
    if accents.is_empty() || taps.is_empty() {
        return Ok(unsplit("", values.len()));
    }

    let accent_avg = mean(&accents);
    let tap_avg = mean(&taps);
    Ok(AccentTapSplit {
        pad: String::new(),
        threshold: Some(split),
        accent_count: accents.len(),
        tap_count: taps.len(),
        accent_avg: Some(accent_avg),
        tap_avg: Some(tap_avg),
        ratio: if tap_avg > 0.0 {
            Some(accent_avg / tap_avg)
        } else {
            None
        },
        spread: Some(accent_avg - tap_avg),
        bimodal,
    })
}

/// Run [`split_accent_tap`] per pad, sorted by pad name.
///
/// Non-bimodal pads are included so the report can show that a pad was
/// examined and did not separate into accents and taps.
pub fn compute_accent_tap_by_pad(
    hits: &[HitEvent],
    min_count: i32,
) -> Result<BTreeMap<String, AccentTapSplit>, String> {
    let mut grouped: BTreeMap<String, Vec<i32>> = BTreeMap::new();
    for event in hits {
        grouped
            .entry(event.pad.clone())
            .or_default()
            .push(event.velocity);
    }

    let mut splits = BTreeMap::new();
    for (pad, velocities) in grouped {
        let mut split = split_accent_tap(&velocities, None, min_count)?;
        split.pad = pad.clone();
        splits.insert(pad, split);
    }
    Ok(splits)
}

/// Build a histogram over the MIDI note-on velocity range `[1..127]`.
///
/// Returns an error when `bins` is not positive.
pub fn histogram(velocities: &[i32], bins: i32) -> Result<Vec<usize>, String> {
    if bins <= 0 {
        return Err("bins must be positive".to_string());
    }
    let mut counts = vec![0usize; bins as usize];
    for velocity in velocities {
        let clamped = (*velocity).clamp(VELOCITY_MIN, VELOCITY_MAX);
        let index =
            ((clamped - VELOCITY_MIN) as i64 * bins as i64 / VELOCITY_MAX as i64)
                .min((bins - 1) as i64) as usize;
        counts[index] += 1;
    }
    Ok(counts)
}

/// Aggregate velocity statistics per pad.
///
/// The histogram spans the MIDI note-on velocity range `[1..127]` across
/// *bins* equal buckets. The returned mapping is sorted by pad name.
pub fn compute_pad_stats(
    events: &[HitEvent],
    bins: i32,
) -> Result<BTreeMap<String, PadStats>, String> {
    if bins <= 0 {
        return Err("bins must be positive".to_string());
    }

    let mut grouped: BTreeMap<String, Vec<&HitEvent>> = BTreeMap::new();
    for event in events {
        grouped.entry(event.pad.clone()).or_default().push(event);
    }

    let mut stats = BTreeMap::new();
    for (pad, pad_events) in grouped {
        let velocities: Vec<i32> = pad_events.iter().map(|event| event.velocity).collect();
        let velocity_floats: Vec<f64> = velocities.iter().map(|value| *value as f64).collect();
        let vel_min = *velocities.iter().min().unwrap_or(&0);
        let vel_max = *velocities.iter().max().unwrap_or(&0);
        stats.insert(
            pad.clone(),
            PadStats {
                pad,
                group: pad_events[0].group.clone(),
                hit_count: velocities.len(),
                vel_min,
                vel_avg: mean(&velocity_floats),
                vel_p10: percentile(&velocity_floats, 10.0)?,
                vel_p90: percentile(&velocity_floats, 90.0)?,
                vel_max,
                histogram: histogram(&velocities, bins)?,
            },
        );
    }
    Ok(stats)
}

fn coefficient_of_variation(iois: &[f64]) -> f64 {
    if iois.is_empty() {
        return 0.0;
    }
    let avg = mean(iois);
    if avg <= 0.0 {
        return 0.0;
    }
    population_std(iois) / avg
}

/// Find contiguous rapid same-group runs of consistent spacing.
///
/// A run breaks whenever an IOI exceeds *max_ioi_ms* or adding it would push
/// the run's IOI coefficient of variation above *max_cv*. Such runs are the
/// raw material for free-play alternating-stroke symmetry analysis.
///
/// Returns an error when `min_run_len` is below 2.
pub fn detect_alternating_runs(
    events: &[HitEvent],
    group: &str,
    max_ioi_ms: f64,
    max_cv: f64,
    min_run_len: i32,
) -> Result<Vec<Vec<HitEvent>>, String> {
    if min_run_len < 2 {
        return Err("min_run_len must be at least 2".to_string());
    }

    let mut ordered: Vec<HitEvent> = events
        .iter()
        .filter(|event| event.group == group)
        .cloned()
        .collect();
    ordered.sort_by_key(|event| event.timestamp_ns);
    if ordered.is_empty() {
        return Ok(Vec::new());
    }

    let mut runs: Vec<Vec<HitEvent>> = Vec::new();
    let mut current: Vec<HitEvent> = vec![ordered[0].clone()];
    let mut iois: Vec<f64> = Vec::new();

    for pair in ordered.windows(2) {
        let previous = &pair[0];
        let event = &pair[1];
        let ioi = (event.timestamp_ns - previous.timestamp_ns) as f64 / 1_000_000.0;
        if ioi <= 0.0 || ioi > max_ioi_ms {
            runs.push(current);
            current = vec![event.clone()];
            iois = Vec::new();
            continue;
        }

        let mut candidate_iois = iois.clone();
        candidate_iois.push(ioi);
        if coefficient_of_variation(&candidate_iois) <= max_cv {
            current.push(event.clone());
            iois = candidate_iois;
        } else {
            runs.push(current);
            // Start a fresh run from the previous hit so a single outlier
            // spacing does not throw away the pair that just formed.
            current = vec![previous.clone(), event.clone()];
            iois = vec![ioi];
        }
    }

    runs.push(current);
    let min_len = min_run_len as usize;
    Ok(runs
        .into_iter()
        .filter(|run| run.len() >= min_len)
        .collect())
}

/// Compute snare velocity-band counts and stroke symmetry.
///
/// Velocity bands for `group == "snare"`:
///
/// * ghost: `velocity < ghost_threshold`
/// * soft: `ghost_threshold <= velocity < backbeat_min`
/// * backbeat: `backbeat_min <= velocity <= backbeat_max`
/// * accent: `velocity > backbeat_max`
///
/// When a threshold is left as `None` the bands are calibrated from the
/// player's own snare velocities (see [`calibrate_velocity_bands`]), so a kit
/// whose backbeats peak at 70 is not judged against a GM velocity curve that
/// peaks at 120.
///
/// `dynamic_spread` is `p90 - p10` across snare hits (falling back to all
/// hits when the session has no snare hits).
///
/// Free-play `hand_balance_ratio` is always `None`: with a single pad and no
/// sticking labels there is no way to know which hand played a stroke, and
/// guessing from stroke order invents a number. What *is* measurable on
/// single-pad runs is stroke symmetry — the velocity of each trailing stroke
/// relative to the leading stroke — exposed as `stroke_symmetry`. Drill mode,
/// which carries explicit sticking, is where real L/R balance lives.
pub fn compute_dynamic_metrics(
    events: &[HitEvent],
    ghost_threshold: Option<i32>,
    backbeat_min: Option<i32>,
    backbeat_max: Option<i32>,
) -> DynamicMetrics {
    let snare_hits: Vec<&HitEvent> = events
        .iter()
        .filter(|event| event.group == "snare")
        .collect();
    let snare_count = snare_hits.len();
    let snare_velocities: Vec<i32> = snare_hits.iter().map(|event| event.velocity).collect();
    let (ghost_cut, backbeat_low, backbeat_high) = calibrate_velocity_bands(
        &snare_velocities,
        ghost_threshold,
        backbeat_min,
        backbeat_max,
    );

    let mut ghost_hits = 0usize;
    let mut soft_hits = 0usize;
    let mut backbeat_hits = 0usize;
    let mut accent_hits = 0usize;
    for event in &snare_hits {
        let velocity = event.velocity;
        if velocity < ghost_cut {
            ghost_hits += 1;
        }
        if ghost_cut <= velocity && velocity < backbeat_low {
            soft_hits += 1;
        }
        if backbeat_low <= velocity && velocity <= backbeat_high {
            backbeat_hits += 1;
        }
        if velocity > backbeat_high {
            accent_hits += 1;
        }
    }

    let ghost_ratio = if snare_count > 0 {
        ghost_hits as f64 / snare_count as f64
    } else {
        0.0
    };

    let spread_source: Vec<f64> = if !snare_hits.is_empty() {
        snare_hits
            .iter()
            .map(|event| event.velocity as f64)
            .collect()
    } else {
        events.iter().map(|event| event.velocity as f64).collect()
    };
    let dynamic_spread = if spread_source.is_empty() {
        0.0
    } else {
        let p90 = percentile_sorted(&sorted_copy(&spread_source), 90.0);
        let p10 = percentile_sorted(&sorted_copy(&spread_source), 10.0);
        p90 - p10
    };

    let runs = detect_alternating_runs(events, "snare", 250.0, 0.25, 4).unwrap_or_default();
    let mut leading: Vec<f64> = Vec::new();
    let mut trailing: Vec<f64> = Vec::new();
    for run in &runs {
        for (index, event) in run.iter().enumerate() {
            if index % 2 == 0 {
                leading.push(event.velocity as f64);
            } else {
                trailing.push(event.velocity as f64);
            }
        }
    }

    let mut stroke_symmetry: Option<f64> = None;
    if !leading.is_empty() && !trailing.is_empty() {
        let leading_avg = mean(&leading);
        let trailing_avg = mean(&trailing);
        if leading_avg > 0.0 {
            stroke_symmetry = Some(trailing_avg / leading_avg);
        }
    }

    DynamicMetrics {
        snare_hits: snare_count,
        ghost_hits,
        soft_hits,
        backbeat_hits,
        accent_hits,
        ghost_ratio,
        dynamic_spread,
        hand_balance_ratio: None,
        left_avg_vel: None,
        right_avg_vel: None,
        alternating_runs: runs.len(),
        stroke_symmetry,
        alternating_strokes: leading.len() + trailing.len(),
        ghost_threshold: ghost_cut,
        backbeat_min: backbeat_low,
        backbeat_max: backbeat_high,
    }
}

/// Return `(ratio_L_over_R, left_avg_vel, right_avg_vel)`.
///
/// Only matched results whose slot has explicit `"L"`/`"R"` sticking are
/// used. Any component is `None` when the corresponding hand has no hits;
/// the ratio additionally requires a non-zero right-hand average.
pub fn compute_sticking_hand_balance(
    results: &[TimingHitResult],
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let mut left: Vec<f64> = Vec::new();
    let mut right: Vec<f64> = Vec::new();
    for result in results {
        let Some(slot) = result.slot.as_ref() else {
            continue;
        };
        let Some(hit) = result.hit.as_ref() else {
            continue;
        };
        match slot.step.sticking.as_str() {
            "L" => left.push(hit.velocity as f64),
            "R" => right.push(hit.velocity as f64),
            _ => {}
        }
    }

    let left_avg = if left.is_empty() {
        None
    } else {
        Some(mean(&left))
    };
    let right_avg = if right.is_empty() {
        None
    } else {
        Some(mean(&right))
    };
    let ratio = match (left_avg, right_avg) {
        (Some(left), Some(right)) if right != 0.0 => Some(left / right),
        _ => None,
    };
    (ratio, left_avg, right_avg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{GridSlot, PatternStep};

    fn make_hit(t_ms: f64, velocity: i32, pad: &str, group: &str) -> HitEvent {
        HitEvent {
            timestamp_ns: (t_ms * 1_000_000.0) as i64,
            session_time_s: t_ms / 1000.0,
            note: 38,
            velocity,
            pad: pad.to_string(),
            group: group.to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }
    }

    fn make_snare(t_ms: f64, velocity: i32) -> HitEvent {
        make_hit(t_ms, velocity, "snare_head", "snare")
    }

    fn two_peaks() -> Vec<i32> {
        let mut values = vec![20; 8];
        values.extend(vec![100; 8]);
        values
    }

    fn make_result(sticking: &str, velocity: Option<i32>) -> TimingHitResult {
        let slot = GridSlot {
            slot_index: 0,
            bar_index: 0,
            expected_ns: 0,
            step: PatternStep {
                bar_offset_beats: 0.0,
                subdivision_index: 0,
                target_group: "snare".to_string(),
                target_pad: "snare_head".to_string(),
                sticking: sticking.to_string(),
                accent: false,
                midi_note: 38,
                cue_velocity: 76,
            },
        };
        TimingHitResult {
            slot: Some(slot),
            hit: velocity.map(|value| make_snare(0.0, value)),
            delta_ms: Some(0.0),
            classification: "tight".to_string(),
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn percentile_linear_interpolation() {
        assert_close(percentile(&[0.0, 10.0], 50.0).unwrap(), 5.0);
        assert_close(percentile(&[1.0, 2.0, 3.0, 4.0], 25.0).unwrap(), 1.75);
        assert_close(percentile(&[4.0, 2.0, 1.0, 3.0], 0.0).unwrap(), 1.0);
        assert_close(percentile(&[1.0, 2.0, 3.0, 4.0], 100.0).unwrap(), 4.0);
        assert_close(percentile(&[42.0], 90.0).unwrap(), 42.0);
        // Out-of-range percentiles clamp to the extremes.
        assert_close(percentile(&[1.0, 5.0], -5.0).unwrap(), 1.0);
        assert_close(percentile(&[1.0, 5.0], 150.0).unwrap(), 5.0);
    }

    #[test]
    fn percentile_empty_raises() {
        let error = percentile(&[], 50.0).unwrap_err();
        assert!(error.contains("requires at least one value"), "{error}");
    }

    #[test]
    fn otsu_candidate_and_threshold() {
        let two_peaks = two_peaks();
        let raw = otsu_candidate(&two_peaks);
        assert_eq!(raw, Some(20));

        // Too few samples.
        assert_eq!(otsu_threshold(&[20, 100]), None);

        // Pure two-population sample has no hits below the quiet peak, so the
        // public guard rejects it while the raw candidate still finds it.
        assert_eq!(otsu_threshold(&two_peaks), None);

        let values: Vec<i32> = [10, 15, 20, 25]
            .iter()
            .flat_map(|value| vec![*value; 4])
            .chain([90, 100, 110, 120].iter().flat_map(|value| vec![*value; 4]))
            .collect();
        assert_eq!(otsu_candidate(&values), Some(25));
        assert_eq!(otsu_threshold(&values), Some(25));

        // Lopsided: all values identical, no split.
        assert_eq!(otsu_threshold(&vec![80; 16]), None);
    }

    #[test]
    fn is_bimodal_valley_checks() {
        let two_peaks = two_peaks();
        assert!(is_bimodal(&two_peaks, 60));
        assert!(is_bimodal_split(&two_peaks, 60));
        assert!(!is_bimodal_split(&vec![80; 16], 60));

        // Tight clusters either side of 80 still form a real valley.
        assert!(is_bimodal_split(&[60, 70, 90, 100], 80));
        assert!(!is_bimodal_split(&[60, 62, 64, 66, 68, 70, 72, 74], 70));

        // Out-of-range split points are rejected defensively.
        assert!(!is_bimodal(&two_peaks, 0));
        assert!(!is_bimodal(&two_peaks, 127));
    }

    #[test]
    fn calibrate_velocity_bands_defaults_and_overrides() {
        // Too few hits: GM defaults.
        assert_eq!(calibrate_velocity_bands(&[], None, None, None), (35, 90, 120));
        assert_eq!(
            calibrate_velocity_bands(&[20, 100, 20, 100], None, None, None),
            (35, 90, 120)
        );
        // Explicit arguments always win.
        assert_eq!(
            calibrate_velocity_bands(
                &[20, 100],
                Some(30),
                Some(80),
                Some(110)
            ),
            (30, 80, 110)
        );
    }

    #[test]
    fn calibrate_velocity_bands_bimodal_and_unimodal() {
        let bimodal: Vec<i32> = [10, 15, 20, 25]
            .iter()
            .flat_map(|value| vec![*value; 4])
            .chain([90, 100, 110, 120].iter().flat_map(|value| vec![*value; 4]))
            .collect();
        assert_eq!(
            calibrate_velocity_bands(&bimodal, None, None, None),
            (25, 90, 120)
        );
        assert_eq!(
            calibrate_velocity_bands(&bimodal, None, Some(80), Some(105)),
            (25, 80, 105)
        );
        // Backbeat bounds are clamped above the ghost threshold.
        assert_eq!(
            calibrate_velocity_bands(&bimodal, None, Some(20), Some(10)),
            (25, 26, 26)
        );

        // Flat 16-hit sample uses the percentile curve.
        assert_eq!(
            calibrate_velocity_bands(&vec![80; 16], None, None, None),
            (48, 68, 88)
        );
        // Consecutive unimodal sample: Otsu candidate is rejected by valley test.
        let consecutive: Vec<i32> = (60..76).collect();
        assert_eq!(
            calibrate_velocity_bands(&consecutive, None, None, None),
            (44, 62, 81)
        );
        // Explicit band values win in the calibrated branch.
        assert_eq!(
            calibrate_velocity_bands(&vec![80; 16], Some(30), Some(75), Some(100)),
            (30, 75, 100)
        );
    }

    #[test]
    fn histogram_and_pad_stats() {
        let events = vec![
            make_snare(0.0, 20),
            make_snare(100.0, 40),
            make_snare(200.0, 60),
            make_snare(300.0, 80),
            make_snare(400.0, 100),
            make_hit(500.0, 100, "kick", "kick"),
        ];
        let stats = compute_pad_stats(&events, 8).unwrap();
        let pads: Vec<&String> = stats.keys().collect();
        assert_eq!(pads, vec!["kick", "snare_head"]);

        let snare = stats.get("snare_head").unwrap();
        assert_eq!(snare.pad, "snare_head");
        assert_eq!(snare.group, "snare");
        assert_eq!(snare.hit_count, 5);
        assert_eq!(snare.vel_min, 20);
        assert_eq!(snare.vel_max, 100);
        assert_close(snare.vel_avg, 60.0);
        assert_close(snare.vel_p10, 28.0);
        assert_close(snare.vel_p90, 92.0);
        assert_eq!(snare.histogram, vec![0, 1, 1, 1, 1, 0, 1, 0]);
        assert_eq!(snare.histogram.iter().sum::<usize>(), 5);

        let kick = stats.get("kick").unwrap();
        assert_eq!(kick.hit_count, 1);
        assert_eq!(kick.histogram, vec![0, 0, 0, 0, 0, 0, 1, 0]);

        assert!(compute_pad_stats(&[], 0).unwrap_err().contains("bins"));
        assert!(compute_pad_stats(&[], -1).unwrap_err().contains("bins"));
        assert!(histogram(&[20], 0).is_err());

        // Out-of-range velocities clamp into the outermost buckets.
        let clamped = histogram(&[0, 200], 8).unwrap();
        assert_eq!(clamped, vec![1, 0, 0, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn detect_alternating_runs_splits_on_large_gap() {
        let times = [0.0, 125.0, 250.0, 1000.0, 1125.0, 1250.0, 1375.0];
        let events: Vec<HitEvent> = times
            .iter()
            .enumerate()
            .map(|(index, time)| make_snare(*time, 100 - index as i32))
            .collect();

        let runs = detect_alternating_runs(&events, "snare", 250.0, 0.25, 4).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0][0].timestamp_ns, events[3].timestamp_ns);
        assert_eq!(runs[0].len(), 4);
    }

    #[test]
    fn detect_alternating_runs_filters_groups_and_short_runs() {
        let kicks: Vec<HitEvent> = (0..6)
            .map(|index| make_hit(index as f64 * 125.0, 80, "kick", "kick"))
            .collect();
        assert!(detect_alternating_runs(&kicks, "snare", 250.0, 0.25, 4)
            .unwrap()
            .is_empty());

        let short: Vec<HitEvent> = (0..3)
            .map(|index| make_snare(index as f64 * 125.0, 80))
            .collect();
        assert!(detect_alternating_runs(&short, "snare", 250.0, 0.25, 4)
            .unwrap()
            .is_empty());

        // Input order does not matter; runs are sorted chronologically.
        let unordered = vec![make_snare(375.0, 80), make_snare(0.0, 80), make_snare(250.0, 80), make_snare(125.0, 80)];
        let runs = detect_alternating_runs(&unordered, "snare", 250.0, 0.25, 4).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0][0].timestamp_ns, 0);

        assert!(
            detect_alternating_runs(&short, "snare", 250.0, 0.25, 1)
                .unwrap_err()
                .contains("min_run_len")
        );
    }

    #[test]
    fn detect_alternating_runs_breaks_on_irregular_spacing() {
        // 100 ms, then a 200 ms outlier pushes the CV well above 0.25 and
        // starts a new run from the previous hit.
        let times = [0.0, 100.0, 300.0, 325.0, 350.0, 375.0];
        let events: Vec<HitEvent> = times
            .iter()
            .map(|time| make_snare(*time, 80))
            .collect();
        let runs = detect_alternating_runs(&events, "snare", 250.0, 0.25, 4).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].len(), 4);
        assert_eq!(runs[0][0].timestamp_ns, events[2].timestamp_ns);
    }

    #[test]
    fn compute_dynamic_metrics_velocity_bands_and_spread() {
        let velocities = [20, 25, 50, 60, 100, 110, 125];
        let events: Vec<HitEvent> = velocities
            .iter()
            .enumerate()
            .map(|(index, velocity)| make_snare(index as f64 * 1000.0, *velocity))
            .collect();

        let metrics = compute_dynamic_metrics(&events, None, None, None);
        assert_eq!(metrics.snare_hits, 7);
        assert_eq!(metrics.ghost_hits, 2);
        assert_eq!(metrics.soft_hits, 2);
        assert_eq!(metrics.backbeat_hits, 2);
        assert_eq!(metrics.accent_hits, 1);
        assert_close(metrics.ghost_ratio, 2.0 / 7.0);
        assert_close(metrics.dynamic_spread, 93.0);
        assert_eq!(metrics.alternating_runs, 0);
        assert!(metrics.hand_balance_ratio.is_none());
        assert!(metrics.left_avg_vel.is_none());
        assert!(metrics.right_avg_vel.is_none());
        assert_eq!(metrics.ghost_threshold, 35);
        assert_eq!(metrics.backbeat_min, 90);
        assert_eq!(metrics.backbeat_max, 120);
    }

    #[test]
    fn compute_dynamic_metrics_falls_back_to_all_hits_for_spread() {
        let events = vec![
            make_hit(0.0, 10, "kick", "kick"),
            make_hit(1000.0, 90, "kick", "kick"),
        ];
        let metrics = compute_dynamic_metrics(&events, None, None, None);
        assert_eq!(metrics.snare_hits, 0);
        assert_close(metrics.ghost_ratio, 0.0);
        assert_close(metrics.dynamic_spread, 64.0);
    }

    #[test]
    fn compute_dynamic_metrics_empty() {
        let metrics = compute_dynamic_metrics(&[], None, None, None);
        assert_eq!(metrics.snare_hits, 0);
        assert_close(metrics.ghost_ratio, 0.0);
        assert_close(metrics.dynamic_spread, 0.0);
        assert!(metrics.hand_balance_ratio.is_none());
    }

    #[test]
    fn alternating_runs_expose_stroke_symmetry_not_hands() {
        let events: Vec<HitEvent> = (0..5)
            .map(|index| {
                let velocity = if index % 2 == 0 { 100 } else { 80 };
                make_snare(index as f64 * 125.0, velocity)
            })
            .collect();

        let runs = detect_alternating_runs(&events, "snare", 250.0, 0.25, 4).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].len(), events.len());

        let metrics = compute_dynamic_metrics(&events, None, None, None);
        assert_eq!(metrics.alternating_runs, 1);
        assert!(metrics.hand_balance_ratio.is_none());
        assert!(metrics.left_avg_vel.is_none());
        assert!(metrics.right_avg_vel.is_none());
        assert_close(metrics.stroke_symmetry.unwrap(), 0.8);
        assert_eq!(metrics.alternating_strokes, 5);
        assert_close(metrics.dynamic_spread, 20.0);
    }

    #[test]
    fn compute_dynamic_metrics_uses_explicit_bands() {
        let events: Vec<HitEvent> = [10, 50, 80, 100, 130]
            .iter()
            .enumerate()
            .map(|(index, velocity)| make_snare(index as f64 * 1000.0, *velocity))
            .collect();
        let metrics = compute_dynamic_metrics(&events, Some(40), Some(70), Some(110));
        assert_eq!(metrics.ghost_threshold, 40);
        assert_eq!(metrics.backbeat_min, 70);
        assert_eq!(metrics.backbeat_max, 110);
        assert_eq!(metrics.ghost_hits, 1);
        assert_eq!(metrics.soft_hits, 1);
        assert_eq!(metrics.backbeat_hits, 2);
        assert_eq!(metrics.accent_hits, 1);
    }

    #[test]
    fn compute_sticking_hand_balance_matches_and_missing() {
        let results = vec![
            make_result("L", Some(70)),
            make_result("R", Some(100)),
            make_result("L", Some(90)),
        ];
        let (ratio, left_avg, right_avg) = compute_sticking_hand_balance(&results);
        assert_close(left_avg.unwrap(), 80.0);
        assert_close(right_avg.unwrap(), 100.0);
        assert_close(ratio.unwrap(), 0.8);

        let (ratio, left, right) = compute_sticking_hand_balance(&[]);
        assert!(ratio.is_none());
        assert!(left.is_none());
        assert!(right.is_none());

        // Missed hits and non L/R sticking are ignored.
        let mixed = vec![
            make_result("L", Some(60)),
            make_result("R", None),
            make_result("F", Some(90)),
            TimingHitResult {
                slot: None,
                hit: Some(make_snare(0.0, 100)),
                delta_ms: None,
                classification: "extra".to_string(),
            },
        ];
        let (ratio, left, right) = compute_sticking_hand_balance(&mixed);
        assert_close(left.unwrap(), 60.0);
        assert!(right.is_none());
        assert!(ratio.is_none());
    }

    #[test]
    fn split_accent_tap_finds_bimodal_populations() {
        let velocities = two_peaks();
        let split = split_accent_tap(&velocities, None, MIN_SPLIT_HITS).unwrap();
        assert_eq!(split.pad, "");
        assert!(split.bimodal);
        let threshold = split.threshold.unwrap();
        assert!(threshold > 20 && threshold <= 100);
        assert_eq!(split.accent_count, 8);
        assert_eq!(split.tap_count, 8);
        assert_close(split.accent_avg.unwrap(), 100.0);
        assert_close(split.tap_avg.unwrap(), 20.0);
        assert_close(split.ratio.unwrap(), 5.0);
        assert_close(split.spread.unwrap(), 80.0);
    }

    #[test]
    fn split_accent_tap_unimodal_has_no_split() {
        let split = split_accent_tap(&vec![80; 16], None, MIN_SPLIT_HITS).unwrap();
        assert_eq!(split.threshold, None);
        assert_eq!(split.accent_count, 0);
        assert_eq!(split.tap_count, 16);
        assert_eq!(split.accent_avg, None);
        assert_eq!(split.tap_avg, None);
        assert_eq!(split.ratio, None);
        assert_eq!(split.spread, None);
        assert!(!split.bimodal);
    }

    #[test]
    fn split_accent_tap_explicit_threshold_and_ratio_math() {
        let split = split_accent_tap(&[60, 70, 90, 100], Some(80), 4).unwrap();
        assert_eq!(split.threshold, Some(80));
        assert_eq!(split.accent_count, 2);
        assert_eq!(split.tap_count, 2);
        assert_close(split.accent_avg.unwrap(), 95.0);
        assert_close(split.tap_avg.unwrap(), 65.0);
        assert_close(split.ratio.unwrap(), 95.0 / 65.0);
        assert_close(split.spread.unwrap(), 30.0);
        assert!(split.bimodal);
    }

    #[test]
    fn split_accent_tap_explicit_threshold_bimodal_flag() {
        let hump = [60, 62, 64, 66, 68, 70, 72, 74];
        let split = split_accent_tap(&hump, Some(70), MIN_SPLIT_HITS).unwrap();
        assert_eq!(split.threshold, Some(70));
        assert_eq!(split.accent_count, 3);
        assert_eq!(split.tap_count, 5);
        assert!(!split.bimodal);

        let two_peaks = two_peaks();
        let split = split_accent_tap(&two_peaks, Some(60), MIN_SPLIT_HITS).unwrap();
        assert_eq!(split.threshold, Some(60));
        assert!(split.bimodal);
        assert_eq!(split.accent_count, 8);
        assert_eq!(split.tap_count, 8);
    }

    #[test]
    fn split_accent_tap_min_count_clamps_and_empty() {
        let split = split_accent_tap(&[20, 30, 40, 100, 110, 120, 125], None, 8).unwrap();
        assert_eq!(split.threshold, None);
        assert_eq!(split.accent_count, 0);
        assert_eq!(split.tap_count, 7);
        assert!(!split.bimodal);

        let split = split_accent_tap(&[0, 200], Some(50), 2).unwrap();
        assert_eq!(split.tap_count, 1);
        assert_eq!(split.accent_count, 1);
        assert_close(split.tap_avg.unwrap(), 1.0);
        assert_close(split.accent_avg.unwrap(), 127.0);

        let split = split_accent_tap(&[], None, MIN_SPLIT_HITS).unwrap();
        assert_eq!(split.threshold, None);
        assert_eq!(split.accent_count, 0);
        assert_eq!(split.tap_count, 0);
        assert!(!split.bimodal);

        let split = split_accent_tap(&[50, 60, 70, 80], Some(0), 4).unwrap();
        assert_eq!(split.threshold, None);
        assert_eq!(split.accent_count, 0);
        assert_eq!(split.tap_count, 4);
    }

    #[test]
    fn split_accent_tap_rejects_bad_threshold_and_min_count() {
        for threshold in [-1, 128] {
            let error = split_accent_tap(&[60, 90], Some(threshold), 1).unwrap_err();
            assert!(error.contains("threshold"), "{error}");
        }
        for min_count in [0, -2] {
            let error = split_accent_tap(&[60], None, min_count).unwrap_err();
            assert!(error.contains("min_count"), "{error}");
        }
        // Threshold validation only happens once the sample is large enough.
        let split = split_accent_tap(&[60], Some(-1), 8).unwrap();
        assert_eq!(split.threshold, None);
        assert_eq!(split.tap_count, 1);
    }

    #[test]
    fn compute_accent_tap_by_pad_sorted_and_includes_flat_pads() {
        let velocities = two_peaks();
        let mut events: Vec<HitEvent> = velocities
            .iter()
            .enumerate()
            .map(|(index, velocity)| make_hit(index as f64, *velocity, "snare_head", "snare"))
            .collect();
        for index in 0..8 {
            events.push(make_hit(index as f64, 80, "kick", "kick"));
        }

        let splits = compute_accent_tap_by_pad(&events, MIN_SPLIT_HITS).unwrap();
        let pads: Vec<&String> = splits.keys().collect();
        assert_eq!(pads, vec!["kick", "snare_head"]);
        let snare = splits.get("snare_head").unwrap();
        assert_eq!(snare.pad, "snare_head");
        assert!(snare.bimodal);
        let kick = splits.get("kick").unwrap();
        assert_eq!(kick.pad, "kick");
        assert!(!kick.bimodal);
        assert_eq!(kick.tap_count, 8);

        assert!(compute_accent_tap_by_pad(&events, 0).is_err());
    }
}
