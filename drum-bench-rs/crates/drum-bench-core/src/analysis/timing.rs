//! Timing analysis: inter-onset intervals, passive tempo and grid alignment.
//!
//! All functions here are pure: they take model objects from
//! [`crate::models`] and return plain values or model instances. No I/O, no
//! global state and no third-party dependencies.

use crate::models::{
    DrillBarResult, GridSlot, HitEvent, TimingHitResult, TIMING_EXTRA, TIMING_GOOD, TIMING_LOOSE,
    TIMING_MISS, TIMING_TIGHT,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashMap;

/// Groups used when estimating a passive playing tempo. These are the limbs
/// that normally carry the pulse in a drum groove.
pub const TEMPO_GROUPS: &[&str] = &["kick", "snare", "hihat"];

/// Width of the histogram bins (in BPM) used to cluster candidate tempos.
const BPM_BIN_WIDTH: f64 = 2.0;

/// Candidate tempos within +-1 bin of the dominant bin are kept for the final
/// median estimate.
const CLUSTER_NEIGHBOURS: i64 = 1;

/// Bin width used to turn hit onsets into a pulse train for confidence scoring.
const TEMPO_BIN_MS: f64 = 10.0;

/// Metrical relationships (relative to a candidate beat) that a tempo estimate
/// is allowed to move to. 3/2 and 2/3 are the shuffle/triplet relationships;
/// without them every swing or 12/8 feel reports 1.5x its real tempo.
const TEMPO_LEVELS: [f64; 5] = [1.0, 2.0 / 3.0, 3.0 / 2.0, 0.5, 2.0];

/// Minimum normalized autocorrelation for an estimate to count as stable.
pub const TEMPO_CONFIDENCE_FLOOR: f64 = 0.35;

/// Autocorrelation peak that counts as "strongly periodic". Sparse human free
/// play typically peaks around 0.10-0.20; a locked-in performance at a steady
/// tempo peaks well above 0.5.
const PERIODICITY_REFERENCE: f64 = 0.50;

/// A tempo estimate that carries its own reliability.
///
/// `bpm` is the most plausible metrical level, `confidence` in `0..1`
/// measures how much the hit pulse train actually repeats at that level
/// (a contrast score, not a raw autocorrelation), and `alternatives` holds
/// other metrical levels that scored within 60% of the winner. `stable` is
/// `confidence >= TEMPO_CONFIDENCE_FLOOR`; callers should not persist or
/// headline an unstable tempo as fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempoEstimate {
    pub bpm: Option<f64>,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub alternatives: Vec<f64>,
    #[serde(default)]
    pub stable: bool,
}

impl Default for TempoEstimate {
    fn default() -> Self {
        Self {
            bpm: None,
            confidence: 0.0,
            alternatives: Vec::new(),
            stable: false,
        }
    }
}

/// Return the median of *values* (caller guarantees non-empty).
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

/// Population standard deviation (0.0 for fewer than two values).
fn population_std(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| {
            let diff = value - mean;
            diff * diff
        })
        .sum::<f64>()
        / values.len() as f64;
    variance.sqrt()
}

/// Return inter-onset intervals in milliseconds between consecutive hits.
///
/// `events` may be in any order (they are sorted by `timestamp_ns`). When
/// `group` is given, only hits whose `group` matches are considered. The
/// result contains positive IOIs in chronological order.
pub fn compute_iois_ms(events: &[HitEvent], group: Option<&str>) -> Vec<f64> {
    let mut filtered: Vec<&HitEvent> = events
        .iter()
        .filter(|event| group.is_none() || Some(event.group.as_str()) == group)
        .collect();
    filtered.sort_by_key(|event| event.timestamp_ns);
    let mut iois = Vec::new();
    for pair in filtered.windows(2) {
        let ioi = (pair[1].timestamp_ns - pair[0].timestamp_ns) as f64 / 1_000_000.0;
        if ioi > 0.0 {
            iois.push(ioi);
        }
    }
    iois
}

/// Fold a candidate tempo by powers of two into `[min_bpm, max_bpm]`.
fn fold_bpm(bpm: f64, min_bpm: f64, max_bpm: f64) -> Option<f64> {
    if bpm <= 0.0 || !bpm.is_finite() {
        return None;
    }
    let mut folded = bpm;
    while folded < min_bpm {
        folded *= 2.0;
    }
    while folded > max_bpm {
        folded /= 2.0;
    }
    if folded >= min_bpm && folded <= max_bpm {
        Some(folded)
    } else {
        None
    }
}

/// Return the median of the dominant histogram cluster for *candidates*.
fn dominant_bpm(candidates: &[f64]) -> f64 {
    if candidates.is_empty() {
        return 0.0;
    }
    // Preserve first-seen bin order so tie-breaking matches Python's Counter
    // insertion order (max keeps the first maximum).
    let mut bin_order: Vec<i64> = Vec::new();
    let mut counts: HashMap<i64, i64> = HashMap::new();
    for &bpm in candidates {
        let bin = (bpm / BPM_BIN_WIDTH).floor() as i64;
        if let Some(count) = counts.get_mut(&bin) {
            *count += 1;
        } else {
            counts.insert(bin, 1);
            bin_order.push(bin);
        }
    }

    let overall_median = median(candidates);
    let mut best_bin = bin_order[0];
    let mut best_count = counts[&best_bin];
    let mut best_distance =
        ((best_bin as f64 + 0.5) * BPM_BIN_WIDTH - overall_median).abs();
    for &bin in &bin_order[1..] {
        let count = counts[&bin];
        let distance = ((bin as f64 + 0.5) * BPM_BIN_WIDTH - overall_median).abs();
        let better = count > best_count || (count == best_count && distance < best_distance);
        if better {
            best_bin = bin;
            best_count = count;
            best_distance = distance;
        }
    }

    let low = (best_bin - CLUSTER_NEIGHBOURS) as f64 * BPM_BIN_WIDTH;
    let high = (best_bin + CLUSTER_NEIGHBOURS + 1) as f64 * BPM_BIN_WIDTH;
    let mut cluster: Vec<f64> = candidates
        .iter()
        .copied()
        .filter(|&bpm| low <= bpm && bpm < high)
        .collect();
    if cluster.is_empty() {
        cluster = candidates.to_vec();
    }
    median(&cluster)
}

fn matches_tempo(bpm: f64, target: f64, tolerance: f64) -> bool {
    ((bpm - target) / target).abs() <= tolerance
}

fn anchor_support_for<'a, F>(
    events: &[&'a HitEvent],
    predicate: F,
    anchor_bpms: &mut Vec<f64>,
) where
    F: Fn(&HitEvent) -> bool,
{
    let mut subset: Vec<&HitEvent> = events
        .iter()
        .copied()
        .filter(|event| predicate(event))
        .collect();
    subset.sort_by_key(|event| event.timestamp_ns);
    for pair in subset.windows(2) {
        let ioi_ms = (pair[1].timestamp_ns - pair[0].timestamp_ns) as f64 / 1_000_000.0;
        if ioi_ms <= 0.0 {
            continue;
        }
        anchor_bpms.push(60_000.0 / ioi_ms);
    }
}

/// Return true when kick/accented-snare pulse clearly anchors at *half_bpm*.
///
/// In a real drum groove (e.g. 100 BPM rock with 8th-note hi-hats or 16th-note
/// rolls), raw consecutive IOIs often cluster at double-time (200 BPM) because
/// `[min_bpm, max_bpm]` spans more than two octaves. Comparing against the
/// macro pulse (kick + accented snare hits >= 90 velocity) resolves that octave
/// ambiguity without halving genuine fast quarter-note playing.
fn anchor_subharmonic_support(events: &[&HitEvent], half_bpm: f64, full_bpm: f64) -> bool {
    if half_bpm <= 0.0 {
        return false;
    }

    let mut anchor_bpms: Vec<f64> = Vec::new();
    anchor_support_for(events, |event| event.group == "kick", &mut anchor_bpms);
    anchor_support_for(
        events,
        |event| event.group == "snare" && event.velocity >= 90,
        &mut anchor_bpms,
    );
    anchor_support_for(
        events,
        |event| {
            (event.group == "kick" || event.group == "snare") && event.velocity >= 90
        },
        &mut anchor_bpms,
    );

    if anchor_bpms.len() < 4 {
        return false;
    }

    let half_matches = anchor_bpms
        .iter()
        .filter(|&&bpm| {
            matches_tempo(bpm, half_bpm, 0.10)
                || matches_tempo(bpm, half_bpm / 2.0, 0.10)
        })
        .count();
    let full_matches = anchor_bpms
        .iter()
        .filter(|&&bpm| matches_tempo(bpm, full_bpm, 0.10))
        .count();
    let total = anchor_bpms.len() as f64;
    (half_matches as f64 / total) >= 0.45 && (full_matches as f64 / total) < 0.30
}

fn estimate_bpm_refs(
    events: &[&HitEvent],
    min_bpm: f64,
    max_bpm: f64,
) -> Result<Option<f64>, String> {
    if min_bpm <= 0.0 || max_bpm <= min_bpm {
        return Err("max_bpm must be greater than a positive min_bpm".to_string());
    }

    let mut filtered: Vec<&HitEvent> = events
        .iter()
        .copied()
        .filter(|event| TEMPO_GROUPS.contains(&event.group.as_str()))
        .collect();
    filtered.sort_by_key(|event| event.timestamp_ns);

    let mut candidates: Vec<f64> = Vec::new();
    for pair in filtered.windows(2) {
        let ioi_ms = (pair[1].timestamp_ns - pair[0].timestamp_ns) as f64 / 1_000_000.0;
        if ioi_ms <= 0.0 {
            continue;
        }
        if let Some(folded) = fold_bpm(60_000.0 / ioi_ms, min_bpm, max_bpm) {
            candidates.push(folded);
        }
    }

    if candidates.len() < 4 {
        return Ok(None);
    }

    let estimate = dominant_bpm(&candidates);
    let half = estimate / 2.0;
    if half >= min_bpm && anchor_subharmonic_support(&filtered, half, estimate) {
        return Ok(Some(half));
    }
    Ok(Some(estimate))
}

/// Estimate a passive playing tempo from kick/snare/hi-hat IOIs.
///
/// Every IOI is converted to a BPM candidate, folded by powers of two into
/// `[min_bpm, max_bpm]` (so half-time and double-time feels collapse into
/// range), and clustered in a BPM histogram. When the dominant cluster lands at
/// a double-time subdivision while the kick/accented-snare macro pulse clearly
/// anchors one octave lower, the estimate is disambiguated down to that beat
/// tempo.
///
/// Returns `None` (inside `Ok`) when fewer than four usable IOIs are available.
pub fn estimate_bpm(
    events: &[HitEvent],
    min_bpm: f64,
    max_bpm: f64,
) -> Result<Option<f64>, String> {
    let refs: Vec<&HitEvent> = events.iter().collect();
    estimate_bpm_refs(&refs, min_bpm, max_bpm)
}

/// Bin hit onsets into a mean-centred pulse train.
fn pulse_train(events: &[&HitEvent], bin_ms: f64) -> Vec<f64> {
    if events.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<i64> = events.iter().map(|event| event.timestamp_ns).collect();
    ordered.sort_unstable();
    let bin_ns = (bin_ms * 1_000_000.0) as i64;
    if bin_ns <= 0 {
        return Vec::new();
    }
    let start = ordered[0];
    let span = ordered[ordered.len() - 1] - start;
    let length = span / bin_ns + 2;
    let mut pulses = vec![0.0; length as usize];
    for timestamp in ordered {
        let index = ((timestamp - start) / bin_ns).min(length - 1) as usize;
        pulses[index] += 1.0;
    }
    let mean = pulses.iter().sum::<f64>() / pulses.len() as f64;
    pulses.into_iter().map(|value| value - mean).collect()
}

fn pulse_energy(pulses: &[f64]) -> f64 {
    pulses.iter().map(|value| value * value).sum()
}

/// Normalized autocorrelation at *lag* (`1.0` means perfect periodicity).
fn autocorrelation(pulses: &[f64], energy: f64, lag: i64) -> f64 {
    if lag <= 0 || energy <= 0.0 || lag as usize >= pulses.len() {
        return 0.0;
    }
    let lag = lag as usize;
    let total: f64 = (0..pulses.len() - lag)
        .map(|index| pulses[index] * pulses[index + lag])
        .sum();
    total / energy
}

fn lag_ms(bpm: f64) -> f64 {
    60_000.0 / bpm
}

/// Best autocorrelation score near the lag for *bpm* (+-*tolerance*).
fn level_score(pulses: &[f64], energy: f64, bpm: f64, tolerance: f64) -> f64 {
    let centre = lag_ms(bpm) / TEMPO_BIN_MS;
    let spread = ((centre * tolerance).round_ties_even() as i64).max(1);
    let base_lag = centre.round_ties_even() as i64;
    let mut best: Option<f64> = None;
    for offset in -spread..=spread {
        let lag = base_lag + offset;
        if lag >= 2 {
            let score = autocorrelation(pulses, energy, lag);
            if best.map_or(true, |current| score > current) {
                best = Some(score);
            }
        }
    }
    best.unwrap_or(0.0)
}

/// Map an autocorrelation peak to a `0..1` confidence.
fn periodicity_confidence(peak: f64) -> f64 {
    if peak <= 0.0 {
        return 0.0;
    }
    (peak / PERIODICITY_REFERENCE).clamp(0.0, 1.0)
}

/// Pick the best metrical level from scored candidates.
///
/// Autocorrelation scores can be negative (anti-correlated lags), so the
/// "near best" threshold uses an absolute margin rather than a multiplicative
/// one that would move the wrong way. Prefer the dominant-IOI level when it is
/// effectively tied, because the metrical level is genuinely ambiguous and
/// stability beats a marginal score win.
fn select_tempo_candidate(scored: &[(f64, f64)], base: f64) -> f64 {
    if scored.is_empty() {
        return base;
    }
    let best_score = scored
        .iter()
        .map(|(_, score)| *score)
        .fold(f64::NEG_INFINITY, f64::max);
    let margin = (best_score.abs() * 0.15).max(1e-9);
    let mut near_best: Vec<(f64, f64)> = scored
        .iter()
        .copied()
        .filter(|(_, score)| *score >= best_score - margin)
        .collect();
    if near_best.is_empty() {
        // Defensive: fall back to the first maximum, matching Python max().
        let mut best = scored[0];
        for &item in &scored[1..] {
            if item.1 > best.1 {
                best = item;
            }
        }
        near_best = vec![best];
    }

    let key_for = |bpm: f64| -> (i32, f64) {
        (
            if (bpm - base).abs() < 0.5 { 0 } else { 1 },
            (bpm - 120.0).abs(),
        )
    };
    let mut best_bpm = near_best[0].0;
    let mut best_key = key_for(best_bpm);
    for &(bpm, _) in &near_best[1..] {
        let key = key_for(bpm);
        let better = match key.0.cmp(&best_key.0) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => key.1 < best_key.1,
        };
        if better {
            best_bpm = bpm;
            best_key = key;
        }
    }
    best_bpm
}

/// Estimate tempo together with a periodicity confidence.
///
/// Unlike [`estimate_bpm`], this considers the triplet relationship (`3/2`) as
/// well as the octave relationship (`2`) when resolving which metrical level
/// the player was on, and it reports how strongly the hit onsets actually
/// repeat. A shuffle such as the Rosanna groove has three evenly spaced
/// hat/ghost positions per beat, so an octave-only estimator reports 1.5x the
/// real tempo; scoring the `2/3` level against the pulse train compensates for
/// that without guessing.
///
/// `bpm` is `None` when there are too few hits to estimate anything.
pub fn estimate_tempo(
    events: &[HitEvent],
    min_bpm: f64,
    max_bpm: f64,
) -> Result<TempoEstimate, String> {
    if min_bpm <= 0.0 || max_bpm <= min_bpm {
        return Err("max_bpm must be greater than a positive min_bpm".to_string());
    }

    let hits: Vec<&HitEvent> = events
        .iter()
        .filter(|event| event.group != "unmapped")
        .collect();
    if hits.len() < 8 {
        return Ok(TempoEstimate::default());
    }

    let base = match estimate_bpm_refs(&hits, min_bpm, max_bpm)? {
        Some(base) => base,
        None => return Ok(TempoEstimate::default()),
    };

    let pulses = pulse_train(&hits, TEMPO_BIN_MS);
    let energy = pulse_energy(&pulses);
    if energy <= 0.0 {
        return Ok(TempoEstimate {
            bpm: Some(base),
            confidence: 0.0,
            alternatives: Vec::new(),
            stable: false,
        });
    }

    let mut candidates: Vec<f64> = Vec::new();
    for factor in TEMPO_LEVELS {
        let level = base * factor;
        if min_bpm <= level
            && level <= max_bpm
            && candidates
                .iter()
                .all(|existing| (level - existing).abs() > 0.5)
        {
            candidates.push(level);
        }
    }
    if candidates.is_empty() {
        candidates.push(base);
    }

    let scored: Vec<(f64, f64)> = candidates
        .iter()
        .map(|&candidate| {
            (
                candidate,
                level_score(&pulses, energy, candidate, 0.04),
            )
        })
        .collect();
    let best_score = scored
        .iter()
        .map(|(_, score)| *score)
        .fold(f64::NEG_INFINITY, f64::max);
    let best_score = if scored.is_empty() { 0.0 } else { best_score };
    let best_bpm = select_tempo_candidate(&scored, base);

    let mut max_lag_score = 0.0_f64;
    let start = min_bpm as i64;
    let end = max_bpm as i64;
    if start <= end {
        for bpm in start..=end {
            let score = level_score(&pulses, energy, bpm as f64, 0.04);
            if score > max_lag_score {
                max_lag_score = score;
            }
        }
    }
    let confidence = periodicity_confidence(max_lag_score);
    let mut ordered_scored = scored.clone();
    ordered_scored.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(Ordering::Equal)
    });
    let alternatives: Vec<f64> = ordered_scored
        .into_iter()
        .filter(|(bpm, score)| *score >= best_score * 0.60 && *bpm != best_bpm)
        .map(|(bpm, _)| bpm)
        .collect();
    Ok(TempoEstimate {
        bpm: Some(best_bpm),
        confidence,
        alternatives,
        stable: confidence >= TEMPO_CONFIDENCE_FLOOR,
    })
}

fn window_from_timestamps(timestamps_ns: &[i64]) -> f64 {
    if timestamps_ns.len() < 2 {
        return 50.0;
    }
    let mut ordered = timestamps_ns.to_vec();
    ordered.sort_unstable();
    let mut min_gap: Option<f64> = None;
    for pair in ordered.windows(2) {
        if pair[1] > pair[0] {
            let gap = (pair[1] - pair[0]) as f64 / 1_000_000.0;
            min_gap = Some(match min_gap {
                Some(current) if current <= gap => current,
                _ => gap,
            });
        }
    }
    match min_gap {
        Some(gap) => 65.0_f64.min(0.45 * gap),
        None => 50.0,
    }
}

/// Compute a matching window from the smallest gap between grid slots.
fn default_window_ms(slots: &[GridSlot]) -> f64 {
    let timestamps: Vec<i64> = slots.iter().map(|slot| slot.expected_ns).collect();
    window_from_timestamps(&timestamps)
}

/// Compute per-group matching windows so cross-limb polyrhythms keep full
/// tolerance.
fn group_windows_ms(slots: &[GridSlot]) -> HashMap<String, f64> {
    let mut by_group: HashMap<String, Vec<i64>> = HashMap::new();
    for slot in slots {
        by_group
            .entry(slot.step.target_group.clone())
            .or_default()
            .push(slot.expected_ns);
    }
    by_group
        .into_iter()
        .map(|(group, timestamps)| (group, window_from_timestamps(&timestamps)))
        .collect()
}

/// Match actual hits to expected grid slots on a continuous timeline.
///
/// Matching is greedy but optimal for the closest pairs: all candidate
/// `(abs(delta), slot_index, hit_index)` triples inside the matching window
/// are sorted and assigned one-to-one. Because `slots` is expected to span the
/// whole drill (all bars), an early hit belonging to bar N+1 is matched to
/// that bar's slot 0 instead of stealing bar N's final slot or being dropped.
///
/// When `window_ms` is `None` and `match_group` is `true`, each target pad
/// group gets its own window computed from same-group slot gaps so close
/// cross-limb hits (e.g. 5:4 polyrhythms) never over-shrink tolerance.
pub fn align_hits_to_grid(
    slots: &[GridSlot],
    hits: &[HitEvent],
    window_ms: Option<f64>,
    tight_ms: f64,
    good_ms: f64,
    match_group: bool,
) -> Vec<TimingHitResult> {
    let explicit_window: Option<f64>;
    let mut group_windows: HashMap<String, f64> = HashMap::new();
    if let Some(value) = window_ms {
        explicit_window = Some(value.max(0.0));
    } else if match_group {
        explicit_window = None;
        group_windows = group_windows_ms(slots);
    } else {
        explicit_window = Some(default_window_ms(slots).max(0.0));
    }

    // Index hits by timestamp (and group when match_group=true) so candidate
    // lookup runs in O(S log H) instead of O(S * H).
    let mut hits_by_group: HashMap<String, (Vec<i64>, Vec<usize>)> = HashMap::new();
    let all_ts: Vec<i64>;
    let all_idx: Vec<usize>;
    if match_group {
        let mut raw_by_group: HashMap<String, Vec<(i64, usize)>> = HashMap::new();
        for (hit_index, hit) in hits.iter().enumerate() {
            raw_by_group
                .entry(hit.group.clone())
                .or_default()
                .push((hit.timestamp_ns, hit_index));
        }
        for (group, mut pairs) in raw_by_group {
            pairs.sort_by_key(|item| item.0);
            let ts_list = pairs.iter().map(|pair| pair.0).collect();
            let idx_list = pairs.iter().map(|pair| pair.1).collect();
            hits_by_group.insert(group, (ts_list, idx_list));
        }
        all_ts = Vec::new();
        all_idx = Vec::new();
    } else {
        let mut all_pairs: Vec<(i64, usize)> = hits
            .iter()
            .enumerate()
            .map(|(index, hit)| (hit.timestamp_ns, index))
            .collect();
        all_pairs.sort_by_key(|pair| pair.0);
        all_ts = all_pairs.iter().map(|pair| pair.0).collect();
        all_idx = all_pairs.iter().map(|pair| pair.1).collect();
    }

    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for (slot_index, slot) in slots.iter().enumerate() {
        let (ts_list, idx_list, win_ms): (&[i64], &[usize], f64);
        if match_group {
            let bucket = match hits_by_group.get(&slot.step.target_group) {
                Some(bucket) => bucket,
                None => continue,
            };
            ts_list = &bucket.0;
            idx_list = &bucket.1;
            win_ms = explicit_window.unwrap_or_else(|| {
                group_windows
                    .get(&slot.step.target_group)
                    .copied()
                    .unwrap_or(50.0)
            });
        } else {
            ts_list = &all_ts;
            idx_list = &all_idx;
            win_ms = explicit_window.unwrap_or(50.0);
        }

        let win_ns = (win_ms * 1_000_000.0).ceil() as i64;
        let lower = slot.expected_ns.saturating_sub(win_ns);
        let upper = slot.expected_ns.saturating_add(win_ns);
        let lo = ts_list.partition_point(|&timestamp| timestamp < lower);
        let hi = ts_list.partition_point(|&timestamp| timestamp <= upper);
        for pos in lo..hi {
            let hit_index = idx_list[pos];
            let delta_ms = (ts_list[pos] - slot.expected_ns) as f64 / 1_000_000.0;
            let abs_delta = delta_ms.abs();
            if abs_delta <= win_ms {
                candidates.push((abs_delta, slot_index, hit_index));
            }
        }
    }

    candidates.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });

    let mut slot_to_hit: Vec<Option<usize>> = vec![None; slots.len()];
    let mut matched_hits: Vec<bool> = vec![false; hits.len()];
    for (_, slot_index, hit_index) in candidates {
        if slot_to_hit[slot_index].is_some() || matched_hits[hit_index] {
            continue;
        }
        slot_to_hit[slot_index] = Some(hit_index);
        matched_hits[hit_index] = true;
    }

    let mut results: Vec<TimingHitResult> = Vec::with_capacity(slots.len() + hits.len());
    for (slot_index, slot) in slots.iter().enumerate() {
        let Some(hit_index) = slot_to_hit[slot_index] else {
            results.push(TimingHitResult {
                slot: Some(slot.clone()),
                hit: None,
                delta_ms: None,
                classification: TIMING_MISS.to_string(),
            });
            continue;
        };
        let hit = &hits[hit_index];
        let delta_ms = (hit.timestamp_ns - slot.expected_ns) as f64 / 1_000_000.0;
        let abs_delta = delta_ms.abs();
        let classification = if abs_delta <= tight_ms {
            TIMING_TIGHT
        } else if abs_delta <= good_ms {
            TIMING_GOOD
        } else {
            TIMING_LOOSE
        };
        results.push(TimingHitResult {
            slot: Some(slot.clone()),
            hit: Some(hit.clone()),
            delta_ms: Some(delta_ms),
            classification: classification.to_string(),
        });
    }

    for (hit_index, hit) in hits.iter().enumerate() {
        if !matched_hits[hit_index] {
            results.push(TimingHitResult {
                slot: None,
                hit: Some(hit.clone()),
                delta_ms: None,
                classification: TIMING_EXTRA.to_string(),
            });
        }
    }

    results
}

/// Summarize one bar of a drill run.
///
/// `accuracy_pct` is the percentage of expected slots that landed `tight` or
/// `good`: `100 * (tight + good) / expected`, clamped to `0..100`. Misses and
/// loose hits reduce it directly; extra hits do not subtract from it (they are
/// counted separately in `extra_count`). A bar with no expected slots scores
/// `0.0`.
///
/// Jitter is the population standard deviation of matched offsets; `rmse` is
/// `sqrt(mean(delta**2))`. Hand balance uses matched slots with explicit
/// `"L"`/`"R"` sticking: `mean(left velocity) / mean(right velocity)`.
pub fn score_bar(
    bar_index: usize,
    pattern_name: &str,
    bpm: f64,
    level: i32,
    slots: &[GridSlot],
    results: &[TimingHitResult],
) -> DrillBarResult {
    let expected_count = slots.len();
    let tight_count = results
        .iter()
        .filter(|result| result.classification == TIMING_TIGHT)
        .count();
    let good_count = results
        .iter()
        .filter(|result| result.classification == TIMING_GOOD)
        .count();
    let miss_count = results
        .iter()
        .filter(|result| result.classification == TIMING_MISS)
        .count();
    let extra_count = results
        .iter()
        .filter(|result| result.classification == TIMING_EXTRA)
        .count();

    let matched: Vec<&TimingHitResult> = results
        .iter()
        .filter(|result| {
            result.slot.is_some() && result.hit.is_some() && result.delta_ms.is_some()
        })
        .collect();
    let matched_count = matched.len();

    let accuracy_pct = if expected_count > 0 {
        let raw = 100.0 * (tight_count + good_count) as f64 / expected_count as f64;
        raw.clamp(0.0, 100.0)
    } else {
        0.0
    };

    let deltas: Vec<f64> = matched
        .iter()
        .filter_map(|result| result.delta_ms)
        .collect();
    let (mean_offset_ms, jitter_ms, rmse_ms) = if !deltas.is_empty() {
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        let jitter = population_std(&deltas);
        let rmse = (deltas.iter().map(|delta| delta * delta).sum::<f64>()
            / deltas.len() as f64)
            .sqrt();
        (mean, jitter, rmse)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut left_velocities: Vec<f64> = Vec::new();
    let mut right_velocities: Vec<f64> = Vec::new();
    let mut left_offsets: Vec<f64> = Vec::new();
    let mut right_offsets: Vec<f64> = Vec::new();
    for result in &matched {
        let Some(slot) = result.slot.as_ref() else {
            continue;
        };
        let Some(hit) = result.hit.as_ref() else {
            continue;
        };
        let Some(delta_ms) = result.delta_ms else {
            continue;
        };
        match slot.step.sticking.as_str() {
            "L" => {
                left_velocities.push(hit.velocity as f64);
                left_offsets.push(delta_ms);
            }
            "R" => {
                right_velocities.push(hit.velocity as f64);
                right_offsets.push(delta_ms);
            }
            _ => {}
        }
    }

    let hand_balance_ratio = if !left_velocities.is_empty() && !right_velocities.is_empty() {
        let left_mean = left_velocities.iter().sum::<f64>() / left_velocities.len() as f64;
        let right_mean = right_velocities.iter().sum::<f64>() / right_velocities.len() as f64;
        if right_mean != 0.0 {
            Some(left_mean / right_mean)
        } else {
            None
        }
    } else {
        None
    };

    let left_offset_ms = if left_offsets.is_empty() {
        None
    } else {
        Some(left_offsets.iter().sum::<f64>() / left_offsets.len() as f64)
    };
    let right_offset_ms = if right_offsets.is_empty() {
        None
    } else {
        Some(right_offsets.iter().sum::<f64>() / right_offsets.len() as f64)
    };

    DrillBarResult {
        bar_index: bar_index as i32,
        pattern_name: pattern_name.to_string(),
        bpm,
        level,
        expected_count,
        matched_count,
        tight_count,
        good_count,
        miss_count,
        extra_count,
        accuracy_pct,
        mean_offset_ms,
        jitter_ms,
        rmse_ms,
        hand_balance_ratio,
        left_offset_ms,
        right_offset_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::PatternStep;

    const SNARE_NOTE: i32 = 38;
    const KICK_NOTE: i32 = 36;
    const HIHAT_NOTE: i32 = 42;

    fn hit_at_ns(timestamp_ns: i64, velocity: i32, group: &str) -> HitEvent {
        let note = match group {
            "kick" => KICK_NOTE,
            "hihat" => HIHAT_NOTE,
            _ => SNARE_NOTE,
        };
        HitEvent {
            timestamp_ns,
            session_time_s: timestamp_ns as f64 / 1_000_000_000.0,
            note,
            velocity,
            pad: format!("{group}_head"),
            group: group.to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        }
    }

    /// Build a HitEvent at *t_ms* milliseconds.
    fn hit(t_ms: f64, velocity: i32, group: &str) -> HitEvent {
        let timestamp_ns = (t_ms * 1_000_000.0).round() as i64;
        hit_at_ns(timestamp_ns, velocity, group)
    }

    fn make_step(
        target_group: &str,
        sticking: &str,
        subdivision_index: i32,
    ) -> PatternStep {
        let midi_note = match target_group {
            "kick" => KICK_NOTE,
            "hihat" => HIHAT_NOTE,
            _ => SNARE_NOTE,
        };
        PatternStep {
            bar_offset_beats: 0.0,
            subdivision_index,
            target_group: target_group.to_string(),
            target_pad: format!("{target_group}_head"),
            sticking: sticking.to_string(),
            accent: false,
            midi_note,
            cue_velocity: 100,
        }
    }

    fn make_slot_ns(
        slot_index: i32,
        bar_index: i32,
        expected_ns: i64,
        target_group: &str,
        sticking: &str,
    ) -> GridSlot {
        GridSlot {
            slot_index,
            bar_index,
            expected_ns,
            step: make_step(target_group, sticking, slot_index),
        }
    }

    fn make_slot(
        slot_index: i32,
        bar_index: i32,
        expected_ms: f64,
        target_group: &str,
        sticking: &str,
    ) -> GridSlot {
        make_slot_ns(
            slot_index,
            bar_index,
            (expected_ms * 1_000_000.0).round() as i64,
            target_group,
            sticking,
        )
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected} +- {tolerance}, got {actual}"
        );
    }

    fn classifications(results: &[TimingHitResult]) -> Vec<&str> {
        results
            .iter()
            .map(|result| result.classification.as_str())
            .collect()
    }

    fn tempo_hits(bpm: f64, count: usize, subdivision: f64) -> Vec<HitEvent> {
        let interval_ns = (60_000_000_000.0 / bpm / subdivision).round() as i64;
        let groups = ["kick", "snare", "hihat"];
        (0..count)
            .map(|index| {
                hit_at_ns(
                    index as i64 * interval_ns,
                    100,
                    groups[index % 3],
                )
            })
            .collect()
    }

    // -----------------------------------------------------------------------
    // IOIs and passive BPM
    // -----------------------------------------------------------------------

    #[test]
    fn compute_iois_ms_all_and_group_filtered() {
        let events = vec![
            hit(0.0, 100, "snare"),
            hit(100.0, 100, "kick"),
            hit(250.0, 100, "snare"),
            hit(400.0, 100, "snare"),
        ];
        let all = compute_iois_ms(&events, None);
        assert_eq!(all.len(), 3);
        assert_close(all[0], 100.0, 1e-9);
        assert_close(all[1], 150.0, 1e-9);
        assert_close(all[2], 150.0, 1e-9);

        let snare = compute_iois_ms(&events, Some("snare"));
        assert_eq!(snare.len(), 2);
        assert_close(snare[0], 250.0, 1e-9);
        assert_close(snare[1], 150.0, 1e-9);

        assert!(compute_iois_ms(&events, Some("hihat")).is_empty());
    }

    #[test]
    fn compute_iois_ms_sorts_out_of_order_events() {
        let events = vec![
            hit(200.0, 100, "snare"),
            hit(0.0, 100, "snare"),
            hit(100.0, 100, "snare"),
        ];
        let iois = compute_iois_ms(&events, None);
        assert_eq!(iois.len(), 2);
        assert_close(iois[0], 100.0, 1e-9);
        assert_close(iois[1], 100.0, 1e-9);
    }

    #[test]
    fn compute_iois_ms_skips_non_positive_gaps() {
        let events = vec![
            hit_at_ns(1_000_000, 100, "snare"),
            hit_at_ns(1_000_000, 100, "snare"),
            hit_at_ns(2_000_000, 100, "snare"),
        ];
        let iois = compute_iois_ms(&events, None);
        assert_eq!(iois, vec![1.0]);
    }

    #[test]
    fn estimate_bpm_steady_120() {
        let events: Vec<HitEvent> = (0..10)
            .map(|index| hit(index as f64 * 500.0, 100, "hihat"))
            .collect();
        let estimate = estimate_bpm(&events, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 120.0, 0.5);
    }

    #[test]
    fn estimate_bpm_steady_90() {
        let events: Vec<HitEvent> = (0..10)
            .map(|index| hit(index as f64 * (60_000.0 / 90.0), 100, "kick"))
            .collect();
        let estimate = estimate_bpm(&events, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 90.0, 0.5);
    }

    #[test]
    fn estimate_bpm_folds_double_time_into_range() {
        // 250 ms between notes is nominally 240 BPM; half-time folding => 120 BPM.
        let events: Vec<HitEvent> = (0..10)
            .map(|index| hit(index as f64 * 250.0, 100, "snare"))
            .collect();
        let estimate = estimate_bpm(&events, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 120.0, 0.5);
    }

    #[test]
    fn estimate_bpm_folds_half_time_up_into_range() {
        // 2000 ms between notes is nominally 30 BPM; doubling => 60 BPM.
        let events: Vec<HitEvent> = (0..6)
            .map(|index| hit(index as f64 * 2000.0, 100, "kick"))
            .collect();
        let estimate = estimate_bpm(&events, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 60.0, 0.5);
    }

    #[test]
    fn estimate_bpm_sparse_returns_none() {
        let events = vec![
            hit(0.0, 100, "kick"),
            hit(500.0, 100, "kick"),
            hit(1000.0, 100, "kick"),
        ];
        assert_eq!(estimate_bpm(&events, 50.0, 220.0).unwrap(), None);
    }

    #[test]
    fn estimate_bpm_ignores_non_pulse_groups() {
        let events: Vec<HitEvent> = (0..6)
            .map(|index| hit(index as f64 * 100.0, 100, "tom1"))
            .collect();
        assert_eq!(estimate_bpm(&events, 50.0, 220.0).unwrap(), None);
    }

    #[test]
    fn estimate_bpm_rejects_invalid_range() {
        let error = estimate_bpm(&[], 220.0, 50.0).unwrap_err();
        assert_eq!(error, "max_bpm must be greater than a positive min_bpm");
        assert!(estimate_bpm(&[], 0.0, 120.0).is_err());
    }

    #[test]
    fn estimate_bpm_steady_tempos() {
        for bpm in [60.0, 72.0, 90.0, 120.0, 150.0, 180.0, 200.0] {
            let hits = tempo_hits(bpm, 16, 1.0);
            let estimate = estimate_bpm(&hits, 50.0, 220.0)
                .unwrap()
                .expect("expected tempo estimate");
            assert_close(estimate, bpm, 2.0);
        }
    }

    #[test]
    fn estimate_bpm_folds_half_and_double_time() {
        for (played_bpm, subdivision, expected) in [
            (120.0, 2.0, 120.0),
            (80.0, 0.5, 80.0),
        ] {
            let hits = tempo_hits(played_bpm, 16, subdivision);
            let estimate = estimate_bpm(&hits, 50.0, 220.0)
                .unwrap()
                .expect("expected tempo estimate");
            assert_close(estimate, expected, 2.0);
        }
    }

    #[test]
    fn estimate_bpm_returns_none_for_sparse_playing() {
        for count in [1, 2, 3, 4] {
            let hits = tempo_hits(120.0, count, 1.0);
            assert_eq!(estimate_bpm(&hits, 50.0, 220.0).unwrap(), None);
        }
    }

    #[test]
    fn estimate_bpm_tracks_jittery_human_playing() {
        let mut state: u64 = 2024;
        let interval_ns: i64 = 500_000_000;
        let mut hits = Vec::new();
        for index in 0..24 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            let jitter_ns = ((unit * 8.0 - 4.0) * 1_000_000.0).round() as i64;
            hits.push(hit_at_ns(
                index as i64 * interval_ns + jitter_ns,
                100,
                "snare",
            ));
        }
        let estimate = estimate_bpm(&hits, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 120.0, 4.0);
    }

    #[test]
    fn estimate_bpm_survives_sparse_outliers() {
        let hits: Vec<HitEvent> = (0..24)
            .map(|index| hit_at_ns(index * 500_000_000, 100, "snare"))
            .collect();
        let mut shifted = Vec::new();
        let mut extra = 0i64;
        for (index, base) in hits.iter().enumerate() {
            if index == 5 || index == 15 {
                extra += 500_000_000;
            }
            shifted.push(hit_at_ns(base.timestamp_ns + extra, 100, "snare"));
        }
        let estimate = estimate_bpm(&shifted, 50.0, 220.0).unwrap().unwrap();
        assert_close(estimate, 120.0, 6.0);
    }

    #[test]
    fn estimate_bpm_avoids_double_time_on_real_grooves() {
        for bpm in [85.0, 100.0, 110.0, 125.0] {
            let beat_ms = 60_000.0 / bpm;
            let eighth_ms = beat_ms / 2.0;
            let mut hits = Vec::new();
            // Kicks on beats 1 and 3, accented snare on 2 and 4, hi-hat 8ths.
            for bar in 0..4 {
                let bar_start = bar as f64 * 4.0 * beat_ms;
                for eighth in 0..8 {
                    let t_ms = bar_start + eighth as f64 * eighth_ms;
                    if eighth == 0 || eighth == 4 {
                        hits.push(hit(t_ms, 110, "kick"));
                    } else if eighth == 2 || eighth == 6 {
                        hits.push(hit(t_ms, 100, "snare"));
                    } else {
                        hits.push(hit(t_ms, 70, "hihat"));
                    }
                }
            }
            let estimate = estimate_bpm(&hits, 50.0, 220.0).unwrap().unwrap();
            assert_close(estimate, bpm, 5.0);
        }
    }

    // -----------------------------------------------------------------------
    // Tempo confidence
    // -----------------------------------------------------------------------

    #[test]
    fn estimate_tempo_is_stable_on_locked_performance() {
        for bpm in [60.0, 90.0, 120.0, 150.0, 200.0] {
            let hits = tempo_hits(bpm, 64, 1.0);
            let estimate = estimate_tempo(&hits, 50.0, 220.0).unwrap();
            assert_close(estimate.bpm.unwrap(), bpm, 2.0);
            assert!(estimate.stable, "expected stable at {bpm} BPM");
            assert!(
                estimate.confidence >= 0.5,
                "confidence too low at {bpm}: {}",
                estimate.confidence
            );
        }
    }

    #[test]
    fn estimate_tempo_handles_too_few_hits_and_invalid_range() {
        let few: Vec<HitEvent> = (0..7)
            .map(|index| hit(index as f64 * 500.0, 100, "hihat"))
            .collect();
        let estimate = estimate_tempo(&few, 50.0, 220.0).unwrap();
        assert_eq!(estimate.bpm, None);
        assert_eq!(estimate.confidence, 0.0);
        assert!(!estimate.stable);
        assert!(estimate.alternatives.is_empty());

        let error = estimate_tempo(&[], 120.0, 120.0).unwrap_err();
        assert_eq!(error, "max_bpm must be greater than a positive min_bpm");
    }

    #[test]
    fn estimate_tempo_flags_loose_free_play_as_unstable() {
        let mut state: u64 = 11;
        let mut onsets = Vec::new();
        for _ in 0..240 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            onsets.push(unit * 30_000.0);
        }
        onsets.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let hits: Vec<HitEvent> = onsets
            .into_iter()
            .map(|t_ms| hit(t_ms, 100, "hihat"))
            .collect();
        let estimate = estimate_tempo(&hits, 50.0, 220.0).unwrap();
        assert!(estimate.bpm.is_some());
        assert!(!estimate.stable);
        assert!(estimate.confidence < 0.35);
    }

    #[test]
    fn select_tempo_candidate_survives_negative_autocorrelation() {
        let scored = vec![(120.0, -0.01), (80.0, -0.01), (180.0, -0.01)];
        let selected = select_tempo_candidate(&scored, 120.0);
        assert_close(selected, 120.0, 1e-9);
        assert_eq!(periodicity_confidence(-0.01), 0.0);
    }

    #[test]
    fn estimate_tempo_triplet_groove_prefers_two_thirds_level() {
        // 120 BPM shuffle/triplet feel: three evenly spaced hits per beat means
        // consecutive IOIs land at 200 BPM (3x base). The 2/3 level resolves
        // the base tempo at 120 BPM.
        let base_bpm = 120.0;
        let interval_ms = 60_000.0 / base_bpm / 3.0;
        let mut hits = Vec::new();
        // 64 hits with explicit kick/snare accents on the beat every three hits.
        for index in 0..64 {
            let t_ms = index as f64 * interval_ms;
            let group = match index % 3 {
                0 => "kick",
                1 => "hihat",
                _ => "snare",
            };
            hits.push(hit(t_ms, if group == "hihat" { 70 } else { 100 }, group));
        }
        let estimate = estimate_tempo(&hits, 50.0, 220.0).unwrap();
        assert_close(estimate.bpm.unwrap(), base_bpm, 3.0);
    }

    // -----------------------------------------------------------------------
    // Grid alignment
    // -----------------------------------------------------------------------

    #[test]
    fn align_exact_hits_are_tight() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
        ];
        let hits = vec![hit(0.0, 100, "snare"), hit(500.0, 100, "snare")];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(classifications(&results), vec![TIMING_TIGHT, TIMING_TIGHT]);
        assert_close(results[0].delta_ms.unwrap(), 0.0, 1e-9);
        assert_eq!(results[0].hit.as_ref().unwrap(), &hits[0]);
        assert_eq!(results[0].slot.as_ref().unwrap(), &slots[0]);
    }

    #[test]
    fn align_rushing_and_dragging_offsets_are_signed() {
        let slots = vec![
            make_slot(0, 0, 1000.0, "snare", "R"),
            make_slot(1, 0, 1500.0, "snare", "R"),
        ];
        let hits = vec![hit(985.0, 100, "snare"), hit(1520.0, 100, "snare")];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_close(results[0].delta_ms.unwrap(), -15.0, 1e-9);
        assert_close(results[1].delta_ms.unwrap(), 20.0, 1e-9);
        assert_eq!(results[0].classification, TIMING_TIGHT);
        assert_eq!(results[1].classification, TIMING_GOOD);
    }

    #[test]
    fn align_bar_boundary_early_hit_matches_next_bar_slot_zero() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
            make_slot(2, 1, 1000.0, "snare", "R"),
            make_slot(3, 1, 1500.0, "snare", "R"),
        ];
        let hits = vec![
            hit(0.0, 100, "snare"),
            hit(510.0, 100, "snare"),
            hit(980.0, 100, "snare"),
            hit(1500.0, 100, "snare"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(
            classifications(&results),
            vec![TIMING_TIGHT, TIMING_TIGHT, TIMING_GOOD, TIMING_TIGHT]
        );
        assert_eq!(results[1].hit.as_ref().unwrap(), &hits[1]);
        assert_eq!(results[2].slot.as_ref().unwrap(), &slots[2]);
        assert_eq!(results[2].hit.as_ref().unwrap(), &hits[2]);
        assert_close(results[2].delta_ms.unwrap(), -20.0, 1e-9);
        assert!(results
            .iter()
            .all(|result| result.classification != TIMING_EXTRA));
        assert!(results
            .iter()
            .all(|result| result.classification != TIMING_MISS));
    }

    #[test]
    fn align_missed_notes_and_extra_hits() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
        ];
        let hits = vec![hit(0.0, 100, "snare"), hit(250.0, 100, "snare")];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(results[0].classification, TIMING_TIGHT);
        assert_eq!(results[1].classification, TIMING_MISS);
        assert_eq!(results[1].slot.as_ref().unwrap(), &slots[1]);
        assert!(results[1].hit.is_none());
        assert!(results[1].delta_ms.is_none());
        assert_eq!(results[2].classification, TIMING_EXTRA);
        assert!(results[2].slot.is_none());
        assert_eq!(results[2].hit.as_ref().unwrap(), &hits[1]);
    }

    #[test]
    fn align_is_one_to_one() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
        ];
        let hits = vec![
            hit(5.0, 100, "snare"),
            hit(20.0, 100, "snare"),
            hit(500.0, 100, "snare"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(
            classifications(&results),
            vec![TIMING_TIGHT, TIMING_TIGHT, TIMING_EXTRA]
        );
        // The closest hit wins slot 0, the second near-hit cannot double-book it.
        assert_eq!(results[0].hit.as_ref().unwrap(), &hits[0]);
        assert_eq!(results[2].hit.as_ref().unwrap(), &hits[1]);
    }

    #[test]
    fn align_group_filtering() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
        ];
        let hits = vec![hit(0.0, 100, "hihat"), hit(500.0, 100, "snare")];

        let filtered = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(
            classifications(&filtered),
            vec![TIMING_MISS, TIMING_TIGHT, TIMING_EXTRA]
        );
        assert_eq!(filtered[2].hit.as_ref().unwrap(), &hits[0]);

        let unfiltered = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, false);
        assert_eq!(
            classifications(&unfiltered),
            vec![TIMING_TIGHT, TIMING_TIGHT]
        );
        assert_eq!(unfiltered[0].hit.as_ref().unwrap(), &hits[0]);
    }

    #[test]
    fn align_custom_window_and_loose_classification() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 500.0, "snare", "R"),
        ];
        let hits = vec![hit(70.0, 100, "snare"), hit(500.0, 100, "snare")];

        let default_results =
            align_hits_to_grid(&slots, &hits, Some(65.0), 15.0, 30.0, true);
        assert_eq!(default_results[0].classification, TIMING_MISS);
        assert_eq!(default_results[2].classification, TIMING_EXTRA);

        let wide_results = align_hits_to_grid(&slots, &hits, Some(100.0), 15.0, 30.0, true);
        assert_eq!(wide_results[0].classification, TIMING_LOOSE);
        assert_close(wide_results[0].delta_ms.unwrap(), 70.0, 1e-9);
    }

    #[test]
    fn align_default_window_uses_slot_gap() {
        // Two slots 200 ms apart: 0.45 * 200 = 90, capped at 65 ms.
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "R"),
            make_slot(1, 0, 200.0, "snare", "R"),
        ];
        let hits = vec![hit(60.0, 100, "snare"), hit(140.0, 100, "snare")];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        // 60 ms is inside the 65 ms window; 140 ms is 60 ms from slot 1.
        assert_eq!(results[0].classification, TIMING_LOOSE);
        assert_eq!(results[1].classification, TIMING_LOOSE);
    }

    #[test]
    fn align_single_slot_defaults_to_50ms_window() {
        let slots = vec![make_slot(0, 0, 0.0, "snare", "R")];
        let inside =
            align_hits_to_grid(&slots, &[hit(49.0, 100, "snare")], None, 15.0, 30.0, true);
        assert_eq!(inside[0].classification, TIMING_LOOSE);
        let outside =
            align_hits_to_grid(&slots, &[hit(51.0, 100, "snare")], None, 15.0, 30.0, true);
        assert_eq!(outside[0].classification, TIMING_MISS);
        assert_eq!(outside[1].classification, TIMING_EXTRA);
    }

    #[test]
    fn align_simultaneous_chord_matches_all_three_slots() {
        let ns = 2_000_000_000i64;
        let slots = vec![
            make_slot_ns(0, 0, ns, "kick", "R"),
            make_slot_ns(1, 0, ns, "crash1", "R"),
            make_slot_ns(2, 0, ns, "snare", "R"),
        ];
        let hits = vec![
            hit_at_ns(ns, 100, "kick"),
            hit_at_ns(ns, 100, "crash1"),
            hit_at_ns(ns, 100, "snare"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        assert_eq!(
            classifications(&results),
            vec![TIMING_TIGHT, TIMING_TIGHT, TIMING_TIGHT]
        );
        assert!(results.iter().all(|result| result.hit.is_some()));
        let matched_timestamps: Vec<i64> = results
            .iter()
            .map(|result| result.hit.as_ref().unwrap().timestamp_ns)
            .collect();
        assert_eq!(matched_timestamps, vec![ns, ns, ns]);
        assert_eq!(
            results
                .iter()
                .filter(|result| result.classification == TIMING_EXTRA)
                .count(),
            0
        );

        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_eq!(bar.matched_count, 3);
        assert_close(bar.accuracy_pct, 100.0, 1e-9);
        assert_eq!(bar.extra_count, 0);
    }

    #[test]
    fn align_wrong_group_hit_rejected_or_matched_by_flag() {
        let slot = vec![make_slot(0, 0, 1000.0, "snare", "R")];
        let kick_hit = vec![hit(1000.0, 100, "kick")];

        let strict = align_hits_to_grid(&slot, &kick_hit, None, 15.0, 30.0, true);
        assert_eq!(strict[0].classification, TIMING_MISS);
        assert_eq!(strict[1].classification, TIMING_EXTRA);

        let lenient = align_hits_to_grid(&slot, &kick_hit, None, 15.0, 30.0, false);
        assert_eq!(lenient[0].classification, TIMING_TIGHT);
        assert_eq!(lenient[0].hit.as_ref().unwrap(), &kick_hit[0]);
        assert_eq!(lenient.len(), 1);
    }

    #[test]
    fn align_early_hit_before_next_bar_matches_next_bar_slot_zero() {
        let slots = vec![
            make_slot_ns(0, 0, 1_000_000_000, "snare", "R"),
            make_slot_ns(1, 1, 2_000_000_000, "snare", "R"),
        ];
        let early = hit_at_ns(2_000_000_000 - 12_000_000, 100, "snare");
        let results = align_hits_to_grid(&slots, &[early.clone()], None, 15.0, 30.0, true);
        assert_eq!(results[0].classification, TIMING_MISS);
        assert_eq!(results[1].hit.as_ref().unwrap(), &early);
        assert_close(results[1].delta_ms.unwrap(), -12.0, 1e-9);
        assert_eq!(results[1].classification, TIMING_TIGHT);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn align_late_hit_after_previous_bar_stays_on_previous_slot() {
        let slots = vec![
            make_slot_ns(0, 0, 1_000_000_000, "snare", "R"),
            make_slot_ns(1, 1, 2_000_000_000, "snare", "R"),
        ];
        let late = hit_at_ns(1_000_000_000 + 12_000_000, 100, "snare");
        let results = align_hits_to_grid(&slots, &[late.clone()], None, 15.0, 30.0, true);
        assert_eq!(results[0].hit.as_ref().unwrap(), &late);
        assert_close(results[0].delta_ms.unwrap(), 12.0, 1e-9);
        assert_eq!(results[0].classification, TIMING_TIGHT);
        assert_eq!(results[1].classification, TIMING_MISS);
    }

    #[test]
    fn align_zero_hits_is_all_misses_and_zero_accuracy() {
        let slots: Vec<GridSlot> = (0..4)
            .map(|index| {
                make_slot_ns(
                    index,
                    0,
                    1_000_000_000 + index as i64 * 100_000_000,
                    "snare",
                    "R",
                )
            })
            .collect();
        let results = align_hits_to_grid(&slots, &[], None, 15.0, 30.0, true);
        assert_eq!(results.len(), 4);
        assert!(results
            .iter()
            .all(|result| result.classification == TIMING_MISS));
        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_eq!(bar.accuracy_pct, 0.0);
        assert_eq!(bar.miss_count, 4);
        assert_eq!(bar.matched_count, 0);
        assert_eq!(bar.expected_count, 4);
    }

    #[test]
    fn align_zero_slots_marks_every_hit_extra() {
        let hits = vec![hit(1000.0, 100, "snare"), hit(1000.0, 100, "kick")];
        let results = align_hits_to_grid(&[], &hits, None, 15.0, 30.0, true);
        assert_eq!(results.len(), 2);
        assert!(results
            .iter()
            .all(|result| result.classification == TIMING_EXTRA));
        let bar = score_bar(0, "single_stroke", 120.0, 1, &[], &results);
        assert_eq!(bar.expected_count, 0);
        assert_eq!(bar.accuracy_pct, 0.0);
        assert_eq!(bar.extra_count, 2);
        assert_eq!(bar.matched_count, 0);
    }

    #[test]
    fn align_hits_per_group_window_preserves_polyrhythm_tolerance() {
        // 5:4 at 160 BPM: ride and snare slots only 75 ms apart across
        // different groups, while ride slots are 300 ms apart. A global
        // min-gap window (33.75 ms) would miss a 40 ms ride hit; per-group
        // windows keep the full 65 ms tolerance.
        let slots = vec![
            make_slot(0, 0, 0.0, "ride", "R"),
            make_slot(1, 0, 75.0, "snare", "R"),
            make_slot(2, 0, 300.0, "ride", "R"),
            make_slot(3, 0, 375.0, "snare", "R"),
            make_slot(4, 0, 600.0, "ride", "R"),
        ];
        let late_ride_hit = hit(340.0, 100, "ride");

        let group_results =
            align_hits_to_grid(&slots, &[late_ride_hit.clone()], None, 15.0, 30.0, true);
        let matched: Vec<&TimingHitResult> = group_results
            .iter()
            .filter(|result| {
                result
                    .hit
                    .as_ref()
                    .map(|hit| hit.timestamp_ns == late_ride_hit.timestamp_ns)
                    .unwrap_or(false)
            })
            .collect();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].slot.as_ref().unwrap(), &slots[2]);
        assert_close(matched[0].delta_ms.unwrap(), 40.0, 0.1);

        let ungrouped =
            align_hits_to_grid(&slots, &[late_ride_hit], None, 15.0, 30.0, false);
        assert_eq!(
            ungrouped
                .iter()
                .filter(|result| result.classification == TIMING_EXTRA)
                .count(),
            1
        );
    }

    #[test]
    fn align_thousand_slot_grid_is_one_to_one() {
        let slots: Vec<GridSlot> = (0..1000)
            .map(|index| {
                make_slot_ns(
                    index as i32,
                    0,
                    index as i64 * 125_000_000,
                    "snare",
                    "R",
                )
            })
            .collect();
        let mut hits: Vec<HitEvent> = slots
            .iter()
            .enumerate()
            .map(|(index, slot)| {
                let jitter_ns = ((index % 5) as i64 - 2) * 1_000_000;
                hit_at_ns(slot.expected_ns + jitter_ns, 100, "snare")
            })
            .collect();
        for index in 0..50 {
            hits.push(hit_at_ns(2_000_000_000_000 + index as i64, 100, "snare"));
        }

        let results = align_hits_to_grid(&slots, &hits, Some(20.0), 15.0, 30.0, true);
        let matched = results
            .iter()
            .filter(|result| result.slot.is_some())
            .collect::<Vec<_>>();
        assert_eq!(matched.len(), 1000);
        assert!(matched
            .iter()
            .all(|result| result.classification != TIMING_MISS));
        let extras = results
            .iter()
            .filter(|result| result.classification == TIMING_EXTRA)
            .count();
        assert!(extras >= 50);
        // Each hit is consumed at most once.
        let matched_timestamps: Vec<i64> = results
            .iter()
            .filter(|result| result.slot.is_some())
            .map(|result| result.hit.as_ref().unwrap().timestamp_ns)
            .collect();
        let unique: std::collections::HashSet<i64> =
            matched_timestamps.iter().copied().collect();
        assert_eq!(unique.len(), 1000);

        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_eq!(bar.expected_count, 1000);
        assert_eq!(bar.matched_count, 1000);
    }

    // -----------------------------------------------------------------------
    // Bar scoring
    // -----------------------------------------------------------------------

    #[test]
    fn score_bar_counts_accuracy_offsets_and_hands() {
        let slots = vec![
            make_slot(0, 0, 0.0, "snare", "L"),
            make_slot(1, 0, 500.0, "snare", "R"),
            make_slot(2, 0, 1000.0, "snare", "L"),
            make_slot(3, 0, 1500.0, "snare", "R"),
        ];
        let hits = vec![
            hit(0.0, 80, "snare"),
            hit(510.0, 60, "snare"),
            hit(980.0, 100, "snare"),
            hit(250.0, 50, "snare"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        let bar = score_bar(0, "single_stroke", 120.0, 2, &slots, &results);

        assert_eq!(bar.bar_index, 0);
        assert_eq!(bar.pattern_name, "single_stroke");
        assert_eq!(bar.bpm, 120.0);
        assert_eq!(bar.level, 2);
        assert_eq!(bar.expected_count, 4);
        assert_eq!(bar.matched_count, 3);
        assert_eq!(bar.tight_count, 2);
        assert_eq!(bar.good_count, 1);
        assert_eq!(bar.miss_count, 1);
        assert_eq!(bar.extra_count, 1);
        assert_close(bar.accuracy_pct, 75.0, 1e-9);

        assert_close(bar.mean_offset_ms, -10.0 / 3.0, 1e-9);
        let expected_jitter = (((0.0_f64 + 10.0 / 3.0).powi(2)
            + (10.0_f64 + 10.0 / 3.0).powi(2)
            + (-20.0_f64 + 10.0 / 3.0).powi(2))
            / 3.0)
            .sqrt();
        assert_close(bar.jitter_ms, expected_jitter, 1e-9);
        assert_close(bar.rmse_ms, (500.0_f64 / 3.0).sqrt(), 1e-9);

        assert_close(bar.left_offset_ms.unwrap(), -10.0, 1e-9);
        assert_close(bar.right_offset_ms.unwrap(), 10.0, 1e-9);
        assert_close(bar.hand_balance_ratio.unwrap(), 90.0 / 60.0, 1e-9);
    }

    #[test]
    fn score_bar_without_matches_or_slots() {
        let empty = score_bar(0, "empty", 100.0, 1, &[], &[]);
        assert_eq!(empty.expected_count, 0);
        assert_eq!(empty.accuracy_pct, 0.0);
        assert_eq!(empty.mean_offset_ms, 0.0);
        assert_eq!(empty.jitter_ms, 0.0);
        assert_eq!(empty.rmse_ms, 0.0);
        assert_eq!(empty.hand_balance_ratio, None);
        assert_eq!(empty.left_offset_ms, None);
        assert_eq!(empty.right_offset_ms, None);
    }

    #[test]
    fn score_bar_exact_mean_jitter_and_rmse() {
        let base = 1_000_000_000i64;
        let slots: Vec<GridSlot> = (0..3)
            .map(|index| {
                make_slot_ns(index, 0, base + index as i64 * 100_000_000, "snare", "R")
            })
            .collect();
        let offsets_ms: [f64; 3] = [0.0, 6.0, -12.0];
        let hits: Vec<HitEvent> = slots
            .iter()
            .zip(offsets_ms.iter())
            .map(|(slot, offset)| {
                hit_at_ns(
                    slot.expected_ns + (offset * 1_000_000.0).round() as i64,
                    100,
                    "snare",
                )
            })
            .collect();
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        let bar = score_bar(7, "single_stroke", 120.0, 2, &slots, &results);

        let mean = offsets_ms.iter().sum::<f64>() / 3.0;
        let variance = offsets_ms
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / 3.0;
        let rmse = (offsets_ms
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            / 3.0)
            .sqrt();
        assert_close(bar.mean_offset_ms, mean, 1e-9);
        assert_close(bar.jitter_ms, variance.sqrt(), 1e-9);
        assert_close(bar.rmse_ms, rmse, 1e-9);
        assert_eq!(bar.tight_count, 3);
        assert_close(bar.accuracy_pct, 100.0, 1e-9);
        assert_eq!(bar.hand_balance_ratio, None);
    }

    #[test]
    fn score_bar_hand_balance_requires_both_hands() {
        for sticking in ["L", "R"] {
            let slots = vec![
                make_slot_ns(0, 0, 1_000_000_000, "snare", sticking),
                make_slot_ns(1, 0, 1_100_000_000, "snare", sticking),
            ];
            let hits = vec![
                hit_at_ns(1_000_000_000, 90, "snare"),
                hit_at_ns(1_100_000_000, 110, "snare"),
            ];
            let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
            let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
            assert_eq!(bar.hand_balance_ratio, None);
            if sticking == "L" {
                assert_close(bar.left_offset_ms.unwrap(), 0.0, 1e-9);
                assert_eq!(bar.right_offset_ms, None);
            } else {
                assert_eq!(bar.left_offset_ms, None);
                assert_close(bar.right_offset_ms.unwrap(), 0.0, 1e-9);
            }
        }
    }

    #[test]
    fn score_bar_extra_hits_never_subtract_accuracy() {
        let slots = vec![
            make_slot_ns(0, 0, 1_000_000_000, "snare", "R"),
            make_slot_ns(1, 0, 1_100_000_000, "snare", "R"),
        ];
        let hits = vec![
            hit_at_ns(1_000_000_000, 100, "snare"),
            hit_at_ns(1_100_000_000, 100, "snare"),
            hit_at_ns(1_050_000_000, 100, "tom1"),
            hit_at_ns(1_150_000_000, 100, "tom1"),
            hit_at_ns(1_250_000_000, 100, "tom1"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_eq!(bar.tight_count, 2);
        assert_eq!(bar.extra_count, 3);
        assert_close(bar.accuracy_pct, 100.0, 1e-9);
    }

    #[test]
    fn score_bar_single_match_has_zero_jitter_and_absolute_rmse() {
        let slots = vec![make_slot_ns(0, 0, 1_000_000_000, "snare", "R")];
        let hits = vec![hit_at_ns(1_010_000_000, 100, "snare")];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_eq!(bar.matched_count, 1);
        assert_close(bar.mean_offset_ms, 10.0, 1e-9);
        assert_eq!(bar.jitter_ms, 0.0);
        // The Python implementation computes sqrt(mean(delta**2)) whenever
        // there is at least one matched offset, so a single delta keeps its
        // absolute magnitude in rmse_ms.
        assert_close(bar.rmse_ms, 10.0, 1e-9);
    }

    #[test]
    fn score_bar_ignores_non_hand_sticking_for_balance() {
        let slots = vec![
            make_slot_ns(0, 0, 1_000_000_000, "kick", "F"),
            make_slot_ns(1, 0, 1_100_000_000, "snare", "L"),
            make_slot_ns(2, 0, 1_200_000_000, "snare", "R"),
        ];
        let hits = vec![
            hit_at_ns(1_000_000_000, 100, "kick"),
            hit_at_ns(1_100_000_000, 70, "snare"),
            hit_at_ns(1_200_000_000, 100, "snare"),
        ];
        let results = align_hits_to_grid(&slots, &hits, None, 15.0, 30.0, true);
        let bar = score_bar(0, "single_stroke", 120.0, 1, &slots, &results);
        assert_close(bar.hand_balance_ratio.unwrap(), 0.7, 1e-9);
        assert_close(bar.left_offset_ms.unwrap(), 0.0, 1e-9);
        assert_close(bar.right_offset_ms.unwrap(), 0.0, 1e-9);
    }

    #[test]
    fn tempo_estimate_default_and_constants() {
        let estimate = TempoEstimate::default();
        assert_eq!(estimate.bpm, None);
        assert_eq!(estimate.confidence, 0.0);
        assert!(estimate.alternatives.is_empty());
        assert!(!estimate.stable);
        assert_eq!(TEMPO_CONFIDENCE_FLOOR, 0.35);
        assert_eq!(TEMPO_GROUPS, &["kick", "snare", "hihat"]);
    }
}
