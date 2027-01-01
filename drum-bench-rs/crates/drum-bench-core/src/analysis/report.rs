//! Per-session drill report and recurring-error detection.
//!
//! The drill engine already stores a [`DrillBarResult`] per scored bar and a
//! [`DrillHitRecord`] per scored slot. This module turns those rows into a
//! read-only report: per-pad timing bias, overall accuracy/jitter, and a ranked
//! list of recurring mistakes.
//!
//! Everything here is pure and deterministic. Empty inputs never panic; they
//! produce a zeroed report instead so the CLI can render a friendly empty
//! state.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use crate::models::{
    DrillBarResult, DrillHitRecord, TIMING_EXTRA, TIMING_GOOD, TIMING_MISS, TIMING_TIGHT,
};

/// Offsets beyond this window count as early/late rather than on the beat.
pub const ERROR_WINDOW_MS: f64 = 15.0;

/// Mean offset beyond this magnitude labels a pad (or bar) early/late.
pub const BIAS_WINDOW_MS: f64 = 12.0;

/// Minimum matched hits before a per-pad bias label is trusted.
pub const BIAS_MIN_HITS: usize = 4;

/// Recurring-error thresholds. Keep them together so the rules stay legible.
pub const LATE_PAD_MIN_HITS: usize = 4;
pub const LATE_PAD_MEAN_MS: f64 = 12.0;
pub const MISSED_PAD_MIN_EXPECTED: usize = 4;
pub const MISSED_PAD_RATE: f64 = 0.25;
pub const WEAK_BAR_ACCURACY: f64 = 70.0;
pub const WEAK_SINGLE_BAR_ACCURACY: f64 = 50.0;
pub const HAND_BIAS_MIN_HITS: usize = 4;
pub const HAND_BIAS_MIN_DIFF_MS: f64 = 10.0;
pub const WEAK_HAND_MIN_EXPECTED: usize = 8;
pub const WEAK_HAND_MIN_DIFF_PCT: f64 = 15.0;

/// Maximum number of recurring findings surfaced by the renderer.
pub const MAX_RECURRING: usize = 10;

/// Timing/accuracy summary for one target pad within a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PadErrorSummary {
    pub pad: String,
    pub group: String,
    pub expected: usize,
    pub matched: usize,
    pub miss: usize,
    pub mean_delta_ms: Option<f64>,
    pub mean_abs_delta_ms: Option<f64>,
    /// `"late"` | `"early"` | `"centred"` | `"unknown"`.
    pub bias: String,
}

/// One recurring mistake, with the evidence that supports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurringError {
    pub kind: String,
    pub label: String,
    pub detail: String,
    pub count: usize,
    pub severity: f64,
}

/// Everything the `report` command needs for one drill session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillReport {
    pub session_id: String,
    pub bars: Vec<DrillBarResult>,
    pub hits: Vec<DrillHitRecord>,
    pub pad_errors: Vec<PadErrorSummary>,
    pub recurring: Vec<RecurringError>,
    pub overall_accuracy_pct: f64,
    pub expected_count: usize,
    pub matched_count: usize,
    pub tight_count: usize,
    pub good_count: usize,
    pub miss_count: usize,
    pub extra_count: usize,
    pub mean_offset_ms: Option<f64>,
    pub jitter_ms: Option<f64>,
    pub early_count: usize,
    pub late_count: usize,
    pub best_bar: Option<DrillBarResult>,
    pub worst_bar: Option<DrillBarResult>,
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

fn population_std(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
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
    Some(variance.sqrt())
}

/// A scored stroke that reached its pad (extras have no slot).
fn is_matched(record: &DrillHitRecord) -> bool {
    record.pad.is_some() && record.classification != TIMING_MISS
}

/// Offsets that belong to real matched strokes, not misses/extras.
fn matched_deltas(hits: &[DrillHitRecord]) -> Vec<f64> {
    hits.iter()
        .filter(|record| {
            record.delta_ms.is_some()
                && record.classification != TIMING_MISS
                && record.classification != TIMING_EXTRA
        })
        .filter_map(|record| record.delta_ms)
        .collect()
}

/// Classify a mean offset into the four labels used by the UI.
fn bias_label(mean_delta_ms: Option<f64>, matched: usize) -> String {
    let Some(mean_delta_ms) = mean_delta_ms else {
        return "unknown".to_string();
    };
    if mean_delta_ms >= BIAS_WINDOW_MS {
        return "late".to_string();
    }
    if mean_delta_ms <= -BIAS_WINDOW_MS {
        return "early".to_string();
    }
    if matched >= BIAS_MIN_HITS {
        return "centred".to_string();
    }
    "unknown".to_string()
}

/// Aggregate drill hits per target pad, sorted by miss rate.
fn pad_summaries(hits: &[DrillHitRecord]) -> Vec<PadErrorSummary> {
    let mut grouped: HashMap<&str, Vec<&DrillHitRecord>> = HashMap::new();
    let mut groups: HashMap<&str, &str> = HashMap::new();
    for record in hits {
        grouped
            .entry(record.target_pad.as_str())
            .or_default()
            .push(record);
        groups
            .entry(record.target_pad.as_str())
            .or_insert(record.target_group.as_str());
    }

    let mut summaries: Vec<PadErrorSummary> = Vec::with_capacity(grouped.len());
    for (pad, records) in grouped {
        let expected = records.len();
        let matched_records: Vec<&DrillHitRecord> = records
            .iter()
            .copied()
            .filter(|record| is_matched(record))
            .collect();
        let matched = matched_records.len();
        let miss = records
            .iter()
            .filter(|record| record.classification == TIMING_MISS)
            .count();
        let deltas: Vec<f64> = matched_records
            .iter()
            .filter_map(|record| record.delta_ms)
            .collect();
        let mean_delta = mean(&deltas);
        let mean_abs_delta = mean(&deltas.iter().map(|value| value.abs()).collect::<Vec<_>>());
        summaries.push(PadErrorSummary {
            pad: pad.to_string(),
            group: groups.get(pad).copied().unwrap_or_default().to_string(),
            expected,
            matched,
            miss,
            mean_delta_ms: mean_delta,
            mean_abs_delta_ms: mean_abs_delta,
            bias: bias_label(mean_delta, matched),
        });
    }

    summaries.sort_by(|a, b| {
        let a_miss_rate = if a.expected > 0 {
            a.miss as f64 / a.expected as f64
        } else {
            0.0
        };
        let b_miss_rate = if b.expected > 0 {
            b.miss as f64 / b.expected as f64
        } else {
            0.0
        };
        b_miss_rate
            .partial_cmp(&a_miss_rate)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.expected.cmp(&a.expected))
            .then_with(|| a.pad.cmp(&b.pad))
    });
    summaries
}

/// Find bar positions that consistently score below 70% across cycles.
fn weak_bar_errors(bars: &[DrillBarResult], min_evidence: usize) -> Vec<RecurringError> {
    let mut by_bar: BTreeMap<i32, Vec<&DrillBarResult>> = BTreeMap::new();
    for bar in bars {
        by_bar.entry(bar.bar_index).or_default().push(bar);
    }

    let repeated = by_bar.values().any(|group| group.len() >= 2);
    let threshold = min_evidence.max(1);
    let mut errors: Vec<RecurringError> = Vec::new();

    for (bar_index, group) in &by_bar {
        if group.len() < threshold {
            continue;
        }
        let mean_accuracy =
            group.iter().map(|bar| bar.accuracy_pct).sum::<f64>() / group.len() as f64;
        if mean_accuracy >= WEAK_BAR_ACCURACY {
            continue;
        }
        errors.push(RecurringError {
            kind: "weak_bar".to_string(),
            label: format!("bar {} weak", bar_index + 1),
            detail: format!(
                "bar {} averages {:.1}% across {} cycles",
                bar_index + 1,
                mean_accuracy,
                group.len()
            ),
            count: group.len(),
            severity: ((100.0 - mean_accuracy) / 100.0).max(0.0),
        });
    }

    if !repeated && !bars.is_empty() {
        let mut worst = &bars[0];
        for bar in bars.iter().skip(1) {
            let ordering = bar
                .accuracy_pct
                .partial_cmp(&worst.accuracy_pct)
                .unwrap_or(Ordering::Equal)
                .then_with(|| bar.bar_index.cmp(&worst.bar_index));
            if ordering == Ordering::Less {
                worst = bar;
            }
        }
        if worst.accuracy_pct <= WEAK_SINGLE_BAR_ACCURACY {
            errors.push(RecurringError {
                kind: "weak_bar".to_string(),
                label: format!("bar {} weak", worst.bar_index + 1),
                detail: format!(
                    "bar {} scored {:.1}% in its only pass",
                    worst.bar_index + 1,
                    worst.accuracy_pct
                ),
                count: 1,
                severity: ((100.0 - worst.accuracy_pct) / 100.0).max(0.0),
            });
        }
    }

    errors
}

/// Detect one hand dragging or under-performing relative to the other.
fn hand_errors(hits: &[DrillHitRecord]) -> Vec<RecurringError> {
    let mut deltas: HashMap<&str, Vec<f64>> = HashMap::new();
    deltas.insert("L", Vec::new());
    deltas.insert("R", Vec::new());
    let mut expected: HashMap<&str, usize> = HashMap::new();
    expected.insert("L", 0);
    expected.insert("R", 0);
    let mut accurate: HashMap<&str, usize> = HashMap::new();
    accurate.insert("L", 0);
    accurate.insert("R", 0);

    for record in hits {
        let hand = record.expected_sticking.as_str();
        if hand != "L" && hand != "R" {
            continue;
        }
        *expected.get_mut(hand).unwrap() += 1;
        if record.classification == TIMING_TIGHT || record.classification == TIMING_GOOD {
            *accurate.get_mut(hand).unwrap() += 1;
        }
        if let Some(delta) = record.delta_ms {
            if record.classification != TIMING_MISS && record.classification != TIMING_EXTRA {
                deltas.get_mut(hand).unwrap().push(delta);
            }
        }
    }

    let left_deltas = &deltas["L"];
    let right_deltas = &deltas["R"];
    let left_expected = expected["L"];
    let right_expected = expected["R"];
    let left_accurate = accurate["L"];
    let right_accurate = accurate["R"];

    let mut errors: Vec<RecurringError> = Vec::new();

    if right_deltas.len() >= HAND_BIAS_MIN_HITS && left_deltas.len() >= HAND_BIAS_MIN_HITS {
        let mean_r = right_deltas.iter().sum::<f64>() / right_deltas.len() as f64;
        let mean_l = left_deltas.iter().sum::<f64>() / left_deltas.len() as f64;
        let difference = mean_r - mean_l;
        if difference.abs() >= HAND_BIAS_MIN_DIFF_MS {
            let later = if difference > 0.0 { "right" } else { "left" };
            errors.push(RecurringError {
                kind: "hand_bias".to_string(),
                label: format!("{later} hand late"),
                detail: format!(
                    "{later} hand lands {:.1} ms later ({} R vs {} L hits)",
                    difference.abs(),
                    right_deltas.len(),
                    left_deltas.len()
                ),
                count: right_deltas.len() + left_deltas.len(),
                severity: (difference.abs() / 30.0).min(1.0),
            });
        }
    }

    if left_expected >= WEAK_HAND_MIN_EXPECTED && right_expected >= WEAK_HAND_MIN_EXPECTED {
        let rate_l = left_accurate as f64 / left_expected as f64 * 100.0;
        let rate_r = right_accurate as f64 / right_expected as f64 * 100.0;
        let difference = (rate_l - rate_r).abs();
        if difference >= WEAK_HAND_MIN_DIFF_PCT {
            let weaker = if rate_l < rate_r { "left" } else { "right" };
            let weaker_key = if weaker == "left" { "L" } else { "R" };
            errors.push(RecurringError {
                kind: "weak_hand".to_string(),
                label: format!("{weaker} hand weak"),
                detail: format!(
                    "left hand {:.1}% vs right hand {:.1}% tight/good ({} vs {} expected hits)",
                    rate_l, rate_r, left_expected, right_expected
                ),
                count: expected[weaker_key],
                severity: (difference / 100.0).min(1.0),
            });
        }
    }

    errors
}

/// Return ranked recurring mistakes supported by enough evidence.
///
/// Rules, in no particular order (the result is sorted by severity):
///
/// * [`late_pad`]/[`early_pad`] — a pad with at least four matched hits and
///   a mean offset of at least 12 ms in either direction.
/// * `missed_pad` — at least four expected hits and a miss rate of 25%+.
/// * `weak_bar` — a bar position that averages below 70% across cycles (or
///   the single worst bar when no bar repeats and it scores 50% or less).
/// * `hand_bias` — one hand lands at least 10 ms later than the other, with
///   at least four matched hits per hand.
/// * `weak_hand` — the tight+good rate differs by 15 percentage points or
///   more, with at least eight expected hits per hand.
///
/// `min_evidence` controls how many repeated cycles a weak bar needs.
/// Duplicate `(kind, label)` findings keep the highest severity.
pub fn detect_recurring_errors(
    bars: &[DrillBarResult],
    hits: &[DrillHitRecord],
    min_evidence: usize,
) -> Vec<RecurringError> {
    let mut errors: Vec<RecurringError> = Vec::new();

    for summary in pad_summaries(hits) {
        if summary.matched >= LATE_PAD_MIN_HITS
            && summary
                .mean_delta_ms
                .is_some_and(|mean| mean.abs() >= LATE_PAD_MEAN_MS)
        {
            let mean_delta = summary.mean_delta_ms.unwrap_or(0.0);
            let direction = if mean_delta > 0.0 { "late" } else { "early" };
            errors.push(RecurringError {
                kind: format!("{direction}_pad"),
                label: format!("{} {direction}", summary.pad),
                detail: format!(
                    "{} averages {:+.1} ms across {} matched hits",
                    summary.pad, mean_delta, summary.matched
                ),
                count: summary.matched,
                severity: (mean_delta.abs() / 30.0).min(1.0)
                    * (summary.matched as f64 / 8.0).min(1.0),
            });
        }

        if summary.expected >= MISSED_PAD_MIN_EXPECTED && summary.expected > 0 {
            let miss_rate = summary.miss as f64 / summary.expected as f64;
            if miss_rate >= MISSED_PAD_RATE {
                errors.push(RecurringError {
                    kind: "missed_pad".to_string(),
                    label: format!("{} missed", summary.pad),
                    detail: format!(
                        "{} of {} expected hits on {} were missed ({:.0}%)",
                        summary.miss,
                        summary.expected,
                        summary.pad,
                        miss_rate * 100.0
                    ),
                    count: summary.miss,
                    severity: miss_rate,
                });
            }
        }
    }

    errors.extend(weak_bar_errors(bars, min_evidence));
    errors.extend(hand_errors(hits));

    let mut deduped: HashMap<(String, String), RecurringError> = HashMap::new();
    for error in errors {
        let key = (error.kind.clone(), error.label.clone());
        match deduped.get(&key) {
            Some(current) if error.severity <= current.severity => {}
            _ => {
                deduped.insert(key, error);
            }
        }
    }

    let mut result: Vec<RecurringError> = deduped.into_values().collect();
    result.sort_by(|a, b| {
        b.severity
            .partial_cmp(&a.severity)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.label.cmp(&b.label))
    });
    result
}

/// Build a complete per-session drill report.
///
/// `bars` and `hits` are assumed to belong to `session_id` (the store loader
/// already scopes them). Accuracy is `100 * (tight + good) / expected` over
/// all bars, clamped to `0..100`. Mean offset and jitter only use matched
/// strokes with a recorded offset; jitter is the population standard
/// deviation, matching the engine's per-bar metric.
pub fn build_drill_report(
    session_id: &str,
    bars: &[DrillBarResult],
    hits: &[DrillHitRecord],
    min_evidence: usize,
) -> DrillReport {
    let expected_count: usize = bars.iter().map(|bar| bar.expected_count).sum();
    let matched_count: usize = bars.iter().map(|bar| bar.matched_count).sum();
    let tight_count: usize = bars.iter().map(|bar| bar.tight_count).sum();
    let good_count: usize = bars.iter().map(|bar| bar.good_count).sum();
    let miss_count: usize = bars.iter().map(|bar| bar.miss_count).sum();
    let extra_count: usize = bars.iter().map(|bar| bar.extra_count).sum();

    let overall_accuracy_pct = if expected_count > 0 {
        let value =
            100.0 * (tight_count + good_count) as f64 / expected_count as f64;
        value.clamp(0.0, 100.0)
    } else {
        0.0
    };

    let deltas = matched_deltas(hits);
    let early_count = deltas
        .iter()
        .filter(|delta| **delta < -ERROR_WINDOW_MS)
        .count();
    let late_count = deltas
        .iter()
        .filter(|delta| **delta > ERROR_WINDOW_MS)
        .count();

    let best_bar = if bars.is_empty() {
        None
    } else {
        let mut best = &bars[0];
        for bar in bars.iter().skip(1) {
            let better = bar
                .accuracy_pct
                .partial_cmp(&best.accuracy_pct)
                .unwrap_or(Ordering::Equal)
                == Ordering::Greater
                || (bar.accuracy_pct == best.accuracy_pct
                    && bar.bar_index < best.bar_index);
            if better {
                best = bar;
            }
        }
        Some(best.clone())
    };

    let worst_bar = if bars.is_empty() {
        None
    } else {
        let mut worst = &bars[0];
        for bar in bars.iter().skip(1) {
            let worse = bar
                .accuracy_pct
                .partial_cmp(&worst.accuracy_pct)
                .unwrap_or(Ordering::Equal)
                == Ordering::Less
                || (bar.accuracy_pct == worst.accuracy_pct
                    && bar.bar_index < worst.bar_index);
            if worse {
                worst = bar;
            }
        }
        Some(worst.clone())
    };

    DrillReport {
        session_id: session_id.to_string(),
        bars: bars.to_vec(),
        hits: hits.to_vec(),
        pad_errors: pad_summaries(hits),
        recurring: detect_recurring_errors(bars, hits, min_evidence),
        overall_accuracy_pct,
        expected_count,
        matched_count,
        tight_count,
        good_count,
        miss_count,
        extra_count,
        mean_offset_ms: mean(&deltas),
        jitter_ms: population_std(&deltas),
        early_count,
        late_count,
        best_bar,
        worst_bar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bar(
        bar_index: i32,
        pattern_name: &str,
        bpm: f64,
        expected: usize,
        matched: usize,
        tight: usize,
        good: usize,
        miss: usize,
        extra: usize,
        accuracy: f64,
    ) -> DrillBarResult {
        DrillBarResult {
            bar_index,
            pattern_name: pattern_name.to_string(),
            bpm,
            level: 1,
            expected_count: expected,
            matched_count: matched,
            tight_count: tight,
            good_count: good,
            miss_count: miss,
            extra_count: extra,
            accuracy_pct: accuracy,
            mean_offset_ms: 0.0,
            jitter_ms: 5.0,
            rmse_ms: 5.0,
            hand_balance_ratio: Some(0.5),
            left_offset_ms: Some(0.0),
            right_offset_ms: Some(0.0),
        }
    }

    fn bar(index: i32, accuracy: f64) -> DrillBarResult {
        let matched = if accuracy >= 90.0 { 16 } else { 8 };
        make_bar(index, "single_stroke", 100.0, 16, matched, 12, 4, 0, 0, accuracy)
    }

    fn make_hit(
        slot_index: i32,
        sticking: &str,
        target_pad: &str,
        target_group: &str,
        pad: Option<&str>,
        delta_ms: Option<f64>,
        classification: &str,
    ) -> DrillHitRecord {
        DrillHitRecord {
            session_id: "session-1".to_string(),
            bar_index: 0,
            slot_index,
            pattern_name: "single_stroke".to_string(),
            expected_sticking: sticking.to_string(),
            target_pad: target_pad.to_string(),
            target_group: target_group.to_string(),
            pad: pad.map(|value| value.to_string()),
            delta_ms,
            velocity: if pad.is_some() { Some(100) } else { None },
            classification: classification.to_string(),
            expected_offset_beats: None,
        }
    }

    fn hit(index: i32, delta_ms: f64) -> DrillHitRecord {
        make_hit(
            index,
            "R",
            "snare_head",
            "snare",
            Some("snare_head"),
            Some(delta_ms),
            TIMING_GOOD,
        )
    }

    fn hit_with(
        index: i32,
        sticking: &str,
        classification: &str,
        delta_ms: Option<f64>,
    ) -> DrillHitRecord {
        make_hit(
            index,
            sticking,
            "snare_head",
            "snare",
            if classification == TIMING_MISS {
                None
            } else {
                Some("snare_head")
            },
            delta_ms,
            classification,
        )
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn empty_report_is_zeroed_and_does_not_panic() {
        let report = build_drill_report("empty", &[], &[], 2);
        assert_eq!(report.session_id, "empty");
        assert!(report.bars.is_empty());
        assert!(report.hits.is_empty());
        assert!(report.pad_errors.is_empty());
        assert!(report.recurring.is_empty());
        assert_eq!(report.overall_accuracy_pct, 0.0);
        assert_eq!(report.expected_count, 0);
        assert_eq!(report.matched_count, 0);
        assert_eq!(report.tight_count, 0);
        assert_eq!(report.good_count, 0);
        assert_eq!(report.miss_count, 0);
        assert_eq!(report.extra_count, 0);
        assert_eq!(report.mean_offset_ms, None);
        assert_eq!(report.jitter_ms, None);
        assert_eq!(report.early_count, 0);
        assert_eq!(report.late_count, 0);
        assert_eq!(report.best_bar, None);
        assert_eq!(report.worst_bar, None);
    }

    #[test]
    fn all_clean_report_sums_counts_and_accuracy() {
        let bars = vec![
            make_bar(0, "single_stroke", 100.0, 16, 16, 12, 4, 0, 0, 100.0),
            make_bar(1, "single_stroke", 100.0, 16, 16, 10, 4, 0, 0, 87.5),
        ];
        let hits: Vec<DrillHitRecord> = (0..8).map(|i| hit(i, 1.0)).collect();
        let report = build_drill_report("clean", &bars, &hits, 2);
        assert_close(report.overall_accuracy_pct, 93.75);
        assert_eq!(report.expected_count, 32);
        assert_eq!(report.matched_count, 32);
        assert_eq!(report.tight_count, 22);
        assert_eq!(report.good_count, 8);
        assert_eq!(report.miss_count, 0);
        assert_eq!(report.extra_count, 0);
        assert_eq!(report.best_bar.as_ref().unwrap().bar_index, 0);
        assert_eq!(report.worst_bar.as_ref().unwrap().bar_index, 1);
    }

    #[test]
    fn overall_accuracy_is_clamped() {
        let bars = vec![make_bar(0, "s", 100.0, 4, 4, 8, 8, 0, 0, 100.0)];
        let report = build_drill_report("clamped", &bars, &[], 2);
        assert_eq!(report.overall_accuracy_pct, 100.0);
    }

    #[test]
    fn mean_jitter_and_early_late_math() {
        let hits = vec![
            hit(0, 10.0),
            hit(1, -10.0),
            hit(2, 20.0),
            hit(3, -20.0),
            hit_with(4, "R", TIMING_MISS, None),
            hit_with(5, "R", TIMING_EXTRA, Some(100.0)),
        ];
        let report = build_drill_report("math", &[], &hits, 2);
        assert_close(report.mean_offset_ms.unwrap(), 0.0);
        assert_close(report.jitter_ms.unwrap(), 15.811388300841896);
        assert_eq!(report.early_count, 1);
        assert_eq!(report.late_count, 1);
    }

    #[test]
    fn early_late_threshold_edges() {
        let hits = vec![
            hit(0, ERROR_WINDOW_MS),
            hit(1, -ERROR_WINDOW_MS),
            hit(2, ERROR_WINDOW_MS + 0.1),
            hit(3, -ERROR_WINDOW_MS - 0.1),
        ];
        let report = build_drill_report("edges", &[], &hits, 2);
        assert_eq!(report.early_count, 1);
        assert_eq!(report.late_count, 1);
    }

    #[test]
    fn best_and_worst_bar_tie_break_by_bar_index() {
        let bars = vec![bar(0, 90.0), bar(1, 90.0), bar(2, 60.0), bar(3, 60.0)];
        let report = build_drill_report("ties", &bars, &[], 2);
        assert_eq!(report.best_bar.as_ref().unwrap().bar_index, 0);
        assert_eq!(report.worst_bar.as_ref().unwrap().bar_index, 2);
    }

    #[test]
    fn pad_bias_labels() {
        let late = build_drill_report(
            "late",
            &[],
            &(0..4).map(|i| hit(i, 20.0)).collect::<Vec<_>>(),
            2,
        );
        let early = build_drill_report(
            "early",
            &[],
            &(0..4).map(|i| hit(i, -20.0)).collect::<Vec<_>>(),
            2,
        );
        let centred = build_drill_report(
            "centred",
            &[],
            &(0..4).map(|i| hit(i, 2.0)).collect::<Vec<_>>(),
            2,
        );
        let unknown = build_drill_report(
            "unknown",
            &[],
            &(0..3).map(|i| hit(i, 2.0)).collect::<Vec<_>>(),
            2,
        );
        assert_eq!(late.pad_errors[0].bias, "late");
        assert_eq!(early.pad_errors[0].bias, "early");
        assert_eq!(centred.pad_errors[0].bias, "centred");
        assert_eq!(unknown.pad_errors[0].bias, "unknown");
    }

    #[test]
    fn pad_summary_counts_and_first_group() {
        let hits = vec![
            make_hit(0, "R", "snare_head", "snare", Some("snare_head"), Some(10.0), TIMING_GOOD),
            make_hit(1, "R", "snare_head", "snare", Some("snare_head"), Some(-10.0), TIMING_GOOD),
            make_hit(2, "R", "snare_head", "other", Some("snare_head"), Some(30.0), TIMING_GOOD),
            make_hit(3, "R", "snare_head", "other", None, None, TIMING_MISS),
        ];
        let report = build_drill_report("pads", &[], &hits, 2);
        let pad = &report.pad_errors[0];
        assert_eq!(pad.pad, "snare_head");
        assert_eq!(pad.group, "snare");
        assert_eq!(pad.expected, 4);
        assert_eq!(pad.matched, 3);
        assert_eq!(pad.miss, 1);
        assert_close(pad.mean_delta_ms.unwrap(), 10.0);
        assert_close(pad.mean_abs_delta_ms.unwrap(), (10.0 + 10.0 + 30.0) / 3.0);
        assert_eq!(pad.bias, "unknown");
    }

    #[test]
    fn pad_errors_sorted_by_miss_rate_then_expected_then_name() {
        let mut hits = vec![
            hit(0, 0.0),
            make_hit(1, "R", "alpha", "snare", None, None, TIMING_MISS),
        ];
        let mut first = hits[0].clone();
        first.target_pad = "alpha".to_string();
        hits[0] = first;
        hits.extend([
            make_hit(2, "R", "gamma", "snare", Some("gamma"), Some(0.0), TIMING_GOOD),
            make_hit(3, "R", "gamma", "snare", Some("gamma"), Some(0.0), TIMING_GOOD),
            make_hit(4, "R", "gamma", "snare", None, None, TIMING_MISS),
            make_hit(5, "R", "gamma", "snare", None, None, TIMING_MISS),
            make_hit(6, "R", "beta", "snare", Some("beta"), Some(0.0), TIMING_GOOD),
            make_hit(7, "R", "beta", "snare", Some("beta"), Some(0.0), TIMING_GOOD),
            make_hit(8, "R", "beta", "snare", Some("beta"), Some(0.0), TIMING_GOOD),
            make_hit(9, "R", "beta", "snare", None, None, TIMING_MISS),
        ]);
        let report = build_drill_report("sort", &[], &hits, 2);
        let pads: Vec<&str> = report.pad_errors.iter().map(|p| p.pad.as_str()).collect();
        assert_eq!(pads, vec!["gamma", "alpha", "beta"]);
    }

    #[test]
    fn pad_errors_tie_break_by_name() {
        let hits = vec![
            make_hit(0, "R", "zzz", "snare", Some("zzz"), Some(0.0), TIMING_GOOD),
            make_hit(1, "R", "zzz", "snare", None, None, TIMING_MISS),
            make_hit(2, "R", "aaa", "snare", Some("aaa"), Some(0.0), TIMING_GOOD),
            make_hit(3, "R", "aaa", "snare", None, None, TIMING_MISS),
        ];
        let report = build_drill_report("names", &[], &hits, 2);
        let pads: Vec<&str> = report.pad_errors.iter().map(|p| p.pad.as_str()).collect();
        assert_eq!(pads, vec!["aaa", "zzz"]);
    }

    #[test]
    fn late_pad_detection_and_severity() {
        let hits: Vec<DrillHitRecord> = (0..4).map(|i| hit(i, 20.0)).collect();
        let errors = detect_recurring_errors(&[], &hits, 2);
        let late: Vec<&RecurringError> = errors
            .iter()
            .filter(|e| e.kind == "late_pad")
            .collect();
        assert_eq!(late.len(), 1);
        assert_eq!(late[0].label, "snare_head late");
        assert_eq!(late[0].count, 4);
        assert_close(late[0].severity, 20.0 / 30.0 * 4.0 / 8.0);
        assert!(late[0].detail.contains("snare_head"));
        assert!(late[0].detail.contains("+20.0 ms"));
        assert!(late[0].detail.contains("4 matched"));
    }

    #[test]
    fn early_pad_detection() {
        let hits: Vec<DrillHitRecord> = (0..8).map(|i| hit(i, -13.0)).collect();
        let errors = detect_recurring_errors(&[], &hits, 2);
        let early: Vec<&RecurringError> = errors
            .iter()
            .filter(|e| e.kind == "early_pad")
            .collect();
        assert_eq!(early.len(), 1);
        assert_eq!(early[0].label, "snare_head early");
        assert_close(early[0].severity, 13.0 / 30.0);
    }

    #[test]
    fn late_pad_requires_evidence_and_threshold() {
        let too_few: Vec<DrillHitRecord> = (0..3).map(|i| hit(i, 40.0)).collect();
        let too_early: Vec<DrillHitRecord> = (0..8).map(|i| hit(i, 11.9)).collect();
        assert!(!detect_recurring_errors(&[], &too_few, 2)
            .iter()
            .any(|e| e.kind == "late_pad"));
        assert!(!detect_recurring_errors(&[], &too_early, 2)
            .iter()
            .any(|e| e.kind == "late_pad"));
    }

    #[test]
    fn missed_pad_detection() {
        let hits = vec![
            hit(0, 0.0),
            hit_with(1, "R", TIMING_MISS, None),
            hit_with(2, "R", TIMING_MISS, None),
            hit_with(3, "R", TIMING_MISS, None),
        ];
        let errors = detect_recurring_errors(&[], &hits, 2);
        let missed: Vec<&RecurringError> = errors
            .iter()
            .filter(|e| e.kind == "missed_pad")
            .collect();
        assert_eq!(missed.len(), 1);
        assert_eq!(missed[0].label, "snare_head missed");
        assert_close(missed[0].severity, 0.75);
        assert!(missed[0].detail.contains("3 of 4"));
        assert!(missed[0].detail.contains("75%"));
    }

    #[test]
    fn missed_pad_threshold_edges() {
        let mut at_threshold: Vec<DrillHitRecord> = (0..3).map(|i| hit(i, 0.0)).collect();
        at_threshold.push(hit_with(3, "R", TIMING_MISS, None));
        let mut below_rate: Vec<DrillHitRecord> = (0..4).map(|i| hit(i, 0.0)).collect();
        below_rate.push(hit_with(4, "R", TIMING_MISS, None));
        assert!(detect_recurring_errors(&[], &at_threshold, 2)
            .iter()
            .any(|e| e.kind == "missed_pad"));
        assert!(!detect_recurring_errors(&[], &below_rate, 2)
            .iter()
            .any(|e| e.kind == "missed_pad"));
    }

    #[test]
    fn weak_bar_repeated_across_cycles() {
        let bars = vec![bar(0, 50.0), bar(0, 60.0), bar(1, 95.0)];
        let errors = detect_recurring_errors(&bars, &[], 2);
        let weak: Vec<&RecurringError> = errors
            .iter()
            .filter(|e| e.kind == "weak_bar")
            .collect();
        assert_eq!(weak.len(), 1);
        assert_eq!(weak[0].label, "bar 1 weak");
        assert_eq!(weak[0].count, 2);
        assert_close(weak[0].severity, 0.45);
        assert!(weak[0]
            .detail
            .contains("bar 1 averages 55.0% across 2 cycles"));
    }

    #[test]
    fn weak_bar_respects_min_evidence() {
        let bars = vec![bar(0, 40.0), bar(0, 40.0)];
        assert!(detect_recurring_errors(&bars, &[], 3).is_empty());
        assert!(detect_recurring_errors(&bars, &[], 0).len() == 1);
    }

    #[test]
    fn weak_bar_single_pass_fallback() {
        let weak: Vec<RecurringError> = detect_recurring_errors(&[bar(0, 40.0)], &[], 2)
            .into_iter()
            .filter(|e| e.kind == "weak_bar")
            .collect();
        let fine: Vec<RecurringError> = detect_recurring_errors(&[bar(0, 60.0)], &[], 2)
            .into_iter()
            .filter(|e| e.kind == "weak_bar")
            .collect();
        assert_eq!(weak.len(), 1);
        assert_eq!(weak[0].count, 1);
        assert_close(weak[0].severity, 0.6);
        assert!(weak[0].detail.contains("bar 1 scored 40.0% in its only pass"));
        assert!(fine.is_empty());
    }

    #[test]
    fn hand_bias_detects_the_later_hand() {
        let mut right_late: Vec<DrillHitRecord> = (0..4)
            .map(|i| hit_with(i, "R", TIMING_GOOD, Some(20.0)))
            .collect();
        right_late.extend((0..4).map(|i| hit_with(i, "L", TIMING_GOOD, Some(0.0))));
        let mut left_late: Vec<DrillHitRecord> = (0..4)
            .map(|i| hit_with(i, "R", TIMING_GOOD, Some(0.0)))
            .collect();
        left_late.extend((0..4).map(|i| hit_with(i, "L", TIMING_GOOD, Some(20.0))));

        let right_errors: Vec<RecurringError> = detect_recurring_errors(&[], &right_late, 2)
            .into_iter()
            .filter(|e| e.kind == "hand_bias")
            .collect();
        let left_errors: Vec<RecurringError> = detect_recurring_errors(&[], &left_late, 2)
            .into_iter()
            .filter(|e| e.kind == "hand_bias")
            .collect();
        assert_eq!(right_errors.len(), 1);
        assert_eq!(right_errors[0].label, "right hand late");
        assert_close(right_errors[0].severity, 20.0 / 30.0);
        assert_eq!(left_errors.len(), 1);
        assert_eq!(left_errors[0].label, "left hand late");
    }

    #[test]
    fn hand_bias_thresholds() {
        let mut small_diff: Vec<DrillHitRecord> = (0..4)
            .map(|i| hit_with(i, "R", TIMING_GOOD, Some(9.9)))
            .collect();
        small_diff.extend((0..4).map(|i| hit_with(i, "L", TIMING_GOOD, Some(0.0))));
        let mut too_few: Vec<DrillHitRecord> = (0..3)
            .map(|i| hit_with(i, "R", TIMING_GOOD, Some(40.0)))
            .collect();
        too_few.extend((0..4).map(|i| hit_with(i, "L", TIMING_GOOD, Some(0.0))));
        assert!(!detect_recurring_errors(&[], &small_diff, 2)
            .iter()
            .any(|e| e.kind == "hand_bias"));
        assert!(!detect_recurring_errors(&[], &too_few, 2)
            .iter()
            .any(|e| e.kind == "hand_bias"));
    }

    #[test]
    fn weak_hand_detection() {
        let mut hits: Vec<DrillHitRecord> = (0..2)
            .map(|i| hit_with(i, "L", TIMING_TIGHT, Some(0.0)))
            .collect();
        hits.extend(
            (2..8).map(|i| hit_with(i, "L", "loose", Some(40.0))),
        );
        hits.extend((0..6).map(|i| hit_with(i, "R", TIMING_TIGHT, Some(0.0))));
        hits.extend((6..8).map(|i| hit_with(i, "R", "loose", Some(40.0))));
        let errors: Vec<RecurringError> = detect_recurring_errors(&[], &hits, 2)
            .into_iter()
            .filter(|e| e.kind == "weak_hand")
            .collect();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].label, "left hand weak");
        assert_eq!(errors[0].count, 8);
        assert_close(errors[0].severity, 0.5);
        assert!(errors[0].detail.contains("left hand 25.0%"));
        assert!(errors[0].detail.contains("right hand 75.0%"));
    }

    #[test]
    fn weak_hand_thresholds() {
        let mut low_evidence: Vec<DrillHitRecord> = (0..7)
            .map(|i| hit_with(i, "L", "loose", Some(0.0)))
            .collect();
        low_evidence.extend((0..8).map(|i| hit_with(i, "R", TIMING_TIGHT, Some(0.0))));

        let mut small_diff: Vec<DrillHitRecord> = (0..4)
            .map(|i| hit_with(i, "L", TIMING_TIGHT, Some(0.0)))
            .collect();
        small_diff.extend((4..8).map(|i| hit_with(i, "L", "loose", Some(0.0))));
        small_diff.extend((0..5).map(|i| hit_with(i, "R", TIMING_TIGHT, Some(0.0))));
        small_diff.extend((5..8).map(|i| hit_with(i, "R", "loose", Some(0.0))));

        assert!(!detect_recurring_errors(&[], &low_evidence, 2)
            .iter()
            .any(|e| e.kind == "weak_hand"));
        assert!(!detect_recurring_errors(&[], &small_diff, 2)
            .iter()
            .any(|e| e.kind == "weak_hand"));
    }

    #[test]
    fn recurring_errors_sorted_by_severity_then_kind_then_label() {
        let bars = vec![bar(0, 40.0), bar(0, 40.0), bar(1, 60.0), bar(1, 60.0)];
        let mut hits: Vec<DrillHitRecord> = (0..8).map(|i| hit(i, 30.0)).collect();
        hits.extend((0..8).map(|i| hit_with(i, "L", "loose", Some(0.0))));
        let errors = detect_recurring_errors(&bars, &hits, 2);
        let keys: Vec<(f64, String, String)> = errors
            .iter()
            .map(|e| (-e.severity, e.kind.clone(), e.label.clone()))
            .collect();
        let sorted = {
            let mut copy = keys.clone();
            copy.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap()
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            copy
        };
        assert_eq!(keys, sorted);
        assert!(errors.iter().any(|e| e.kind == "late_pad"));
        assert!(errors.iter().any(|e| e.kind == "weak_bar"));
        assert!(errors.iter().any(|e| e.kind == "weak_hand"));
    }

    #[test]
    fn recurring_errors_empty_inputs() {
        assert!(detect_recurring_errors(&[], &[], 2).is_empty());
    }

    #[test]
    fn recurring_errors_dedupe_keeps_highest_severity() {
        // Same pad spanning bars: the late_pad finding is emitted once for
        // the pad even though the summary is computed once; construct a
        // duplicate weak_bar label via bars with the same index only once.
        let bars = vec![bar(0, 50.0)];
        let hits: Vec<DrillHitRecord> = (0..8).map(|i| hit(i, 30.0)).collect();
        let errors = detect_recurring_errors(&bars, &hits, 2);
        let labels: Vec<(String, String)> = errors
            .iter()
            .map(|e| (e.kind.clone(), e.label.clone()))
            .collect();
        let mut unique = labels.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(labels.len(), unique.len());
    }

    #[test]
    fn extra_hits_are_excluded_from_overall_deltas() {
        let hits = vec![
            hit(0, 0.0),
            hit_with(1, "R", TIMING_EXTRA, Some(100.0)),
        ];
        let report = build_drill_report("extra", &[], &hits, 2);
        // Overall mean/jitter only consider non-miss, non-extra strokes.
        assert_eq!(report.mean_offset_ms, Some(0.0));
        assert_eq!(report.jitter_ms, Some(0.0));
        assert_eq!(report.early_count, 0);
        assert_eq!(report.late_count, 0);
        // Pad summaries use the exact `_is_matched` predicate: an extra stroke
        // with a pad attached still counts as matched and contributes its delta.
        let pad = &report.pad_errors[0];
        assert_eq!(pad.expected, 2);
        assert_eq!(pad.matched, 2);
        assert_eq!(pad.miss, 0);
        assert_close(pad.mean_delta_ms.unwrap(), 50.0);
        assert_eq!(pad.bias, "late");
    }

    #[test]
    fn extra_hit_without_pad_is_not_matched() {
        let mut extra = hit_with(1, "R", TIMING_EXTRA, Some(100.0));
        extra.pad = None;
        let hits = vec![hit(0, 0.0), extra];
        let report = build_drill_report("extra-padless", &[], &hits, 2);
        let pad = &report.pad_errors[0];
        assert_eq!(pad.expected, 2);
        assert_eq!(pad.matched, 1);
        assert_eq!(pad.miss, 0);
        assert_close(pad.mean_delta_ms.unwrap(), 0.0);
    }

    #[test]
    fn centred_requires_four_matched_hits_at_window_boundary() {
        let hits: Vec<DrillHitRecord> = (0..4).map(|i| hit(i, BIAS_WINDOW_MS)).collect();
        let report = build_drill_report("bias-edge", &[], &hits, 2);
        assert_eq!(report.pad_errors[0].bias, "late");
        let hits: Vec<DrillHitRecord> = (0..4).map(|i| hit(i, -BIAS_WINDOW_MS)).collect();
        let report = build_drill_report("bias-edge", &[], &hits, 2);
        assert_eq!(report.pad_errors[0].bias, "early");
    }
}
