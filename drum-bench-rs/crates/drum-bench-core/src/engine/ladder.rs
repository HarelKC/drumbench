//! Tempo-ladder search for the fastest clean practice tempo.
//!
//! A ladder walks a pattern through increasing metronome tempos and stops at the
//! first rung that is not clean. This module contains only the pure summary
//! logic and data structures; playback loops live elsewhere.
//!
//! Rungs are expected to be supplied in chronological order with monotonically
//! non-decreasing BPM values. The input is deliberately not over-validated: the
//! summarizer trusts its caller.

use crate::models::DrillBarResult;
use serde::{Deserialize, Serialize};

/// Default minimum accuracy percentage for a clean rung.
pub const DEFAULT_CLEAN_ACCURACY: f64 = 90.0;
/// Default largest tolerated absolute mean offset in milliseconds.
pub const DEFAULT_MAX_ABS_OFFSET_MS: f64 = 25.0;
/// Default largest tolerated jitter in milliseconds.
pub const DEFAULT_MAX_JITTER_MS: f64 = 25.0;

/// Aggregated result of one tempo rung.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LadderRung {
    pub bpm: f64,
    pub bars: Vec<DrillBarResult>,
    pub accuracy_pct: f64,
    pub mean_offset_ms: Option<f64>,
    pub mean_abs_offset_ms: Option<f64>,
    pub jitter_ms: Option<f64>,
    pub clean: bool,
}

/// The full tempo-ladder outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LadderResult {
    pub pattern_name: String,
    pub start_bpm: f64,
    pub step_bpm: f64,
    pub max_bpm: f64,
    pub clean_accuracy: f64,
    pub max_clean_bpm: Option<f64>,
    pub rungs: Vec<LadderRung>,
    /// Why the ladder stopped: `"first_rung_failed"`, `"failed_rung"`,
    /// `"max_bpm"` or `"safety_limit"` (the latter is set by the caller).
    pub stopped_reason: String,
}

/// Return the next ladder tempo, or `None` when *max_bpm* is reached.
///
/// The step is clamped so the final rung lands exactly on *max_bpm* instead of
/// overshooting it.
pub fn next_bpm(current_bpm: f64, step_bpm: f64, max_bpm: f64) -> Result<Option<f64>, String> {
    let current = current_bpm as f64;
    let step = step_bpm as f64;
    let maximum = max_bpm as f64;
    if step <= 0.0 {
        return Err(format!("step_bpm must be positive, got {step_bpm:?}"));
    }
    if current >= maximum - 1e-9 {
        return Ok(None);
    }
    Ok(Some(maximum.min(current + step)))
}

/// Mean of *values* weighted by *weights*, falling back to unweighted.
fn weighted_mean(values: &[f64], weights: &[usize]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let total_weight: usize = weights.iter().copied().sum();
    if total_weight > 0 {
        let weighted: f64 = values
            .iter()
            .zip(weights.iter())
            .map(|(value, weight)| *value * (*weight as f64))
            .sum();
        Some(weighted / total_weight as f64)
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

fn summarize_rung(
    bpm: f64,
    bars: &[DrillBarResult],
    clean_accuracy: f64,
    max_abs_offset_ms: f64,
    max_jitter_ms: f64,
) -> LadderRung {
    if bars.is_empty() {
        return LadderRung {
            bpm,
            bars: Vec::new(),
            accuracy_pct: 0.0,
            mean_offset_ms: None,
            mean_abs_offset_ms: None,
            jitter_ms: None,
            clean: false,
        };
    }

    let expected: usize = bars.iter().map(|bar| bar.expected_count).sum();
    let hits: usize = bars
        .iter()
        .map(|bar| bar.tight_count + bar.good_count)
        .sum();
    let accuracy = if expected > 0 {
        100.0 * hits as f64 / expected as f64
    } else {
        0.0
    };

    let weights: Vec<usize> = bars.iter().map(|bar| bar.matched_count).collect();
    let means: Vec<f64> = bars.iter().map(|bar| bar.mean_offset_ms as f64).collect();
    let abs_means: Vec<f64> = means.iter().map(|value| value.abs()).collect();
    let jitters: Vec<f64> = bars.iter().map(|bar| bar.jitter_ms as f64).collect();

    let mean_offset = weighted_mean(&means, &weights);
    let mean_abs_offset = weighted_mean(&abs_means, &weights);
    let jitter = weighted_mean(&jitters, &weights);

    let clean = accuracy >= clean_accuracy
        && mean_offset.map_or(false, |value| value.abs() <= max_abs_offset_ms)
        && jitter.map_or(false, |value| value <= max_jitter_ms);

    LadderRung {
        bpm,
        bars: bars.to_vec(),
        accuracy_pct: accuracy,
        mean_offset_ms: mean_offset,
        mean_abs_offset_ms: mean_abs_offset,
        jitter_ms: jitter,
        clean,
    }
}

/// Aggregate per-rung bar results into a [`LadderResult`] with default
/// thresholds (`clean_accuracy = 90.0`, `max_abs_offset_ms = 25.0`,
/// `max_jitter_ms = 25.0`).
///
/// Accuracy is `100 * (tight + good) / expected` across the rung's bars.
/// Offsets and jitter are averaged across bars, weighted by each bar's matched
/// hit count; bars without matched hits fall back to a plain unweighted mean.
/// A rung is clean when accuracy, absolute mean offset and jitter all stay
/// within their thresholds. Rungs without bars score 0% and are not clean.
///
/// The last clean rung determines `max_clean_bpm`; a failing last rung yields
/// `"first_rung_failed"` when it is the only rung, otherwise `"failed_rung"`.
/// An empty run is treated as a failed first rung.
pub fn summarize_ladder(
    pattern_name: &str,
    start_bpm: f64,
    step_bpm: f64,
    max_bpm: f64,
    rung_bars: &[(f64, Vec<DrillBarResult>)],
) -> LadderResult {
    summarize_ladder_with_thresholds(
        pattern_name,
        start_bpm,
        step_bpm,
        max_bpm,
        rung_bars,
        DEFAULT_CLEAN_ACCURACY,
        DEFAULT_MAX_ABS_OFFSET_MS,
        DEFAULT_MAX_JITTER_MS,
    )
}

/// Aggregate per-rung bar results into a [`LadderResult`] using explicit clean
/// thresholds.
pub fn summarize_ladder_with_thresholds(
    pattern_name: &str,
    start_bpm: f64,
    step_bpm: f64,
    max_bpm: f64,
    rung_bars: &[(f64, Vec<DrillBarResult>)],
    clean_accuracy: f64,
    max_abs_offset_ms: f64,
    max_jitter_ms: f64,
) -> LadderResult {
    let rungs: Vec<LadderRung> = rung_bars
        .iter()
        .map(|(bpm, bars)| {
            summarize_rung(
                *bpm,
                bars,
                clean_accuracy,
                max_abs_offset_ms,
                max_jitter_ms,
            )
        })
        .collect();

    let clean_bpms: Vec<f64> = rungs
        .iter()
        .filter(|rung| rung.clean)
        .map(|rung| rung.bpm)
        .collect();
    let max_clean_bpm = if clean_bpms.is_empty() {
        None
    } else {
        clean_bpms.iter().copied().reduce(f64::max)
    };

    let stopped_reason = if rungs.is_empty() || !rungs.last().map_or(false, |rung| rung.clean) {
        if rungs.len() <= 1 {
            "first_rung_failed"
        } else {
            "failed_rung"
        }
    } else {
        "max_bpm"
    };

    LadderResult {
        pattern_name: pattern_name.to_string(),
        start_bpm,
        step_bpm,
        max_bpm,
        clean_accuracy,
        max_clean_bpm,
        rungs,
        stopped_reason: stopped_reason.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bar(
        bar_index: i32,
        expected: usize,
        tight: usize,
        good: usize,
        matched: Option<usize>,
        mean_offset_ms: f64,
        jitter_ms: f64,
    ) -> DrillBarResult {
        let matched_count = matched.unwrap_or(tight + good);
        let accuracy_pct = if expected > 0 {
            100.0 * (tight + good) as f64 / expected as f64
        } else {
            0.0
        };
        DrillBarResult {
            bar_index,
            pattern_name: "paradiddle".to_string(),
            bpm: 100.0,
            level: 1,
            expected_count: expected,
            matched_count,
            tight_count: tight,
            good_count: good,
            miss_count: expected.saturating_sub(matched_count),
            extra_count: 0,
            accuracy_pct,
            mean_offset_ms,
            jitter_ms,
            rmse_ms: mean_offset_ms.abs(),
            hand_balance_ratio: None,
            left_offset_ms: None,
            right_offset_ms: None,
        }
    }

    fn clean_bar(bar_index: i32) -> DrillBarResult {
        make_bar(bar_index, 16, 14, 2, None, 0.0, 0.0)
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn next_bpm_steps_clamps_and_stops() {
        assert_eq!(next_bpm(60.0, 5.0, 240.0).unwrap(), Some(65.0));
        assert_eq!(next_bpm(238.0, 5.0, 240.0).unwrap(), Some(240.0));
        assert_eq!(next_bpm(240.0, 5.0, 240.0).unwrap(), None);
        assert_eq!(next_bpm(250.0, 5.0, 240.0).unwrap(), None);
        // Within the epsilon tolerance the ladder is considered finished.
        assert_eq!(next_bpm(240.0 - 5e-10, 5.0, 240.0).unwrap(), None);
        let err = next_bpm(60.0, 0.0, 240.0).unwrap_err();
        assert!(err.contains("step_bpm"), "{err}");
        assert!(next_bpm(60.0, -5.0, 240.0).is_err());
    }

    #[test]
    fn summarize_ladder_all_clean_reaches_max() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            65.0,
            &[
                (60.0, vec![clean_bar(0)]),
                (65.0, vec![clean_bar(0), clean_bar(1)]),
            ],
        );
        assert_eq!(
            result.rungs.iter().map(|rung| rung.bpm).collect::<Vec<_>>(),
            vec![60.0, 65.0]
        );
        assert!(result.rungs.iter().all(|rung| rung.clean));
        assert_eq!(result.rungs[1].accuracy_pct, 100.0);
        assert_eq!(result.max_clean_bpm, Some(65.0));
        assert_eq!(result.stopped_reason, "max_bpm");
        assert_eq!(result.pattern_name, "paradiddle");
        assert_eq!(result.clean_accuracy, 90.0);
    }

    #[test]
    fn summarize_ladder_first_rung_failure() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            100.0,
            &[(60.0, vec![make_bar(0, 16, 0, 2, None, 0.0, 0.0)])],
        );
        assert!(!result.rungs[0].clean);
        assert_eq!(result.max_clean_bpm, None);
        assert_eq!(result.stopped_reason, "first_rung_failed");
    }

    #[test]
    fn summarize_ladder_empty_run_is_failed_first_rung() {
        let result = summarize_ladder("paradiddle", 60.0, 5.0, 100.0, &[]);
        assert!(result.rungs.is_empty());
        assert_eq!(result.max_clean_bpm, None);
        assert_eq!(result.stopped_reason, "first_rung_failed");
    }

    #[test]
    fn summarize_ladder_failed_rung_keeps_previous_clean_bpm() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            100.0,
            &[
                (60.0, vec![clean_bar(0)]),
                (65.0, vec![make_bar(0, 16, 2, 2, None, 0.0, 0.0)]),
            ],
        );
        assert!(!result.rungs.last().unwrap().clean);
        assert_eq!(result.max_clean_bpm, Some(60.0));
        assert_eq!(result.stopped_reason, "failed_rung");
    }

    #[test]
    fn summarize_ladder_max_clean_bpm_not_necessarily_last() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            100.0,
            &[
                (60.0, vec![clean_bar(0)]),
                (65.0, vec![make_bar(0, 16, 0, 0, None, 0.0, 0.0)]),
                (70.0, vec![clean_bar(0)]),
            ],
        );
        assert_eq!(
            result
                .rungs
                .iter()
                .map(|rung| rung.clean)
                .collect::<Vec<_>>(),
            vec![true, false, true]
        );
        assert_eq!(result.max_clean_bpm, Some(70.0));
        assert_eq!(result.stopped_reason, "max_bpm");
    }

    #[test]
    fn summarize_ladder_weights_offsets_by_matched_hits() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            60.0,
            &[(
                60.0,
                vec![
                    make_bar(0, 4, 3, 0, Some(3), 0.0, 6.0),
                    make_bar(1, 4, 1, 0, Some(1), 20.0, 14.0),
                ],
            )],
        );
        let rung = &result.rungs[0];
        assert_eq!(rung.accuracy_pct, 50.0);
        assert_close(rung.mean_offset_ms.unwrap(), 5.0);
        assert_close(rung.mean_abs_offset_ms.unwrap(), 5.0);
        assert_close(rung.jitter_ms.unwrap(), 8.0);
        assert!(!rung.clean);
    }

    #[test]
    fn summarize_ladder_unweighted_fallback_without_matched_hits() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            60.0,
            &[(
                60.0,
                vec![
                    make_bar(0, 16, 0, 0, Some(0), 0.0, 6.0),
                    make_bar(1, 16, 0, 0, Some(0), 20.0, 14.0),
                ],
            )],
        );
        let rung = &result.rungs[0];
        assert_close(rung.mean_offset_ms.unwrap(), 10.0);
        assert_close(rung.mean_abs_offset_ms.unwrap(), 10.0);
        assert_close(rung.jitter_ms.unwrap(), 10.0);
    }

    #[test]
    fn summarize_ladder_clean_thresholds() {
        let cases: [(usize, usize, f64, f64, bool); 8] = [
            (13, 2, 0.0, 0.0, true),    // 93.75%
            (14, 0, 0.0, 0.0, false),   // 87.5% is below the default 90
            (14, 1, 0.0, 0.0, true),    // 93.75%
            (13, 1, 0.0, 0.0, false),   // 87.5%
            (14, 2, 25.0, 0.0, true),
            (14, 2, -25.1, 0.0, false),
            (14, 2, 0.0, 25.0, true),
            (14, 2, 0.0, 25.1, false),
        ];
        for (tight, good, mean_offset, jitter, expected_clean) in cases {
            let result = summarize_ladder(
                "paradiddle",
                60.0,
                5.0,
                60.0,
                &[(
                    60.0,
                    vec![make_bar(0, 16, tight, good, None, mean_offset, jitter)],
                )],
            );
            assert_eq!(
                result.rungs[0].clean, expected_clean,
                "tight={tight} good={good} offset={mean_offset} jitter={jitter}"
            );
        }
    }

    #[test]
    fn summarize_ladder_no_bars_rung_is_not_clean() {
        let result = summarize_ladder(
            "paradiddle",
            60.0,
            5.0,
            100.0,
            &[(60.0, Vec::new())],
        );
        let rung = &result.rungs[0];
        assert!(rung.bars.is_empty());
        assert_eq!(rung.accuracy_pct, 0.0);
        assert_eq!(rung.mean_offset_ms, None);
        assert_eq!(rung.mean_abs_offset_ms, None);
        assert_eq!(rung.jitter_ms, None);
        assert!(!rung.clean);
        assert_eq!(result.max_clean_bpm, None);
        assert_eq!(result.stopped_reason, "first_rung_failed");
    }

    #[test]
    fn summarize_ladder_custom_thresholds() {
        let bars = vector_bar(95.0, 20.0, 20.0);
        let result = summarize_ladder_with_thresholds(
            "paradiddle",
            60.0,
            5.0,
            60.0,
            &[(60.0, bars)],
            95.0,
            20.0,
            20.0,
        );
        assert_eq!(result.clean_accuracy, 95.0);
        assert!(result.rungs[0].clean);
        let strict = summarize_ladder_with_thresholds(
            "paradiddle",
            60.0,
            5.0,
            60.0,
            &[(60.0, vector_bar(95.0, 20.0, 20.0))],
            95.1,
            20.0,
            20.0,
        );
        assert!(!strict.rungs[0].clean);
    }

    fn vector_bar(accuracy: f64, offset: f64, jitter: f64) -> Vec<DrillBarResult> {
        // expected=100, tight+good need to match accuracy percent.
        let hits = accuracy.round() as usize;
        vec![make_bar(0, 100, hits, 0, Some(hits), offset, jitter)]
    }
}
