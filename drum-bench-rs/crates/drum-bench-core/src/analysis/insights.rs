//! Deterministic practice insights over stored session history.
//!
//! The functions here are pure and operate on the same `(SessionSummary,
//! Vec<DrillBarResult>)` history used by [`super::records`]. Sessions are
//! expected in chronological order, oldest first, matching the records
//! convention. Empty or short histories never panic; every metric reports its
//! evidence counts and degrades to an "insufficient"/unknown state instead of
//! inventing a diagnosis.
//!
//! Timing convention follows the drill engine: a negative `mean_offset_ms`
//! means the player landed early (rushing) and a positive value means late
//! (dragging). A bar or session mean within +/- `bias_threshold_ms` (default
//! 5.0 ms) is treated as centered. For the history-wide bias, each bar is
//! weighted by its `matched_count` so bars with more scored strokes carry more
//! evidence.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::records::{civil_from_days, days_from_civil, session_date, SessionBars, SimpleDate};
use crate::models::DrillBarResult;

/// Mean-offset deadband for early/late classification, in milliseconds.
pub const DEFAULT_BIAS_THRESHOLD_MS: f64 = 5.0;
/// Minimum scored bars before a timing-bias classification is trusted.
pub const DEFAULT_MIN_BIAS_BARS: usize = 2;
/// Minimum matched hits before a timing-bias classification is trusted.
pub const DEFAULT_MIN_BIAS_MATCHED_HITS: usize = 8;
/// Sessions compared in each side of the jitter trend.
pub const DEFAULT_TREND_WINDOW: usize = 3;
/// Minimum sessions required on each side of the jitter trend.
pub const DEFAULT_MIN_TREND_SESSIONS_PER_WINDOW: usize = 2;
/// Absolute jitter change treated as stable, in milliseconds.
pub const DEFAULT_STABLE_JITTER_ABS_MS: f64 = 0.5;
/// Relative jitter change treated as stable, in percent.
pub const DEFAULT_STABLE_JITTER_REL_PCT: f64 = 5.0;
/// Mean session jitter at or above this value counts as high jitter.
pub const DEFAULT_HIGH_JITTER_MS: f64 = 12.0;
/// Minimum ordered bars in the latest session for late-session drift.
pub const DEFAULT_MIN_DRIFT_BARS: usize = 4;
/// Meaningful late-session offset shift, in milliseconds.
pub const DEFAULT_FATIGUE_OFFSET_SHIFT_MS: f64 = 3.0;
/// Meaningful late-session jitter increase, in milliseconds.
pub const DEFAULT_FATIGUE_JITTER_INCREASE_MS: f64 = 2.0;
/// Meaningful late-session jitter increase, in percent.
pub const DEFAULT_FATIGUE_JITTER_INCREASE_PCT: f64 = 20.0;
/// Meaningful late-session accuracy drop, in percentage points.
pub const DEFAULT_FATIGUE_ACCURACY_DROP_PCT: f64 = 5.0;
/// Length of the daily practice consistency window.
pub const DAILY_WINDOW_DAYS: usize = 7;
/// Active days out of 7 targeted by the routine recommendation.
pub const DEFAULT_ACTIVE_DAYS_GOAL: usize = 5;
/// Bars averaging below this accuracy are reported as weak.
pub const DEFAULT_WEAK_BAR_ACCURACY_PCT: f64 = 90.0;
/// Minimum passes needed before a bar is called weak.
pub const DEFAULT_MIN_WEAK_BAR_SAMPLES: usize = 1;
/// Minimum recommendations emitted when a history has sessions.
pub const MIN_RECOMMENDATIONS: usize = 2;
/// Maximum recommendations emitted.
pub const MAX_RECOMMENDATIONS: usize = 5;

/// Direction of the overall timing bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiasClassification {
    /// Mean offset is negative beyond the threshold: early/rushing.
    Rushing,
    /// Mean offset is positive beyond the threshold: late/dragging.
    Dragging,
    /// Mean offset sits inside the centered deadband.
    Centered,
    /// Not enough scored bars/hits to classify.
    Insufficient,
}

impl BiasClassification {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rushing => "Rushing",
            Self::Dragging => "Dragging",
            Self::Centered => "Centered",
            Self::Insufficient => "Insufficient data",
        }
    }
}

/// Direction of the recent vs previous session jitter trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JitterTrend {
    Improved,
    Stable,
    Worse,
    Insufficient,
}

impl JitterTrend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Improved => "Improved",
            Self::Stable => "Stable",
            Self::Worse => "Worse",
            Self::Insufficient => "Insufficient data",
        }
    }
}

/// Qualitative confidence derived from evidence counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsightConfidence {
    None,
    Low,
    Medium,
    High,
}

impl InsightConfidence {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
        }
    }

    fn from_rank(rank: u8) -> Self {
        match rank {
            0 => Self::None,
            1 => Self::Low,
            2 => Self::Medium,
            _ => Self::High,
        }
    }
}

/// Tunable thresholds for every insight. Defaults are documented on the
/// module-level constants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsightsOptions {
    pub bias_threshold_ms: f64,
    pub min_bias_bars: usize,
    pub min_bias_matched_hits: usize,
    pub trend_window: usize,
    pub min_trend_sessions_per_window: usize,
    pub stable_jitter_abs_ms: f64,
    pub stable_jitter_rel_pct: f64,
    pub high_jitter_ms: f64,
    pub min_drift_bars: usize,
    pub fatigue_offset_shift_ms: f64,
    pub fatigue_jitter_increase_ms: f64,
    pub fatigue_jitter_increase_pct: f64,
    pub fatigue_accuracy_drop_pct: f64,
    pub active_days_goal: usize,
    pub weak_bar_accuracy_pct: f64,
    pub min_weak_bar_samples: usize,
    /// Explicit anchor date (ISO date or timestamp) for the 7-day window.
    /// `None` anchors on the latest parseable session date.
    pub reference_date: Option<String>,
}

impl Default for InsightsOptions {
    fn default() -> Self {
        Self {
            bias_threshold_ms: DEFAULT_BIAS_THRESHOLD_MS,
            min_bias_bars: DEFAULT_MIN_BIAS_BARS,
            min_bias_matched_hits: DEFAULT_MIN_BIAS_MATCHED_HITS,
            trend_window: DEFAULT_TREND_WINDOW,
            min_trend_sessions_per_window: DEFAULT_MIN_TREND_SESSIONS_PER_WINDOW,
            stable_jitter_abs_ms: DEFAULT_STABLE_JITTER_ABS_MS,
            stable_jitter_rel_pct: DEFAULT_STABLE_JITTER_REL_PCT,
            high_jitter_ms: DEFAULT_HIGH_JITTER_MS,
            min_drift_bars: DEFAULT_MIN_DRIFT_BARS,
            fatigue_offset_shift_ms: DEFAULT_FATIGUE_OFFSET_SHIFT_MS,
            fatigue_jitter_increase_ms: DEFAULT_FATIGUE_JITTER_INCREASE_MS,
            fatigue_jitter_increase_pct: DEFAULT_FATIGUE_JITTER_INCREASE_PCT,
            fatigue_accuracy_drop_pct: DEFAULT_FATIGUE_ACCURACY_DROP_PCT,
            active_days_goal: DEFAULT_ACTIVE_DAYS_GOAL,
            weak_bar_accuracy_pct: DEFAULT_WEAK_BAR_ACCURACY_PCT,
            min_weak_bar_samples: DEFAULT_MIN_WEAK_BAR_SAMPLES,
            reference_date: None,
        }
    }
}

/// Timing bias across all scored bars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingBias {
    pub classification: BiasClassification,
    pub mean_offset_ms: Option<f64>,
    /// Percentage of matched-hit evidence that landed early (per-bar mean
    /// beyond `-threshold`).
    pub early_pct: f64,
    /// Percentage of matched-hit evidence that landed late (per-bar mean
    /// beyond `+threshold`).
    pub late_pct: f64,
    /// Percentage of matched-hit evidence inside the centered deadband.
    pub centered_pct: f64,
    pub early_bars: usize,
    pub late_bars: usize,
    pub centered_bars: usize,
    pub bar_count: usize,
    pub matched_hits: usize,
    pub session_count: usize,
    pub confidence: InsightConfidence,
    pub threshold_ms: f64,
}

/// Jitter consistency and recent trend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsistencyInsight {
    pub mean_jitter_ms: Option<f64>,
    pub median_jitter_ms: Option<f64>,
    pub trend: JitterTrend,
    pub recent_mean_jitter_ms: Option<f64>,
    pub previous_mean_jitter_ms: Option<f64>,
    /// `recent - previous` in milliseconds; negative means less jitter.
    pub delta_ms: Option<f64>,
    /// `delta_ms / previous * 100`; `None` when previous is zero.
    pub delta_pct: Option<f64>,
    pub recent_session_count: usize,
    pub previous_session_count: usize,
    pub sample_count: usize,
    pub confidence: InsightConfidence,
    pub trend_window: usize,
    pub high_jitter: bool,
}

/// Fatigue-like drift comparing the first and second half of the latest
/// session's ordered bars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LateSessionDrift {
    pub session_id: Option<String>,
    pub bar_count: usize,
    pub first_half_bars: usize,
    pub second_half_bars: usize,
    pub first_half_mean_offset_ms: Option<f64>,
    pub second_half_mean_offset_ms: Option<f64>,
    /// `second - first` mean offset in milliseconds.
    pub offset_delta_ms: Option<f64>,
    pub first_half_jitter_ms: Option<f64>,
    pub second_half_jitter_ms: Option<f64>,
    pub jitter_delta_ms: Option<f64>,
    pub jitter_delta_pct: Option<f64>,
    pub first_half_accuracy_pct: Option<f64>,
    pub second_half_accuracy_pct: Option<f64>,
    pub accuracy_delta_pct: Option<f64>,
    pub fatigue_like: bool,
    pub reasons: Vec<String>,
    pub confidence: InsightConfidence,
}

impl LateSessionDrift {
    fn empty() -> Self {
        Self {
            session_id: None,
            bar_count: 0,
            first_half_bars: 0,
            second_half_bars: 0,
            first_half_mean_offset_ms: None,
            second_half_mean_offset_ms: None,
            offset_delta_ms: None,
            first_half_jitter_ms: None,
            second_half_jitter_ms: None,
            jitter_delta_ms: None,
            jitter_delta_pct: None,
            first_half_accuracy_pct: None,
            second_half_accuracy_pct: None,
            accuracy_delta_pct: None,
            fatigue_like: false,
            reasons: Vec::new(),
            confidence: InsightConfidence::None,
        }
    }
}

/// One calendar day in the 7-day practice window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailyPracticeDay {
    pub date: String,
    pub session_count: usize,
    pub duration_seconds: f64,
    pub total_hits: usize,
    pub active: bool,
}

/// Last-7-calendar-day practice consistency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailyPractice {
    pub reference_date: Option<String>,
    /// Oldest first, ending at `reference_date`. Empty when no anchor exists.
    pub days: Vec<DailyPracticeDay>,
    pub active_days: usize,
    pub total_sessions: usize,
    pub total_duration_seconds: f64,
    pub total_hits: usize,
}

/// A bar position that averages below the weak-bar accuracy threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeakBarInsight {
    /// Zero-based local bar index (folded into the selected chart when known).
    pub bar_index: i32,
    /// One-based display number.
    pub bar_number: i32,
    pub mean_accuracy_pct: f64,
    pub mean_offset_ms: Option<f64>,
    pub mean_jitter_ms: Option<f64>,
    pub samples: usize,
    pub patterns: Vec<String>,
}

/// One actionable, evidence-backed practice recommendation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    /// Stable machine-readable category.
    pub kind: String,
    pub title: String,
    pub detail: String,
}

/// Complete practice-insights report for a history window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PracticeInsights {
    pub session_count: usize,
    pub drill_session_count: usize,
    pub bar_count: usize,
    pub timing_bias: TimingBias,
    pub consistency: ConsistencyInsight,
    pub late_session_drift: LateSessionDrift,
    pub daily: DailyPractice,
    pub weak_bars: Vec<WeakBarInsight>,
    pub recommendations: Vec<Recommendation>,
}

fn finite(value: f64) -> Option<f64> {
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        Some(ordered[mid])
    } else {
        Some((ordered[mid - 1] + ordered[mid]) / 2.0)
    }
}

fn weighted_bar_offset(bars: &[DrillBarResult]) -> Option<f64> {
    let mut sum = 0.0;
    let mut weight = 0.0;
    for bar in bars {
        if bar.matched_count == 0 {
            continue;
        }
        let Some(offset) = finite(bar.mean_offset_ms) else {
            continue;
        };
        let w = bar.matched_count as f64;
        sum += offset * w;
        weight += w;
    }
    if weight > 0.0 {
        Some(sum / weight)
    } else {
        None
    }
}

fn weighted_bar_jitter(bars: &[DrillBarResult]) -> Option<f64> {
    let mut sum = 0.0;
    let mut weight = 0.0;
    for bar in bars {
        if bar.matched_count == 0 {
            continue;
        }
        let Some(jitter) = finite(bar.jitter_ms) else {
            continue;
        };
        let w = bar.matched_count as f64;
        sum += jitter.max(0.0) * w;
        weight += w;
    }
    if weight > 0.0 {
        Some(sum / weight)
    } else {
        None
    }
}

fn mean_bar_accuracy(bars: &[DrillBarResult]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for bar in bars {
        if let Some(accuracy) = finite(bar.accuracy_pct) {
            sum += accuracy;
            count += 1;
        }
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

fn session_jitter(bars: &[DrillBarResult], fallback: Option<f64>) -> Option<f64> {
    if let Some(jitter) = weighted_bar_jitter(bars) {
        return Some(jitter.max(0.0));
    }
    fallback.and_then(finite).filter(|value| *value >= 0.0)
}

fn scaled_confidence(count: usize, minimum: usize) -> InsightConfidence {
    let minimum = minimum.max(1);
    if count >= minimum.saturating_mul(3) {
        InsightConfidence::High
    } else if count >= minimum.saturating_mul(2) {
        InsightConfidence::Medium
    } else if count >= minimum {
        InsightConfidence::Low
    } else {
        InsightConfidence::None
    }
}

/// Analyze timing bias across all scored bars in the history.
pub fn analyze_timing_bias(sessions: &[SessionBars], options: &InsightsOptions) -> TimingBias {
    let threshold = finite(options.bias_threshold_ms)
        .unwrap_or(DEFAULT_BIAS_THRESHOLD_MS)
        .max(0.0);

    let mut mean_sum = 0.0;
    let mut total_weight = 0.0;
    let mut early_weight = 0.0;
    let mut late_weight = 0.0;
    let mut centered_weight = 0.0;
    let mut early_bars = 0usize;
    let mut late_bars = 0usize;
    let mut centered_bars = 0usize;
    let mut bar_count = 0usize;
    let mut matched_hits = 0usize;
    let mut session_count = 0usize;

    for (_summary, bars) in sessions {
        let mut session_had_bar = false;
        for bar in bars {
            if bar.matched_count == 0 {
                continue;
            }
            let Some(offset) = finite(bar.mean_offset_ms) else {
                continue;
            };
            let weight = bar.matched_count as f64;
            mean_sum += offset * weight;
            total_weight += weight;
            matched_hits += bar.matched_count;
            bar_count += 1;
            session_had_bar = true;
            if offset <= -threshold {
                early_weight += weight;
                early_bars += 1;
            } else if offset >= threshold {
                late_weight += weight;
                late_bars += 1;
            } else {
                centered_weight += weight;
                centered_bars += 1;
            }
        }
        if session_had_bar {
            session_count += 1;
        }
    }

    let mean_offset_ms = if total_weight > 0.0 {
        Some(mean_sum / total_weight)
    } else {
        None
    };
    let (early_pct, late_pct, centered_pct) = if total_weight > 0.0 {
        (
            early_weight / total_weight * 100.0,
            late_weight / total_weight * 100.0,
            centered_weight / total_weight * 100.0,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let min_bars = options.min_bias_bars.max(1);
    let min_hits = options.min_bias_matched_hits.max(1);
    let enough = bar_count >= min_bars && matched_hits >= min_hits;
    let (classification, confidence) = match mean_offset_ms {
        Some(mean) if enough => {
            let classification = if mean <= -threshold {
                BiasClassification::Rushing
            } else if mean >= threshold {
                BiasClassification::Dragging
            } else {
                BiasClassification::Centered
            };
            let rank = scaled_confidence(bar_count, min_bars)
                .rank()
                .min(scaled_confidence(matched_hits, min_hits).rank());
            (classification, InsightConfidence::from_rank(rank))
        }
        _ => (BiasClassification::Insufficient, InsightConfidence::None),
    };

    TimingBias {
        classification,
        mean_offset_ms,
        early_pct,
        late_pct,
        centered_pct,
        early_bars,
        late_bars,
        centered_bars,
        bar_count,
        matched_hits,
        session_count,
        confidence,
        threshold_ms: threshold,
    }
}

/// Analyze jitter consistency and the recent-vs-previous session trend.
pub fn analyze_consistency(
    sessions: &[SessionBars],
    options: &InsightsOptions,
) -> ConsistencyInsight {
    let mut samples: Vec<f64> = Vec::new();
    for (summary, bars) in sessions {
        if let Some(jitter) = session_jitter(bars, summary.mean_jitter_ms) {
            samples.push(jitter);
        }
    }

    let mean_jitter_ms = mean(&samples);
    let median_jitter_ms = median(&samples);
    let window = options.trend_window.max(1);
    let min_per = options.min_trend_sessions_per_window.max(1).min(window);

    let stable_abs = finite(options.stable_jitter_abs_ms)
        .unwrap_or(DEFAULT_STABLE_JITTER_ABS_MS)
        .max(0.0);
    let stable_rel = finite(options.stable_jitter_rel_pct)
        .unwrap_or(DEFAULT_STABLE_JITTER_REL_PCT)
        .max(0.0);

    let (
        trend,
        recent_mean,
        previous_mean,
        delta_ms,
        delta_pct,
        recent_len,
        previous_len,
        confidence,
    ) = if samples.len() >= min_per.saturating_mul(2) {
        let recent_len = window.min(samples.len() - min_per);
        let recent = &samples[samples.len() - recent_len..];
        let previous_len = window.min(samples.len() - recent_len);
        let previous_start = samples.len() - recent_len - previous_len;
        let previous = &samples[previous_start..samples.len() - recent_len];
        let recent_mean = mean(recent).unwrap_or(0.0);
        let previous_mean = mean(previous).unwrap_or(0.0);
        let delta = recent_mean - previous_mean;
        let pct = if previous_mean > 1e-9 {
            Some(delta / previous_mean * 100.0)
        } else {
            None
        };
        let stable =
            delta.abs() <= stable_abs || pct.is_some_and(|value| value.abs() <= stable_rel);
        let trend = if stable {
            JitterTrend::Stable
        } else if delta < 0.0 {
            JitterTrend::Improved
        } else {
            JitterTrend::Worse
        };
        let full_recent = recent_len >= window;
        let full_previous = previous_len >= window;
        let confidence = if full_recent && full_previous {
            if samples.len() >= window.saturating_mul(2) + 2 {
                InsightConfidence::High
            } else {
                InsightConfidence::Medium
            }
        } else {
            InsightConfidence::Low
        };
        (
            trend,
            Some(recent_mean),
            Some(previous_mean),
            Some(delta),
            pct,
            recent_len,
            previous_len,
            confidence,
        )
    } else {
        (
            JitterTrend::Insufficient,
            None,
            None,
            None,
            None,
            0,
            0,
            InsightConfidence::None,
        )
    };

    let high_jitter = mean_jitter_ms.is_some_and(|value| {
        let threshold = finite(options.high_jitter_ms).unwrap_or(DEFAULT_HIGH_JITTER_MS);
        value >= threshold
    });

    ConsistencyInsight {
        mean_jitter_ms,
        median_jitter_ms,
        trend,
        recent_mean_jitter_ms: recent_mean,
        previous_mean_jitter_ms: previous_mean,
        delta_ms,
        delta_pct,
        recent_session_count: recent_len,
        previous_session_count: previous_len,
        sample_count: samples.len(),
        confidence,
        trend_window: window,
        high_jitter,
    }
}

/// Compare the first and second halves of the latest session's ordered bars.
pub fn analyze_late_session_drift(
    sessions: &[SessionBars],
    options: &InsightsOptions,
) -> LateSessionDrift {
    let Some((summary, bars)) = sessions.last() else {
        return LateSessionDrift::empty();
    };
    let mut drift = LateSessionDrift::empty();
    drift.session_id = Some(summary.session_id.clone());
    drift.bar_count = bars.len();

    let min_bars = options.min_drift_bars.max(2);
    if bars.len() < min_bars {
        return drift;
    }

    let mut ordered = bars.clone();
    ordered.sort_by_key(|bar| bar.bar_index);
    let split = ordered.len() / 2;
    let first = &ordered[..split];
    let second = &ordered[split..];

    let first_offset = weighted_bar_offset(first);
    let second_offset = weighted_bar_offset(second);
    let first_jitter = weighted_bar_jitter(first);
    let second_jitter = weighted_bar_jitter(second);
    let first_accuracy = mean_bar_accuracy(first);
    let second_accuracy = mean_bar_accuracy(second);

    let offset_delta = match (first_offset, second_offset) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let jitter_delta = match (first_jitter, second_jitter) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let jitter_delta_pct = match (first_jitter, jitter_delta) {
        (Some(first), Some(delta)) if first > 1e-9 => Some(delta / first * 100.0),
        _ => None,
    };
    let accuracy_delta = match (first_accuracy, second_accuracy) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };

    let mut reasons: Vec<String> = Vec::new();
    let offset_shift = finite(options.fatigue_offset_shift_ms)
        .unwrap_or(DEFAULT_FATIGUE_OFFSET_SHIFT_MS)
        .max(0.0);
    if let Some(delta) = offset_delta {
        if delta.abs() >= offset_shift && offset_shift >= 0.0 {
            let direction = if delta > 0.0 { "later" } else { "earlier" };
            reasons.push(format!(
                "mean offset drifted {direction} by {:.1} ms",
                delta.abs()
            ));
        }
    }

    let jitter_increase_ms = finite(options.fatigue_jitter_increase_ms)
        .unwrap_or(DEFAULT_FATIGUE_JITTER_INCREASE_MS)
        .max(0.0);
    let jitter_increase_pct = finite(options.fatigue_jitter_increase_pct)
        .unwrap_or(DEFAULT_FATIGUE_JITTER_INCREASE_PCT)
        .max(0.0);
    if let (Some(delta), Some(first)) = (jitter_delta, first_jitter) {
        if delta >= jitter_increase_ms && delta > 0.0 {
            let relative_ok = jitter_delta_pct
                .map(|pct| pct >= jitter_increase_pct)
                .unwrap_or(true);
            if relative_ok || first <= 1e-9 {
                let pct = jitter_delta_pct
                    .map(|value| format!(" (+{value:.0}%)"))
                    .unwrap_or_default();
                reasons.push(format!("jitter rose by {:.1} ms{pct}", delta));
            }
        }
    }

    let accuracy_drop = finite(options.fatigue_accuracy_drop_pct)
        .unwrap_or(DEFAULT_FATIGUE_ACCURACY_DROP_PCT)
        .max(0.0);
    if let Some(delta) = accuracy_delta {
        if delta <= -accuracy_drop && accuracy_drop >= 0.0 {
            reasons.push(format!("accuracy dropped by {:.1} points", delta.abs()));
        }
    }

    let base = min_bars;
    let confidence = if drift.bar_count >= base + 4 {
        InsightConfidence::High
    } else if drift.bar_count >= base + 2 {
        InsightConfidence::Medium
    } else {
        InsightConfidence::Low
    };

    drift.first_half_bars = first.len();
    drift.second_half_bars = second.len();
    drift.first_half_mean_offset_ms = first_offset;
    drift.second_half_mean_offset_ms = second_offset;
    drift.offset_delta_ms = offset_delta;
    drift.first_half_jitter_ms = first_jitter;
    drift.second_half_jitter_ms = second_jitter;
    drift.jitter_delta_ms = jitter_delta;
    drift.jitter_delta_pct = jitter_delta_pct;
    drift.first_half_accuracy_pct = first_accuracy;
    drift.second_half_accuracy_pct = second_accuracy;
    drift.accuracy_delta_pct = accuracy_delta;
    drift.fatigue_like = !reasons.is_empty();
    drift.reasons = reasons;
    drift.confidence = confidence;
    drift
}

/// Compute daily practice buckets for the 7 calendar days ending at
/// `reference_date`, or at the latest parseable session date when `None`.
pub fn compute_daily_consistency(
    sessions: &[SessionBars],
    reference_date: Option<&str>,
) -> DailyPractice {
    let dated: Vec<(SimpleDate, &SessionBars)> = sessions
        .iter()
        .filter_map(|entry| session_date(&entry.0.started_at).map(|date| (date, entry)))
        .collect();

    let anchor = match reference_date {
        Some(reference) => match session_date(reference) {
            Some(date) => Some(date),
            None => None,
        },
        None => dated.iter().map(|(date, _)| *date).max(),
    };
    let Some(anchor) = anchor else {
        return DailyPractice {
            reference_date: None,
            days: Vec::new(),
            active_days: 0,
            total_sessions: 0,
            total_duration_seconds: 0.0,
            total_hits: 0,
        };
    };

    let anchor_days = days_from_civil(anchor.year, anchor.month, anchor.day);
    let mut days: Vec<DailyPracticeDay> = (0..DAILY_WINDOW_DAYS)
        .map(|index| {
            let day = civil_from_days(anchor_days - (DAILY_WINDOW_DAYS as i64 - 1) + index as i64);
            DailyPracticeDay {
                date: day.to_iso(),
                session_count: 0,
                duration_seconds: 0.0,
                total_hits: 0,
                active: false,
            }
        })
        .collect();

    for (date, (summary, _bars)) in &dated {
        let day_delta = days_from_civil(date.year, date.month, date.day) - anchor_days;
        if !(-(DAILY_WINDOW_DAYS as i64 - 1)..=0).contains(&day_delta) {
            continue;
        }
        let index = (day_delta + DAILY_WINDOW_DAYS as i64 - 1) as usize;
        let bucket = &mut days[index];
        bucket.session_count += 1;
        if summary.duration_s.is_finite() && summary.duration_s > 0.0 {
            bucket.duration_seconds += summary.duration_s;
        }
        bucket.total_hits += summary.total_hits;
    }

    let mut active_days = 0usize;
    let mut total_sessions = 0usize;
    let mut total_duration_seconds = 0.0;
    let mut total_hits = 0usize;
    for day in &mut days {
        day.active = day.session_count > 0;
        if day.active {
            active_days += 1;
        }
        total_sessions += day.session_count;
        total_duration_seconds += day.duration_seconds;
        total_hits += day.total_hits;
    }

    DailyPractice {
        reference_date: Some(anchor.to_iso()),
        days,
        active_days,
        total_sessions,
        total_duration_seconds,
        total_hits,
    }
}

#[derive(Default)]
struct WeakBarAccum {
    accuracy_sum: f64,
    samples: usize,
    offset_sum: f64,
    offset_weight: usize,
    jitter_sum: f64,
    jitter_weight: usize,
    patterns: BTreeSet<String>,
}

/// Aggregate weak bar positions across the supplied history.
///
/// When `chart_bars` is `Some(n)`, bar indices fold into the chart length
/// (`bar_index.rem_euclid(n)`) so repeated cycles/chart loops line up. When
/// `None`, the raw `bar_index` is used.
pub fn compute_weak_bars(
    sessions: &[SessionBars],
    chart_bars: Option<usize>,
    options: &InsightsOptions,
) -> Vec<WeakBarInsight> {
    let mut by_bar: BTreeMap<i32, WeakBarAccum> = BTreeMap::new();
    let fold = chart_bars
        .filter(|count| *count > 0)
        .map(|count| count.min(i32::MAX as usize) as i32);

    for (_summary, bars) in sessions {
        for bar in bars {
            let Some(accuracy) = finite(bar.accuracy_pct) else {
                continue;
            };
            let local = match fold {
                Some(count) => bar.bar_index.rem_euclid(count),
                None => bar.bar_index.max(0),
            };
            let entry = by_bar.entry(local).or_default();
            entry.accuracy_sum += accuracy;
            entry.samples += 1;
            if bar.matched_count > 0 {
                if let Some(offset) = finite(bar.mean_offset_ms) {
                    entry.offset_sum += offset * bar.matched_count as f64;
                    entry.offset_weight += bar.matched_count;
                }
                if let Some(jitter) = finite(bar.jitter_ms) {
                    entry.jitter_sum += jitter.max(0.0) * bar.matched_count as f64;
                    entry.jitter_weight += bar.matched_count;
                }
            }
            if !bar.pattern_name.trim().is_empty() {
                entry.patterns.insert(bar.pattern_name.clone());
            }
        }
    }

    let threshold = finite(options.weak_bar_accuracy_pct).unwrap_or(DEFAULT_WEAK_BAR_ACCURACY_PCT);
    let min_samples = options.min_weak_bar_samples.max(1);

    let mut weak: Vec<WeakBarInsight> = by_bar
        .into_iter()
        .filter_map(|(bar_index, acc)| {
            if acc.samples < min_samples {
                return None;
            }
            let mean_accuracy_pct = acc.accuracy_sum / acc.samples as f64;
            if mean_accuracy_pct >= threshold {
                return None;
            }
            let mean_offset_ms = if acc.offset_weight > 0 {
                Some(acc.offset_sum / acc.offset_weight as f64)
            } else {
                None
            };
            let mean_jitter_ms = if acc.jitter_weight > 0 {
                Some(acc.jitter_sum / acc.jitter_weight as f64)
            } else {
                None
            };
            Some(WeakBarInsight {
                bar_index,
                bar_number: bar_index + 1,
                mean_accuracy_pct,
                mean_offset_ms,
                mean_jitter_ms,
                samples: acc.samples,
                patterns: acc.patterns.into_iter().collect(),
            })
        })
        .collect();

    weak.sort_by(|a, b| {
        a.mean_accuracy_pct
            .partial_cmp(&b.mean_accuracy_pct)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.bar_index.cmp(&b.bar_index))
    });
    weak
}

struct Candidate {
    priority: f64,
    kind: &'static str,
    title: String,
    detail: String,
}

fn push_candidate(candidates: &mut Vec<Candidate>, candidate: Candidate) {
    let priority = if candidate.priority.is_finite() {
        candidate.priority
    } else {
        0.0
    };
    candidates.push(Candidate {
        priority,
        ..candidate
    });
}

#[allow(clippy::too_many_arguments)]
fn recommendations_for(
    session_count: usize,
    drill_session_count: usize,
    timing: &TimingBias,
    consistency: &ConsistencyInsight,
    drift: &LateSessionDrift,
    daily: &DailyPractice,
    weak_bars: &[WeakBarInsight],
    options: &InsightsOptions,
) -> Vec<Recommendation> {
    if session_count == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<Candidate> = Vec::new();

    if drift.fatigue_like {
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 92.0,
                kind: "late_session_drift",
                title: "Manage late-session fatigue".to_string(),
                detail: format!(
                    "In the latest session ({} bars), {}. Shorten the session or drop the final bars to a comfortable tempo before the drift starts.",
                    drift.bar_count,
                    drift.reasons.join("; ")
                ),
            },
        );
    }

    if let Some(worst) = weak_bars.first() {
        let severity = ((100.0 - worst.mean_accuracy_pct) / 100.0).clamp(0.0, 1.0);
        let listed: Vec<String> = weak_bars
            .iter()
            .take(3)
            .map(|bar| format!("Bar {} ({:.0}%)", bar.bar_number, bar.mean_accuracy_pct))
            .collect();
        let extra = if weak_bars.len() > 3 {
            format!(" and {} more", weak_bars.len() - 3)
        } else {
            String::new()
        };
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 86.0 + severity * 4.0,
                kind: "weak_bars",
                title: format!("Loop weak bar {}", worst.bar_number),
                detail: format!(
                    "Weak bars: {}{}. Isolate bar {} slowly, then reconnect the surrounding bars.",
                    listed.join(", "),
                    extra,
                    worst.bar_number
                ),
            },
        );
    }

    match timing.classification {
        BiasClassification::Rushing => {
            push_candidate(
                &mut candidates,
                Candidate {
                    priority: 82.0,
                    kind: "timing_rushing",
                    title: "Ease off rushing".to_string(),
                    detail: format!(
                        "Mean offset is {} ms across {} matched hits, with {:.0}% of bars early. Play with the click and aim to land a touch later until the mean sits inside +/-{:.0} ms.",
                        format_signed(timing.mean_offset_ms.unwrap_or(0.0)),
                        timing.matched_hits,
                        timing.early_pct,
                        timing.threshold_ms
                    ),
                },
            );
        }
        BiasClassification::Dragging => {
            push_candidate(
                &mut candidates,
                Candidate {
                    priority: 82.0,
                    kind: "timing_dragging",
                    title: "Pull back from dragging".to_string(),
                    detail: format!(
                        "Mean offset is {} ms across {} matched hits, with {:.0}% of bars late. Play with the click and aim to land a touch earlier until the mean sits inside +/-{:.0} ms.",
                        format_signed(timing.mean_offset_ms.unwrap_or(0.0)),
                        timing.matched_hits,
                        timing.late_pct,
                        timing.threshold_ms
                    ),
                },
            );
        }
        _ => {}
    }

    if consistency.high_jitter {
        let mean_jitter = consistency.mean_jitter_ms.unwrap_or(0.0);
        let threshold = finite(options.high_jitter_ms).unwrap_or(DEFAULT_HIGH_JITTER_MS);
        let median = consistency
            .median_jitter_ms
            .map(|value| format!(" (median {:.1} ms)", value))
            .unwrap_or_default();
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 78.0,
                kind: "high_jitter",
                title: "Tighten timing consistency".to_string(),
                detail: format!(
                    "Jitter averages {:.1} ms{} across {} sessions. Slow the tempo by 5-10% and play short bursts until jitter stays below {:.0} ms.",
                    mean_jitter, median, consistency.sample_count, threshold
                ),
            },
        );
    }

    if consistency.trend == JitterTrend::Worse {
        let recent = consistency.recent_mean_jitter_ms.unwrap_or(0.0);
        let previous = consistency.previous_mean_jitter_ms.unwrap_or(0.0);
        let delta = consistency.delta_ms.unwrap_or(0.0);
        let pct = consistency
            .delta_pct
            .map(|value| format!(", {:+0.0}%", value))
            .unwrap_or_default();
        let recent_n = consistency.recent_session_count;
        let previous_n = consistency.previous_session_count;
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 76.0,
                kind: "consistency_trend",
                title: "Reverse the jitter uptick".to_string(),
                detail: format!(
                    "The last {} sessions averaged {:.1} ms jitter versus {:.1} ms in the previous {} sessions ({:+.1} ms{}). Repeat a familiar pattern at a slower tempo to reset the feel.",
                    recent_n, recent, previous, previous_n, delta, pct
                ),
            },
        );
    }

    if consistency.trend == JitterTrend::Improved {
        let recent = consistency.recent_mean_jitter_ms.unwrap_or(0.0);
        let previous = consistency.previous_mean_jitter_ms.unwrap_or(0.0);
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 34.0,
                kind: "consistency_improved",
                title: "Keep the consistency gains".to_string(),
                detail: format!(
                    "Recent jitter dropped from {:.1} ms to {:.1} ms. Hold the same warm-up and only nudge the tempo after two clean sessions.",
                    previous, recent
                ),
            },
        );
    }

    if daily.reference_date.is_some() && daily.total_sessions > 0 {
        let goal = options.active_days_goal.clamp(1, DAILY_WINDOW_DAYS);
        if daily.active_days < goal {
            push_candidate(
                &mut candidates,
                Candidate {
                    priority: 65.0
                        + ((goal - daily.active_days) as f64 / goal as f64) * 8.0,
                    kind: "uneven_practice_days",
                    title: "Even out practice days".to_string(),
                    detail: format!(
                        "You practiced on {}/{} of the last 7 days ({} sessions, {}). Add short 10-15 minute sessions on the quiet days so timing stays fresh.",
                        daily.active_days,
                        daily.days.len(),
                        daily.total_sessions,
                        format_duration(daily.total_duration_seconds)
                    ),
                },
            );
        } else {
            push_candidate(
                &mut candidates,
                Candidate {
                    priority: 26.0,
                    kind: "practice_rhythm",
                    title: "Practice rhythm is solid".to_string(),
                    detail: format!(
                        "You practiced on {}/{} of the last 7 days ({} sessions, {}). Keep this cadence and keep one session focused on weak bars.",
                        daily.active_days,
                        daily.days.len(),
                        daily.total_sessions,
                        format_duration(daily.total_duration_seconds)
                    ),
                },
            );
        }
    }

    if drill_session_count == 0 {
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 22.0,
                kind: "log_drill",
                title: "Add a scored drill session".to_string(),
                detail: format!(
                    "Your history has {} session(s) but no scored drill bars yet. Run a 4-bar drill to unlock timing bias, jitter trend and weak-bar insights.",
                    session_count
                ),
            },
        );
    }

    let no_issues = !drift.fatigue_like
        && weak_bars.is_empty()
        && !consistency.high_jitter
        && matches!(
            timing.classification,
            BiasClassification::Centered | BiasClassification::Insufficient
        );
    if no_issues
        && timing.classification == BiasClassification::Centered
        && consistency.mean_jitter_ms.is_some()
    {
        push_candidate(
            &mut candidates,
            Candidate {
                priority: 30.0,
                kind: "steady_progress",
                title: "Keep the pocket and progress".to_string(),
                detail: format!(
                    "Mean offset is {} ms with {:.1} ms mean jitter across {} matched hits. Raise the tempo by 5 BPM or add a bar while keeping offsets inside +/-{:.0} ms.",
                    format_signed(timing.mean_offset_ms.unwrap_or(0.0)),
                    consistency.mean_jitter_ms.unwrap_or(0.0),
                    timing.matched_hits,
                    timing.threshold_ms
                ),
            },
        );
    }

    candidates.sort_by(|a, b| {
        b.priority
            .partial_cmp(&a.priority)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.kind.cmp(b.kind))
    });

    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    let mut recommendations: Vec<Recommendation> = Vec::new();
    for candidate in candidates {
        if recommendations.len() >= MAX_RECOMMENDATIONS {
            break;
        }
        if !seen.insert(candidate.kind) {
            continue;
        }
        recommendations.push(Recommendation {
            kind: candidate.kind.to_string(),
            title: candidate.title,
            detail: candidate.detail,
        });
    }

    if recommendations.len() < MIN_RECOMMENDATIONS && drill_session_count > 0 {
        let exists = recommendations.iter().any(|rec| rec.kind == "follow_up");
        if !exists {
            recommendations.push(Recommendation {
                kind: "follow_up".to_string(),
                title: "Confirm the pattern next session".to_string(),
                detail: format!(
                    "Log another drill session after these {} scored session(s) and compare this card to see whether the signal holds.",
                    drill_session_count
                ),
            });
        }
    }
    if recommendations.len() < MIN_RECOMMENDATIONS && drill_session_count == 0 {
        let exists = recommendations.iter().any(|rec| rec.kind == "follow_up");
        if !exists {
            recommendations.push(Recommendation {
                kind: "follow_up".to_string(),
                title: "Log the next session".to_string(),
                detail: format!(
                    "Save another session and compare this card to see whether your timing is settling over {} logged session(s).",
                    session_count
                ),
            });
        }
    }

    recommendations
}

fn format_signed(value: f64) -> String {
    if value >= 0.0 {
        format!("+{value:.1}")
    } else {
        format!("{value:.1}")
    }
}

fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds <= 0.0 {
        return "0s".to_string();
    }
    let total = seconds.round() as u64;
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours}h {minutes:02}m")
    } else if minutes > 0 {
        format!("{minutes}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}

/// Build the recommendations for a history without assembling the full report.
pub fn build_recommendations(
    sessions: &[SessionBars],
    chart_bars: Option<usize>,
    options: &InsightsOptions,
) -> Vec<Recommendation> {
    let timing_bias = analyze_timing_bias(sessions, options);
    let consistency = analyze_consistency(sessions, options);
    let late_session_drift = analyze_late_session_drift(sessions, options);
    let daily = compute_daily_consistency(sessions, options.reference_date.as_deref());
    let weak_bars = compute_weak_bars(sessions, chart_bars, options);
    let drill_session_count = sessions.iter().filter(|(_, bars)| !bars.is_empty()).count();
    recommendations_for(
        sessions.len(),
        drill_session_count,
        &timing_bias,
        &consistency,
        &late_session_drift,
        &daily,
        &weak_bars,
        options,
    )
}

/// Build the complete deterministic practice-insights report.
pub fn build_insights(
    sessions: &[SessionBars],
    chart_bars: Option<usize>,
    options: &InsightsOptions,
) -> PracticeInsights {
    let timing_bias = analyze_timing_bias(sessions, options);
    let consistency = analyze_consistency(sessions, options);
    let late_session_drift = analyze_late_session_drift(sessions, options);
    let daily = compute_daily_consistency(sessions, options.reference_date.as_deref());
    let weak_bars = compute_weak_bars(sessions, chart_bars, options);
    let drill_session_count = sessions.iter().filter(|(_, bars)| !bars.is_empty()).count();
    let bar_count = sessions.iter().map(|(_, bars)| bars.len()).sum::<usize>();
    let recommendations = recommendations_for(
        sessions.len(),
        drill_session_count,
        &timing_bias,
        &consistency,
        &late_session_drift,
        &daily,
        &weak_bars,
        options,
    );

    PracticeInsights {
        session_count: sessions.len(),
        drill_session_count,
        bar_count,
        timing_bias,
        consistency,
        late_session_drift,
        daily,
        weak_bars,
        recommendations,
    }
}

/// Convenience wrapper using default thresholds.
pub fn build_insights_default(
    sessions: &[SessionBars],
    chart_bars: Option<usize>,
) -> PracticeInsights {
    build_insights(sessions, chart_bars, &InsightsOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::SessionSummary;

    fn summary_at(session_id: &str, started_at: &str, jitter: Option<f64>) -> SessionSummary {
        SessionSummary {
            session_id: session_id.to_string(),
            mode: "drill".to_string(),
            profile: "roland_default".to_string(),
            started_at: started_at.to_string(),
            ended_at: started_at.to_string(),
            duration_s: 120.0,
            total_hits: 64,
            bpm_start: Some(100.0),
            bpm_peak: Some(120.0),
            mean_jitter_ms: jitter,
            ghost_ratio: Some(0.1),
            hand_balance: Some(0.95),
            fatigue_onset_s: None,
            notes: String::new(),
            chart_id: None,
            next_step: String::new(),
            audio_path: None,
        }
    }

    fn bar_with(
        bar_index: i32,
        pattern_name: &str,
        accuracy: f64,
        offset: f64,
        jitter: f64,
        matched: usize,
    ) -> DrillBarResult {
        DrillBarResult {
            bar_index,
            pattern_name: pattern_name.to_string(),
            bpm: 100.0,
            level: 1,
            expected_count: 16,
            matched_count: matched,
            tight_count: 12,
            good_count: 4,
            miss_count: 0,
            extra_count: 0,
            accuracy_pct: accuracy,
            mean_offset_ms: offset,
            jitter_ms: jitter,
            rmse_ms: jitter,
            hand_balance_ratio: Some(0.5),
            left_offset_ms: Some(0.0),
            right_offset_ms: Some(0.0),
        }
    }

    fn bar(index: i32, offset: f64, jitter: f64, accuracy: f64) -> DrillBarResult {
        bar_with(index, "single_stroke", accuracy, offset, jitter, 16)
    }

    fn session(session_id: &str, started_at: &str, bars: Vec<DrillBarResult>) -> SessionBars {
        (summary_at(session_id, started_at, Some(8.0)), bars)
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn empty_history_is_graceful() {
        let report = build_insights_default(&[], None);
        assert_eq!(report.session_count, 0);
        assert_eq!(report.drill_session_count, 0);
        assert_eq!(report.bar_count, 0);
        assert_eq!(
            report.timing_bias.classification,
            BiasClassification::Insufficient
        );
        assert_eq!(report.timing_bias.mean_offset_ms, None);
        assert_eq!(report.timing_bias.confidence, InsightConfidence::None);
        assert_eq!(report.timing_bias.early_pct, 0.0);
        assert_eq!(report.timing_bias.late_pct, 0.0);
        assert_eq!(report.timing_bias.centered_pct, 0.0);
        assert_eq!(report.consistency.trend, JitterTrend::Insufficient);
        assert_eq!(report.consistency.mean_jitter_ms, None);
        assert_eq!(report.consistency.median_jitter_ms, None);
        assert_eq!(report.consistency.confidence, InsightConfidence::None);
        assert_eq!(report.late_session_drift.session_id, None);
        assert_eq!(report.late_session_drift.bar_count, 0);
        assert!(!report.late_session_drift.fatigue_like);
        assert_eq!(
            report.late_session_drift.confidence,
            InsightConfidence::None
        );
        assert!(report.daily.days.is_empty());
        assert_eq!(report.daily.reference_date, None);
        assert_eq!(report.daily.active_days, 0);
        assert!(report.weak_bars.is_empty());
        assert!(report.recommendations.is_empty());
    }

    #[test]
    fn timing_bias_classifies_rushing_dragging_and_centered() {
        let rushing = vec![session(
            "r",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar(0, -8.0, 4.0, 95.0),
                bar(1, -7.0, 4.0, 94.0),
                bar(2, -9.0, 4.0, 93.0),
                bar(3, -8.0, 4.0, 92.0),
            ],
        )];
        let bias = analyze_timing_bias(&rushing, &InsightsOptions::default());
        assert_eq!(bias.classification, BiasClassification::Rushing);
        assert_eq!(bias.confidence, InsightConfidence::Medium);
        close(bias.mean_offset_ms.unwrap(), -8.0);
        close(bias.early_pct, 100.0);
        close(bias.late_pct, 0.0);
        close(bias.centered_pct, 0.0);
        assert_eq!(bias.early_bars, 4);
        assert_eq!(bias.bar_count, 4);
        assert_eq!(bias.matched_hits, 64);

        let dragging = vec![session(
            "d",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar(0, 7.0, 4.0, 95.0),
                bar(1, 8.0, 4.0, 94.0),
                bar(2, 6.0, 4.0, 93.0),
                bar(3, 7.0, 4.0, 92.0),
            ],
        )];
        let bias = analyze_timing_bias(&dragging, &InsightsOptions::default());
        assert_eq!(bias.classification, BiasClassification::Dragging);
        close(bias.mean_offset_ms.unwrap(), 7.0);
        close(bias.late_pct, 100.0);
        assert_eq!(bias.late_bars, 4);

        let centered = vec![session(
            "c",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar(0, -1.0, 4.0, 95.0),
                bar(1, 2.0, 4.0, 94.0),
                bar(2, -2.0, 4.0, 93.0),
                bar(3, 1.0, 4.0, 92.0),
            ],
        )];
        let bias = analyze_timing_bias(&centered, &InsightsOptions::default());
        assert_eq!(bias.classification, BiasClassification::Centered);
        close(bias.mean_offset_ms.unwrap(), 0.0);
        close(bias.centered_pct, 100.0);
        assert_eq!(bias.centered_bars, 4);
    }

    #[test]
    fn timing_bias_weights_bars_by_matched_hits_and_honors_threshold_edges() {
        let sessions = vec![session(
            "s",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar_with(0, "a", 95.0, -10.0, 4.0, 4),
                bar_with(1, "a", 95.0, 5.0, 4.0, 12),
                bar_with(2, "a", 95.0, -5.0, 4.0, 4),
            ],
        )];
        let bias = analyze_timing_bias(&sessions, &InsightsOptions::default());
        // Weighted mean: (-40 + 60 - 20) / 20 = 0.0.
        close(bias.mean_offset_ms.unwrap(), 0.0);
        // 8 early matched hits, 12 late, 0 centered.
        close(bias.early_pct, 40.0);
        close(bias.late_pct, 60.0);
        close(bias.centered_pct, 0.0);
        assert_eq!(bias.early_bars, 2);
        assert_eq!(bias.late_bars, 1);
        assert_eq!(bias.matched_hits, 20);
        assert_eq!(bias.classification, BiasClassification::Centered);
    }

    #[test]
    fn timing_bias_requires_minimum_evidence() {
        let sessions = vec![session(
            "s",
            "2026-01-01T10:00:00+00:00",
            vec![bar(0, -20.0, 4.0, 95.0)],
        )];
        let bias = analyze_timing_bias(&sessions, &InsightsOptions::default());
        assert_eq!(bias.classification, BiasClassification::Insufficient);
        assert_eq!(bias.confidence, InsightConfidence::None);
        close(bias.mean_offset_ms.unwrap(), -20.0);
        assert_eq!(bias.bar_count, 1);
        assert_eq!(bias.matched_hits, 16);

        let options = InsightsOptions {
            min_bias_bars: 1,
            ..InsightsOptions::default()
        };
        let bias = analyze_timing_bias(&sessions, &options);
        assert_eq!(bias.classification, BiasClassification::Rushing);
        assert_eq!(bias.confidence, InsightConfidence::Low);
    }

    #[test]
    fn consistency_mean_median_and_improved_trend() {
        let sessions: Vec<SessionBars> = [
            (12.0, "2026-01-01"),
            (10.0, "2026-01-02"),
            (8.0, "2026-01-03"),
            (6.0, "2026-01-04"),
        ]
        .into_iter()
        .map(|(jitter, date)| {
            (
                summary_at("s", &format!("{date}T10:00:00+00:00"), Some(jitter)),
                Vec::new(),
            )
        })
        .collect();
        let insight = analyze_consistency(&sessions, &InsightsOptions::default());
        close(insight.mean_jitter_ms.unwrap(), 9.0);
        close(insight.median_jitter_ms.unwrap(), 9.0);
        assert_eq!(insight.trend, JitterTrend::Improved);
        close(insight.recent_mean_jitter_ms.unwrap(), 7.0);
        close(insight.previous_mean_jitter_ms.unwrap(), 11.0);
        close(insight.delta_ms.unwrap(), -4.0);
        close(insight.delta_pct.unwrap(), -4.0 / 11.0 * 100.0);
        assert_eq!(insight.recent_session_count, 2);
        assert_eq!(insight.previous_session_count, 2);
        assert_eq!(insight.sample_count, 4);
        assert_eq!(insight.confidence, InsightConfidence::Low);
        assert!(!insight.high_jitter);
    }

    #[test]
    fn consistency_trend_worse_and_full_window_confidence() {
        let sessions: Vec<SessionBars> = [20.0, 20.0, 4.0, 4.0, 4.0, 14.0, 15.0, 16.0]
            .into_iter()
            .enumerate()
            .map(|(index, jitter)| {
                (
                    summary_at(
                        &format!("s{index}"),
                        &format!("2026-01-{:02}T10:00:00+00:00", index + 1),
                        Some(jitter),
                    ),
                    Vec::new(),
                )
            })
            .collect();
        let insight = analyze_consistency(&sessions, &InsightsOptions::default());
        assert_eq!(insight.trend, JitterTrend::Worse);
        close(insight.recent_mean_jitter_ms.unwrap(), 15.0);
        close(insight.previous_mean_jitter_ms.unwrap(), 4.0);
        close(insight.delta_ms.unwrap(), 11.0);
        close(insight.delta_pct.unwrap(), 275.0);
        assert_eq!(insight.recent_session_count, 3);
        assert_eq!(insight.previous_session_count, 3);
        assert_eq!(insight.confidence, InsightConfidence::High);
        assert!(insight.high_jitter);
    }

    #[test]
    fn consistency_trend_stable_by_absolute_and_relative_bands() {
        let absolute: Vec<SessionBars> = [6.0, 6.2, 6.1, 5.9]
            .into_iter()
            .map(|jitter| (summary_at("s", "2026-01-01", Some(jitter)), Vec::new()))
            .collect();
        let insight = analyze_consistency(&absolute, &InsightsOptions::default());
        assert_eq!(insight.trend, JitterTrend::Stable);

        let relative: Vec<SessionBars> = [100.0, 100.0, 104.0, 104.0]
            .into_iter()
            .map(|jitter| (summary_at("s", "2026-01-01", Some(jitter)), Vec::new()))
            .collect();
        let insight = analyze_consistency(&relative, &InsightsOptions::default());
        assert_eq!(insight.trend, JitterTrend::Stable);
        close(insight.delta_ms.unwrap(), 4.0);
        close(insight.delta_pct.unwrap(), 4.0);
    }

    #[test]
    fn consistency_requires_enough_sessions_for_trend() {
        let sessions: Vec<SessionBars> = [5.0, 6.0, 7.0]
            .into_iter()
            .map(|jitter| (summary_at("s", "2026-01-01", Some(jitter)), Vec::new()))
            .collect();
        let insight = analyze_consistency(&sessions, &InsightsOptions::default());
        close(insight.mean_jitter_ms.unwrap(), 6.0);
        close(insight.median_jitter_ms.unwrap(), 6.0);
        assert_eq!(insight.trend, JitterTrend::Insufficient);
        assert_eq!(insight.recent_mean_jitter_ms, None);
        assert_eq!(insight.delta_ms, None);
        assert_eq!(insight.confidence, InsightConfidence::None);
        assert_eq!(insight.recent_session_count, 0);
        assert_eq!(insight.previous_session_count, 0);
    }

    #[test]
    fn consistency_prefers_bar_jitter_over_summary_and_falls_back() {
        let with_bars = vec![session(
            "s1",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar_with(0, "a", 95.0, 0.0, 4.0, 10),
                bar_with(1, "a", 95.0, 0.0, 8.0, 30),
            ],
        )];
        let mut with_bars = with_bars;
        with_bars[0].0.mean_jitter_ms = Some(99.0);
        let insight = analyze_consistency(&with_bars, &InsightsOptions::default());
        // (4*10 + 8*30) / 40 = 7.0.
        close(insight.mean_jitter_ms.unwrap(), 7.0);

        let fallback = vec![
            (summary_at("a", "2026-01-01", Some(5.0)), Vec::new()),
            (summary_at("b", "2026-01-02", None), Vec::new()),
        ];
        let insight = analyze_consistency(&fallback, &InsightsOptions::default());
        close(insight.mean_jitter_ms.unwrap(), 5.0);
        assert_eq!(insight.sample_count, 1);
    }

    #[test]
    fn late_session_drift_detects_fatigue_like_shift_and_sorts_bars() {
        let options = InsightsOptions::default();
        let latest: Vec<DrillBarResult> = vec![
            bar(3, 10.0, 9.0, 80.0),
            bar(1, 0.0, 4.0, 95.0),
            bar(2, 8.0, 9.0, 80.0),
            bar(0, 0.0, 4.0, 95.0),
        ];
        let sessions = vec![
            session(
                "old",
                "2026-01-01T10:00:00+00:00",
                vec![bar(0, 0.0, 4.0, 95.0)],
            ),
            session("latest", "2026-01-02T10:00:00+00:00", latest),
        ];
        let drift = analyze_late_session_drift(&sessions, &options);
        assert_eq!(drift.session_id.as_deref(), Some("latest"));
        assert_eq!(drift.bar_count, 4);
        assert_eq!(drift.first_half_bars, 2);
        assert_eq!(drift.second_half_bars, 2);
        close(drift.first_half_mean_offset_ms.unwrap(), 0.0);
        close(drift.second_half_mean_offset_ms.unwrap(), 9.0);
        close(drift.offset_delta_ms.unwrap(), 9.0);
        close(drift.first_half_jitter_ms.unwrap(), 4.0);
        close(drift.second_half_jitter_ms.unwrap(), 9.0);
        close(drift.jitter_delta_ms.unwrap(), 5.0);
        close(drift.jitter_delta_pct.unwrap(), 125.0);
        close(drift.first_half_accuracy_pct.unwrap(), 95.0);
        close(drift.second_half_accuracy_pct.unwrap(), 80.0);
        close(drift.accuracy_delta_pct.unwrap(), -15.0);
        assert!(drift.fatigue_like);
        assert_eq!(drift.reasons.len(), 3);
        assert!(drift.reasons.iter().any(|r| r.contains("later by 9.0 ms")));
        assert!(drift
            .reasons
            .iter()
            .any(|r| r.contains("jitter rose by 5.0 ms")));
        assert!(drift
            .reasons
            .iter()
            .any(|r| r.contains("accuracy dropped by 15.0 points")));
        assert_eq!(drift.confidence, InsightConfidence::Low);
    }

    #[test]
    fn late_session_drift_stable_and_insufficient() {
        let options = InsightsOptions::default();
        let stable = vec![session(
            "s",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar(0, 1.0, 5.0, 95.0),
                bar(1, 1.0, 5.0, 95.0),
                bar(2, 1.5, 5.2, 94.0),
                bar(3, 1.5, 5.2, 94.0),
            ],
        )];
        let drift = analyze_late_session_drift(&stable, &options);
        assert!(!drift.fatigue_like);
        assert!(drift.reasons.is_empty());
        assert_eq!(drift.confidence, InsightConfidence::Low);

        let short = vec![session(
            "s",
            "2026-01-01T10:00:00+00:00",
            vec![bar(0, 0.0, 4.0, 95.0), bar(1, 9.0, 12.0, 70.0)],
        )];
        let drift = analyze_late_session_drift(&short, &options);
        assert_eq!(drift.session_id.as_deref(), Some("s"));
        assert_eq!(drift.bar_count, 2);
        assert!(!drift.fatigue_like);
        assert_eq!(drift.offset_delta_ms, None);
        assert_eq!(drift.confidence, InsightConfidence::None);

        let empty = analyze_late_session_drift(&[], &options);
        assert_eq!(empty.session_id, None);
        assert_eq!(empty.confidence, InsightConfidence::None);
    }

    #[test]
    fn late_session_drift_uses_halves_for_odd_bar_counts() {
        let options = InsightsOptions::default();
        let sessions = vec![session(
            "s",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar(0, 0.0, 4.0, 95.0),
                bar(1, 0.0, 4.0, 95.0),
                bar(2, 4.0, 4.0, 95.0),
                bar(3, 4.0, 4.0, 95.0),
                bar(4, 4.0, 4.0, 95.0),
            ],
        )];
        let drift = analyze_late_session_drift(&sessions, &options);
        assert_eq!(drift.first_half_bars, 2);
        assert_eq!(drift.second_half_bars, 3);
        close(drift.first_half_mean_offset_ms.unwrap(), 0.0);
        close(drift.second_half_mean_offset_ms.unwrap(), 4.0);
        assert!(drift.fatigue_like);
    }

    #[test]
    fn daily_consistency_buckets_explicit_reference_window() {
        let sessions = vec![
            (
                summary_at("s1", "2026-03-10T09:00:00+00:00", Some(4.0)),
                Vec::new(),
            ),
            (
                summary_at("s2", "2026-03-10T18:00:00+00:00", Some(4.0)),
                Vec::new(),
            ),
            (
                summary_at("s3", "2026-03-08T12:00:00+00:00", Some(4.0)),
                Vec::new(),
            ),
            (
                summary_at("s4", "2026-03-03T12:00:00+00:00", Some(4.0)),
                Vec::new(),
            ),
            (summary_at("bad", "not-a-date", Some(4.0)), Vec::new()),
        ];
        let mut sessions = sessions;
        sessions[0].0.duration_s = 60.0;
        sessions[0].0.total_hits = 100;
        sessions[1].0.duration_s = 30.0;
        sessions[1].0.total_hits = 50;
        sessions[2].0.duration_s = 45.0;
        sessions[2].0.total_hits = 20;

        let daily = compute_daily_consistency(&sessions, Some("2026-03-10"));
        assert_eq!(daily.reference_date.as_deref(), Some("2026-03-10"));
        assert_eq!(daily.days.len(), 7);
        assert_eq!(daily.days[0].date, "2026-03-04");
        assert_eq!(daily.days[6].date, "2026-03-10");
        // 2026-03-03 is outside the 7-day window.
        assert_eq!(daily.total_sessions, 3);
        assert_eq!(daily.active_days, 2);
        assert_eq!(daily.days[6].session_count, 2);
        assert_eq!(daily.days[6].duration_seconds, 90.0);
        assert_eq!(daily.days[6].total_hits, 150);
        assert!(daily.days[6].active);
        assert_eq!(daily.days[4].date, "2026-03-08");
        assert_eq!(daily.days[4].session_count, 1);
        assert!(!daily.days[3].active);
        assert_eq!(daily.total_duration_seconds, 135.0);
        assert_eq!(daily.total_hits, 170);
    }

    #[test]
    fn daily_consistency_defaults_to_latest_session_date() {
        let mut sessions = vec![
            (
                summary_at("later", "2026-01-05T23:30:00-05:00", Some(4.0)),
                Vec::new(),
            ),
            (
                summary_at("earlier", "2026-01-02T10:00:00+00:00", Some(4.0)),
                Vec::new(),
            ),
        ];
        sessions[0].0.started_at = "2026-01-06T04:30:00Z".to_string();
        let daily = compute_daily_consistency(&sessions, None);
        // 2026-01-06 is the latest UTC date.
        assert_eq!(daily.reference_date.as_deref(), Some("2026-01-06"));
        assert_eq!(daily.days.last().unwrap().date, "2026-01-06");
        assert_eq!(daily.active_days, 2);
        assert_eq!(daily.total_sessions, 2);
    }

    #[test]
    fn daily_consistency_empty_and_invalid_reference() {
        let empty = compute_daily_consistency(&[], None);
        assert!(empty.days.is_empty());
        assert_eq!(empty.reference_date, None);
        assert_eq!(empty.active_days, 0);

        let no_sessions = compute_daily_consistency(&[], Some("2026-02-10"));
        assert_eq!(no_sessions.days.len(), 7);
        assert_eq!(no_sessions.reference_date.as_deref(), Some("2026-02-10"));
        assert_eq!(no_sessions.active_days, 0);

        let invalid = compute_daily_consistency(&[], Some("nope"));
        assert!(invalid.days.is_empty());
        assert_eq!(invalid.reference_date, None);
    }

    #[test]
    fn weak_bars_fold_into_chart_and_rank_by_accuracy() {
        let sessions = vec![
            session(
                "s1",
                "2026-01-01T10:00:00+00:00",
                vec![
                    bar_with(0, "rock", 60.0, -6.0, 8.0, 10),
                    bar_with(1, "rock", 95.0, 0.0, 4.0, 16),
                    bar_with(4, "rock", 80.0, 2.0, 6.0, 20),
                ],
            ),
            session(
                "s2",
                "2026-01-02T10:00:00+00:00",
                vec![
                    bar_with(4, "fill", 80.0, 4.0, 10.0, 10),
                    bar_with(1, "fill", 70.0, 1.0, 5.0, 12),
                ],
            ),
        ];
        let weak = compute_weak_bars(&sessions, Some(4), &InsightsOptions::default());
        assert_eq!(weak.len(), 2);
        // Local bar 0 (indices 0, 4, 4): 60, 80, 80 average 73.33.
        let first = &weak[0];
        assert_eq!(first.bar_index, 0);
        assert_eq!(first.bar_number, 1);
        close(first.mean_accuracy_pct, 220.0 / 3.0);
        close(first.mean_offset_ms.unwrap(), 0.5);
        close(first.mean_jitter_ms.unwrap(), 7.5);
        assert_eq!(first.samples, 3);
        assert_eq!(first.patterns, vec!["fill".to_string(), "rock".to_string()]);
        // Local bar 1 (indices 1, 1): 95 and 70 average 82.5.
        let second = &weak[1];
        assert_eq!(second.bar_index, 1);
        close(second.mean_accuracy_pct, 82.5);
        assert_eq!(second.samples, 2);

        // Without a chart length, raw bar 0 and bar 4 stay separate.
        let raw = compute_weak_bars(&sessions, None, &InsightsOptions::default());
        let indices: Vec<i32> = raw.iter().map(|item| item.bar_index).collect();
        assert_eq!(indices, vec![0, 4, 1]);
    }

    #[test]
    fn weak_bars_respect_min_samples_and_clean_bars() {
        let sessions = vec![session(
            "s1",
            "2026-01-01T10:00:00+00:00",
            vec![
                bar_with(0, "rock", 50.0, 0.0, 4.0, 16),
                bar_with(1, "rock", 91.0, 0.0, 4.0, 16),
                bar_with(2, "rock", 100.0, 0.0, 4.0, 16),
            ],
        )];
        let options = InsightsOptions {
            min_weak_bar_samples: 2,
            ..InsightsOptions::default()
        };
        assert!(compute_weak_bars(&sessions, None, &options).is_empty());
        let weak = compute_weak_bars(&sessions, None, &InsightsOptions::default());
        assert_eq!(weak.len(), 1);
        assert_eq!(weak[0].bar_index, 0);
        let empty = compute_weak_bars(&[], None, &InsightsOptions::default());
        assert!(empty.is_empty());
    }

    #[test]
    fn recommendations_cover_evidence_based_categories() {
        // Dragging + uneven days + fatigue drift in the latest session.
        let sessions = vec![session(
            "drag",
            "2026-03-10T10:00:00+00:00",
            vec![
                bar(0, 7.0, 4.0, 95.0),
                bar(1, 7.0, 4.0, 95.0),
                bar(2, 12.0, 10.0, 82.0),
                bar(3, 12.0, 10.0, 82.0),
            ],
        )];
        let recs = build_recommendations(&sessions, None, &InsightsOptions::default());
        assert!((MIN_RECOMMENDATIONS..=MAX_RECOMMENDATIONS).contains(&recs.len()));
        let kinds: Vec<&str> = recs.iter().map(|rec| rec.kind.as_str()).collect();
        assert!(kinds.contains(&"timing_dragging"));
        assert!(kinds.contains(&"late_session_drift"));
        assert!(kinds.contains(&"uneven_practice_days"));
        let mut unique = kinds.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(kinds.len(), unique.len());
        for rec in &recs {
            assert!(!rec.title.trim().is_empty());
            assert!(!rec.detail.trim().is_empty());
        }

        // Rushing variant.
        let rushing = vec![session(
            "rush",
            "2026-03-10T10:00:00+00:00",
            vec![
                bar(0, -7.0, 4.0, 95.0),
                bar(1, -7.0, 4.0, 95.0),
                bar(2, -7.0, 4.0, 95.0),
                bar(3, -7.0, 4.0, 95.0),
            ],
        )];
        let recs = build_recommendations(&rushing, None, &InsightsOptions::default());
        assert!(recs.iter().any(|rec| rec.kind == "timing_rushing"));
        assert!(!recs.iter().any(|rec| rec.kind == "timing_dragging"));
    }

    #[test]
    fn recommendations_cover_jitter_trend_weak_bars_and_cap() {
        // Six sessions with rising jitter, weak bar 2, and drifting final bar.
        let sessions: Vec<SessionBars> = [
            (
                "2026-03-01",
                vec![bar(0, 30.0, 8.0, 95.0), bar(1, 20.0, 8.0, 70.0)],
            ),
            (
                "2026-03-02",
                vec![bar(0, 30.0, 8.0, 95.0), bar(1, 20.0, 8.0, 70.0)],
            ),
            (
                "2026-03-03",
                vec![bar(0, 30.0, 8.0, 95.0), bar(1, 20.0, 8.0, 70.0)],
            ),
            (
                "2026-03-04",
                vec![bar(0, 30.0, 18.0, 95.0), bar(1, 20.0, 18.0, 70.0)],
            ),
            (
                "2026-03-05",
                vec![bar(0, 30.0, 18.0, 95.0), bar(1, 20.0, 18.0, 70.0)],
            ),
            (
                "2026-03-10",
                vec![
                    bar(0, 30.0, 20.0, 95.0),
                    bar(1, 20.0, 20.0, 70.0),
                    bar(2, 35.0, 20.0, 75.0),
                    bar(3, 40.0, 20.0, 75.0),
                ],
            ),
        ]
        .into_iter()
        .map(|(date, bars)| session(date, &format!("{date}T10:00:00+00:00"), bars))
        .collect();
        let recs = build_recommendations(&sessions, Some(2), &InsightsOptions::default());
        assert!(recs.len() <= MAX_RECOMMENDATIONS);
        assert!(recs.len() >= MIN_RECOMMENDATIONS);
        let kinds: Vec<&str> = recs.iter().map(|rec| rec.kind.as_str()).collect();
        assert!(kinds.contains(&"timing_dragging"), "{kinds:?}");
        assert!(kinds.contains(&"high_jitter"), "{kinds:?}");
        assert!(kinds.contains(&"consistency_trend"), "{kinds:?}");
        assert!(kinds.contains(&"weak_bars"), "{kinds:?}");
        assert!(kinds.contains(&"late_session_drift"), "{kinds:?}");
        // Six signals compete and the cap keeps the five highest priorities.
        assert_eq!(recs.len(), MAX_RECOMMENDATIONS);
        assert!(!kinds.contains(&"uneven_practice_days"), "{kinds:?}");
        let mut unique = kinds.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(kinds.len(), unique.len());
        assert!(recs
            .iter()
            .find(|rec| rec.kind == "weak_bars")
            .unwrap()
            .detail
            .contains("Bar 2"));
    }

    #[test]
    fn recommendations_are_deterministic_and_handle_clean_history() {
        let sessions: Vec<SessionBars> = (0..6)
            .map(|day| {
                session(
                    &format!("s{day}"),
                    &format!("2026-03-{:02}T10:00:00+00:00", day + 1),
                    vec![bar(0, 0.5, 4.0, 96.0), bar(1, -0.5, 4.0, 96.0)],
                )
            })
            .collect();
        let options = InsightsOptions::default();
        let first = build_recommendations(&sessions, None, &options);
        let second = build_recommendations(&sessions, None, &options);
        assert_eq!(first, second);
        assert!((MIN_RECOMMENDATIONS..=MAX_RECOMMENDATIONS).contains(&first.len()));
        let kinds: Vec<&str> = first.iter().map(|rec| rec.kind.as_str()).collect();
        assert!(kinds.contains(&"steady_progress"), "{kinds:?}");
        // Days 1-6 active out of 1-7 ending 03-06 = 6/7 active.
        assert!(kinds.contains(&"practice_rhythm"), "{kinds:?}");
        assert!(!kinds.contains(&"timing_rushing"));
        assert!(!kinds.contains(&"timing_dragging"));

        let monitor_only = vec![(
            summary_at("m", "2026-03-10T10:00:00+00:00", Some(5.0)),
            Vec::new(),
        )];
        let recs = build_recommendations(&monitor_only, None, &options);
        assert!((MIN_RECOMMENDATIONS..=MAX_RECOMMENDATIONS).contains(&recs.len()));
        assert!(recs.iter().any(|rec| rec.kind == "log_drill"));
    }

    #[test]
    fn build_insights_aggregates_and_default_matches_explicit() {
        let sessions = vec![session(
            "s1",
            "2026-03-10T10:00:00+00:00",
            vec![bar(0, -8.0, 5.0, 82.0), bar(1, -8.0, 5.0, 78.0)],
        )];
        let report = build_insights_default(&sessions, Some(4));
        assert_eq!(report.session_count, 1);
        assert_eq!(report.drill_session_count, 1);
        assert_eq!(report.bar_count, 2);
        assert_eq!(report.daily.reference_date.as_deref(), Some("2026-03-10"));
        assert_eq!(
            report.timing_bias.classification,
            BiasClassification::Rushing
        );
        assert_eq!(report.weak_bars.len(), 2);
        let explicit = build_insights(&sessions, Some(4), &InsightsOptions::default());
        assert_eq!(report, explicit);
    }
}
