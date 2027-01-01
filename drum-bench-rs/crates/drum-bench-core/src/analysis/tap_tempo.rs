//! Deterministic tap-tempo estimator.
//!
//! The helper is pure: callers supply tap timestamps (nanoseconds or
//! milliseconds) and it keeps only a small recent window of accepted intervals.
//! Stale gaps reset the tap sequence, obvious double-tap bounces are ignored,
//! and the reported tempo is derived from the median interval so a single
//! fumbled tap does not drag the estimate around. Results are clamped to a
//! practical 40..240 BPM practice range.

/// Lowest reported tap tempo (inclusive).
pub const TAP_TEMPO_MIN_BPM: f64 = 40.0;
/// Highest reported tap tempo (inclusive).
pub const TAP_TEMPO_MAX_BPM: f64 = 240.0;
/// Inactivity beyond this gap starts a fresh tap sequence.
pub const TAP_STALE_GAP_MS: f64 = 2_000.0;
/// Intervals shorter than this are treated as a double-tap bounce and ignored.
pub const TAP_TOO_FAST_MS: f64 = 80.0;
/// Number of most recent intervals kept for the robust estimate.
pub const TAP_MAX_INTERVALS: usize = 8;

/// Pure, deterministic tap-tempo accumulator.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TapTempo {
    last_tap_ms: Option<f64>,
    intervals_ms: Vec<f64>,
    bpm: Option<f64>,
}

impl TapTempo {
    /// Create an empty tap-tempo accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget all taps and the current estimate.
    pub fn reset(&mut self) {
        self.last_tap_ms = None;
        self.intervals_ms.clear();
        self.bpm = None;
    }

    /// Record a tap timestamp in nanoseconds.
    ///
    /// Returns the updated clamped BPM estimate, or `None` until at least one
    /// valid interval has been observed (or when a stale gap resets the taps).
    pub fn tap_ns(&mut self, timestamp_ns: i64) -> Option<f64> {
        self.tap_ms(timestamp_ns as f64 / 1_000_000.0)
    }

    /// Record a tap timestamp in milliseconds.
    ///
    /// Returns the updated clamped BPM estimate, or `None` until at least one
    /// valid interval has been observed (or when a stale gap resets the taps).
    pub fn tap_ms(&mut self, timestamp_ms: f64) -> Option<f64> {
        if !timestamp_ms.is_finite() || timestamp_ms < 0.0 {
            return self.bpm;
        }
        let Some(last) = self.last_tap_ms else {
            self.last_tap_ms = Some(timestamp_ms);
            return None;
        };
        let gap = timestamp_ms - last;
        if gap <= 0.0 || gap < TAP_TOO_FAST_MS {
            // Duplicate/out-of-order or double-tap bounce: leave the previous
            // accepted tap anchor untouched.
            return self.bpm;
        }
        if gap > TAP_STALE_GAP_MS {
            self.reset();
            self.last_tap_ms = Some(timestamp_ms);
            return None;
        }

        self.last_tap_ms = Some(timestamp_ms);
        self.intervals_ms.push(gap);
        if self.intervals_ms.len() > TAP_MAX_INTERVALS {
            let excess = self.intervals_ms.len() - TAP_MAX_INTERVALS;
            self.intervals_ms.drain(0..excess);
        }

        let mut ordered = self.intervals_ms.clone();
        ordered.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        let mid = ordered.len() / 2;
        let median = if ordered.len() % 2 == 1 {
            ordered[mid]
        } else {
            (ordered[mid - 1] + ordered[mid]) / 2.0
        };
        let bpm = (60_000.0 / median).clamp(TAP_TEMPO_MIN_BPM, TAP_TEMPO_MAX_BPM);
        self.bpm = Some(bpm);
        self.bpm
    }

    /// Current clamped BPM estimate, if any taps have formed an interval.
    pub fn bpm(&self) -> Option<f64> {
        self.bpm
    }

    /// Number of accepted intervals currently used for the estimate.
    pub fn interval_count(&self) -> usize {
        self.intervals_ms.len()
    }

    /// Total accepted taps in the current sequence (0 when empty).
    pub fn tap_count(&self) -> usize {
        if self.last_tap_ms.is_none() {
            0
        } else {
            self.intervals_ms.len() + 1
        }
    }

    /// Timestamp of the most recently accepted tap, in milliseconds.
    pub fn last_tap_ms(&self) -> Option<f64> {
        self.last_tap_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-6, "expected {right}, got {left}");
    }

    #[test]
    fn empty_and_single_tap_have_no_estimate() {
        let mut tap = TapTempo::new();
        assert_eq!(tap.bpm(), None);
        assert_eq!(tap.tap_count(), 0);
        assert_eq!(tap.tap_ms(1_000.0), None);
        assert_eq!(tap.bpm(), None);
        assert_eq!(tap.tap_count(), 1);
        assert_eq!(tap.last_tap_ms(), Some(1_000.0));
        assert_eq!(tap.interval_count(), 0);
        assert_eq!(tap.tap_ms(f64::NAN), None);
        assert_eq!(tap.tap_ms(-5.0), None);
    }

    #[test]
    fn regular_taps_estimate_bpm_in_ns_and_ms() {
        let mut ms_tap = TapTempo::new();
        assert_eq!(ms_tap.tap_ms(0.0), None);
        assert_eq!(ms_tap.tap_ms(500.0), Some(120.0));
        assert_eq!(ms_tap.tap_ms(1_000.0), Some(120.0));
        assert_eq!(ms_tap.interval_count(), 2);
        assert_eq!(ms_tap.tap_count(), 3);

        let mut ns_tap = TapTempo::new();
        assert_eq!(ns_tap.tap_ns(0), None);
        let bpm = ns_tap.tap_ns(750_000_000).unwrap();
        assert_close(bpm, 80.0);
        assert_close(ns_tap.bpm().unwrap(), 80.0);
    }

    #[test]
    fn stale_gap_resets_sequence() {
        let mut tap = TapTempo::new();
        tap.tap_ms(0.0);
        assert_eq!(tap.tap_ms(500.0), Some(120.0));
        // Longer than TAP_STALE_GAP_MS starts over.
        assert_eq!(tap.tap_ms(3_500.0), None);
        assert_eq!(tap.bpm(), None);
        assert_eq!(tap.tap_count(), 1);
        assert_eq!(tap.last_tap_ms(), Some(3_500.0));
        // The next real interval is measured from the fresh anchor.
        assert_eq!(tap.tap_ms(4_500.0), Some(60.0));
    }

    #[test]
    fn too_fast_double_taps_are_ignored_without_moving_anchor() {
        let mut tap = TapTempo::new();
        tap.tap_ms(0.0);
        tap.tap_ms(500.0);
        // Bounce 35 ms later is ignored and does not become the anchor.
        assert_eq!(tap.tap_ms(535.0), Some(120.0));
        // Next real tap is 500 ms after the accepted tap.
        assert_eq!(tap.tap_ms(1_000.0), Some(120.0));
        assert_eq!(tap.interval_count(), 2);
        assert_eq!(tap.last_tap_ms(), Some(1_000.0));
        // Out-of-order timestamp is ignored too.
        assert_eq!(tap.tap_ms(900.0), Some(120.0));
        assert_eq!(tap.last_tap_ms(), Some(1_000.0));
    }

    #[test]
    fn median_ignores_outlier_intervals_and_keeps_recent_window() {
        let mut tap = TapTempo::new();
        tap.tap_ms(0.0);
        tap.tap_ms(500.0);
        tap.tap_ms(1_000.0);
        // One late tap should not skew the median estimate.
        assert_eq!(tap.tap_ms(1_900.0), Some(120.0));
        assert_eq!(tap.tap_ms(2_400.0), Some(120.0));
        assert_eq!(tap.interval_count(), 4);

        // Only the most recent TAP_MAX_INTERVALS intervals are retained.
        for index in 1..=20 {
            let timestamp = 2_400.0 + index as f64 * 500.0;
            tap.tap_ms(timestamp);
        }
        assert_eq!(tap.interval_count(), TAP_MAX_INTERVALS);
        assert_eq!(tap.bpm(), Some(120.0));
    }

    #[test]
    fn bpm_is_clamped_to_supported_range_and_reset_clears() {
        let mut fast = TapTempo::new();
        fast.tap_ms(0.0);
        // 100 ms -> 600 BPM, clamped to 240.
        assert_eq!(fast.tap_ms(100.0), Some(TAP_TEMPO_MAX_BPM));

        let mut slow = TapTempo::new();
        slow.tap_ms(0.0);
        // 1900 ms is under the stale threshold but below 40 BPM.
        assert_eq!(slow.tap_ms(1_900.0), Some(TAP_TEMPO_MIN_BPM));

        slow.reset();
        assert_eq!(slow.bpm(), None);
        assert_eq!(slow.tap_count(), 0);
        assert_eq!(slow.last_tap_ms(), None);
    }
}
