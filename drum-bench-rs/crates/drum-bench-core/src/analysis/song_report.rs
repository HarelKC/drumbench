//! Per-song performance aggregation and timeline alignment across takes.
//!
//! When free-play takes are linked to a `song_id` (via audio fingerprinting
//! or manual tagging), this module rolls up practice progress across days:
//! tempo trends, ghost-note dynamics, jitter consistency, active time, and
//! song-timeline buckets aligned by `song_offset_s`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Metrics for one take linked to a song.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongTakeMetrics {
    pub session_id: String,
    pub started_at: String,
    pub take_index: i32,
    pub start_s: f64,
    pub end_s: f64,
    pub active_duration_s: f64,
    pub hit_count: usize,
    pub estimated_bpm: Option<f64>,
    pub ioi_jitter_ms: Option<f64>,
    pub mean_velocity: Option<f64>,
    pub ghost_ratio: Option<f64>,
    pub song_offset_s: Option<f64>,
    pub match_confidence: Option<f64>,
}

/// Aggregated activity inside one window of the song's own timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongTimelineBucket {
    pub bucket_index: usize,
    pub start_s: f64,
    pub end_s: f64,
    pub take_count: usize,
    pub hit_count: usize,
    pub avg_bpm: Option<f64>,
    pub avg_jitter_ms: Option<f64>,
    pub avg_velocity: Option<f64>,
}

/// Trend direction comparing the latest take BPM against the earliest take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SongBpmTrend {
    Faster,
    Steady,
    Slower,
    Insufficient,
}

/// Complete per-song performance report across one or more sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongPerformanceReport {
    pub song_id: String,
    pub title: String,
    pub artist: String,
    pub take_count: usize,
    pub session_count: usize,
    pub total_active_s: f64,
    pub total_hits: usize,
    pub best_bpm: Option<f64>,
    pub median_bpm: Option<f64>,
    pub latest_bpm: Option<f64>,
    pub bpm_trend: SongBpmTrend,
    pub avg_ghost_ratio: Option<f64>,
    pub avg_jitter_ms: Option<f64>,
    pub first_practiced: Option<String>,
    pub last_practiced: Option<String>,
    pub takes: Vec<SongTakeMetrics>,
    pub timeline: Vec<SongTimelineBucket>,
    pub next_step: String,
}

/// Build a deterministic [`SongPerformanceReport`] from all takes linked to a song.
///
/// `bucket_s` controls the width of timeline alignment buckets (defaults to
/// 15 s if `<= 0` or non-finite).
pub fn build_song_report(
    song_id: &str,
    title: &str,
    artist: &str,
    takes: &[SongTakeMetrics],
    bucket_s: f64,
) -> SongPerformanceReport {
    let bucket_width = if bucket_s.is_finite() && bucket_s > 0.0 {
        bucket_s
    } else {
        15.0
    };

    let mut ordered = takes.to_vec();
    ordered.sort_by(|a, b| {
        a.started_at
            .cmp(&b.started_at)
            .then_with(|| a.session_id.cmp(&b.session_id))
            .then_with(|| a.take_index.cmp(&b.take_index))
    });

    let sessions: BTreeSet<&str> = ordered.iter().map(|t| t.session_id.as_str()).collect();
    let total_active_s: f64 = ordered
        .iter()
        .map(|t| {
            if t.active_duration_s.is_finite() && t.active_duration_s > 0.0 {
                t.active_duration_s
            } else {
                0.0
            }
        })
        .sum();
    let total_hits: usize = ordered.iter().map(|t| t.hit_count).sum();

    let mut bpms: Vec<f64> = ordered
        .iter()
        .filter_map(|t| t.estimated_bpm.filter(|v| v.is_finite() && *v > 0.0))
        .collect();
    let latest_bpm = ordered
        .iter()
        .rev()
        .find_map(|t| t.estimated_bpm.filter(|v| v.is_finite() && *v > 0.0));
    let earliest_bpm = ordered
        .iter()
        .find_map(|t| t.estimated_bpm.filter(|v| v.is_finite() && *v > 0.0));
    let best_bpm = bpms
        .iter()
        .copied()
        .reduce(f64::max);
    let median_bpm = if bpms.is_empty() {
        None
    } else {
        bpms.sort_by(|a, b| a.total_cmp(b));
        let mid = bpms.len() / 2;
        if bpms.len() % 2 == 1 {
            Some(bpms[mid])
        } else {
            Some(0.5 * (bpms[mid - 1] + bpms[mid]))
        }
    };

    let bpm_trend = match (earliest_bpm, latest_bpm) {
        (Some(first), Some(last)) if bpms.len() >= 2 => {
            let delta = last - first;
            if delta >= 3.0 {
                SongBpmTrend::Faster
            } else if delta <= -3.0 {
                SongBpmTrend::Slower
            } else {
                SongBpmTrend::Steady
            }
        }
        _ => SongBpmTrend::Insufficient,
    };

    let avg_ghost_ratio = mean_opt(ordered.iter().map(|t| t.ghost_ratio));
    let avg_jitter_ms = mean_opt(ordered.iter().map(|t| t.ioi_jitter_ms));
    let first_practiced = ordered.first().map(|t| t.started_at.clone());
    let last_practiced = ordered.last().map(|t| t.started_at.clone());

    // Build song-timeline buckets using `song_offset_s` (falling back to 0.0
    // when aligned manually without an offset).
    let mut bucket_map: BTreeMap<usize, Vec<&SongTakeMetrics>> = BTreeMap::new();
    for take in &ordered {
        let base_offset = take
            .song_offset_s
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let take_end = base_offset + take.active_duration_s.max(0.0);
        let start_bucket = (base_offset / bucket_width).floor() as usize;
        let end_bucket = ((take_end.max(base_offset) / bucket_width).floor() as usize)
            .max(start_bucket)
            .min(start_bucket + 200);
        for b in start_bucket..=end_bucket {
            bucket_map.entry(b).or_default().push(take);
        }
    }

    let timeline: Vec<SongTimelineBucket> = bucket_map
        .into_iter()
        .map(|(idx, items)| {
            let start_s = idx as f64 * bucket_width;
            let end_s = start_s + bucket_width;
            SongTimelineBucket {
                bucket_index: idx,
                start_s,
                end_s,
                take_count: items.len(),
                hit_count: items.iter().map(|t| t.hit_count).sum(),
                avg_bpm: mean_opt(items.iter().map(|t| t.estimated_bpm)),
                avg_jitter_ms: mean_opt(items.iter().map(|t| t.ioi_jitter_ms)),
                avg_velocity: mean_opt(items.iter().map(|t| t.mean_velocity)),
            }
        })
        .collect();

    let next_step = if ordered.is_empty() {
        "Record or tag a take for this song to start tracking progress.".to_string()
    } else if let Some(rough) = timeline
        .iter()
        .filter(|b| b.avg_jitter_ms.is_some())
        .max_by(|a, b| {
            a.avg_jitter_ms
                .unwrap_or(0.0)
                .total_cmp(&b.avg_jitter_ms.unwrap_or(0.0))
        })
        .filter(|b| b.avg_jitter_ms.unwrap_or(0.0) >= 20.0)
    {
        let start_total = rough.start_s.max(0.0).round() as u32;
        let end_total = rough.end_s.max(0.0).round() as u32;
        format!(
            "Focus on {}:{:02}–{}:{:02} (highest jitter at {:.1} ms).",
            start_total / 60,
            start_total % 60,
            end_total / 60,
            end_total % 60,
            rough.avg_jitter_ms.unwrap_or(0.0)
        )
    } else if let Some(bpm) = latest_bpm {
        format!(
            "Groove is steady around {:.0} BPM — try another full take focusing on dynamics.",
            bpm
        )
    } else {
        "Keep running full takes so tempo and jitter trends lock in.".to_string()
    };

    SongPerformanceReport {
        song_id: song_id.to_string(),
        title: title.to_string(),
        artist: artist.to_string(),
        take_count: ordered.len(),
        session_count: sessions.len(),
        total_active_s,
        total_hits,
        best_bpm,
        median_bpm,
        latest_bpm,
        bpm_trend,
        avg_ghost_ratio,
        avg_jitter_ms,
        first_practiced,
        last_practiced,
        takes: ordered,
        timeline,
        next_step,
    }
}

fn mean_opt(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for value in values.flatten() {
        if value.is_finite() {
            sum += value;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(sum / count as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_take(
        session_id: &str,
        started_at: &str,
        take_index: i32,
        bpm: f64,
        jitter: f64,
        offset_s: f64,
        dur_s: f64,
    ) -> SongTakeMetrics {
        SongTakeMetrics {
            session_id: session_id.to_string(),
            started_at: started_at.to_string(),
            take_index,
            start_s: 0.0,
            end_s: dur_s,
            active_duration_s: dur_s,
            hit_count: 100,
            estimated_bpm: Some(bpm),
            ioi_jitter_ms: Some(jitter),
            mean_velocity: Some(80.0),
            ghost_ratio: Some(0.25),
            song_offset_s: Some(offset_s),
            match_confidence: Some(0.8),
        }
    }

    #[test]
    fn song_report_aggregates_trends_and_timeline_buckets() {
        let takes = vec![
            sample_take("s2", "2026-12-27T10:00:00Z", 0, 126.0, 26.0, 30.0, 28.0),
            sample_take("s1", "2026-12-20T10:00:00Z", 0, 118.0, 12.0, 0.0, 40.0),
        ];
        let report = build_song_report("my-song", "My Song", "Artist", &takes, 15.0);
        assert_eq!(report.take_count, 2);
        assert_eq!(report.session_count, 2);
        assert_eq!(report.total_hits, 200);
        assert!((report.total_active_s - 68.0).abs() < 1e-6);
        assert_eq!(report.best_bpm, Some(126.0));
        assert_eq!(report.latest_bpm, Some(126.0));
        assert_eq!(report.median_bpm, Some(122.0));
        assert_eq!(report.bpm_trend, SongBpmTrend::Faster);
        assert!(report.timeline.len() >= 3);
        // Bucket at 30–45s has both takes overlapping, pushing jitter above threshold.
        assert!(report.next_step.contains("jitter") || report.next_step.contains("Focus"));
    }

    #[test]
    fn song_report_handles_empty_takes() {
        let report = build_song_report("empty", "Empty", "", &[], 15.0);
        assert_eq!(report.take_count, 0);
        assert_eq!(report.session_count, 0);
        assert_eq!(report.bpm_trend, SongBpmTrend::Insufficient);
        assert!(report.timeline.is_empty());
    }

    #[test]
    fn song_report_rounds_59_7_seconds_to_next_minute() {
        let takes = vec![sample_take("s1", "2026-12-27T10:00:00Z", 0, 120.0, 28.0, 59.7, 10.0)];
        let report = build_song_report("r", "Round", "", &takes, 59.7);
        assert!(!report.next_step.contains("0:00"), "next_step was {}", report.next_step);
        assert!(report.next_step.contains("1:00"), "next_step was {}", report.next_step);
    }
}
