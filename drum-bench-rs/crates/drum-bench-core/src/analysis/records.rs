//! Personal bests and streaks over recorded practice history.
//!
//! The input is a chronological sequence of `(SessionSummary, drill_bars)`
//! pairs — oldest session first. Callers own the ordering; this module never
//! sorts sessions so a deliberately scoped history (a time window, a mode
//! filter) keeps its own chronology.
//!
//! All functions are pure and tolerant of partial data. Sessions without drill
//! bars still count towards session totals and practice-day streaks; malformed
//! timestamps are skipped rather than raising.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::models::{DrillBarResult, SessionSummary};

/// Default accuracy percentage at or above which a bar is considered clean.
pub const DEFAULT_CLEAN_ACCURACY: f64 = 90.0;

/// One session summary paired with its stored drill bars, oldest first.
pub type SessionBars = (SessionSummary, Vec<DrillBarResult>);

/// A run of consecutive clean bars (or the current trailing run).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanStreak {
    pub bars: usize,
    pub session_id: Option<String>,
    pub started_at: Option<String>,
}

/// A run of consecutive calendar days with at least one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticeDayStreak {
    pub days: usize,
    pub start_date: Option<String>,
    pub end_date: Option<String>,
}

/// One named record with the session that set it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalBest {
    pub label: String,
    pub value: f64,
    pub unit: String,
    pub session_id: String,
    pub started_at: String,
    pub detail: String,
}

/// Everything the `bests` command needs for one history window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordsReport {
    pub best_session_accuracy: Option<PersonalBest>,
    pub highest_clean_bpm: Option<PersonalBest>,
    pub longest_clean_streak: CleanStreak,
    pub current_clean_streak: CleanStreak,
    pub longest_practice_day_streak: PracticeDayStreak,
    pub current_practice_day_streak: PracticeDayStreak,
    pub per_pattern_best_bpm: Vec<(String, f64)>,
    pub session_count: usize,
    pub drill_session_count: usize,
}

/// A UTC calendar date without an external date/time dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SimpleDate {
    pub(crate) year: i32,
    pub(crate) month: u32,
    pub(crate) day: u32,
}

impl SimpleDate {
    pub(crate) fn to_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian civil date.
pub(crate) fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year as i64 - 1 } else { year as i64 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 {
        month as i64 - 3
    } else {
        month as i64 + 9
    };
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Inverse of [`days_from_civil`].
pub(crate) fn civil_from_days(days: i64) -> SimpleDate {
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };
    SimpleDate {
        year: year as i32,
        month: month as u32,
        day: day as u32,
    }
}

fn parse_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut value: u32 = 0;
    for byte in bytes {
        value = value.checked_mul(10)?.checked_add((byte - b'0') as u32)?;
    }
    Some(value)
}

fn parse_time(value: &str) -> Option<(u32, u32, u32)> {
    let mut parts = value.split(':');
    let hour_part = parts.next()?;
    let minute_part = parts.next()?;
    let second_part = parts.next();
    if parts.next().is_some() {
        return None;
    }
    if hour_part.len() != 2 || minute_part.len() != 2 {
        return None;
    }
    let hour = parse_digits(hour_part.as_bytes())?;
    let minute = parse_digits(minute_part.as_bytes())?;

    let second = match second_part {
        None => 0,
        Some(part) => {
            let (main, fraction) = match part.find(|c| c == '.' || c == ',') {
                Some(index) => (&part[..index], Some(&part[index + 1..])),
                None => (part, None),
            };
            if let Some(fraction) = fraction {
                if fraction.is_empty() || !fraction.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
            }
            if main.len() != 2 {
                return None;
            }
            parse_digits(main.as_bytes())?
        }
    };

    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some((hour, minute, second))
}

fn parse_offset_seconds(value: &str) -> Option<i64> {
    let bytes = value.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let sign = match bytes[0] {
        b'+' => 1i64,
        b'-' => -1i64,
        _ => return None,
    };
    let body = &value[1..];
    let (hour, minute, second) = if body.len() == 2 {
        (parse_digits(body.as_bytes())?, 0, 0)
    } else if body.len() == 4 {
        (
            parse_digits(body[0..2].as_bytes())?,
            parse_digits(body[2..4].as_bytes())?,
            0,
        )
    } else if body.len() == 5 && body.as_bytes()[2] == b':' {
        (
            parse_digits(body[0..2].as_bytes())?,
            parse_digits(body[3..5].as_bytes())?,
            0,
        )
    } else if body.len() == 8 && body.as_bytes()[2] == b':' && body.as_bytes()[5] == b':' {
        (
            parse_digits(body[0..2].as_bytes())?,
            parse_digits(body[3..5].as_bytes())?,
            parse_digits(body[6..8].as_bytes())?,
        )
    } else {
        return None;
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(sign * (hour as i64 * 3600 + minute as i64 * 60 + second as i64))
}

/// Parse an ISO-8601 timestamp into a UTC calendar date.
///
/// Naive timestamps keep their own date; aware timestamps are converted to UTC
/// first. Anything unparseable returns `None` so day streaks simply skip it.
pub(crate) fn session_date(value: &str) -> Option<SimpleDate> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let text = if let Some(stripped) = trimmed.strip_suffix('Z') {
        format!("{stripped}+00:00")
    } else {
        trimmed.to_string()
    };
    let bytes = text.as_bytes();
    if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year = parse_digits(&bytes[0..4])? as i32;
    let month = parse_digits(&bytes[5..7])?;
    let day = parse_digits(&bytes[8..10])?;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    if day == 0 || day > days_in_month(year, month) {
        return None;
    }
    let date = SimpleDate { year, month, day };

    if bytes.len() == 10 {
        return Some(date);
    }
    let separator = bytes[10];
    if separator != b'T' && separator != b't' && separator != b' ' {
        return None;
    }
    if bytes.len() == 11 {
        return None;
    }
    let rest = &text[11..];
    let tz_index = rest.find(|c| c == '+' || c == '-');
    let (time_part, offset_part) = match tz_index {
        Some(index) => (&rest[..index], Some(&rest[index..])),
        None => (rest, None),
    };
    let (hour, minute, second) = parse_time(time_part)?;

    let Some(offset_part) = offset_part else {
        // Naive timestamps keep their own date.
        return Some(date);
    };
    let offset_seconds = parse_offset_seconds(offset_part)?;
    let local_seconds = days_from_civil(year, month, day) * 86_400
        + hour as i64 * 3600
        + minute as i64 * 60
        + second as i64;
    let utc_days = (local_seconds - offset_seconds).div_euclid(86_400);
    Some(civil_from_days(utc_days))
}

/// Return `(longest, current)` consecutive-day runs.
///
/// `current` is the trailing run ending on the most recent practice day in the
/// supplied history, not necessarily today: a window that ends last week still
/// has a current streak within that window.
fn practice_day_streaks(sessions: &[SessionBars]) -> (PracticeDayStreak, PracticeDayStreak) {
    let mut days: Vec<SimpleDate> = sessions
        .iter()
        .filter_map(|(summary, _bars)| session_date(&summary.started_at))
        .collect();
    days.sort();
    days.dedup();

    if days.is_empty() {
        let empty = PracticeDayStreak {
            days: 0,
            start_date: None,
            end_date: None,
        };
        return (empty.clone(), empty);
    }

    let mut runs: Vec<Vec<SimpleDate>> = Vec::new();
    let mut run: Vec<SimpleDate> = vec![days[0]];
    for pair in days.windows(2) {
        let previous = pair[0];
        let current = pair[1];
        let diff = days_from_civil(current.year, current.month, current.day)
            - days_from_civil(previous.year, previous.month, previous.day);
        if diff == 1 {
            run.push(current);
        } else {
            runs.push(run);
            run = vec![current];
        }
    }
    runs.push(run);

    let mut longest = &runs[0];
    for candidate in runs.iter().skip(1) {
        if candidate.len() > longest.len() {
            longest = candidate;
        }
    }
    let current = runs.last().expect("runs is non-empty");

    (
        PracticeDayStreak {
            days: longest.len(),
            start_date: Some(longest[0].to_iso()),
            end_date: Some(longest[longest.len() - 1].to_iso()),
        },
        PracticeDayStreak {
            days: current.len(),
            start_date: Some(current[0].to_iso()),
            end_date: Some(current[current.len() - 1].to_iso()),
        },
    )
}

/// Return `(longest, current)` clean-bar runs in history order.
fn clean_streaks(sessions: &[SessionBars], clean_accuracy: f64) -> (CleanStreak, CleanStreak) {
    let mut longest = CleanStreak {
        bars: 0,
        session_id: None,
        started_at: None,
    };
    let mut current_bars: usize = 0;
    let mut current_session_id: Option<String> = None;
    let mut current_started_at: Option<String> = None;

    for (summary, bars) in sessions {
        for bar in bars {
            if bar.accuracy_pct >= clean_accuracy {
                current_bars += 1;
                current_session_id = Some(summary.session_id.clone());
                current_started_at = Some(summary.started_at.clone());
                if current_bars > longest.bars {
                    longest = CleanStreak {
                        bars: current_bars,
                        session_id: Some(summary.session_id.clone()),
                        started_at: Some(summary.started_at.clone()),
                    };
                }
            } else {
                current_bars = 0;
                current_session_id = None;
                current_started_at = None;
            }
        }
    }

    let current = CleanStreak {
        bars: current_bars,
        session_id: current_session_id,
        started_at: current_started_at,
    };
    (longest, current)
}

fn compare_bpm_key(a: &(f64, f64, usize), b: &(f64, f64, usize)) -> Ordering {
    a.0.partial_cmp(&b.0)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
        .then_with(|| a.2.cmp(&b.2))
}

/// Compute personal bests and streaks over a chronological history.
///
/// A "clean" bar is one whose `accuracy_pct` is at least `clean_accuracy`.
/// Ties are resolved deterministically:
///
/// * best session accuracy — later session wins;
/// * highest clean BPM — higher accuracy wins, then the later session;
/// * longest clean/day streak — the earliest run wins.
///
/// Sessions without bars are ignored for bar-based records but still count
/// towards `session_count` and the practice-day streak.
pub fn build_records(sessions: &[SessionBars], clean_accuracy: f64) -> RecordsReport {
    let session_count = sessions.len();
    let drill_session_count = sessions
        .iter()
        .filter(|(_summary, bars)| !bars.is_empty())
        .count();

    let mut best_accuracy: Option<PersonalBest> = None;
    let mut best_bpm: Option<PersonalBest> = None;
    let mut best_bpm_key: Option<(f64, f64, usize)> = None;
    let mut per_pattern: BTreeMap<String, f64> = BTreeMap::new();

    for (index, (summary, bars)) in sessions.iter().enumerate() {
        if !bars.is_empty() {
            let mean_accuracy =
                bars.iter().map(|bar| bar.accuracy_pct).sum::<f64>() / bars.len() as f64;
            // `>=` keeps the later session when two sessions tie.
            if best_accuracy
                .as_ref()
                .is_none_or(|best| mean_accuracy >= best.value)
            {
                best_accuracy = Some(PersonalBest {
                    label: "Best session accuracy".to_string(),
                    value: mean_accuracy,
                    unit: "%".to_string(),
                    session_id: summary.session_id.clone(),
                    started_at: summary.started_at.clone(),
                    detail: format!("mean of {} bars", bars.len()),
                });
            }
        }

        for bar in bars {
            if bar.accuracy_pct < clean_accuracy {
                continue;
            }

            let key = (bar.bpm as f64, bar.accuracy_pct as f64, index);
            if best_bpm_key
                .as_ref()
                .is_none_or(|current| compare_bpm_key(&key, current) == Ordering::Greater)
            {
                best_bpm_key = Some(key);
                best_bpm = Some(PersonalBest {
                    label: "Highest clean BPM".to_string(),
                    value: bar.bpm as f64,
                    unit: "BPM".to_string(),
                    session_id: summary.session_id.clone(),
                    started_at: summary.started_at.clone(),
                    detail: format!(
                        "{} · {:.1}% accuracy",
                        bar.pattern_name, bar.accuracy_pct
                    ),
                });
            }

            let name = &bar.pattern_name;
            let previous = per_pattern.get(name).copied();
            if previous.is_none_or(|value| bar.bpm > value) {
                per_pattern.insert(name.clone(), bar.bpm as f64);
            }
        }
    }

    let (longest_clean, current_clean) = clean_streaks(sessions, clean_accuracy);
    let (longest_days, current_days) = practice_day_streaks(sessions);

    RecordsReport {
        best_session_accuracy: best_accuracy,
        highest_clean_bpm: best_bpm,
        longest_clean_streak: longest_clean,
        current_clean_streak: current_clean,
        longest_practice_day_streak: longest_days,
        current_practice_day_streak: current_days,
        per_pattern_best_bpm: per_pattern.into_iter().collect(),
        session_count,
        drill_session_count,
    }
}

/// Convenience wrapper using the default clean threshold of 90%.
pub fn build_records_default(sessions: &[SessionBars]) -> RecordsReport {
    build_records(sessions, DEFAULT_CLEAN_ACCURACY)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_summary(session_id: &str, started_at: &str) -> SessionSummary {
        make_summary_mode(session_id, "drill", started_at)
    }

    fn make_summary_mode(session_id: &str, mode: &str, started_at: &str) -> SessionSummary {
        SessionSummary {
            session_id: session_id.to_string(),
            mode: mode.to_string(),
            profile: "roland_default".to_string(),
            started_at: started_at.to_string(),
            ended_at: started_at.to_string(),
            duration_s: 120.0,
            total_hits: 64,
            bpm_start: Some(100.0),
            bpm_peak: Some(120.0),
            mean_jitter_ms: Some(8.0),
            ghost_ratio: Some(0.1),
            hand_balance: Some(0.95),
            fatigue_onset_s: None,
            notes: String::new(),
            chart_id: None,
            next_step: String::new(),
            audio_path: None,
        }
    }

    fn make_bar(
        bar_index: i32,
        pattern_name: &str,
        bpm: f64,
        accuracy: f64,
    ) -> DrillBarResult {
        let matched = if accuracy >= 90.0 { 16 } else { 8 };
        DrillBarResult {
            bar_index,
            pattern_name: pattern_name.to_string(),
            bpm,
            level: 1,
            expected_count: 16,
            matched_count: matched,
            tight_count: 12,
            good_count: 4,
            miss_count: 0,
            extra_count: 0,
            accuracy_pct: accuracy,
            mean_offset_ms: 0.0,
            jitter_ms: 5.0,
            rmse_ms: 5.0,
            hand_balance_ratio: Some(0.5),
            left_offset_ms: Some(0.0),
            right_offset_ms: Some(0.0),
        }
    }

    fn make_bars(accuracies: &[f64], pattern_name: &str, bpm: f64) -> Vec<DrillBarResult> {
        accuracies
            .iter()
            .enumerate()
            .map(|(index, accuracy)| {
                make_bar(index as i32, pattern_name, bpm, *accuracy)
            })
            .collect()
    }

    fn histories(
        session_id: &str,
        accuracies: &[f64],
        pattern_name: &str,
        bpm: f64,
    ) -> SessionBars {
        (
            make_summary(session_id, "2026-01-01T10:00:00+00:00"),
            make_bars(accuracies, pattern_name, bpm),
        )
    }

    fn session_at(session_id: &str, started_at: &str) -> SessionBars {
        (make_summary(session_id, started_at), Vec::new())
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn clean_streak_longest_and_current() {
        let sessions = vec![
            histories("s1", &[95.0, 50.0, 95.0], "single_stroke", 100.0),
            histories("s2", &[95.0, 95.0], "single_stroke", 100.0),
            histories("s3", &[50.0, 50.0], "single_stroke", 100.0),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_clean_streak.bars, 3);
        assert_eq!(report.longest_clean_streak.session_id.as_deref(), Some("s2"));
        assert_eq!(report.current_clean_streak.bars, 0);
        assert_eq!(report.current_clean_streak.session_id, None);
        assert_eq!(report.current_clean_streak.started_at, None);
    }

    #[test]
    fn current_clean_streak_trailing_run() {
        let sessions = vec![
            histories("s1", &[95.0, 50.0], "single_stroke", 100.0),
            histories("s2", &[95.0, 95.0], "single_stroke", 100.0),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_clean_streak.bars, 2);
        assert_eq!(report.current_clean_streak.bars, 2);
        assert_eq!(report.current_clean_streak.session_id.as_deref(), Some("s2"));
    }

    #[test]
    fn clean_streak_empty_and_all_clean() {
        let empty = build_records(&[], 90.0);
        assert_eq!(empty.longest_clean_streak.bars, 0);
        assert_eq!(empty.current_clean_streak.bars, 0);

        let all_clean = build_records(
            &[histories("s1", &[95.0, 96.0, 97.0], "single_stroke", 100.0)],
            90.0,
        );
        assert_eq!(all_clean.longest_clean_streak.bars, 3);
        assert_eq!(all_clean.current_clean_streak.bars, 3);
        assert_eq!(all_clean.longest_clean_streak.session_id.as_deref(), Some("s1"));
        assert_eq!(all_clean.current_clean_streak.session_id.as_deref(), Some("s1"));
    }

    #[test]
    fn clean_streak_spanning_sessions_uses_bar_session() {
        let sessions = vec![
            histories("s1", &[95.0], "single_stroke", 100.0),
            histories("s2", &[50.0, 95.0, 95.0], "single_stroke", 100.0),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_clean_streak.bars, 2);
        assert_eq!(report.longest_clean_streak.session_id.as_deref(), Some("s2"));
        assert_eq!(report.longest_clean_streak.started_at.as_deref(), Some("2026-01-01T10:00:00+00:00"));
    }

    #[test]
    fn clean_accuracy_threshold_is_configurable() {
        let sessions = vec![histories("s1", &[94.0, 95.0], "single_stroke", 100.0)];
        let report = build_records(&sessions, 95.0);
        assert_eq!(report.longest_clean_streak.bars, 1);
        assert_eq!(report.highest_clean_bpm.as_ref().unwrap().value, 100.0);
    }

    #[test]
    fn best_session_accuracy_tie_breaks_later_session() {
        let sessions = vec![
            histories("earlier", &[90.0, 100.0], "single_stroke", 100.0),
            histories("later", &[95.0, 95.0], "single_stroke", 100.0),
        ];
        let report = build_records(&sessions, 90.0);
        let best = report.best_session_accuracy.unwrap();
        assert_close(best.value, 95.0);
        assert_eq!(best.session_id, "later");
        assert_eq!(best.label, "Best session accuracy");
        assert_eq!(best.unit, "%");
        assert_eq!(best.detail, "mean of 2 bars");
    }

    #[test]
    fn best_session_accuracy_ignores_sessions_without_bars() {
        let sessions = vec![
            histories("drill", &[80.0, 82.0], "single_stroke", 100.0),
            (
                make_summary_mode("monitor", "monitor", "2026-01-01T11:00:00+00:00"),
                Vec::new(),
            ),
        ];
        let report = build_records(&sessions, 90.0);
        let best = report.best_session_accuracy.unwrap();
        assert_eq!(best.session_id, "drill");
        assert_close(best.value, 81.0);
        assert_eq!(report.session_count, 2);
        assert_eq!(report.drill_session_count, 1);
    }

    #[test]
    fn highest_clean_bpm_tie_breaks_accuracy_then_session() {
        let mut first = make_bars(&[90.0], "single_stroke", 120.0);
        let second = make_bars(&[95.0], "single_stroke", 120.0);
        first.extend(second);
        let later = make_bars(&[95.0], "single_stroke", 120.0);
        let sessions = vec![
            (
                make_summary("s1", "2026-01-01T10:00:00+00:00"),
                first,
            ),
            (
                make_summary("s2", "2026-01-01T11:00:00+00:00"),
                later,
            ),
        ];
        let report = build_records(&sessions, 90.0);
        let best = report.highest_clean_bpm.unwrap();
        assert_close(best.value, 120.0);
        assert_eq!(best.session_id, "s2");
        assert!(best.detail.contains("95.0%"));
    }

    #[test]
    fn highest_clean_bpm_ignores_unclean_and_keeps_max() {
        let mut bars = make_bars(&[95.0], "single_stroke", 110.0);
        bars.extend(make_bars(&[89.0], "single_stroke", 200.0));
        let sessions = vec![(
            make_summary("s1", "2026-01-01T10:00:00+00:00"),
            bars,
        )];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.highest_clean_bpm.as_ref().unwrap().value, 110.0);
    }

    #[test]
    fn per_pattern_best_bpm_sorted_and_clean_only() {
        let mut bars = make_bars(&[95.0], "rock", 100.0);
        bars.extend(make_bars(&[92.0], "rock", 110.0));
        bars.extend(make_bars(&[95.0], "funk", 90.0));
        bars.extend(make_bars(&[99.0], "funk", 80.0));
        bars.extend(make_bars(&[50.0], "funk", 200.0));
        let sessions = vec![(
            make_summary("s1", "2026-01-01T10:00:00+00:00"),
            bars,
        )];
        let report = build_records(&sessions, 90.0);
        assert_eq!(
            report.per_pattern_best_bpm,
            vec![("funk".to_string(), 90.0), ("rock".to_string(), 110.0)]
        );
    }

    #[test]
    fn practice_day_streaks_consecutive_and_gap() {
        let sessions = vec![
            session_at("d1", "2026-01-01T10:00:00+00:00"),
            session_at("d2", "2026-01-02T23:00:00+00:00"),
            session_at("d3", "2026-01-03T01:00:00+00:00"),
            session_at("d4", "2026-01-05T12:00:00+00:00"),
            session_at("d5", "2026-01-06T12:00:00+00:00"),
        ];
        let report = build_records(&sessions, 90.0);
        let longest = &report.longest_practice_day_streak;
        assert_eq!(longest.days, 3);
        assert_eq!(longest.start_date.as_deref(), Some("2026-01-01"));
        assert_eq!(longest.end_date.as_deref(), Some("2026-01-03"));
        let current = &report.current_practice_day_streak;
        assert_eq!(current.days, 2);
        assert_eq!(current.start_date.as_deref(), Some("2026-01-05"));
        assert_eq!(current.end_date.as_deref(), Some("2026-01-06"));
    }

    #[test]
    fn practice_day_streak_same_day_and_z_suffix() {
        let sessions = vec![
            session_at("a", "2026-02-01T08:00:00Z"),
            session_at("b", "2026-02-01T20:00:00Z"),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 1);
        assert_eq!(report.current_practice_day_streak.days, 1);
        assert_eq!(
            report.current_practice_day_streak.start_date.as_deref(),
            Some("2026-02-01")
        );
    }

    #[test]
    fn practice_day_streak_uses_utc_for_aware_timestamps() {
        let sessions = vec![
            session_at("a", "2026-01-02T10:00:00+00:00"),
            session_at("b", "2026-01-02T23:30:00-05:00"),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 2);
        assert_eq!(
            report.longest_practice_day_streak.end_date.as_deref(),
            Some("2026-01-03")
        );
    }

    #[test]
    fn practice_day_streak_skips_unparseable_timestamps() {
        let sessions = vec![
            session_at("a", "2026-03-01T10:00:00+00:00"),
            session_at("broken", "not-a-date"),
            session_at("b", "2026-03-02T10:00:00+00:00"),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 2);
        assert_eq!(report.current_practice_day_streak.days, 2);
        assert_eq!(report.session_count, 3);
    }

    #[test]
    fn practice_day_streak_empty() {
        let report = build_records(&[], 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 0);
        assert_eq!(report.longest_practice_day_streak.start_date, None);
        assert_eq!(report.current_practice_day_streak.days, 0);
        assert_eq!(report.current_practice_day_streak.end_date, None);
    }

    #[test]
    fn practice_day_streak_tie_keeps_earliest_run() {
        let sessions = vec![
            session_at("a1", "2026-01-01T10:00:00+00:00"),
            session_at("a2", "2026-01-02T10:00:00+00:00"),
            session_at("b1", "2026-01-05T10:00:00+00:00"),
            session_at("b2", "2026-01-06T10:00:00+00:00"),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 2);
        assert_eq!(
            report.longest_practice_day_streak.start_date.as_deref(),
            Some("2026-01-01")
        );
        assert_eq!(
            report.longest_practice_day_streak.end_date.as_deref(),
            Some("2026-01-02")
        );
        assert_eq!(
            report.current_practice_day_streak.start_date.as_deref(),
            Some("2026-01-05")
        );
    }

    #[test]
    fn naive_and_whitespace_timestamps_parse() {
        let sessions = vec![
            session_at("naive", "  2026-04-10 23:59:59  "),
            session_at("date-only", "2026-04-11"),
            session_at("bad-empty", "   "),
            session_at("bad-day", "2026-02-30T10:00:00Z"),
        ];
        let report = build_records(&sessions, 90.0);
        assert_eq!(report.longest_practice_day_streak.days, 2);
        assert_eq!(
            report.longest_practice_day_streak.start_date.as_deref(),
            Some("2026-04-10")
        );
        assert_eq!(
            report.longest_practice_day_streak.end_date.as_deref(),
            Some("2026-04-11")
        );
        assert_eq!(report.session_count, 4);
    }

    #[test]
    fn malformed_timestamps_are_skipped() {
        for bad in [
            "",
            "not-a-date",
            "2026-13-01T10:00:00Z",
            "2026-01-01T25:00:00Z",
            "2026-01-01T10:00:00+99:00",
            "2026-01-01T",
            "2026/01/01",
        ] {
            assert!(session_date(bad).is_none(), "expected {bad:?} to fail");
        }
    }

    #[test]
    fn timezone_offset_crosses_year_boundary() {
        let date = session_date("2025-12-31T23:30:00-02:00").unwrap();
        assert_eq!(date.to_iso(), "2026-01-01");
        let date = session_date("2026-01-01T00:30:00+02:00").unwrap();
        assert_eq!(date.to_iso(), "2025-12-31");
        let date = session_date("2026-03-01T10:00:00").unwrap();
        assert_eq!(date.to_iso(), "2026-03-01");
    }

    #[test]
    fn default_wrapper_matches_explicit_threshold() {
        let sessions = vec![
            histories("s1", &[95.0, 89.0], "single_stroke", 100.0),
            histories("s2", &[95.0, 95.0], "single_stroke", 100.0),
        ];
        assert_eq!(
            build_records_default(&sessions),
            build_records(&sessions, 90.0)
        );
    }
}
