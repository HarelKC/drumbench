//! Formatting, path and display-label helpers.

use crate::theme;
use drum_bench_core::analysis::report::DrillReport;
use drum_bench_core::models::DrillBarResult;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Current UTC timestamp in the canonical ISO-8601 format used by storage.
pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::AutoSi, false)
}

/// UTC timestamp `seconds` in the past, used for monitor summary windows.
pub fn iso_seconds_ago(seconds: f64) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as i64;
    let when = chrono::Utc::now() - chrono::Duration::milliseconds(millis);
    when.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, false)
}

/// Parse an optional page-number text field.
pub fn parse_optional_page(text: &str) -> Result<Option<i32>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.parse::<i32>() {
        Ok(value) if value >= 0 => Ok(Some(value)),
        Ok(_) => Err("Page must be zero or a positive whole number.".to_string()),
        Err(_) => Err("Page must be a whole number (or leave it empty).".to_string()),
    }
}

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Generate a unique 32-hex session identifier, matching the core engine shape.
pub fn new_session_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let nanos = now.as_nanos() as u64;
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed =
        nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((std::process::id() as u64) << 32) ^ seq;
    let first = mix64(seed);
    let second = mix64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    format!("{first:016x}{second:016x}")
}

/// `DRUM_BENCH_DATA_DIR` or `~/.local/share/drum-bench/sessions.db`.
pub fn env_db_path() -> PathBuf {
    if let Ok(dir) = std::env::var("DRUM_BENCH_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("sessions.db");
        }
    }
    home_dir()
        .map(|home| home.join(".local/share/drum-bench/sessions.db"))
        .unwrap_or_else(|| PathBuf::from("drum-bench-data/sessions.db"))
}

/// `DRUM_BENCH_CONFIG_DIR/gui_settings.json` or `~/.config/drum-bench/gui_settings.json`.
pub fn env_config_path() -> PathBuf {
    if let Ok(dir) = std::env::var("DRUM_BENCH_CONFIG_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("gui_settings.json");
        }
    }
    home_dir()
        .map(|home| home.join(".config/drum-bench/gui_settings.json"))
        .unwrap_or_else(|| PathBuf::from("drum-bench-config/gui_settings.json"))
}

/// Default directory for Library exports.
///
/// Uses `DRUM_BENCH_EXPORT_DIR` when set, otherwise
/// `~/.local/share/drum-bench/exports` (or a local fallback folder).
pub fn env_exports_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("DRUM_BENCH_EXPORT_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    home_dir()
        .map(|home| home.join(".local/share/drum-bench/exports"))
        .unwrap_or_else(|| PathBuf::from("drum-bench-exports"))
}

/// Default directory for recorded USB audio WAV files.
///
/// Uses `DRUM_BENCH_DATA_DIR/recordings` when set, otherwise
/// `~/.local/share/drum-bench/recordings`.
pub fn env_recordings_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("DRUM_BENCH_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("recordings");
        }
    }
    home_dir()
        .map(|home| home.join(".local/share/drum-bench/recordings"))
        .unwrap_or_else(|| PathBuf::from("drum-bench-recordings"))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
}

/// Shorten a long path for the status bar while keeping both ends readable.
pub fn shorten_path(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(3) / 2;
    let head: String = chars.iter().take(keep).collect();
    let tail: String = chars.iter().skip(chars.len() - keep).collect();
    format!("{head}...{tail}")
}

/// Format an integer-valued BPM without `.0`, otherwise one decimal.
pub fn fmt_bpm(value: f64) -> String {
    if !value.is_finite() {
        return "-".to_string();
    }
    if (value - value.round()).abs() < 0.05 {
        format!("{value:.0}")
    } else {
        format!("{value:.1}")
    }
}

pub fn fmt_bpm_opt(value: Option<f64>) -> String {
    value.map(fmt_bpm).unwrap_or_else(|| "-".to_string())
}

/// Signed millisecond offset, e.g. `+8.2 ms` or `-4.0 ms`.
pub fn fmt_signed_ms(value: f64) -> String {
    if !value.is_finite() {
        return "-".to_string();
    }
    format!("{value:+.1} ms")
}

pub fn fmt_ms_opt(value: Option<f64>) -> String {
    value
        .map(|v| format!("{:.1} ms", v))
        .unwrap_or_else(|| "-".to_string())
}

pub fn fmt_pct(value: f64) -> String {
    if !value.is_finite() {
        return "-".to_string();
    }
    format!("{value:.1}%")
}

pub fn fmt_pct_opt(value: Option<f64>) -> String {
    value.map(fmt_pct).unwrap_or_else(|| "-".to_string())
}

/// Hand balance is left-hand average velocity divided by right-hand average.
pub fn fmt_hand_balance(value: Option<f64>) -> String {
    match value {
        Some(ratio) => format!("{ratio:.2} L/R"),
        None => "-".to_string(),
    }
}

pub fn fmt_duration(seconds: f64) -> String {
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

/// Elapsed clock for stage mode: `mm:ss` or `h:mm:ss`.
pub fn fmt_clock(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes:02}:{secs:02}")
    }
}

/// Format a canonical UTC timestamp for tables, e.g. `Dec 15, 14:02`.
pub fn fmt_timestamp(iso: &str) -> String {
    match chrono::DateTime::parse_from_rfc3339(iso) {
        Ok(parsed) => parsed
            .with_timezone(&chrono::Utc)
            .format("%b %d, %H:%M")
            .to_string(),
        Err(_) => {
            let trimmed = iso.trim();
            if trimmed.len() > 16 {
                trimmed[..16].replace('T', " ")
            } else {
                trimmed.to_string()
            }
        }
    }
}

pub fn fmt_date(iso: &str) -> String {
    match chrono::DateTime::parse_from_rfc3339(iso) {
        Ok(parsed) => parsed
            .with_timezone(&chrono::Utc)
            .format("%Y-%m-%d")
            .to_string(),
        Err(_) => iso.chars().take(10).collect(),
    }
}

/// Mean accuracy of a set of bars; `None` when empty.
pub fn mean_bar_accuracy(bars: &[DrillBarResult]) -> Option<f64> {
    if bars.is_empty() {
        return None;
    }
    Some(bars.iter().map(|bar| bar.accuracy_pct).sum::<f64>() / bars.len() as f64)
}

fn capitalize_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

/// Simple, concrete next-step sentence for a finished drill recap.
pub fn next_step_sentence(report: &DrillReport, bpm_after: f64) -> String {
    let tempo = if report.overall_accuracy_pct < 80.0
        || report.mean_offset_ms.map_or(false, |m| m.abs() > 15.0)
    {
        (bpm_after - 5.0).max(40.0)
    } else if report.overall_accuracy_pct >= 90.0 && report.recurring.is_empty() {
        (bpm_after + 5.0).min(240.0)
    } else {
        bpm_after
    };
    if report.bars.is_empty() || report.expected_count == 0 {
        return "Next: play a full cycle at a comfortable tempo, then nudge the BPM by 5 until every bar clears 90%.".to_string();
    }
    if let Some(error) = report.recurring.first() {
        let detail = error.detail.trim().trim_end_matches('.').to_string();
        return format!(
            "Next: {} — hold {} BPM and aim for centered, even strokes.",
            capitalize_first(&detail),
            fmt_bpm(tempo)
        );
    }
    if report.overall_accuracy_pct >= 90.0 {
        format!(
            "Next: clean run at {:.1}% — push to {} BPM or one level up while keeping bars above 90%.",
            report.overall_accuracy_pct,
            fmt_bpm(tempo)
        )
    } else if report.overall_accuracy_pct >= 75.0 {
        format!(
            "Next: {:.1}% is close — repeat at {} BPM until every bar clears 90%.",
            report.overall_accuracy_pct,
            fmt_bpm(tempo)
        )
    } else {
        format!(
            "Next: drop to {} BPM and focus on clean, even strokes before speeding up.",
            fmt_bpm(tempo)
        )
    }
}

// ---------------------------------------------------------------------------
// Drum vocabulary helpers
// ---------------------------------------------------------------------------

/// Readable pad name for legends and heatmap cards.
pub fn pad_label(group: &str, pad: &str) -> String {
    let lower = pad.to_lowercase();
    let mapped = match lower.as_str() {
        "kick" | "kick_head" => "Kick",
        "snare_head" | "snare" => "Snare (head)",
        "snare_xstick" | "cross_stick" | "snare_rim" => "Cross-stick",
        "hihat_closed" | "hh_closed" => "Hi-hat (closed)",
        "hihat_open" | "hh_open" => "Hi-hat (open)",
        "hihat_pedal" | "hh_pedal" => "Hi-hat (pedal)",
        "ride_bow" | "ride" => "Ride (bow)",
        "ride_bell" => "Ride (bell)",
        "ride_edge" => "Ride (edge)",
        "crash1_bow" | "crash" | "crash1" => "Crash 1",
        "crash2_bow" | "crash2" => "Crash 2",
        "tom1_head" | "tom1" | "high_tom" => "Tom 1 (high)",
        "tom2_head" | "tom2" | "mid_tom" => "Tom 2 (mid)",
        "tom3_head" | "tom3" | "floor_tom" => "Tom 3 (floor)",
        "tom4_head" | "tom4" => "Tom 4",
        _ => "",
    };
    if !mapped.is_empty() {
        return mapped.to_string();
    }
    // Unknown pad: humanise the identifier and add the group if it clarifies.
    let words: Vec<String> = pad
        .split(['_', '-', ' '])
        .filter(|part| !part.is_empty())
        .map(|part| capitalize_first(&part.to_lowercase()))
        .collect();
    let mut label = words.join(" ");
    if label.is_empty() {
        label = capitalize_first(group);
    }
    if !group.is_empty() && !group.eq_ignore_ascii_case(pad) {
        label = format!("{label} ({})", group.to_lowercase());
    }
    label
}

/// Short lane label used in pattern strips and chart previews.
pub fn short_lane_label(group: &str, pad: &str) -> String {
    let g = group.to_lowercase();
    let p = pad.to_lowercase();
    if p.contains("xstick") || p.contains("cross") {
        return "CS".to_string();
    }
    if g.contains("hihat") || p.contains("hihat") || g == "hh" {
        if p.contains("open") {
            return "OH".to_string();
        }
        if p.contains("pedal") {
            return "HF".to_string();
        }
        return "HH".to_string();
    }
    match g.as_str() {
        "kick" | "bd" => "BD".to_string(),
        "snare" | "sd" => "SD".to_string(),
        "ride" | "rd" => "RD".to_string(),
        "crash" | "crash1" | "cc" => "CC".to_string(),
        "crash2" => "C2".to_string(),
        "tom1" | "ht" => "HT".to_string(),
        "tom2" | "mt" => "MT".to_string(),
        "tom3" | "ft" => "FT".to_string(),
        "tom4" => "T4".to_string(),
        _ => {
            let upper: String = g
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .take(2)
                .collect();
            if upper.is_empty() {
                "??".to_string()
            } else {
                upper.to_uppercase()
            }
        }
    }
}

/// Whether the pad is played with a stick (so sticking letters are meaningful).
pub fn is_cymbal(group: &str, pad: &str) -> bool {
    let g = group.to_lowercase();
    let p = pad.to_lowercase();
    g.contains("hihat")
        || g.contains("cymbal")
        || g.contains("ride")
        || g.contains("crash")
        || p.contains("hihat")
        || p.contains("ride")
        || p.contains("crash")
}

/// Notehead style for the percussion legend: `x` for cymbals, `normal` otherwise.
pub fn notehead_for(group: &str, pad: &str) -> &'static str {
    if is_cymbal(group, pad) {
        "x"
    } else {
        "normal"
    }
}

/// Simplified staff position for the percussion legend.
pub fn staff_position_for(group: &str, pad: &str) -> &'static str {
    let g = group.to_lowercase();
    let p = pad.to_lowercase();
    if p.contains("xstick") || p.contains("cross") {
        return "Third space (x notehead)";
    }
    if g.contains("kick") || p.contains("kick") {
        return "Bottom space";
    }
    if g.contains("snare") || p.contains("snare") {
        return "Third space";
    }
    if g.contains("hihat") || p.contains("hihat") {
        return "Above top line";
    }
    if g.contains("ride") || p.contains("ride") {
        return "Top line";
    }
    if g.contains("crash") || p.contains("crash") {
        return "Above staff";
    }
    if g.contains("tom1") || g.contains("high") || p.contains("tom1") {
        return "Fourth line";
    }
    if g.contains("tom2") || g.contains("mid") || p.contains("tom2") {
        return "Fourth space";
    }
    if g.contains("tom3") || g.contains("floor") || g.contains("low") || p.contains("tom3") {
        return "Second space";
    }
    "Percussion line"
}

/// Group color used consistently across pattern strips and previews.
pub fn group_color(group: &str) -> eframe::egui::Color32 {
    match group.to_lowercase().as_str() {
        "snare" | "sd" => theme::AMBER,
        "kick" | "bd" => theme::TEAL,
        "hihat" | "hh" => theme::TEXT_SECONDARY,
        "ride" | "rd" | "crash" | "crash1" | "crash2" => theme::TEAL,
        "tom1" | "tom2" | "tom3" | "tom4" | "ht" | "mt" | "ft" => theme::GREEN,
        _ => theme::TEXT_SECONDARY,
    }
}

/// Format a mode string for display.
pub fn mode_label(mode: &str) -> String {
    capitalize_first(mode)
}

/// Chart display title helper.
pub fn chart_display_name(name: &str, id: &str) -> String {
    if name.trim().is_empty() {
        id.to_string()
    } else {
        name.to_string()
    }
}
