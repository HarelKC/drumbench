//! Parse and emit human-friendly ASCII drum tab.
//!
//! The accepted format is a small, forgiving text grid:
//!
//! ```text
//! # optional comment
//! NAME: Rock beat
//! M: 4/4
//! BPM: 100
//! SUB: 4
//! HH: x-x-x-x-x-x-x-x-
//! SD: ----o-------o---
//! BD: o-------o-------
//! ```
//!
//! Single-bar lanes may also use pipe walls, and multiple bars per line are
//! separated by `|`:
//!
//! ```text
//! HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
//! ```
//!
//! Each column is one subdivision; `-`/`.` is a rest, `X` an accent,
//! `x`/`o`/`O` a normal stroke and `g` a ghost stroke. ASCII tab has no
//! sticking syntax: hand instruments default to `"R"` and kick / hi-hat pedal
//! default to `"F"`. Sticking therefore does not survive an emit -> parse
//! round trip; canonical JSON (`chart export --format json`) is lossless.

use crate::charts::model::{beats_per_bar, Chart, ChartEvent};
use std::collections::BTreeMap;

/// Canonical label order used by the emitter.
const LABEL_ORDER: [&str; 11] = [
    "HH", "OH", "HF", "RD", "CC", "SD", "CS", "HT", "MT", "FT", "BD",
];

#[derive(Debug, Clone, Copy)]
struct LabelSpec {
    group: &'static str,
    pad: &'static str,
    midi_note: i32,
}

fn label_spec(label: &str) -> Option<LabelSpec> {
    let spec = match label {
        "HH" => LabelSpec {
            group: "hihat",
            pad: "hihat_closed",
            midi_note: 42,
        },
        "OH" => LabelSpec {
            group: "hihat",
            pad: "hihat_open",
            midi_note: 46,
        },
        "HF" => LabelSpec {
            group: "hihat",
            pad: "hihat_pedal",
            midi_note: 44,
        },
        "RD" => LabelSpec {
            group: "ride",
            pad: "ride_bow",
            midi_note: 51,
        },
        "CC" => LabelSpec {
            group: "crash1",
            pad: "crash1_bow",
            midi_note: 49,
        },
        "SD" => LabelSpec {
            group: "snare",
            pad: "snare_head",
            midi_note: 38,
        },
        "CS" => LabelSpec {
            group: "snare",
            pad: "snare_xstick",
            midi_note: 37,
        },
        "HT" => LabelSpec {
            group: "tom1",
            pad: "tom1_head",
            midi_note: 48,
        },
        "MT" => LabelSpec {
            group: "tom2",
            pad: "tom2_head",
            midi_note: 45,
        },
        "FT" => LabelSpec {
            group: "tom3",
            pad: "tom3_head",
            midi_note: 43,
        },
        "BD" => LabelSpec {
            group: "kick",
            pad: "kick",
            midi_note: 36,
        },
        _ => return None,
    };
    Some(spec)
}

fn alias_to_label(key: &str) -> Option<&'static str> {
    let label = match key {
        "HH" | "HIHAT" | "HI_HAT" | "HHC" | "HIHAT_CLOSED" | "CLOSED" => "HH",
        "OH" | "OPEN" | "OPENHAT" | "OPEN_HAT" | "HIHAT_OPEN" => "OH",
        "HF" | "PEDAL" | "HH_PEDAL" | "HIHAT_PEDAL" => "HF",
        "RD" | "RIDE" | "RIDE_BOW" => "RD",
        "CC" | "CRASH" | "CRASH1" | "CRASH_1" | "CRASH1_BOW" => "CC",
        "SD" | "SNARE" | "SNARE_HEAD" => "SD",
        "CS" | "CROSS" | "XSTICK" | "CROSS_STICK" | "SNARE_XSTICK" | "RIM" => "CS",
        "HT" | "TOM1" | "HIGH_TOM" | "HIGHTOM" => "HT",
        "MT" | "TOM2" | "MID_TOM" | "MIDTOM" => "MT",
        "FT" | "FLOOR" | "FLOOR_TOM" | "TOM3" | "LOW_TOM" => "FT",
        "BD" | "B" | "K" | "KICK" => "BD",
        _ => return None,
    };
    Some(label)
}

fn normalize_label(raw: &str) -> Option<&'static str> {
    // Collapse runs of whitespace and hyphens to a single underscore, matching
    // Python's `re.sub(r"[\s\-]+", "_", raw.strip().upper())`.
    let upper = raw.trim().to_uppercase();
    let mut key = String::with_capacity(upper.len());
    let mut previous_separator = false;
    for ch in upper.chars() {
        if ch.is_whitespace() || ch == '-' {
            if !previous_separator {
                key.push('_');
                previous_separator = true;
            }
        } else {
            key.push(ch);
            previous_separator = false;
        }
    }
    alias_to_label(&key)
}

/// Map a chart event target back to an ASCII lane label.
///
/// Exact standard pairs use the primary label; other pads map by group and pad
/// keywords so imported charts (e.g. MusicXML pad names) still export, though
/// the mapping is intentionally lossy (documented in the module docstring).
/// Unknown groups return an error.
pub fn label_for_target(target_group: &str, target_pad: &str) -> Result<String, String> {
    let group = target_group.trim().to_lowercase();
    let pad = target_pad.trim().to_lowercase();

    for label in LABEL_ORDER {
        if let Some(spec) = label_spec(label) {
            if spec.group == group && spec.pad == pad {
                return Ok(label.to_string());
            }
        }
    }

    if group == "hihat" {
        if pad.contains("open") {
            return Ok("OH".to_string());
        }
        if pad.contains("pedal") {
            return Ok("HF".to_string());
        }
        return Ok("HH".to_string());
    }
    if group == "snare" {
        if pad.contains("xstick") || pad.contains("rim") || pad.contains("cross") {
            return Ok("CS".to_string());
        }
        return Ok("SD".to_string());
    }
    if group == "ride" {
        return Ok("RD".to_string());
    }
    if group == "crash1" || group.starts_with("crash") {
        return Ok("CC".to_string());
    }
    if group == "tom1" {
        return Ok("HT".to_string());
    }
    if group == "tom2" {
        return Ok("MT".to_string());
    }
    if group == "tom3" {
        return Ok("FT".to_string());
    }
    if group == "kick" {
        return Ok("BD".to_string());
    }
    Err(format!(
        "cannot represent pad '{target_pad}' (group '{target_group}') in ASCII tab"
    ))
}

fn is_directive_key(key: &str) -> bool {
    matches!(
        key,
        "NAME"
            | "M"
            | "TIME"
            | "BPM"
            | "T"
            | "SUB"
            | "SUBDIV"
            | "BOOK"
            | "PAGE"
            | "NOTE"
            | "NOTES"
            | "TAGS"
    )
}

fn parse_time_signature(value: &str, lineno: usize) -> Result<(i32, i32), String> {
    let invalid = || {
        format!(
            "line {lineno}: invalid time signature '{value}'; expected e.g. '4/4'"
        )
    };
    let trimmed = value.trim();
    let (num_part, den_part) = trimmed.split_once('/').ok_or_else(invalid)?;
    let num_text = num_part.trim();
    let den_text = den_part.trim();
    if num_text.is_empty()
        || den_text.is_empty()
        || !num_text.chars().all(|ch| ch.is_ascii_digit())
        || !den_text.chars().all(|ch| ch.is_ascii_digit())
    {
        return Err(invalid());
    }
    let num = num_text.parse::<i32>().map_err(|_| invalid())?;
    let den = den_text.parse::<i32>().map_err(|_| invalid())?;
    Ok((num, den))
}

fn parse_bpm(value: &str, lineno: usize) -> Result<f64, String> {
    let bpm = value
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("line {lineno}: invalid BPM '{value}'"))?;
    if !bpm.is_finite() || bpm <= 0.0 {
        return Err(format!(
            "line {lineno}: BPM must be a positive number, got '{value}'"
        ));
    }
    Ok(bpm)
}

fn parse_subdivisions(value: &str, lineno: usize) -> Result<i32, String> {
    let subs = value
        .trim()
        .parse::<i32>()
        .map_err(|_| format!("line {lineno}: invalid subdivision count '{value}'"))?;
    if subs < 1 {
        return Err(format!(
            "line {lineno}: subdivisions must be >= 1, got {subs}"
        ));
    }
    Ok(subs)
}

fn parse_page(value: &str, lineno: usize) -> Result<i32, String> {
    let page = value
        .trim()
        .parse::<i32>()
        .map_err(|_| format!("line {lineno}: invalid page number '{value}'"))?;
    if page < 0 {
        return Err(format!("line {lineno}: page must be >= 0, got {page}"));
    }
    Ok(page)
}

fn parse_tags(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|tag| tag.trim())
        .filter(|tag| !tag.is_empty())
        .map(|tag| tag.to_string())
        .collect()
}

#[derive(Debug, Default)]
struct Directives {
    name: Option<String>,
    m: Option<(i32, i32)>,
    time: Option<(i32, i32)>,
    bpm: Option<f64>,
    tempo_alias: Option<f64>,
    sub: Option<i32>,
    subdiv: Option<i32>,
    book: Option<String>,
    page: Option<i32>,
    note: Option<String>,
    notes: Option<String>,
    tags: Option<Vec<String>>,
}

#[derive(Debug)]
struct GridLine {
    lineno: usize,
    label: &'static str,
    tokens: Vec<String>,
}

/// Options for [`parse_ascii_chart_with_options`].
///
/// Explicit option values override header directives when they are non-empty
/// (or non-`None` for `page` / `tempo_bpm`). `source` is always `"ascii"`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AsciiChartOptions {
    pub name: String,
    pub description: String,
    pub book: String,
    pub page: Option<i32>,
    pub notes: String,
    pub tags: Vec<String>,
    pub tempo_bpm: Option<f64>,
    pub source_path: Option<String>,
}

fn compute_columns(
    time_sig_num: i32,
    time_sig_den: i32,
    subdivisions: i32,
) -> Result<usize, f64> {
    let columns_float = beats_per_bar(time_sig_num, time_sig_den) * subdivisions as f64;
    if !columns_float.is_finite() {
        return Err(columns_float);
    }
    let rounded = columns_float.round_ties_even();
    if (columns_float - rounded).abs() > 1e-6
        || rounded < 1.0
        || rounded > i32::MAX as f64
    {
        return Err(columns_float);
    }
    Ok(rounded as usize)
}

/// Format a number the way Python's `:g` does for typical tempo values.
fn format_general(value: f64) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent).max(0) as usize;
        let formatted = format!("{value:.decimals$}");
        if formatted.contains('.') {
            formatted
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            formatted
        }
    } else {
        let scientific = format!("{value:.5e}");
        let (mantissa, exp_text) = scientific
            .split_once('e')
            .unwrap_or((scientific.as_str(), "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            mantissa.to_string()
        };
        let exp = exp_text.parse::<i32>().unwrap_or(0);
        format!(
            "{mantissa}e{}{:02}",
            if exp >= 0 { "+" } else { "-" },
            exp.abs()
        )
    }
}

/// Format a tempo without a trailing `.0` for integral values.
fn format_number(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        return format!("{value:.0}");
    }
    format_general(value)
}

/// Parse an ASCII drum tab into a validated [`Chart`].
pub fn parse_ascii_chart(text: &str) -> Result<Chart, String> {
    parse_ascii_chart_with_options(text, &AsciiChartOptions::default())
}

/// Parse an ASCII drum tab into a validated [`Chart`], applying *options* as
/// explicit metadata overrides.
pub fn parse_ascii_chart_with_options(
    text: &str,
    options: &AsciiChartOptions,
) -> Result<Chart, String> {
    let mut directives = Directives::default();
    let mut grid_lines: Vec<GridLine> = Vec::new();

    for (index, raw_line) in text.lines().enumerate() {
        let lineno = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some((label_part, remainder)) = line.split_once('|') {
            let raw_label = label_part.trim();
            let label = normalize_label(raw_label).ok_or_else(|| {
                format!("line {lineno}: unknown drum label '{raw_label}'")
            })?;
            // Split on pipes; outer walls leave empty leading/trailing tokens
            // which are simply dropped. Interior empty tokens become rests.
            let mut tokens: Vec<String> = remainder
                .split('|')
                .map(|part| part.trim().to_string())
                .collect();
            while tokens.last().map(|token| token.is_empty()).unwrap_or(false) {
                tokens.pop();
            }
            if tokens.is_empty() {
                return Err(format!(
                    "line {lineno}: grid line for {label} has no bars"
                ));
            }
            grid_lines.push(GridLine {
                lineno,
                label,
                tokens,
            });
            continue;
        }

        if let Some((key_part, value)) = line.split_once(':') {
            let key = key_part.trim().to_uppercase();
            if is_directive_key(&key) {
                match key.as_str() {
                    "NAME" => directives.name = Some(value.trim().to_string()),
                    "M" => directives.m = Some(parse_time_signature(value, lineno)?),
                    "TIME" => directives.time = Some(parse_time_signature(value, lineno)?),
                    "BPM" => directives.bpm = Some(parse_bpm(value, lineno)?),
                    "T" => directives.tempo_alias = Some(parse_bpm(value, lineno)?),
                    "SUB" => directives.sub = Some(parse_subdivisions(value, lineno)?),
                    "SUBDIV" => directives.subdiv = Some(parse_subdivisions(value, lineno)?),
                    "BOOK" => directives.book = Some(value.trim().to_string()),
                    "PAGE" => directives.page = Some(parse_page(value, lineno)?),
                    "NOTE" => directives.note = Some(value.trim().to_string()),
                    "NOTES" => directives.notes = Some(value.trim().to_string()),
                    "TAGS" => directives.tags = Some(parse_tags(value)),
                    _ => unreachable!("directive key check covers all cases"),
                }
                continue;
            }
            let raw_label = key_part.trim();
            let label = normalize_label(raw_label).ok_or_else(|| {
                format!("line {lineno}: unknown drum label '{raw_label}'")
            })?;
            grid_lines.push(GridLine {
                lineno,
                label,
                tokens: vec![value.trim().to_string()],
            });
            continue;
        }

        return Err(format!(
            "line {lineno}: expected a directive ('NAME: ...') or a grid line \
             ('HH|x-x-|'), got '{line}'"
        ));
    }

    if grid_lines.is_empty() {
        return Err("ASCII chart has no grid lines".to_string());
    }

    let (time_sig_num, time_sig_den) = directives
        .m
        .or(directives.time)
        .unwrap_or((4, 4));
    let subdivisions = directives.sub.or(directives.subdiv).unwrap_or(4);
    let columns = compute_columns(time_sig_num, time_sig_den, subdivisions).map_err(|columns_float| {
        format!(
            "time signature {time_sig_num}/{time_sig_den} with SUB {subdivisions} \
             does not produce an integer number of columns ({})",
            format_general(columns_float)
        )
    })?;

    let bar_count = grid_lines[0].tokens.len();
    for grid_line in &grid_lines {
        if grid_line.tokens.len() != bar_count {
            return Err(format!(
                "line {}: {} has {} bar(s), expected {bar_count}",
                grid_line.lineno,
                grid_line.label,
                grid_line.tokens.len()
            ));
        }
    }

    let mut events: Vec<ChartEvent> = Vec::new();
    for grid_line in &grid_lines {
        let label = grid_line.label;
        let spec = label_spec(label).expect("grid labels come from the alias table");
        let foot = label == "BD" || label == "HF";
        for (bar_index, token) in grid_line.tokens.iter().enumerate() {
            let mut cells: String = token.chars().filter(|ch| !ch.is_whitespace()).collect();
            if cells.is_empty() {
                // An empty bar token (e.g. "HH||x-|") means all rests.
                cells = "-".repeat(columns);
            }
            let cell_count = cells.chars().count();
            if cell_count != columns {
                return Err(format!(
                    "line {}: {label} bar {} has {cell_count} column(s), expected {columns}",
                    grid_line.lineno,
                    bar_index + 1
                ));
            }
            for (column, ch) in cells.chars().enumerate() {
                let mut accent = false;
                let mut ghost = false;
                match ch {
                    '-' | '.' => continue,
                    'X' => accent = true,
                    'x' | 'o' | 'O' => {}
                    'g' => ghost = true,
                    _ => {
                        return Err(format!(
                            "line {}: invalid cell '{ch}' in {label} bar {} column {}",
                            grid_line.lineno,
                            bar_index + 1,
                            column + 1
                        ));
                    }
                }
                events.push(ChartEvent {
                    bar: bar_index as i32,
                    beat_offset: column as f64 / subdivisions as f64,
                    target_group: spec.group.to_string(),
                    target_pad: spec.pad.to_string(),
                    sticking: if foot { "F" } else { "R" }.to_string(),
                    accent,
                    ghost,
                    midi_note: spec.midi_note,
                    velocity: None,
                    duration_beats: 1.0 / subdivisions as f64,
                });
            }
        }
    }

    let resolved_name = if !options.name.is_empty() && !options.name.trim().is_empty() {
        options.name.trim().to_string()
    } else {
        let directive_name = directives.name.unwrap_or_default();
        let trimmed = directive_name.trim();
        if trimmed.is_empty() {
            "untitled".to_string()
        } else {
            trimmed.to_string()
        }
    };
    let resolved_book = if !options.book.is_empty() {
        options.book.clone()
    } else {
        directives.book.unwrap_or_default()
    };
    let resolved_page = options.page.or(directives.page);
    let resolved_notes = if !options.notes.is_empty() {
        options.notes.clone()
    } else {
        directives
            .notes
            .or(directives.note)
            .unwrap_or_default()
    };
    let resolved_tags = if !options.tags.is_empty() {
        options.tags.clone()
    } else {
        directives.tags.unwrap_or_default()
    };
    let resolved_tempo = match options.tempo_bpm {
        Some(value) => Some(value as f64),
        None => directives.bpm.or(directives.tempo_alias),
    };

    let chart = Chart {
        name: resolved_name,
        description: options.description.clone(),
        time_sig_num,
        time_sig_den,
        bars: bar_count as i32,
        subdivisions_per_beat: subdivisions,
        events,
        tempo_bpm: resolved_tempo,
        book: resolved_book,
        page: resolved_page,
        source: "ascii".to_string(),
        source_path: options.source_path.clone(),
        tags: resolved_tags,
        notes: resolved_notes,
        id: String::new(),
    };
    chart.validate()?;
    Ok(chart)
}

/// Serialize *chart* to ASCII drum tab.
///
/// Emits a header (name, meter, optional tempo/book/page/tags, and notes as
/// `#` comments) followed by one pipe-separated grid line per drum lane used
/// by the chart, in a stable canonical order. Pads not in the standard label
/// map fall back to their instrument group when possible; truly unknown
/// groups return an error.
pub fn emit_ascii_chart(chart: &Chart) -> Result<String, String> {
    chart.validate()?;
    let columns = compute_columns(
        chart.time_sig_num,
        chart.time_sig_den,
        chart.subdivisions_per_beat,
    )
    .map_err(|columns_float| {
        format!(
            "cannot emit ASCII tab: {}/{} with SUB {} does not produce an integer \
             column count ({})",
            chart.time_sig_num,
            chart.time_sig_den,
            chart.subdivisions_per_beat,
            format_general(columns_float)
        )
    })?;
    let columns_i32 = columns as i32;

    // Map every event to its lane + (bar, column) cell.
    let mut lanes: BTreeMap<String, Vec<Vec<char>>> = BTreeMap::new();
    let bars = chart.bars as usize;
    for event in &chart.events {
        let label = label_for_target(&event.target_group, &event.target_pad)?;
        let column = (event.beat_offset * chart.subdivisions_per_beat as f64).round_ties_even() as i32;
        if column < 0 || column >= columns_i32 {
            return Err(format!(
                "cannot emit ASCII tab: event beat_offset {:?} maps to column {column}, \
                 outside 0..{}",
                event.beat_offset,
                columns_i32 - 1
            ));
        }
        let bar_index = event.bar as usize;
        let bar_cells = lanes
            .entry(label)
            .or_insert_with(|| vec![vec!['-'; columns]; bars]);
        let column_index = column as usize;
        let current = bar_cells[bar_index][column_index];
        let token = if event.accent {
            'X'
        } else if event.ghost {
            'g'
        } else {
            'o'
        };
        // Priority when several events share a cell: accent > ghost > normal.
        if token == 'X' {
            bar_cells[bar_index][column_index] = 'X';
        } else if current != 'X' {
            if token == 'g' && current != 'g' {
                bar_cells[bar_index][column_index] = 'g';
            } else if current == '-' || current == '.' {
                bar_cells[bar_index][column_index] = token;
            } else if current == 'g' && token == 'o' {
                // A ghost stroke wins over a normal stroke in the same cell.
            }
        }
    }

    if lanes.is_empty() {
        // Preserve bar count for an event-less chart via one silent lane.
        lanes.insert("HH".to_string(), vec![vec!['-'; columns]; bars]);
    }

    let mut lines: Vec<String> = vec![
        format!("NAME: {}", chart.name),
        format!("M: {}/{}", chart.time_sig_num, chart.time_sig_den),
    ];
    if let Some(tempo_bpm) = chart.tempo_bpm {
        lines.push(format!("BPM: {}", format_number(tempo_bpm)));
    }
    lines.push(format!("SUB: {}", chart.subdivisions_per_beat));
    if !chart.book.is_empty() {
        lines.push(format!("BOOK: {}", chart.book));
    }
    if let Some(page) = chart.page {
        lines.push(format!("PAGE: {page}"));
    }
    if !chart.tags.is_empty() {
        lines.push(format!("TAGS: {}", chart.tags.join(", ")));
    }
    if !chart.notes.is_empty() {
        for note_line in chart.notes.lines() {
            if note_line.is_empty() {
                lines.push("#".to_string());
            } else {
                lines.push(format!("# {note_line}"));
            }
        }
    }
    lines.push(String::new());

    let mut ordered: Vec<String> = LABEL_ORDER
        .iter()
        .filter(|label| lanes.contains_key(**label))
        .map(|label| (*label).to_string())
        .collect();
    let mut remaining: Vec<String> = lanes
        .keys()
        .filter(|label| !LABEL_ORDER.contains(&label.as_str()))
        .cloned()
        .collect();
    remaining.sort();
    ordered.extend(remaining);

    for label in ordered {
        let bar_strings: Vec<String> = lanes[&label]
            .iter()
            .map(|cells| cells.iter().collect::<String>())
            .collect();
        lines.push(format!("{label}|{}|", bar_strings.join("|")));
    }

    Ok(format!("{}\n", lines.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK_TAB: &str = "# optional comment
NAME: Rock beat
M: 4/4
BPM: 100
SUB: 4
BOOK: Syncopation
PAGE: 12
NOTES: practice slowly
TAGS: rock, basic,
HH: x-x-x-x-x-x-x-x-
SD: ----o-------o---
BD: o-------o-------
";

    const TWO_BAR_TAB: &str = "NAME: Two Bar Groove
M: 4/4
SUB: 4
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
BD|o-------o-------|o-------o-------|
";

    fn event(
        bar: i32,
        beat_offset: f64,
        target_group: &str,
        target_pad: &str,
    ) -> ChartEvent {
        ChartEvent {
            bar,
            beat_offset,
            target_group: target_group.to_string(),
            target_pad: target_pad.to_string(),
            sticking: "R".to_string(),
            accent: false,
            ghost: false,
            midi_note: 38,
            velocity: None,
            duration_beats: 0.25,
        }
    }

    fn base_chart(name: &str, bars: i32, events: Vec<ChartEvent>) -> Chart {
        Chart {
            name: name.to_string(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars,
            subdivisions_per_beat: 4,
            events,
            tempo_bpm: None,
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: String::new(),
        }
    }

    #[test]
    fn parse_ascii_rock_beat() {
        let chart = parse_ascii_chart(ROCK_TAB).unwrap();
        assert_eq!(chart.name, "Rock beat");
        assert_eq!(chart.source, "ascii");
        assert_eq!(chart.tempo_bpm, Some(100.0));
        assert_eq!(chart.book, "Syncopation");
        assert_eq!(chart.page, Some(12));
        assert_eq!(chart.notes, "practice slowly");
        assert_eq!(chart.tags, vec!["rock", "basic"]);
        assert_eq!(
            (
                chart.time_sig_num,
                chart.time_sig_den,
                chart.bars,
                chart.subdivisions_per_beat
            ),
            (4, 4, 1, 4)
        );
        assert_eq!(chart.events.len(), 12);
        let hh: Vec<_> = chart
            .events
            .iter()
            .filter(|event| event.target_group == "hihat")
            .collect();
        assert_eq!(hh.len(), 8);
        assert!(hh.iter().all(|event| event.sticking == "R"));
        assert!(hh.iter().all(|event| event.target_pad == "hihat_closed"));
        assert!(hh.iter().all(|event| event.midi_note == 42));
        let offsets: Vec<f64> = hh.iter().map(|event| event.beat_offset).collect();
        assert_eq!(
            offsets,
            (0..8).map(|index| 0.5 * index as f64).collect::<Vec<_>>()
        );
        assert!(hh
            .iter()
            .all(|event| event.velocity.is_none() && event.duration_beats == 0.25));
        let kick: Vec<_> = chart
            .events
            .iter()
            .filter(|event| event.target_group == "kick")
            .collect();
        assert!(kick.iter().all(|event| event.sticking == "F"));
        assert!(kick.iter().all(|event| event.midi_note == 36));
        assert!(chart
            .events
            .iter()
            .all(|event| !event.accent && !event.ghost));
    }

    #[test]
    fn parse_ascii_pipe_multi_bar() {
        let chart = parse_ascii_chart(TWO_BAR_TAB).unwrap();
        assert_eq!(chart.name, "Two Bar Groove");
        assert_eq!(chart.bars, 2);
        assert_eq!(chart.events.len(), 24);
        let bars: std::collections::BTreeSet<i32> =
            chart.events.iter().map(|event| event.bar).collect();
        assert_eq!(bars, [0, 1].into_iter().collect());
        let snare: Vec<_> = chart
            .events
            .iter()
            .filter(|event| event.target_group == "snare")
            .collect();
        let snare_bars: Vec<i32> = snare.iter().map(|event| event.bar).collect();
        assert_eq!(snare_bars, vec![0, 0, 1, 1]);
        assert_eq!(snare[0].beat_offset, 1.0);
    }

    #[test]
    fn parse_ascii_single_bar_colon_and_spaces() {
        let text = "
    name : Spaces Chart
    m: 4/4
    sub: 4
    hh : x - x - x - x - x - x - x - x -
    sd : ---- o--- ---- o---
    ";
        let chart = parse_ascii_chart(text).unwrap();
        assert_eq!(chart.name, "Spaces Chart");
        assert_eq!(chart.events.len(), 10);
        assert_eq!(chart.source, "ascii");
    }

    #[test]
    fn parse_ascii_accents_ghosts_and_normal_variants() {
        let chart = parse_ascii_chart("M: 4/4\nSUB: 4\nSD: X-g-O--.--------\n").unwrap();
        assert_eq!(chart.events.len(), 3);
        let by_col: std::collections::BTreeMap<i32, &ChartEvent> = chart
            .events
            .iter()
            .map(|event| ((event.beat_offset * 4.0).round() as i32, event))
            .collect();
        assert_eq!(by_col.keys().copied().collect::<Vec<_>>(), vec![0, 2, 4]);
        assert!(by_col[&0].accent && !by_col[&0].ghost);
        assert!(by_col[&2].ghost && !by_col[&2].accent);
        assert!(!by_col[&4].accent && !by_col[&4].ghost);
    }

    #[test]
    fn parse_ascii_long_aliases_and_foot_sticking() {
        let text = "
    M: 4/4
    SUB: 4
    HIHAT: x---------------
    OPEN: -o--------------
    PEDAL: --x-------------
    CRASH: ---x------------
    RIDE: ----o-----------
    SNARE: -----o----------
    CROSS: ------o---------
    TOM1: -------o--------
    TOM2: --------o-------
    FLOOR: ---------o------
    KICK: ----------o-----
    B: ------------o---
    K: -------------o--
    ";
        let chart = parse_ascii_chart(text).unwrap();
        let by_pad: std::collections::BTreeMap<&str, &ChartEvent> = chart
            .events
            .iter()
            .map(|event| (event.target_pad.as_str(), event))
            .collect();
        let pads: std::collections::BTreeSet<&str> = by_pad.keys().copied().collect();
        assert_eq!(
            pads,
            [
                "hihat_closed",
                "hihat_open",
                "hihat_pedal",
                "crash1_bow",
                "ride_bow",
                "snare_head",
                "snare_xstick",
                "tom1_head",
                "tom2_head",
                "tom3_head",
                "kick",
            ]
            .into_iter()
            .collect()
        );
        assert_eq!(by_pad["hihat_pedal"].sticking, "F");
        assert_eq!(by_pad["hihat_pedal"].midi_note, 44);
        assert_eq!(by_pad["kick"].sticking, "F");
        assert_eq!(by_pad["snare_xstick"].midi_note, 37);
        assert_eq!(by_pad["crash1_bow"].target_group, "crash1");
        assert_eq!(by_pad["crash1_bow"].midi_note, 49);
        assert_eq!(by_pad["tom3_head"].midi_note, 43);
    }

    #[test]
    fn parse_ascii_alias_directives() {
        let chart = parse_ascii_chart(
            "NAME: Alias Directives\n\
             TIME: 3/4\n\
             SUBDIV: 2\n\
             T: 90.5\n\
             NOTE: single note directive\n\
             HH: x-x-x-\n",
        )
        .unwrap();
        assert_eq!(chart.name, "Alias Directives");
        assert_eq!((chart.time_sig_num, chart.time_sig_den), (3, 4));
        assert_eq!(chart.subdivisions_per_beat, 2);
        assert_eq!(chart.tempo_bpm, Some(90.5));
        assert_eq!(chart.notes, "single note directive");
        assert_eq!(chart.events.len(), 3);
        assert_eq!(chart.events[0].duration_beats, 0.5);

        let both = parse_ascii_chart(
            "M: 4/4\nTIME: 3/4\nSUB: 4\nSUBDIV: 2\nBPM: 100\nT: 80\nHH: x-x-x-x-x-x-x-x-\n",
        )
        .unwrap();
        assert_eq!((both.time_sig_num, both.time_sig_den), (4, 4));
        assert_eq!(both.subdivisions_per_beat, 4);
        assert_eq!(both.tempo_bpm, Some(100.0));
    }

    #[test]
    fn parse_ascii_explicit_overrides_and_source_path() {
        let options = AsciiChartOptions {
            name: "Override".to_string(),
            description: "explicit desc".to_string(),
            book: "Explicit Book".to_string(),
            page: Some(0),
            notes: "explicit notes".to_string(),
            tags: vec!["x".to_string(), "y".to_string()],
            tempo_bpm: Some(88.0),
            source_path: Some("/tmp/rock.txt".to_string()),
        };
        let chart = parse_ascii_chart_with_options(ROCK_TAB, &options).unwrap();
        assert_eq!(chart.name, "Override");
        assert_eq!(chart.description, "explicit desc");
        assert_eq!(chart.book, "Explicit Book");
        assert_eq!(chart.page, Some(0));
        assert_eq!(chart.notes, "explicit notes");
        assert_eq!(chart.tags, vec!["x", "y"]);
        assert_eq!(chart.tempo_bpm, Some(88.0));
        assert_eq!(chart.source_path.as_deref(), Some("/tmp/rock.txt"));
        assert_eq!(chart.source, "ascii");
    }

    #[test]
    fn parse_ascii_untitled_fallback() {
        let chart = parse_ascii_chart("SD: ----------------\n").unwrap();
        assert_eq!(chart.name, "untitled");
        assert!(chart.events.is_empty());
        assert_eq!(chart.bars, 1);
    }

    #[test]
    fn parse_ascii_empty_bar_token_expands_to_rests() {
        let chart = parse_ascii_chart("SUB: 1\nHH|x-x-|x-x-|\nSD||----|\n").unwrap();
        // SUB 1 in 4/4 => 4 columns per bar.
        assert_eq!(chart.bars, 2);
        assert_eq!(
            chart
                .events
                .iter()
                .filter(|event| event.target_group == "hihat")
                .count(),
            4
        );
        assert_eq!(
            chart
                .events
                .iter()
                .filter(|event| event.target_group == "snare")
                .count(),
            0
        );
    }

    #[test]
    fn parse_ascii_partial_metadata_args() {
        let chart = parse_ascii_chart_with_options(ROCK_TAB, &AsciiChartOptions::default()).unwrap();
        assert_eq!(chart.name, "Rock beat");
        assert_eq!(chart.book, "Syncopation");
        assert_eq!(chart.page, Some(12));
        assert_eq!(chart.notes, "practice slowly");
        assert_eq!(chart.tags, vec!["rock", "basic"]);
    }

    #[test]
    fn parse_ascii_empty_chart_errors() {
        for text in ["", "# only comments\n\n", "NAME: no grid\n"] {
            let error = parse_ascii_chart(text).unwrap_err();
            assert!(error.contains("no grid lines"), "{error}");
        }
    }

    #[test]
    fn parse_ascii_invalid_inputs() {
        let cases = [
            ("ZZ: ----------------\n", "unknown drum label"),
            ("HH|----q-----------|\n", "invalid cell"),
            ("just some text\n", "expected a directive"),
            ("M: fourfour\nHH: ----\n", "invalid time signature"),
            ("M: 4/4\nSUB: x\nHH: ----\n", "invalid subdivision"),
            (
                "M: 4/4\nSUB: 0\nHH: ----\n",
                "subdivisions must be >= 1",
            ),
            (
                "M: 4/4\nSUB: 4\nPAGE: -1\nHH: ----\n",
                "page must be >= 0",
            ),
            (
                "M: 4/4\nSUB: 4\nPAGE: nope\nHH: ----\n",
                "invalid page number",
            ),
            (
                "M: 4/4\nSUB: 4\nBPM: -5\nHH: ----\n",
                "BPM must be a positive",
            ),
            (
                "M: 4/4\nSUB: 4\nBPM: nan\nHH: ----\n",
                "BPM must be a positive",
            ),
            ("M: 4/4\nSUB: 4\nBPM: fast\nHH: ----\n", "invalid BPM"),
            (
                "M: 4/4\nSUB: 4\nHH: ----\nSD: ----\n",
                "expected 16",
            ),
            (
                "M: 4/4\nSUB: 1\nHH|----|----|\nSD|----|\n",
                "bar(s), expected 2",
            ),
            (
                "M: 5/8\nSUB: 3\nHH: -------\n",
                "integer number of columns",
            ),
            ("HH|||\n", "has no bars"),
        ];
        for (text, needle) in cases {
            let error = parse_ascii_chart(text).unwrap_err();
            assert!(
                error.contains(needle),
                "expected {needle:?} in error for {text:?}, got {error:?}"
            );
        }
    }

    #[test]
    fn parse_ascii_invalid_cell_reports_line_and_column() {
        let error = parse_ascii_chart("M: 4/4\nSUB: 4\nSD: --q-------------\n").unwrap_err();
        assert!(
            error.contains("line 3: invalid cell 'q'") && error.contains("column 3"),
            "{error}"
        );
    }

    #[test]
    fn emit_ascii_round_trip() {
        let chart = parse_ascii_chart(TWO_BAR_TAB).unwrap();
        let text = emit_ascii_chart(&chart).unwrap();
        assert!(text.contains("NAME: Two Bar Groove"));
        assert!(text.contains("M: 4/4"));
        assert!(text.contains("SUB: 4"));
        assert!(text.contains("\nHH|"));
        assert!(text.contains("\nSD|"));
        assert!(text.contains("\nBD|"));
        let reparsed = parse_ascii_chart(&text).unwrap();
        assert_eq!(reparsed.name, chart.name);
        assert_eq!(reparsed.bars, chart.bars);
        assert_eq!(
            (reparsed.time_sig_num, reparsed.time_sig_den),
            (chart.time_sig_num, chart.time_sig_den)
        );
        assert_eq!(
            reparsed.subdivisions_per_beat,
            chart.subdivisions_per_beat
        );
        assert_eq!(reparsed.events.len(), chart.events.len());

        let signature = |events: &[ChartEvent]| -> Vec<(i32, i64, String, String, i32, String, bool, bool)> {
            let mut result: Vec<_> = events
                .iter()
                .map(|event| {
                    (
                        event.bar,
                        (event.beat_offset * 1_000_000.0).round() as i64,
                        event.target_group.clone(),
                        event.target_pad.clone(),
                        event.midi_note,
                        event.sticking.clone(),
                        event.accent,
                        event.ghost,
                    )
                })
                .collect();
            result.sort();
            result
        };
        assert_eq!(signature(&reparsed.events), signature(&chart.events));
    }

    #[test]
    fn emit_ascii_header_and_metadata() {
        let chart = parse_ascii_chart(ROCK_TAB).unwrap();
        let text = emit_ascii_chart(&chart).unwrap();
        for expected in [
            "NAME: Rock beat",
            "M: 4/4",
            "BPM: 100",
            "SUB: 4",
            "BOOK: Syncopation",
            "PAGE: 12",
            "TAGS: rock, basic",
            "# practice slowly",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text:?}");
        }
        assert!(text.contains("\nHH|o-o-o-o-o-o-o-o-|\n"));
    }

    #[test]
    fn emit_ascii_multiline_notes() {
        let chart = Chart {
            notes: "line one\n\nline three".to_string(),
            ..base_chart("Notes", 1, vec![])
        };
        let text = emit_ascii_chart(&chart).unwrap();
        assert!(text.contains("# line one\n#\n# line three\n"));
    }

    #[test]
    fn emit_ascii_round_trip_accents_ghosts_and_priority() {
        let chart = base_chart(
            "Dynamics",
            1,
            vec![
                ChartEvent {
                    accent: true,
                    ..event(0, 0.0, "snare", "snare_head")
                },
                event(0, 0.0, "snare", "snare_head"),
                ChartEvent {
                    ghost: true,
                    ..event(0, 0.25, "snare", "snare_head")
                },
                event(0, 0.25, "snare", "snare_head"),
                event(0, 0.5, "snare", "snare_head"),
            ],
        );
        let text = emit_ascii_chart(&chart).unwrap();
        assert!(text.contains("SD|Xgo-------------|"), "{text}");
        let reparsed = parse_ascii_chart(&text).unwrap();
        let dynamics: Vec<_> = reparsed
            .events
            .iter()
            .map(|event| (event.beat_offset, event.accent, event.ghost))
            .collect();
        assert_eq!(
            dynamics,
            vec![
                (0.0, true, false),
                (0.25, false, true),
                (0.5, false, false),
            ]
        );
    }

    #[test]
    fn emit_ascii_fallback_pad_mapping() {
        let chart = base_chart(
            "Fallback",
            1,
            vec![
                event(0, 0.0, "hihat", "hihat_closed_bow"),
                event(0, 0.25, "hihat", "hihat_open_bow"),
                event(0, 0.5, "snare", "snare_rim"),
                event(0, 0.75, "ride", "ride_bell"),
                event(0, 1.0, "crash", "crash_edge"),
                event(0, 1.25, "tom1", "tom1_rim"),
                event(0, 1.5, "tom2", "tom2_rim"),
                event(0, 1.75, "tom3", "tom3_rim"),
                event(0, 2.0, "kick", "kick_alt"),
            ],
        );
        let text = emit_ascii_chart(&chart).unwrap();
        for prefix in ["HH|", "OH|", "CS|", "RD|", "CC|", "HT|", "MT|", "FT|", "BD|"] {
            assert!(text.contains(&format!("\n{prefix}")), "missing {prefix:?} in {text:?}");
        }
        let reparsed = parse_ascii_chart(&text).unwrap();
        let groups: std::collections::BTreeSet<&str> = reparsed
            .events
            .iter()
            .map(|event| event.target_group.as_str())
            .collect();
        assert_eq!(
            groups,
            [
                "hihat", "snare", "ride", "crash1", "tom1", "tom2", "tom3", "kick"
            ]
            .into_iter()
            .collect()
        );
    }

    #[test]
    fn emit_ascii_unknown_pad_errors() {
        let chart = base_chart("Cowbell", 1, vec![event(0, 0.0, "cowbell", "cowbell")]);
        let error = emit_ascii_chart(&chart).unwrap_err();
        assert!(error.contains("cannot represent pad"), "{error}");
    }

    #[test]
    fn emit_ascii_empty_chart_preserves_bars() {
        let chart = base_chart("Silent", 2, vec![]);
        let text = emit_ascii_chart(&chart).unwrap();
        assert!(text.contains("HH|----------------|----------------|"));
        let reparsed = parse_ascii_chart(&text).unwrap();
        assert_eq!(reparsed.bars, 2);
        assert!(reparsed.events.is_empty());
    }

    #[test]
    fn emit_ascii_invalid_geometry_errors() {
        let chart = Chart {
            name: "Odd".to_string(),
            time_sig_num: 5,
            time_sig_den: 8,
            subdivisions_per_beat: 3,
            ..base_chart("Odd", 1, vec![])
        };
        let error = emit_ascii_chart(&chart).unwrap_err();
        assert!(error.contains("integer column count"), "{error}");
    }

    #[test]
    fn label_for_target_exact_and_fallback_mapping() {
        let cases = [
            ("hihat", "hihat_closed", "HH"),
            ("hihat", "hihat_closed_bow", "HH"),
            ("hihat", "hihat_open_bow", "OH"),
            ("hihat", "hihat_pedal", "HF"),
            ("snare", "snare_head", "SD"),
            ("snare", "snare_rim", "CS"),
            ("snare", "snare_xstick", "CS"),
            ("ride", "ride_bell", "RD"),
            ("crash1", "crash1_bow", "CC"),
            ("crash2", "crash2_edge", "CC"),
            ("tom1", "tom1_rim", "HT"),
            ("tom2", "tom2_rim", "MT"),
            ("tom3", "tom3_rim", "FT"),
            ("kick", "kick_alt", "BD"),
            (" HiHat ", " HiHat_Closed ", "HH"),
        ];
        for (group, pad, expected) in cases {
            assert_eq!(label_for_target(group, pad).unwrap(), expected);
        }
        let error = label_for_target("cowbell", "cowbell").unwrap_err();
        assert!(error.contains("cannot represent pad"), "{error}");
    }

    #[test]
    fn normalize_label_whitespace_and_hyphens() {
        assert_eq!(normalize_label("hi hat"), Some("HH"));
        assert_eq!(normalize_label("Hi-Hat"), Some("HH"));
        assert_eq!(normalize_label("  snare   head "), Some("SD"));
        assert_eq!(normalize_label("cross-stick"), Some("CS"));
        assert_eq!(normalize_label("unknown"), None);
    }

    #[test]
    fn format_number_and_general_cases() {
        assert_eq!(format_number(100.0), "100");
        assert_eq!(format_number(120.0), "120");
        assert_eq!(format_number(92.5), "92.5");
        assert_eq!(format_number(0.5), "0.5");
        assert_eq!(format_number(1.0 / 3.0), "0.333333");
        assert_eq!(format_general(0.0), "0");
    }
}
