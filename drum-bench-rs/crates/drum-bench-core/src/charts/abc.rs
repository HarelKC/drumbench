//! ABC notation import and export for drum/percussion charts.
//!
//! The importer supports a practical percussion subset of ABC:
//!
//! * header fields `X:`, `T:`, `M:` (including `C`/`C|`), `L:`, `Q:`, `K:`,
//!   `V:` (voice headers are ignored; body lines are parsed sequentially and a
//!   warning is emitted when several voices are detected);
//! * `%%MIDI drummap <pitch> <midi-note>` directives (accidentals are stripped
//!   from the pitch token) plus a small default drum map;
//! * comments starting with `%` and inline fields such as `[M:3/4]` (skipped
//!   with a warning);
//! * notes `A-G`/`a-g` with octave marks (`'`/`,`), rests `z`/`x`, chords
//!   `[...]`, length multipliers (`2`, `/`, `/2`, `3/2` ...), simple tuplets
//!   (`(2`, `(3`, ...) and simple `|: ... :|` repeats;
//! * grace notes, ties, broken rhythms and unknown characters are ignored
//!   with warnings rather than aborting the import.

use crate::charts::compile::infer_subdivisions;
use crate::charts::model::{beats_per_bar, Chart, ChartEvent};
use crate::models::KitProfile;
use std::collections::{BTreeMap, BTreeSet};

const BARLINE_TOKENS: [&str; 7] = ["|]", "[|", "|:", ":|", "||", "::", "|"];
const SYMBOL_POOL: [&str; 28] = [
    "g", "g'", "g''", "G", "G'", "B", "f", "f'", "f''", "F", "A'", "A''", "c", "c'", "c''",
    "C", "d", "d'", "D", "e", "e'", "E", "a", "a'", "A", "b", "b'", "B'",
];

fn default_abc_drummap(pitch: &str) -> Option<i32> {
    match pitch {
        "g" => Some(42),
        "g'" => Some(46),
        "B" => Some(44),
        "f" => Some(51),
        "A'" => Some(49),
        "F" => Some(36),
        "c" => Some(38),
        "C" => Some(37),
        "e" => Some(48),
        "d" => Some(45),
        "D" => Some(43),
        _ => None,
    }
}

fn preferred_symbol(midi: i32) -> Option<&'static str> {
    match midi {
        42 => Some("g"),
        46 => Some("g'"),
        44 => Some("B"),
        51 => Some("f"),
        49 => Some("A'"),
        36 => Some("F"),
        38 => Some("c"),
        37 => Some("C"),
        48 => Some("e"),
        45 => Some("d"),
        43 => Some("D"),
        _ => None,
    }
}

fn tuplet_factor_for(count: usize) -> f64 {
    match count {
        2 => 3.0 / 2.0,
        3 => 2.0 / 3.0,
        4 => 3.0 / 4.0,
        5 => 4.0 / 5.0,
        6 => 2.0 / 6.0,
        7 => 4.0 / 7.0,
        8 => 3.0 / 8.0,
        9 => 8.0 / 9.0,
        _ => 2.0 / count as f64,
    }
}

fn round_digits(value: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (value * scale).round_ties_even() / scale
}

fn is_foot(group: &str, pad: &str) -> bool {
    group == "kick" || pad.to_lowercase().contains("pedal")
}

fn is_pitch_letter(ch: char) -> bool {
    matches!(ch, 'A'..='G' | 'a'..='g')
}

fn normalize_pitch(raw: &str) -> String {
    raw.trim().trim_start_matches(['^', '_', '=']).to_string()
}

fn parse_field_line(line: &str) -> Option<(char, &str)> {
    let mut chars = line.chars();
    let key = chars.next()?;
    if !key.is_ascii_alphabetic() {
        return None;
    }
    if chars.next()? != ':' {
        return None;
    }
    let value = chars.as_str().trim();
    Some((key.to_ascii_uppercase(), value))
}

fn parse_meter(value: &str, lineno: usize) -> Result<(i32, i32), String> {
    let text = value.trim();
    if text == "C" || text == "c" {
        return Ok((4, 4));
    }
    if text == "C|" || text == "c|" {
        return Ok((2, 2));
    }
    if let Some((num, den)) = parse_int_fraction(text) {
        if num < 1 || den < 1 {
            return Err(format!("line {lineno}: invalid ABC meter '{value}'"));
        }
        return Ok((num as i32, den as i32));
    }
    if text.eq_ignore_ascii_case("none") {
        return Ok((4, 4));
    }
    Err(format!("line {lineno}: invalid ABC meter '{value}'"))
}

fn parse_unit_length(value: &str, lineno: usize) -> Result<(i32, i32), String> {
    if let Some((num, den)) = parse_int_fraction(value.trim()) {
        if num < 1 || den < 1 {
            return Err(format!(
                "line {lineno}: invalid ABC unit note length '{value}'"
            ));
        }
        return Ok((num as i32, den as i32));
    }
    Err(format!(
        "line {lineno}: invalid ABC unit note length '{value}'"
    ))
}

fn parse_int_fraction(text: &str) -> Option<(i64, i64)> {
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    let start = index;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    if index == start {
        return None;
    }
    let numerator: i64 = chars[start..index]
        .iter()
        .collect::<String>()
        .parse()
        .ok()?;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    if index >= chars.len() || chars[index] != '/' {
        return None;
    }
    index += 1;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    let denominator_start = index;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    if index == denominator_start {
        return None;
    }
    let denominator: i64 = chars[denominator_start..index]
        .iter()
        .collect::<String>()
        .parse()
        .ok()?;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    if index != chars.len() {
        return None;
    }
    Some((numerator, denominator))
}

fn strip_quoted(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == '"' {
            if let Some(rel) = chars[index + 1..].iter().position(|&c| c == '"') {
                out.push(' ');
                index = index + 1 + rel + 1;
                continue;
            }
        }
        out.push(chars[index]);
        index += 1;
    }
    out
}

fn parse_number_at(chars: &[char], start: usize) -> Option<(f64, usize)> {
    if start >= chars.len() || !chars[start].is_ascii_digit() {
        return None;
    }
    let mut index = start;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    if index + 1 < chars.len() && chars[index] == '.' && chars[index + 1].is_ascii_digit() {
        index += 1;
        while index < chars.len() && chars[index].is_ascii_digit() {
            index += 1;
        }
    }
    let text: String = chars[start..index].iter().collect();
    let value: f64 = text.parse().ok()?;
    Some((value, index))
}

fn first_number(chars: &[char]) -> Option<f64> {
    let mut index = 0;
    while index < chars.len() {
        if let Some((value, _end)) = parse_number_at(chars, index) {
            return Some(value);
        }
        index += 1;
    }
    None
}

struct FractionTempoMatch {
    unit_num: i64,
    unit_den: i64,
    bpm: f64,
}

fn find_fraction_tempo(chars: &[char]) -> Option<FractionTempoMatch> {
    let mut index = 0;
    while index < chars.len() {
        if !chars[index].is_ascii_digit() {
            index += 1;
            continue;
        }
        let num_start = index;
        while index < chars.len() && chars[index].is_ascii_digit() {
            index += 1;
        }
        let num_end = index;
        let mut cursor = index;
        while cursor < chars.len() && chars[cursor].is_whitespace() {
            cursor += 1;
        }
        if cursor < chars.len() && chars[cursor] == '/' {
            cursor += 1;
            while cursor < chars.len() && chars[cursor].is_whitespace() {
                cursor += 1;
            }
            let den_start = cursor;
            while cursor < chars.len() && chars[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor > den_start {
                let den_end = cursor;
                let mut after_den = cursor;
                while after_den < chars.len() && chars[after_den].is_whitespace() {
                    after_den += 1;
                }
                if after_den < chars.len() && chars[after_den] == '=' {
                    after_den += 1;
                    while after_den < chars.len() && chars[after_den].is_whitespace() {
                        after_den += 1;
                    }
                    if let Some((bpm, _end)) = parse_number_at(chars, after_den) {
                        let unit_num: i64 = chars[num_start..num_end]
                            .iter()
                            .collect::<String>()
                            .parse()
                            .ok()?;
                        let unit_den: i64 = chars[den_start..den_end]
                            .iter()
                            .collect::<String>()
                            .parse()
                            .ok()?;
                        return Some(FractionTempoMatch {
                            unit_num,
                            unit_den,
                            bpm,
                        });
                    }
                }
            }
        }
        if index == num_start {
            index += 1;
        }
    }
    None
}

fn parse_tempo(value: &str, lineno: usize) -> Result<f64, String> {
    let stripped = strip_quoted(value);
    let text = stripped.trim();
    let chars: Vec<char> = text.chars().collect();
    let quarter_bpm = if let Some(found) = find_fraction_tempo(&chars) {
        if found.unit_num < 1 || found.unit_den < 1 {
            return Err(format!("line {lineno}: invalid ABC tempo '{value}'"));
        }
        found.bpm * (4.0 * found.unit_num as f64 / found.unit_den as f64)
    } else if let Some((_, rhs)) = text.split_once('=') {
        let rhs_chars: Vec<char> = rhs.trim().chars().collect();
        match first_number(&rhs_chars) {
            Some(number) => number,
            None => return Err(format!("line {lineno}: invalid ABC tempo '{value}'")),
        }
    } else {
        match first_number(&chars) {
            Some(number) => number,
            None => return Err(format!("line {lineno}: invalid ABC tempo '{value}'")),
        }
    };
    if !quarter_bpm.is_finite() || quarter_bpm <= 0.0 {
        return Err(format!(
            "line {lineno}: ABC tempo must be positive, got '{value}'"
        ));
    }
    Ok(quarter_bpm)
}

fn match_barline(chars: &[char], pos: usize) -> Option<(&'static str, usize)> {
    for token in BARLINE_TOKENS {
        let token_chars: Vec<char> = token.chars().collect();
        if pos + token_chars.len() <= chars.len()
            && chars[pos..pos + token_chars.len()] == token_chars[..]
        {
            return Some((token, token_chars.len()));
        }
    }
    None
}

fn read_length(chars: &[char], pos: usize) -> (f64, usize) {
    let mut index = pos;
    let num_start = index;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    let num_end = index;
    let slash_start = index;
    while index < chars.len() && chars[index] == '/' {
        index += 1;
    }
    let slash_count = index - slash_start;
    let den_start = index;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    let den_end = index;
    if num_end == num_start && slash_count == 0 && den_end == den_start {
        return (1.0, pos);
    }
    let numerator: f64 = if num_end > num_start {
        chars[num_start..num_end]
            .iter()
            .collect::<String>()
            .parse()
            .unwrap_or(0.0)
    } else {
        1.0
    };
    let multiplier = if slash_count > 0 {
        if den_end > den_start {
            let mut denominator: f64 = chars[den_start..den_end]
                .iter()
                .collect::<String>()
                .parse()
                .unwrap_or(0.0);
            if denominator == 0.0 {
                denominator = 1.0;
            }
            numerator / denominator
        } else {
            numerator / 2_f64.powi(slash_count.min(i32::MAX as usize) as i32)
        }
    } else {
        numerator
    };
    (multiplier, index)
}

fn parse_chord_pitches(inner: &[char]) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < inner.len() {
        let ch = inner[index];
        if ch.is_whitespace() || matches!(ch, '^' | '_' | '=' | '-' | '~') {
            index += 1;
            continue;
        }
        if is_pitch_letter(ch) {
            let start = index;
            let mut end = index + 1;
            while end < inner.len() && matches!(inner[end], '\'' | ',') {
                end += 1;
            }
            tokens.push(inner[start..end].iter().collect::<String>());
            index = end;
            while index < inner.len() && (inner[index].is_ascii_digit() || inner[index] == '/') {
                index += 1;
            }
            continue;
        }
        index += 1;
    }
    tokens
}

struct InlineFieldMatch {
    end: usize,
}

fn match_inline_field(chars: &[char], pos: usize) -> Option<InlineFieldMatch> {
    if pos + 2 >= chars.len() {
        return None;
    }
    if chars[pos] != '[' {
        return None;
    }
    if !chars[pos + 1].is_ascii_alphabetic() || chars[pos + 2] != ':' {
        return None;
    }
    let mut index = pos + 3;
    while index < chars.len() {
        if chars[index] == ']' {
            return Some(InlineFieldMatch { end: index + 1 });
        }
        index += 1;
    }
    None
}

struct TupletMatch {
    count: usize,
    in_time_of: Option<usize>,
    end: usize,
}

fn match_tuplet(chars: &[char], pos: usize) -> Option<TupletMatch> {
    if pos >= chars.len() || chars[pos] != '(' {
        return None;
    }
    let mut index = pos + 1;
    let count_start = index;
    while index < chars.len() && chars[index].is_ascii_digit() {
        index += 1;
    }
    if index == count_start {
        return None;
    }
    let count: usize = chars[count_start..index]
        .iter()
        .collect::<String>()
        .parse()
        .ok()?;
    let mut in_time_of = None;
    let mut optional_group = 0;
    while optional_group < 2 {
        if index < chars.len() && chars[index] == ':' {
            let digits_start = index + 1;
            let mut cursor = digits_start;
            while cursor < chars.len() && chars[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor > digits_start {
                if optional_group == 0 {
                    in_time_of = chars[digits_start..cursor]
                        .iter()
                        .collect::<String>()
                        .parse()
                        .ok();
                }
                index = cursor;
            }
        }
        optional_group += 1;
    }
    Some(TupletMatch {
        count,
        in_time_of,
        end: index,
    })
}

fn lookup_drummap(drummap: &BTreeMap<String, i32>, pitch: &str) -> Option<i32> {
    if let Some(value) = drummap.get(pitch) {
        return Some(*value);
    }
    if let Some(value) = default_abc_drummap(pitch) {
        return Some(value);
    }
    None
}

struct ParserState<'a> {
    profile: &'a KitProfile,
    drummap: &'a BTreeMap<String, i32>,
    bar_beats: f64,
    bars_events: Vec<Vec<ChartEvent>>,
    current_events: Vec<ChartEvent>,
    cursor: f64,
    bar_started: bool,
    repeat_start_index: Option<usize>,
    repeat_expansions: usize,
    unclosed_repeat: bool,
    overfull_bars: usize,
    unresolved_pitches: BTreeMap<String, usize>,
    unmapped_notes: BTreeMap<i32, usize>,
    tuplet_remaining: usize,
    tuplet_factor: f64,
}

impl<'a> ParserState<'a> {
    fn new(profile: &'a KitProfile, drummap: &'a BTreeMap<String, i32>, bar_beats: f64) -> Self {
        Self {
            profile,
            drummap,
            bar_beats,
            bars_events: Vec::new(),
            current_events: Vec::new(),
            cursor: 0.0,
            bar_started: false,
            repeat_start_index: None,
            repeat_expansions: 0,
            unclosed_repeat: false,
            overfull_bars: 0,
            unresolved_pitches: BTreeMap::new(),
            unmapped_notes: BTreeMap::new(),
            tuplet_remaining: 0,
            tuplet_factor: 1.0,
        }
    }

    fn finalize_bar(&mut self) -> bool {
        if self.current_events.is_empty() && !self.bar_started {
            return false;
        }
        let events = std::mem::take(&mut self.current_events);
        self.bars_events.push(events);
        self.cursor = 0.0;
        self.bar_started = false;
        true
    }

    fn ensure_bar_space(&mut self) {
        while self.cursor >= self.bar_beats - 1e-7 {
            let events = std::mem::take(&mut self.current_events);
            self.bars_events.push(events);
            self.overfull_bars += 1;
            self.cursor = (self.cursor - self.bar_beats).max(0.0);
            self.bar_started = false;
        }
    }

    fn apply_tuplet(&mut self, mut duration: f64) -> f64 {
        if self.tuplet_remaining > 0 {
            duration *= self.tuplet_factor;
            self.tuplet_remaining -= 1;
            if self.tuplet_remaining == 0 {
                self.tuplet_factor = 1.0;
            }
        }
        duration
    }

    fn record_pitch(&mut self, raw_pitch: &str, beat_offset: f64, duration: f64) {
        let normalized = normalize_pitch(raw_pitch);
        if normalized.is_empty() {
            return;
        }
        let mut midi_value = lookup_drummap(self.drummap, &normalized);
        if midi_value.is_none() {
            if let Some(letter) = normalized.chars().next() {
                midi_value = lookup_drummap(self.drummap, &letter.to_string());
            }
        }
        let Some(midi_value) = midi_value else {
            *self
                .unresolved_pitches
                .entry(normalized)
                .or_insert(0) += 1;
            return;
        };
        let spec = self.profile.lookup_note(midi_value);
        if spec.group == "unmapped" {
            *self.unmapped_notes.entry(midi_value).or_insert(0) += 1;
            return;
        }
        let mut offset = beat_offset;
        if offset < 0.0 {
            offset = 0.0;
        }
        if offset >= self.bar_beats - 1e-9 {
            offset = (self.bar_beats - 1e-6).max(0.0);
        }
        offset = round_digits(offset, 9);
        if offset >= self.bar_beats {
            offset = (self.bar_beats - 1e-6).max(0.0);
        }
        let sticking = if is_foot(&spec.group, &spec.pad) {
            "F"
        } else {
            "R"
        };
        let event = ChartEvent {
            bar: 0,
            beat_offset: offset,
            target_group: spec.group,
            target_pad: spec.pad,
            sticking: sticking.to_string(),
            accent: false,
            ghost: false,
            midi_note: midi_value,
            velocity: None,
            duration_beats: duration.max(0.0),
        };
        if event.validate().is_ok() {
            self.current_events.push(event);
        }
    }

    fn handle_barline(&mut self, token: &str) {
        if token == "|:" {
            if !self.current_events.is_empty() || self.bar_started {
                if self.cursor > self.bar_beats + 1e-6 {
                    self.overfull_bars += 1;
                }
                self.finalize_bar();
            }
            if self.repeat_start_index.is_some() {
                self.unclosed_repeat = true;
            }
            self.repeat_start_index = Some(self.bars_events.len());
            return;
        }
        if token == ":|" || token == "::" {
            if !self.current_events.is_empty() || self.bar_started {
                if self.cursor > self.bar_beats + 1e-6 {
                    self.overfull_bars += 1;
                }
                self.finalize_bar();
            }
            let start = self.repeat_start_index.unwrap_or(0);
            if self.bars_events.len() > start {
                let segment = self.bars_events[start..].to_vec();
                self.bars_events.extend(segment);
                self.repeat_expansions += 1;
            }
            self.repeat_start_index = None;
            if token == "::" {
                self.repeat_start_index = Some(self.bars_events.len());
            }
            return;
        }
        if !self.current_events.is_empty() || self.bar_started {
            if self.cursor > self.bar_beats + 1e-6 {
                self.overfull_bars += 1;
            }
            self.finalize_bar();
        }
    }
}

/// Parse ABC notation text into a validated drum chart and warnings.
pub fn parse_abc_chart(
    text: &str,
    profile: &KitProfile,
    name: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    parse_abc_chart_with_options(text, profile, name, None, None)
}

/// Full-featured ABC importer mirroring the Python keyword options.
pub fn parse_abc_chart_with_options(
    text: &str,
    profile: &KitProfile,
    name: Option<&str>,
    default_name: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    let mut warnings: Vec<String> = Vec::new();
    let mut drummap: BTreeMap<String, i32> = BTreeMap::new();
    let mut title = String::new();
    let mut time_sig = (4_i32, 4_i32);
    let mut unit_num: i32 = 1;
    let mut unit_den: i32 = 8;
    let mut tempo_bpm: Option<f64> = None;
    let mut voices: BTreeSet<String> = BTreeSet::new();
    let mut body_lines: Vec<String> = Vec::new();
    let mut pending_body = String::new();
    let mut meter_change_ignored = false;
    let mut length_change_ignored = false;

    for (index, raw_line) in text.lines().enumerate() {
        let lineno = index + 1;
        let stripped = raw_line.trim();
        if stripped.is_empty() {
            continue;
        }
        if !stripped.starts_with("%%") {
            let line = raw_line.split('%').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some((key, value)) = parse_field_line(line) {
                match key {
                    'T' => {
                        if title.is_empty() && !value.is_empty() {
                            title = value.to_string();
                        }
                    }
                    'M' => {
                        let new_meter = parse_meter(value, lineno)?;
                        if !body_lines.is_empty() && new_meter != time_sig {
                            meter_change_ignored = true;
                        } else {
                            time_sig = new_meter;
                        }
                    }
                    'L' => {
                        let new_unit = parse_unit_length(value, lineno)?;
                        if !body_lines.is_empty()
                            && new_unit != (unit_num, unit_den)
                        {
                            length_change_ignored = true;
                        } else {
                            unit_num = new_unit.0;
                            unit_den = new_unit.1;
                        }
                    }
                    'Q' => {
                        let parsed_tempo = parse_tempo(value, lineno)?;
                        if tempo_bpm.is_none() {
                            tempo_bpm = Some(parsed_tempo);
                        }
                    }
                    'V' => {
                        if let Some(voice_id) = value.split_whitespace().next() {
                            if !voice_id.is_empty() {
                                voices.insert(voice_id.to_string());
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
            if line.ends_with('\\') {
                pending_body.push_str(&line[..line.len() - 1]);
                continue;
            }
            pending_body.push_str(line);
            body_lines.push(std::mem::take(&mut pending_body));
            continue;
        }

        let directive = stripped[2..].trim();
        let parts: Vec<&str> = directive.split_whitespace().collect();
        if parts.len() >= 4
            && parts[0].eq_ignore_ascii_case("midi")
            && parts[1].eq_ignore_ascii_case("drummap")
        {
            let raw_pitch = parts[2].trim_matches('"');
            let normalized = normalize_pitch(raw_pitch);
            let midi_value = match parts[3].parse::<i64>() {
                Ok(value) => value,
                Err(_) => {
                    warnings.push(format!(
                        "line {lineno}: invalid drummap MIDI value '{}' ignored",
                        parts[3]
                    ));
                    continue;
                }
            };
            if !(0..=127).contains(&midi_value) {
                warnings.push(format!(
                    "line {lineno}: drummap MIDI note {midi_value} out of range (0..127) ignored"
                ));
                continue;
            }
            if !normalized.is_empty() {
                drummap.insert(normalized, midi_value as i32);
            }
        }
    }
    if !pending_body.is_empty() {
        body_lines.push(pending_body);
    }

    if body_lines.is_empty() {
        return Err("ABC chart contains no music body".to_string());
    }

    let bar_beats = beats_per_bar(time_sig.0, time_sig.1);
    let unit_beats = 4.0 * (unit_num as f64 / unit_den as f64);

    let mut state = ParserState::new(profile, &drummap, bar_beats);
    let mut inline_fields_ignored = 0usize;
    let mut grace_skipped = 0usize;
    let mut ties_ignored = 0usize;
    let mut broken_rhythms_ignored = 0usize;
    let mut unknown_chars = 0usize;

    for raw_body in &body_lines {
        let body_chars: Vec<char> = raw_body.trim().chars().collect();
        if body_chars.is_empty() {
            continue;
        }
        let mut index = 0usize;
        let total = body_chars.len();
        while index < total {
            let ch = body_chars[index];
            if ch.is_whitespace() || ch == '\\' {
                index += 1;
                continue;
            }
            if ch == '%' {
                break;
            }
            if ch == '[' {
                if let Some(found) = match_inline_field(&body_chars, index) {
                    inline_fields_ignored += 1;
                    index = found.end;
                    continue;
                }
            }
            if let Some((token, token_length)) = match_barline(&body_chars, index) {
                state.handle_barline(token);
                index += token_length;
                continue;
            }
            if ch == '(' {
                if let Some(tuplet) = match_tuplet(&body_chars, index) {
                    if tuplet.count > 0 {
                        let factor = match tuplet.in_time_of {
                            Some(in_time_of) if in_time_of > 0 => {
                                in_time_of as f64 / tuplet.count as f64
                            }
                            _ => tuplet_factor_for(tuplet.count),
                        };
                        state.tuplet_remaining = tuplet.count;
                        state.tuplet_factor = factor;
                    }
                    index = tuplet.end;
                    continue;
                }
                index += 1;
                continue;
            }
            if ch == '{' {
                let end = body_chars[index + 1..]
                    .iter()
                    .position(|&c| c == '}')
                    .map(|rel| index + 1 + rel);
                grace_skipped += 1;
                index = match end {
                    Some(end) => end + 1,
                    None => total,
                };
                continue;
            }
            if ch == '!' || ch == '+' {
                let end = body_chars[index + 1..]
                    .iter()
                    .position(|&c| c == ch)
                    .map(|rel| index + 1 + rel);
                index = match end {
                    Some(end) => end + 1,
                    None => total,
                };
                continue;
            }
            if ch == '>' || ch == '<' {
                let mut end = index;
                while end < total && body_chars[end] == ch {
                    end += 1;
                }
                broken_rhythms_ignored += 1;
                index = end;
                continue;
            }
            if ch == '-' {
                ties_ignored += 1;
                index += 1;
                continue;
            }
            if matches!(ch, 'z' | 'x' | 'Z') {
                let (multiplier, next_index) = read_length(&body_chars, index + 1);
                let duration = state.apply_tuplet(unit_beats * multiplier);
                state.ensure_bar_space();
                state.bar_started = true;
                state.cursor += duration;
                index = next_index;
                continue;
            }
            if ch == '[' {
                let close = body_chars[index + 1..]
                    .iter()
                    .position(|&c| c == ']')
                    .map(|rel| index + 1 + rel);
                let Some(close) = close else {
                    return Err(
                        "ABC chart has an unterminated chord bracket '['".to_string()
                    );
                };
                let inner = &body_chars[index + 1..close];
                let (multiplier, next_index) = read_length(&body_chars, close + 1);
                let duration = state.apply_tuplet(unit_beats * multiplier);
                let chord_pitches = parse_chord_pitches(inner);
                state.ensure_bar_space();
                state.bar_started = true;
                let onset = state.cursor;
                for raw_pitch in chord_pitches {
                    state.record_pitch(&raw_pitch, onset, duration);
                }
                state.cursor += duration;
                index = next_index;
                continue;
            }
            if is_pitch_letter(ch) {
                let mut end = index + 1;
                while end < total && matches!(body_chars[end], '\'' | ',') {
                    end += 1;
                }
                let raw_pitch: String = body_chars[index..end].iter().collect();
                let (multiplier, next_index) = read_length(&body_chars, end);
                let duration = state.apply_tuplet(unit_beats * multiplier);
                state.ensure_bar_space();
                state.bar_started = true;
                let onset = state.cursor;
                state.record_pitch(&raw_pitch, onset, duration);
                state.cursor += duration;
                index = next_index;
                continue;
            }
            if matches!(ch, '^' | '_' | '=') {
                let mut end = index;
                while end < total && matches!(body_chars[end], '^' | '_' | '=') {
                    end += 1;
                }
                if end < total && is_pitch_letter(body_chars[end]) {
                    let pitch_start = end;
                    end += 1;
                    while end < total && matches!(body_chars[end], '\'' | ',') {
                        end += 1;
                    }
                    let raw_pitch: String = body_chars[pitch_start..end].iter().collect();
                    let (multiplier, next_index) = read_length(&body_chars, end);
                    let duration = state.apply_tuplet(unit_beats * multiplier);
                    state.ensure_bar_space();
                    state.bar_started = true;
                    let onset = state.cursor;
                    state.record_pitch(&raw_pitch, onset, duration);
                    state.cursor += duration;
                    index = next_index;
                } else {
                    index = end;
                }
                continue;
            }
            if ch.is_ascii_digit() || ch == '/' {
                let mut end = index;
                while end < total
                    && (body_chars[end].is_ascii_digit() || body_chars[end] == '/')
                {
                    end += 1;
                }
                index = end;
                continue;
            }
            unknown_chars += 1;
            index += 1;
        }
    }

    if !state.current_events.is_empty() || state.bar_started {
        if state.cursor > bar_beats + 1e-6 {
            state.overfull_bars += 1;
        }
        state.finalize_bar();
    }
    if state.repeat_start_index.is_some() {
        state.unclosed_repeat = true;
    }
    if state.bars_events.is_empty() {
        state.bars_events.push(Vec::new());
    }

    let bar_count = state.bars_events.len();
    let mut events: Vec<ChartEvent> = Vec::new();
    for (bar_index, block) in state.bars_events.iter().enumerate() {
        for event in block {
            let mut event = event.clone();
            event.bar = bar_index as i32;
            events.push(event);
        }
    }

    if voices.len() > 1 {
        warnings.push(format!(
            "multiple voices ({}) merged sequentially",
            voices.iter().cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    if inline_fields_ignored > 0 {
        warnings.push(format!(
            "ignored {inline_fields_ignored} inline field(s)"
        ));
    }
    if grace_skipped > 0 {
        warnings.push(format!("skipped {grace_skipped} grace note(s)"));
    }
    if ties_ignored > 0 {
        warnings.push(format!("ignored {ties_ignored} tie(s)"));
    }
    if broken_rhythms_ignored > 0 {
        warnings.push(format!(
            "ignored {broken_rhythms_ignored} broken-rhythm marker(s)"
        ));
    }
    if unknown_chars > 0 {
        warnings.push(format!(
            "ignored {unknown_chars} unrecognized character(s)"
        ));
    }
    if !state.unresolved_pitches.is_empty() {
        let total_unresolved: usize = state.unresolved_pitches.values().sum();
        let breakdown = state
            .unresolved_pitches
            .iter()
            .map(|(pitch, count)| format!("'{pitch}' x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "skipped {total_unresolved} unmapped pitch token(s): {breakdown}"
        ));
    }
    if !state.unmapped_notes.is_empty() {
        let total_unmapped: usize = state.unmapped_notes.values().sum();
        let breakdown = state
            .unmapped_notes
            .iter()
            .map(|(note, count)| format!("{note} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "skipped {total_unmapped} unmapped note(s): {breakdown}"
        ));
    }
    if meter_change_ignored {
        warnings.push(format!(
            "meter change after body ignored (keeping {}/{})",
            time_sig.0, time_sig.1
        ));
    }
    if length_change_ignored {
        warnings.push("unit note length change after body ignored".to_string());
    }
    if state.repeat_expansions > 0 {
        warnings.push(format!(
            "expanded {} repeat(s)",
            state.repeat_expansions
        ));
    }
    if state.unclosed_repeat {
        warnings.push("unclosed repeat marker ignored".to_string());
    }
    if state.overfull_bars > 0 {
        warnings.push(format!(
            "auto-split {} overfull bar(s)",
            state.overfull_bars
        ));
    }

    let offset_values: Vec<f64> = events.iter().map(|event| event.beat_offset).collect();
    let subdivisions = infer_subdivisions(&offset_values, 4, 48)?;

    let explicit_name = name.unwrap_or("").trim();
    let resolved_name = if !explicit_name.is_empty() {
        explicit_name.to_string()
    } else if !title.is_empty() {
        title.clone()
    } else {
        let default = default_name.unwrap_or("").trim();
        if !default.is_empty() {
            default.to_string()
        } else {
            "abc chart".to_string()
        }
    };

    let chart = Chart {
        name: resolved_name,
        description: String::new(),
        time_sig_num: time_sig.0,
        time_sig_den: time_sig.1,
        bars: bar_count.max(1) as i32,
        subdivisions_per_beat: subdivisions,
        events,
        tempo_bpm,
        book: String::new(),
        page: None,
        source: "abc".to_string(),
        source_path: source_path.map(|value| value.to_string()),
        tags: Vec::new(),
        notes: String::new(),
        id: String::new(),
    };
    chart.validate()?;
    Ok((chart, warnings))
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

fn format_number(value: f64) -> String {
    let numeric = value;
    if !numeric.is_finite() {
        return format!("{numeric}");
    }
    if numeric.fract() == 0.0 {
        return format!("{}", numeric as i64);
    }
    let abs = numeric.abs();
    let exponent = abs.log10().floor() as i32;
    if exponent < -4 || exponent >= 6 {
        let mantissa = numeric / 10_f64.powi(exponent);
        let mut rendered = format!("{mantissa:.5}");
        if rendered.contains('.') {
            while rendered.ends_with('0') {
                rendered.pop();
            }
            if rendered.ends_with('.') {
                rendered.pop();
            }
        }
        return format!("{rendered}e{:+03}", exponent);
    }
    let decimals = (5 - exponent).max(0) as usize;
    let mut rendered = format!("{numeric:.decimals$}");
    if rendered.contains('.') {
        while rendered.ends_with('0') {
            rendered.pop();
        }
        if rendered.ends_with('.') {
            rendered.pop();
        }
    }
    rendered
}

fn pitch_symbols_for_notes(midi_notes: &[i32]) -> BTreeMap<i32, String> {
    let mut unique: BTreeSet<i32> = BTreeSet::new();
    for midi in midi_notes {
        unique.insert(*midi);
    }
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut mapping: BTreeMap<i32, String> = BTreeMap::new();
    for midi in &unique {
        if let Some(preferred) = preferred_symbol(*midi) {
            if !used.contains(preferred) {
                mapping.insert(*midi, preferred.to_string());
                used.insert(preferred.to_string());
            }
        }
    }
    let remaining: Vec<i32> = unique
        .iter()
        .copied()
        .filter(|midi| !mapping.contains_key(midi))
        .collect();
    if !remaining.is_empty() {
        let mut pool: Vec<String> = SYMBOL_POOL.iter().map(|s| s.to_string()).collect();
        for marks in 0..16 {
            for letter in "CDEFGABcdefgab".chars() {
                let mut candidate = String::new();
                candidate.push(letter);
                for _ in 0..marks {
                    candidate.push('\'');
                }
                pool.push(candidate);
            }
        }
        for midi in remaining {
            for candidate in &pool {
                if !used.contains(candidate) {
                    mapping.insert(midi, candidate.clone());
                    used.insert(candidate.clone());
                    break;
                }
            }
        }
    }
    mapping
}

/// Serialize *chart* to a single-voice ABC percussion chart.
///
/// The unit note length is chosen as `L:1/(4 * subdivisions_per_beat)` so one
/// grid slot equals one ABC length unit. Simultaneous events become bracketed
/// chords; every MIDI note used gets an explicit `%%MIDI drummap` directive.
pub fn emit_abc_chart(chart: &Chart) -> Result<String, String> {
    chart.validate()?;
    let bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den);
    let subdivisions = chart.subdivisions_per_beat.max(1);
    let slots_float = bar_beats * subdivisions as f64;
    let slots = slots_float.round_ties_even() as i64;
    if (slots_float - slots as f64).abs() > 1e-6 || slots < 1 {
        return Err(format!(
            "cannot emit ABC: {}/{} with {subdivisions} subdivisions per beat does not produce an integer number of grid slots ({})",
            chart.time_sig_num,
            chart.time_sig_den,
            format_number(slots_float)
        ));
    }

    let midi_notes: Vec<i32> = chart.events.iter().map(|event| event.midi_note).collect();
    let symbols = pitch_symbols_for_notes(&midi_notes);
    let unit_denominator = 4 * subdivisions;

    let mut header: Vec<String> = vec![
        "X:1".to_string(),
        format!(
            "T:{}",
            chart
                .name
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        ),
        format!("M:{}/{}", chart.time_sig_num, chart.time_sig_den),
        format!("L:1/{unit_denominator}"),
    ];
    if let Some(bpm) = chart.tempo_bpm {
        header.push(format!("Q:1/4={}", format_number(bpm)));
    }
    header.push("%%MIDI channel 10".to_string());
    for (midi, symbol) in &symbols {
        header.push(format!("%%MIDI drummap {symbol} {midi}"));
    }

    let mut bar_tokens: Vec<String> = Vec::new();
    for bar in 0..chart.bars {
        let mut slots_map: BTreeMap<i64, Vec<String>> = BTreeMap::new();
        for event in &chart.events {
            if event.bar != bar {
                continue;
            }
            let slot = (event.beat_offset * subdivisions as f64).round_ties_even() as i64;
            if slot < 0 || slot >= slots {
                return Err(format!(
                    "cannot emit ABC: event beat_offset {:?} maps to slot {slot}, outside 0..{}",
                    event.beat_offset,
                    slots - 1
                ));
            }
            if let Some(symbol) = symbols.get(&event.midi_note) {
                slots_map
                    .entry(slot)
                    .or_default()
                    .push(symbol.clone());
            }
        }
        let mut tokens: Vec<String> = Vec::new();
        let mut slot = 0i64;
        while slot < slots {
            if !slots_map.contains_key(&slot) {
                let mut run = 1i64;
                while slot + run < slots && !slots_map.contains_key(&(slot + run)) {
                    run += 1;
                }
                if run == 1 {
                    tokens.push("z".to_string());
                } else {
                    tokens.push(format!("z{run}"));
                }
                slot += run;
                continue;
            }
            let unique: BTreeSet<String> = slots_map
                .get(&slot)
                .map(|items| items.iter().cloned().collect())
                .unwrap_or_default();
            if unique.len() == 1 {
                tokens.push(unique.iter().next().cloned().unwrap_or_default());
            } else {
                tokens.push(format!(
                    "[{}]",
                    unique.iter().cloned().collect::<Vec<_>>().join("")
                ));
            }
            slot += 1;
        }
        bar_tokens.push(if tokens.is_empty() {
            "z".to_string()
        } else {
            tokens.join(" ")
        });
    }

    let mut body_lines: Vec<String> = Vec::new();
    let bars_per_line = 4usize;
    let mut start = 0usize;
    while start < bar_tokens.len() {
        let end = (start + bars_per_line).min(bar_tokens.len());
        let chunk = &bar_tokens[start..end];
        let is_last = start + bars_per_line >= bar_tokens.len();
        let suffix = if is_last { " |]" } else { " |" };
        body_lines.push(format!("{}{}", chunk.join(" | "), suffix));
        start += bars_per_line;
    }

    let mut lines = header;
    lines.push(String::new());
    lines.extend(body_lines);
    let mut output = lines.join("\n");
    output.push('\n');
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::model::ChartEvent;
    use crate::profiles::load_builtin_profile;

    fn profile() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn chart_with_events() -> Chart {
        Chart {
            name: "ABC Out".to_string(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.0,
                    target_group: "snare".into(),
                    target_pad: "snare_head".into(),
                    sticking: "R".into(),
                    accent: true,
                    ghost: false,
                    midi_note: 38,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.0,
                    target_group: "kick".into(),
                    target_pad: "kick".into(),
                    sticking: "F".into(),
                    accent: false,
                    ghost: false,
                    midi_note: 36,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.5,
                    target_group: "hihat".into(),
                    target_pad: "hihat_closed_bow".into(),
                    sticking: "R".into(),
                    accent: false,
                    ghost: true,
                    midi_note: 42,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 1,
                    beat_offset: 2.5,
                    target_group: "ride".into(),
                    target_pad: "ride_bow".into(),
                    sticking: "R".into(),
                    accent: false,
                    ghost: false,
                    midi_note: 51,
                    velocity: None,
                    duration_beats: 0.25,
                },
            ],
            tempo_bpm: Some(110.0),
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
    fn parse_headers_notes_rests_and_repeats() {
        let text = "X:1\nT:ABC Groove\nM:4/4\nL:1/8\nQ:1/4=90\nK:perc clef=perc\nV:1\n% a comment\n|: g g c g | F z d z :|\n";
        let (chart, warnings) = parse_abc_chart(text, &profile(), None).unwrap();
        assert_eq!(chart.name, "ABC Groove");
        assert_eq!(chart.source, "abc");
        assert_eq!((chart.time_sig_num, chart.time_sig_den), (4, 4));
        assert_eq!(chart.tempo_bpm, Some(90.0));
        assert_eq!(chart.bars, 4);
        assert_eq!(chart.events.len(), 12);
        let first_four: Vec<(f64, i32, f64)> = chart.events[..4]
            .iter()
            .map(|e| (e.beat_offset, e.midi_note, e.duration_beats))
            .collect();
        assert_eq!(
            first_four,
            vec![
                (0.0, 42, 0.5),
                (0.5, 42, 0.5),
                (1.0, 38, 0.5),
                (1.5, 42, 0.5)
            ]
        );
        assert!(warnings.iter().any(|w| w.contains("repeat")));

        let (explicit, _) = parse_abc_chart_with_options(
            text,
            &profile(),
            Some("Override"),
            Some("stem.abc"),
            Some("/x/a.abc"),
        )
        .unwrap();
        assert_eq!(explicit.name, "Override");
        assert_eq!(explicit.source_path.as_deref(), Some("/x/a.abc"));
        let (untitled, _) = parse_abc_chart_with_options(
            "M:4/4\nL:1/8\ng c |\n",
            &profile(),
            None,
            Some("file-stem"),
            None,
        )
        .unwrap();
        assert_eq!(untitled.name, "file-stem");
        let (no_name, _) =
            parse_abc_chart("M:4/4\nL:1/8\ng c |\n", &profile(), None).unwrap();
        assert_eq!(no_name.name, "abc chart");
    }

    #[test]
    fn parse_lengths_chords_tuplets_and_drummap() {
        let text = "X:1\nT:Lengths\nM:4/4\nL:1/8\nK:perc\n%%MIDI channel 10\n%%MIDI drummap ^G 46\ng2 g/ g/2 g3/2 g// |\n[gc]2 (3ggg z |\n^G B A' F c |\n";
        let (chart, warnings) = parse_abc_chart(text, &profile(), None).unwrap();
        assert_eq!(chart.bars, 3);
        let mut bar0: Vec<(f64, i32, f64)> = chart
            .events
            .iter()
            .filter(|e| e.bar == 0)
            .map(|e| (e.beat_offset, e.midi_note, e.duration_beats))
            .collect();
        bar0.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(bar0[0], (0.0, 42, 1.0));
        assert_eq!(bar0[1], (1.0, 42, 0.25));
        assert_eq!(bar0[2], (1.25, 42, 0.25));
        assert_eq!(bar0[3], (1.5, 42, 0.75));
        assert_eq!(bar0[4], (2.25, 42, 0.125));

        let bar1: Vec<(f64, i32, f64)> = chart
            .events
            .iter()
            .filter(|e| e.bar == 1)
            .map(|e| {
                (
                    (e.beat_offset * 1e6).round() / 1e6,
                    e.midi_note,
                    (e.duration_beats * 1e6).round() / 1e6,
                )
            })
            .collect();
        assert!(bar1.iter().any(|&(o, n, _)| o == 0.0 && n == 38));
        assert!(bar1.iter().any(|&(o, n, _)| o == 0.0 && n == 42));
        let triplets: Vec<f64> = bar1
            .iter()
            .filter(|&&(o, n, _)| (1.0..2.0).contains(&o) && n == 42)
            .map(|&(o, _, _)| o)
            .collect();
        assert_eq!(triplets, vec![1.0, 1.333333, 1.666667]);
        assert!(bar1
            .iter()
            .filter(|&&(o, n, _)| (1.0..2.0).contains(&o) && n == 42)
            .all(|&(_, _, d)| (d - 1.0 / 3.0).abs() < 1e-5));

        let bar2: BTreeMap<i32, &ChartEvent> = chart
            .events
            .iter()
            .filter(|e| e.bar == 2)
            .map(|e| (e.midi_note, e))
            .collect();
        for note in [46, 49, 36, 38, 44] {
            assert!(bar2.contains_key(&note), "missing note {note}");
        }
        assert_eq!(bar2[&44].sticking, "F");
        assert_eq!(bar2[&36].sticking, "F");
        assert_eq!(bar2[&38].sticking, "R");
        assert!(!warnings.iter().any(|w| w.contains("unmapped")));
    }

    #[test]
    fn parse_abc_unmapped_and_unresolved_warnings() {
        let (warned, warnings) =
            parse_abc_chart("M:4/4\nL:1/8\na g |\n", &profile(), None).unwrap();
        assert!(warned.events.iter().all(|e| e.midi_note != 42) == false);
        let joined = warnings.join(" | ");
        assert!(joined.contains("unmapped pitch token"));
        assert!(joined.contains("'a' x1"));

        let (unmapped, warnings) =
            parse_abc_chart("M:4/4\nL:1/8\n%%MIDI drummap A 100\nA |\n", &profile(), None)
                .unwrap();
        assert!(warnings
            .iter()
            .any(|w| w.contains("unmapped note(s): 100 x1")));
        assert!(unmapped.events.is_empty());
    }

    #[test]
    fn parse_abc_meters_default_length_and_tempos() {
        let (cut, _) =
            parse_abc_chart("T:Cut\nM:C|\nQ:1/2=60\nK:perc\ng c |\n", &profile(), None)
                .unwrap();
        assert_eq!((cut.time_sig_num, cut.time_sig_den), (2, 2));
        assert_eq!(cut.tempo_bpm, Some(120.0));

        let (common, _) =
            parse_abc_chart("T:Common\nM:C\nQ:120\nK:perc\ng c |\n", &profile(), None)
                .unwrap();
        assert_eq!((common.time_sig_num, common.time_sig_den), (4, 4));
        assert_eq!(common.tempo_bpm, Some(120.0));

        let (default_l, _) =
            parse_abc_chart("M:4/4\ng g c g |\n", &profile(), None).unwrap();
        assert!(default_l.events.iter().all(|e| e.duration_beats == 0.5));

        let (eighth_tempo, _) = parse_abc_chart(
            "M:4/4\nL:1/8\nQ:1/8=120\nK:perc\ng c |\n",
            &profile(),
            None,
        )
        .unwrap();
        assert_eq!(eighth_tempo.tempo_bpm, Some(60.0));
    }

    #[test]
    fn parse_abc_warnings_inline_grace_ties_broken_multi_voice() {
        let text = "X:1\nT:Warnings\nM:4/4\nL:1/8\nK:perc\nV:1\n[M:3/4] {g}c-g>c ? g c |\nV:2\nM:3/4\ng c |\n";
        let (_chart, warnings) = parse_abc_chart(text, &profile(), None).unwrap();
        let joined = warnings.join(" | ");
        assert!(joined.contains("inline field"));
        assert!(joined.contains("grace note"));
        assert!(joined.contains("tie"));
        assert!(joined.contains("broken-rhythm"));
        assert!(joined.contains("unrecognized character"));
        assert!(joined.contains("multiple voices"));
        assert!(joined.contains("meter change after body"));
    }

    #[test]
    fn parse_abc_errors() {
        for (text, needle) in [
            ("X:1\nT:Empty\n", "no music body"),
            ("X:1\nK:perc\n", "no music body"),
            ("M:4/5/6\ng |\n", "invalid ABC meter"),
            ("L:abc\ng |\n", "invalid ABC unit note length"),
            ("Q:Allegro\ng |\n", "invalid ABC tempo"),
            ("[gc g |\n", "unterminated chord"),
        ] {
            let error = parse_abc_chart(text, &profile(), None).unwrap_err();
            assert!(
                error.contains(needle),
                "expected {needle:?} in {error:?} for {text:?}"
            );
        }
    }

    #[test]
    fn emit_abc_round_trip_and_errors() {
        let chart = chart_with_events();
        let text = emit_abc_chart(&chart).unwrap();
        assert!(text.starts_with("X:1\n"));
        assert!(text.contains("T:ABC Out"));
        assert!(text.contains("M:4/4"));
        assert!(text.contains("L:1/16"));
        assert!(text.contains("Q:1/4=110"));
        assert!(text.contains("%%MIDI channel 10"));
        for midi_note in [36, 38, 42, 51] {
            assert!(text.contains(&format!(" {midi_note}")));
        }
        assert!(text.contains("[Fc]"));
        assert!(text.trim_end().ends_with("|]"));

        let (restored, warnings) = parse_abc_chart(&text, &profile(), None).unwrap();
        assert_eq!(restored.name, "ABC Out");
        assert_eq!(restored.bars, 2);
        assert_eq!((restored.time_sig_num, restored.time_sig_den), (4, 4));
        assert_eq!(restored.tempo_bpm, Some(110.0));
        assert!(warnings.is_empty(), "{warnings:?}");
        let mut summary: Vec<(i32, i64, i32)> = restored
            .events
            .iter()
            .map(|e| (e.bar, (e.beat_offset * 1e6).round() as i64, e.midi_note))
            .collect();
        summary.sort();
        assert_eq!(summary, vec![(0, 0, 36), (0, 0, 38), (0, 500_000, 42), (1, 2_500_000, 51)]);
        let foot = restored.events.iter().find(|e| e.midi_note == 36).unwrap();
        assert_eq!(foot.sticking, "F");

        let mut empty = chart.clone();
        empty.name = "Silent ABC".to_string();
        empty.events.clear();
        empty.tempo_bpm = None;
        let empty_text = emit_abc_chart(&empty).unwrap();
        assert!(empty_text.contains("z16"));
        let (empty_parsed, _) = parse_abc_chart(&empty_text, &profile(), None).unwrap();
        assert_eq!(empty_parsed.bars, 2);
        assert!(empty_parsed.events.is_empty());

        let bad_slots = Chart {
            name: "Bad Slots".to_string(),
            time_sig_num: 7,
            time_sig_den: 8,
            subdivisions_per_beat: 3,
            ..chart.clone()
        };
        assert!(emit_abc_chart(&bad_slots)
            .unwrap_err()
            .contains("integer number of grid slots"));

        let bad_offset = Chart {
            name: "Bad Offset".to_string(),
            bars: 1,
            subdivisions_per_beat: 4,
            events: vec![ChartEvent {
                bar: 0,
                beat_offset: 3.99,
                target_group: "snare".into(),
                target_pad: "snare_head".into(),
                sticking: "R".into(),
                accent: false,
                ghost: false,
                midi_note: 38,
                velocity: None,
                duration_beats: 0.25,
            }],
            ..chart.clone()
        };
        assert!(emit_abc_chart(&bad_offset)
            .unwrap_err()
            .contains("outside"));
    }

    #[test]
    fn emit_abc_symbols_for_unusual_notes_and_validation() {
        let mut chart = chart_with_events();
        chart.bars = 1;
        chart.events = vec![ChartEvent {
            bar: 0,
            beat_offset: 0.0,
            target_group: "unmapped".into(),
            target_pad: "note_100".into(),
            sticking: "R".into(),
            accent: false,
            ghost: false,
            midi_note: 100,
            velocity: None,
            duration_beats: 0.25,
        }];
        let text = emit_abc_chart(&chart).unwrap();
        assert!(text.contains("%%MIDI drummap"));
        assert!(text.contains(" 100"));
        let mut invalid = chart.clone();
        invalid.time_sig_num = 0;
        assert!(emit_abc_chart(&invalid).is_err());
    }

    #[test]
    fn parse_abc_drummap_directive_warnings_and_c_duration() {
        let (_, warnings) = parse_abc_chart(
            "M:4/4\nL:1/8\n%%MIDI drummap g nope\n%%MIDI drummap g 200\n%%MIDI drummap g 42\ng |\n",
            &profile(),
            None,
        )
        .unwrap();
        assert!(warnings
            .iter()
            .any(|w| w.contains("invalid drummap MIDI value")));
        assert!(warnings
            .iter()
            .any(|w| w.contains("out of range (0..127)")));

        let (chart, _) = parse_abc_chart("M:4/4\nL:1/8\ng,,c' |\n", &profile(), None).unwrap();
        assert_eq!(chart.events.len(), 2);
        assert_eq!(chart.events[0].midi_note, 42);
        assert_eq!(chart.events[1].midi_note, 38);
    }
}
