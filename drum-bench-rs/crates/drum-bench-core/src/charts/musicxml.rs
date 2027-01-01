//! MusicXML / compressed MXL import and export for drum charts.
//!
//! The importer reads ``score-partwise`` files and matches the behavior of the
//! Python ``drum_bench.charts.musicxml`` module:
//!
//! * ``score-timewise`` files are rejected with a clear error;
//! * the drum/percussion part is selected automatically (or explicitly by id,
//!   1-based index or id/name substring);
//! * unpitched notes are mapped through ``<midi-instrument>`` /
//!   ``<midi-unpitched>`` (1-based in MusicXML), with an instrument-name and
//!   display-position fallback, and then through the active [`KitProfile`];
//! * voices, ``<backup>``/``<forward>``, tuplet durations, rests, simple
//!   repeats and ``<measure-repeat>`` are handled; grace notes and other
//!   unsupported constructs are skipped/counted in the returned warnings;
//! * accents come from ``<articulations>``, ghost notes from
//!   ``<notehead parentheses="yes">`` and sticking from ``R``/``L``/``F``
//!   lyrics.
//!
//! [`emit_musicxml`] produces a compact ``score-partwise`` document that
//! round-trips through the importer. Each unique
//! ``(target_group, target_pad, midi_note)`` target becomes one
//! ``<score-instrument>`` with ``<midi-channel>10</midi-channel>`` and
//! ``<midi-unpitched>`` set to ``midi_note + 1``. Each bar emits one voice per
//! instrument separated by ``<backup>`` elements so simultaneous hits remain
//! aligned. Unlike the Python emitter (which raises ``ValueError`` on an
//! invalid chart), [`emit_musicxml`] returns ``Result<String, String>`` because
//! chart validation can fail.

use crate::charts::compile::infer_subdivisions;
use crate::charts::model::{beats_per_bar, Chart, ChartEvent};
use crate::models::KitProfile;
use roxmltree::{Document, Node, ParsingOptions};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Cursor, Read, Seek};
use std::path::Path;

const XML_DECLARATION: &str = r#"<?xml version="1.0" encoding="UTF-8"?>"#;

const ZIP_MAGIC: [&[u8]; 2] = [b"PK\x03\x04", b"PK\x05\x06"];

/// Common MuseScore-style unpitched display positions as a last resort.
const DISPLAY_NOTE_HINTS: [(&str, i64, i64); 8] = [
    ("F", 4, 36),
    ("C", 5, 38),
    ("G", 5, 42),
    ("F", 5, 51),
    ("A", 5, 49),
    ("D", 5, 48),
    ("E", 5, 45),
    ("B", 4, 43),
];

/// Standard note type names keyed by duration in quarter-note beats.
const NOTE_TYPES: [(f64, &str); 7] = [
    (4.0, "whole"),
    (2.0, "half"),
    (1.0, "quarter"),
    (0.5, "eighth"),
    (0.25, "16th"),
    (0.125, "32nd"),
    (0.0625, "64th"),
];

// ---------------------------------------------------------------------------
// Small XML / parsing helpers
// ---------------------------------------------------------------------------

fn local_tag<'a, 'input>(node: Node<'a, 'input>) -> &'input str {
    node.tag_name().name()
}

fn child<'a, 'input>(
    elem: Node<'a, 'input>,
    name: &str,
) -> Option<Node<'a, 'input>> {
    elem.children()
        .find(|c| c.is_element() && c.tag_name().name() == name)
}

fn child_text(elem: Node<'_, '_>, name: &str) -> String {
    child(elem, name)
        .and_then(|c| c.text())
        .map(|text| text.trim().to_string())
        .unwrap_or_default()
}

fn parse_int(raw: &str) -> Option<i64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(value) = text.parse::<i64>() {
        return Some(value);
    }
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Some(value.trunc() as i64),
        _ => None,
    }
}

fn parse_beats_text(raw: &str) -> Option<i64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    if text.contains('+') {
        let mut total: i64 = 0;
        for part in text.split('+') {
            let trimmed = part.trim();
            if trimmed.is_empty() || !trimmed.chars().all(|ch| ch.is_ascii_digit()) {
                return None;
            }
            let value = trimmed.parse::<i64>().ok()?;
            total = total.checked_add(value)?;
        }
        return if total >= 1 { Some(total) } else { None };
    }
    match text.parse::<i64>() {
        Ok(value) if value >= 1 => Some(value),
        _ => None,
    }
}

fn round_digits(value: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (value * factor).round_ties_even() / factor
}

/// Format a float like Python's ``f"{value:g}"`` (6 significant digits).
fn format_g(value: f64) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let abs = value.abs();
    let exp = abs.log10().floor() as i32;
    if exp < -4 || exp >= 6 {
        let raw = format!("{value:.5e}");
        if let Some((mantissa, exponent)) = raw.split_once('e') {
            let mut mantissa = mantissa.to_string();
            if mantissa.contains('.') {
                while mantissa.ends_with('0') {
                    mantissa.pop();
                }
                if mantissa.ends_with('.') {
                    mantissa.pop();
                }
            }
            let exp_num: i32 = exponent.parse().unwrap_or(0);
            let sign = if exp_num < 0 { '-' } else { '+' };
            let abs_exp = exp_num.abs();
            return format!("{mantissa}e{sign}{abs_exp:02}");
        }
        return raw;
    }
    let decimals = (5 - exp).max(0) as usize;
    let mut text = format!("{:.*}", decimals, value);
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    if text == "-0" {
        text = "0".to_string();
    }
    text
}

fn midi_note_from_name(name: &str) -> Option<i64> {
    let lowered = name.trim().to_lowercase();
    if lowered.is_empty() {
        return None;
    }
    let contains_any = |keywords: &[&str]| {
        keywords.iter().any(|keyword| lowered.contains(keyword))
    };
    // More specific keywords first (rim/side stick before snare, open/pedal
    // hi-hat before generic hi-hat, etc.).
    if contains_any(&[
        "cross stick",
        "cross-stick",
        "xstick",
        "x-stick",
        "side stick",
        "sidestick",
        "rim",
    ]) {
        return Some(37);
    }
    if contains_any(&["snare", "snr"]) {
        return Some(38);
    }
    if lowered.contains("pedal") && (lowered.contains("hat") || lowered.contains("hh")) {
        return Some(44);
    }
    if contains_any(&[
        "open hat",
        "open hi-hat",
        "open hihat",
        "open_hh",
        "oh ",
    ]) {
        return Some(46);
    }
    if contains_any(&[
        "closed hat",
        "closed hi-hat",
        "closed hihat",
        "hi-hat",
        "hihat",
        "hi hat",
        "hh",
        "hat",
    ]) {
        return Some(42);
    }
    if contains_any(&["ride", "rd"]) {
        return Some(51);
    }
    if contains_any(&["crash", "cr "]) {
        return Some(49);
    }
    if contains_any(&["kick", "bass drum", "bassdrum", "bd"]) {
        return Some(36);
    }
    if contains_any(&["floor tom", "floor", "low tom", "tom 3", "tom3"]) {
        return Some(43);
    }
    if contains_any(&["mid tom", "middle tom", "tom 2", "tom2"]) {
        return Some(45);
    }
    if contains_any(&["high tom", "hi tom", "tom 1", "tom1"]) {
        return Some(48);
    }
    if lowered.contains("tom") {
        return Some(45);
    }
    if lowered.contains("clap") {
        return Some(39);
    }
    None
}

fn midi_note_from_display(step: &str, octave_text: &str) -> Option<i64> {
    let octave = parse_int(octave_text)?;
    let wanted = step.trim().to_uppercase();
    DISPLAY_NOTE_HINTS
        .iter()
        .find(|(candidate_step, candidate_octave, _)| {
            *candidate_step == wanted && *candidate_octave == octave
        })
        .map(|(_, _, midi_note)| *midi_note)
}

fn midi_from_pitch(pitch_elem: Node<'_, '_>) -> Option<i64> {
    let step = child_text(pitch_elem, "step").to_uppercase();
    let step_offset: i64 = match step.as_str() {
        "C" => 0,
        "D" => 2,
        "E" => 4,
        "F" => 5,
        "G" => 7,
        "A" => 9,
        "B" => 11,
        _ => return None,
    };
    let octave = parse_int(&child_text(pitch_elem, "octave"))?;
    let alter_text = child_text(pitch_elem, "alter");
    let alter = if !alter_text.is_empty() {
        parse_int(&alter_text).unwrap_or(0)
    } else {
        0
    };
    Some(12 * (octave + 1) + step_offset + alter)
}

fn sticking_from_lyrics(lyrics: &[String]) -> String {
    for raw in lyrics {
        let cleaned = raw.trim().to_uppercase();
        if cleaned.is_empty() {
            continue;
        }
        let core = cleaned.trim_matches(&['(', ')', '[', ']', '{', '}', '.'][..]);
        if matches!(core, "R" | "L" | "F") {
            return core.to_string();
        }
        let chars: Vec<char> = cleaned.chars().collect();
        if chars.len() <= 3
            && matches!(chars.first(), Some('R') | Some('L'))
            && chars.iter().all(|ch| matches!(ch, 'R' | 'L' | '.'))
        {
            return chars[0].to_string();
        }
    }
    String::new()
}

fn is_zip(data: &[u8]) -> bool {
    ZIP_MAGIC.iter().any(|magic| data.starts_with(magic))
}

// ---------------------------------------------------------------------------
// MXL extraction and XML loading
// ---------------------------------------------------------------------------

fn read_zip_entry<R: Read + Seek>(
    archive: &mut zip::ZipArchive<R>,
    index: usize,
) -> Option<Vec<u8>> {
    let mut file = archive.by_index(index).ok()?;
    let mut data = Vec::new();
    file.read_to_end(&mut data).ok()?;
    Some(data)
}

fn extract_mxl(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut archive = zip::ZipArchive::new(Cursor::new(data))
        .map_err(|error| format!("invalid MXL archive: {error}"))?;

    let mut names: Vec<String> = Vec::new();
    for index in 0..archive.len() {
        match archive.by_index(index) {
            Ok(file) => names.push(file.name().to_string()),
            Err(_) => names.push(String::new()),
        }
    }

    let mut lowered: BTreeMap<String, usize> = BTreeMap::new();
    for (index, name) in names.iter().enumerate() {
        lowered.insert(name.to_lowercase(), index);
    }

    let mut target: Option<usize> = None;
    if let Some(&container_index) = lowered.get("meta-inf/container.xml") {
        if let Some(container_bytes) = read_zip_entry(&mut archive, container_index) {
            if let Ok(text) = std::str::from_utf8(&container_bytes) {
                let cleaned = text.strip_prefix('\u{feff}').unwrap_or(text);
                let options = ParsingOptions {
                    allow_dtd: true,
                    ..Default::default()
                };
                if let Ok(document) = Document::parse_with_options(cleaned, options) {
                    for elem in document.descendants().filter(|node| {
                        node.is_element() && local_tag(*node) == "rootfile"
                    }) {
                        let full_path = elem.attribute("full-path").unwrap_or("").trim();
                        if full_path.is_empty() {
                            continue;
                        }
                        if let Some(index) = names.iter().position(|name| name == full_path) {
                            target = Some(index);
                            break;
                        }
                        if let Some(&index) = lowered.get(&full_path.to_lowercase()) {
                            target = Some(index);
                            break;
                        }
                    }
                }
            }
        }
    }

    if target.is_none() {
        for (index, name) in names.iter().enumerate() {
            let low = name.to_lowercase();
            if low.starts_with("meta-inf/") {
                continue;
            }
            if low.ends_with(".musicxml") || low.ends_with(".xml") {
                target = Some(index);
                break;
            }
        }
    }

    let target_index =
        target.ok_or_else(|| "MXL archive contains no MusicXML document".to_string())?;
    let target_name = names[target_index].clone();
    read_zip_entry(&mut archive, target_index)
        .ok_or_else(|| format!("MXL container references missing file '{target_name}'"))
}

fn parse_xml_bytes(
    raw: &[u8],
    profile: &KitProfile,
    name: &str,
    part: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    let text = std::str::from_utf8(raw)
        .map_err(|error| format!("invalid MusicXML: {error}"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let options = ParsingOptions {
        allow_dtd: true,
        ..Default::default()
    };
    let document = Document::parse_with_options(text, options)
        .map_err(|error| format!("invalid MusicXML: {error}"))?;
    parse_musicxml_root(document.root_element(), profile, name, part, source_path)
}

// ---------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct InstrumentInfo {
    name: String,
    midi_note: Option<i32>,
}

#[derive(Debug, Clone)]
struct PartInfo {
    #[allow(dead_code)]
    id: String,
    name: String,
    instruments: BTreeMap<String, InstrumentInfo>,
    channels: BTreeSet<i64>,
}

#[derive(Debug, Clone)]
struct ParsedMeasure {
    events: Vec<ChartEvent>,
    repeat_start: bool,
    repeat_end: Option<i64>,
    measure_repeat: Option<String>,
}

fn instrument_names(info: &PartInfo) -> String {
    let mut names: Vec<String> = info
        .instruments
        .values()
        .filter(|inst| !inst.name.is_empty())
        .map(|inst| inst.name.clone())
        .collect();
    names.push(info.name.clone());
    names.join(" ").to_lowercase()
}

fn count_unpitched<'a, 'input>(part_elem: Node<'a, 'input>) -> i64 {
    part_elem
        .descendants()
        .filter(|elem| {
            elem.is_element()
                && local_tag(*elem) == "note"
                && child(*elem, "unpitched").is_some()
        })
        .count() as i64
}

fn parse_part_list<'a, 'input>(
    root: Node<'a, 'input>,
) -> (
    BTreeMap<String, PartInfo>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let mut infos: BTreeMap<String, PartInfo> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut part_names: Vec<String> = Vec::new();

    let part_list = match child(root, "part-list") {
        Some(elem) => elem,
        None => return (infos, order, warnings, part_names),
    };

    for score_part in part_list
        .children()
        .filter(|c| c.is_element() && local_tag(*c) == "score-part")
    {
        let part_id = score_part
            .attribute("id")
            .unwrap_or("")
            .trim()
            .to_string();
        if part_id.is_empty() {
            continue;
        }
        let part_name = child_text(score_part, "part-name");
        part_names.push(part_name.clone());

        let mut instruments: BTreeMap<String, InstrumentInfo> = BTreeMap::new();
        let mut channels: BTreeSet<i64> = BTreeSet::new();

        for score_inst in score_part
            .children()
            .filter(|c| c.is_element() && local_tag(*c) == "score-instrument")
        {
            let inst_id = score_inst
                .attribute("id")
                .unwrap_or("")
                .trim()
                .to_string();
            if inst_id.is_empty() {
                continue;
            }
            let inst_name = child_text(score_inst, "instrument-name");
            instruments.insert(
                inst_id,
                InstrumentInfo {
                    name: inst_name,
                    midi_note: None,
                },
            );
        }

        for midi_inst in score_part
            .children()
            .filter(|c| c.is_element() && local_tag(*c) == "midi-instrument")
        {
            let inst_id = midi_inst
                .attribute("id")
                .unwrap_or("")
                .trim()
                .to_string();
            let channel_text = child_text(midi_inst, "midi-channel");
            if !channel_text.is_empty() {
                if let Some(channel) = parse_int(&channel_text) {
                    channels.insert(channel);
                }
            }
            let mut midi_note: Option<i32> = None;
            let unpitched_text = child_text(midi_inst, "midi-unpitched");
            if !unpitched_text.is_empty() {
                match parse_int(&unpitched_text) {
                    Some(value) if (1..=128).contains(&value) => {
                        midi_note = Some((value - 1) as i32);
                    }
                    _ => {
                        warnings.push(format!(
                            "ignored invalid midi-unpitched value '{}' for part '{}' instrument '{}' (expected 1..128)",
                            unpitched_text, part_id, inst_id
                        ));
                    }
                }
            }
            match instruments.get(&inst_id) {
                Some(existing) => {
                    let existing_name = existing.name.clone();
                    instruments.insert(
                        inst_id,
                        InstrumentInfo {
                            name: existing_name,
                            midi_note,
                        },
                    );
                }
                None => {
                    instruments.insert(
                        inst_id,
                        InstrumentInfo {
                            name: String::new(),
                            midi_note,
                        },
                    );
                }
            }
        }

        infos.insert(
            part_id.clone(),
            PartInfo {
                id: part_id.clone(),
                name: part_name,
                instruments,
                channels,
            },
        );
        order.push(part_id);
    }

    (infos, order, warnings, part_names)
}

fn select_part(
    part_infos: &BTreeMap<String, PartInfo>,
    part_order: &[String],
    part: Option<&str>,
    unpitched_counts: &BTreeMap<String, i64>,
) -> Result<(String, PartInfo), String> {
    let available = if part_order.is_empty() {
        "<none>".to_string()
    } else {
        part_order
            .iter()
            .map(|pid| {
                let info = &part_infos[pid];
                let display = if info.name.is_empty() {
                    pid.as_str()
                } else {
                    info.name.as_str()
                };
                format!("{pid} ({display})")
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    if let Some(raw) = part {
        let requested = raw.trim();
        if !requested.is_empty() {
            let requested_lower = requested.to_lowercase();
            let mut chosen: Option<String> = None;

            // 1. Exact id (case-insensitive).
            for pid in part_order {
                if pid.to_lowercase() == requested_lower {
                    chosen = Some(pid.clone());
                    break;
                }
            }
            // 2. 1-based numeric index.
            if chosen.is_none() && requested.chars().all(|ch| ch.is_ascii_digit()) {
                if let Ok(index) = requested.parse::<usize>() {
                    if index >= 1 && index <= part_order.len() {
                        chosen = Some(part_order[index - 1].clone());
                    }
                }
            }
            // 3. Substring of part id or part name (case-insensitive).
            if chosen.is_none() {
                for pid in part_order {
                    let info = &part_infos[pid];
                    if pid.to_lowercase().contains(&requested_lower)
                        || info.name.to_lowercase().contains(&requested_lower)
                    {
                        chosen = Some(pid.clone());
                        break;
                    }
                }
            }

            let chosen = chosen.ok_or_else(|| {
                format!(
                    "part '{}' not found in MusicXML; available parts: {}",
                    requested, available
                )
            })?;
            if unpitched_counts.get(&chosen).copied().unwrap_or(0) == 0 {
                let info = &part_infos[&chosen];
                let display = if info.name.is_empty() {
                    "unnamed"
                } else {
                    info.name.as_str()
                };
                return Err(format!(
                    "no unpitched percussion/drum part found in part '{}' ({})",
                    chosen, display
                ));
            }
            let info = part_infos[&chosen].clone();
            return Ok((chosen, info));
        }
    }

    let candidates: Vec<&String> = part_order
        .iter()
        .filter(|pid| unpitched_counts.get(*pid).copied().unwrap_or(0) > 0)
        .collect();
    if candidates.is_empty() {
        return Err(format!(
            "no unpitched percussion/drum part found in MusicXML; available parts: {available}"
        ));
    }

    let score = |pid: &str| -> (i32, i32, i64) {
        let info = &part_infos[pid];
        let names = instrument_names(info);
        let looks_like_drums =
            names.contains("drum") || names.contains("perc") || names.contains("kit");
        let channel_10 = info.channels.contains(&10);
        (
            if channel_10 { 1 } else { 0 },
            if looks_like_drums { 1 } else { 0 },
            unpitched_counts.get(pid).copied().unwrap_or(0),
        )
    };

    let mut best = candidates[0].clone();
    let mut best_score = score(best.as_str());
    for pid in &candidates[1..] {
        let current = score(pid.as_str());
        if current > best_score {
            best = (*pid).clone();
            best_score = current;
        }
    }
    let info = part_infos[&best].clone();
    Ok((best, info))
}

fn parse_musicxml_root<'a, 'input>(
    root: Node<'a, 'input>,
    profile: &KitProfile,
    name: &str,
    part: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    let root_tag = local_tag(root);
    if root_tag == "score-timewise" {
        return Err(
            "score-timewise MusicXML is not supported; convert it to score-partwise first"
                .to_string(),
        );
    }
    if root_tag != "score-partwise" {
        return Err(format!(
            "unsupported MusicXML root element '{}'",
            root_tag
        ));
    }

    let (mut part_infos, mut part_order, initial_warnings, part_list_names) =
        parse_part_list(root);

    let mut part_elems: BTreeMap<String, Vec<Node<'a, 'input>>> = BTreeMap::new();
    for elem in root
        .children()
        .filter(|c| c.is_element() && local_tag(*c) == "part")
    {
        let part_id = elem.attribute("id").unwrap_or("").trim().to_string();
        if part_id.is_empty() {
            continue;
        }
        part_elems.entry(part_id.clone()).or_default().push(elem);
        if !part_infos.contains_key(&part_id) {
            part_infos.insert(
                part_id.clone(),
                PartInfo {
                    id: part_id.clone(),
                    name: String::new(),
                    instruments: BTreeMap::new(),
                    channels: BTreeSet::new(),
                },
            );
            part_order.push(part_id);
        }
    }

    let mut flattened_elems: BTreeMap<String, Node<'a, 'input>> = BTreeMap::new();
    for pid in &part_order {
        if let Some(elems) = part_elems.get(pid) {
            if let Some(first) = elems.first() {
                flattened_elems.insert(pid.clone(), *first);
            }
        }
    }

    let mut unpitched_counts: BTreeMap<String, i64> = BTreeMap::new();
    for pid in &part_order {
        let count = part_elems
            .get(pid)
            .map(|elems| elems.iter().map(|elem| count_unpitched(*elem)).sum())
            .unwrap_or(0);
        unpitched_counts.insert(pid.clone(), count);
    }

    let (selected_id, selected_info) =
        select_part(&part_infos, &part_order, part, &unpitched_counts)?;
    let selected_part = flattened_elems
        .get(&selected_id)
        .copied()
        .ok_or_else(|| format!("MusicXML has no measure data for part '{selected_id}'"))?;
    let measure_elements: Vec<Node<'a, 'input>> = selected_part
        .children()
        .filter(|c| c.is_element() && local_tag(*c) == "measure")
        .collect();
    if measure_elements.is_empty() {
        return Err(format!(
            "MusicXML part '{selected_id}' contains no measures"
        ));
    }

    let mut warnings: Vec<String> = initial_warnings;
    let mut unmapped: BTreeMap<i32, i64> = BTreeMap::new();
    let mut unresolved_unpitched: i64 = 0;
    let mut unresolved_chords: i64 = 0;
    let mut fallback_used: i64 = 0;
    let mut grace_skipped: i64 = 0;
    let mut out_of_bar: i64 = 0;
    let mut negative_onsets: i64 = 0;
    let mut invalid_tempo: i64 = 0;
    let mut time_sig_changes: Vec<usize> = Vec::new();
    let mut duration_mismatches: Vec<String> = Vec::new();
    let mut invalid_duration_notes: i64 = 0;

    let mut divisions: i64 = 1;
    let mut time_sig: Option<(i32, i32)> = None;
    let mut bar_beats: f64 = 4.0;
    let mut tempo_bpm: Option<f64> = None;

    let mut parsed_measures: Vec<ParsedMeasure> = Vec::new();

    for (measure_index, measure_elem) in measure_elements.iter().copied().enumerate() {
        let measure_no = measure_index + 1;
        let mut raw_events: Vec<ChartEvent> = Vec::new();
        let mut cursor: f64 = 0.0;
        let mut max_pos: f64 = 0.0;
        let mut last_note_onset: Option<f64> = None;
        let mut repeat_start = false;
        let mut repeat_end: Option<i64> = None;
        let mut measure_repeat: Option<String> = None;

        for child_elem in measure_elem.children().filter(|c| c.is_element()) {
            let tag = local_tag(child_elem);
            match tag {
                "attributes" => {
                    if let Some(divisions_elem) = child(child_elem, "divisions") {
                        if let Some(raw) = divisions_elem.text() {
                            if !raw.is_empty() {
                                if let Some(parsed_divisions) = parse_int(raw) {
                                    if parsed_divisions > 0 {
                                        divisions = parsed_divisions;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(time_elem) = child(child_elem, "time") {
                        let beats_text = child_text(time_elem, "beats");
                        let beat_type_text = child_text(time_elem, "beat-type");
                        let beats = parse_beats_text(&beats_text);
                        let beat_type = parse_int(&beat_type_text);
                        let candidate = match (beats, beat_type) {
                            (Some(beats), Some(beat_type)) if beat_type >= 1 => {
                                match (
                                    i32::try_from(beats).ok(),
                                    i32::try_from(beat_type).ok(),
                                ) {
                                    (Some(beats), Some(beat_type)) => {
                                        Some((beats, beat_type))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        if let Some(candidate) = candidate {
                            match time_sig {
                                None => {
                                    time_sig = Some(candidate);
                                    bar_beats =
                                        beats_per_bar(candidate.0, candidate.1);
                                }
                                Some(existing) => {
                                    if candidate != existing {
                                        time_sig_changes.push(measure_no);
                                    }
                                }
                            }
                        } else if !beats_text.is_empty() || !beat_type_text.is_empty() {
                            duration_mismatches.push(format!(
                                "measure {} has invalid time signature '{}'/'{}' (ignored)",
                                measure_no, beats_text, beat_type_text
                            ));
                        }
                    }
                }
                "sound" => {
                    if tempo_bpm.is_none() {
                        if let Some(tempo_text) = child_elem.attribute("tempo") {
                            match tempo_text.trim().parse::<f64>() {
                                Err(_) => invalid_tempo += 1,
                                Ok(candidate_tempo) => {
                                    if candidate_tempo.is_finite()
                                        && candidate_tempo > 0.0
                                    {
                                        tempo_bpm = Some(candidate_tempo);
                                    } else {
                                        invalid_tempo += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                "direction" => {
                    if tempo_bpm.is_none() {
                        for sub in child_elem.descendants() {
                            if !sub.is_element() || local_tag(sub) != "sound" {
                                continue;
                            }
                            let tempo_text = match sub.attribute("tempo") {
                                Some(text) => text,
                                None => continue,
                            };
                            match tempo_text.trim().parse::<f64>() {
                                Err(_) => invalid_tempo += 1,
                                Ok(candidate_tempo) => {
                                    if candidate_tempo.is_finite()
                                        && candidate_tempo > 0.0
                                    {
                                        tempo_bpm = Some(candidate_tempo);
                                    } else {
                                        invalid_tempo += 1;
                                    }
                                }
                            }
                            if tempo_bpm.is_some() {
                                break;
                            }
                        }
                    }
                }
                "backup" => {
                    let duration_div = child(child_elem, "duration")
                        .and_then(|elem| elem.text())
                        .and_then(parse_int)
                        .unwrap_or(0);
                    cursor -= duration_div as f64;
                }
                "forward" => {
                    let duration_div = child(child_elem, "duration")
                        .and_then(|elem| elem.text())
                        .and_then(parse_int)
                        .unwrap_or(0);
                    cursor += duration_div as f64;
                    if cursor > max_pos {
                        max_pos = cursor;
                    }
                }
                "barline" => {
                    for rep in child_elem
                        .children()
                        .filter(|c| c.is_element() && local_tag(*c) == "repeat")
                    {
                        let direction = rep
                            .attribute("direction")
                            .unwrap_or("")
                            .trim()
                            .to_lowercase();
                        if direction == "forward" {
                            repeat_start = true;
                        } else if direction == "backward" {
                            let times_text = rep
                                .attribute("times")
                                .unwrap_or("")
                                .trim()
                                .to_string();
                            let mut times = if !times_text.is_empty() {
                                parse_int(&times_text).unwrap_or(2)
                            } else {
                                2
                            };
                            if times < 1 {
                                times = 2;
                            }
                            if repeat_end.map(|existing| times > existing).unwrap_or(true) {
                                repeat_end = Some(times);
                            }
                        }
                    }
                }
                "measure-repeat" => {
                    let repeat_type = child_elem
                        .attribute("type")
                        .unwrap_or("")
                        .trim()
                        .to_lowercase();
                    if repeat_type != "stop" {
                        let text = child_elem.text().unwrap_or("").trim();
                        measure_repeat = Some(if text.is_empty() {
                            "1".to_string()
                        } else {
                            text.to_string()
                        });
                    }
                }
                "note" => {
                    let is_chord = child(child_elem, "chord").is_some();
                    let is_grace = child(child_elem, "grace").is_some();
                    if is_grace {
                        grace_skipped += 1;
                        continue;
                    }

                    let mut duration_div: Option<i64> = None;
                    if let Some(duration_elem) = child(child_elem, "duration") {
                        if let Some(raw) = duration_elem.text() {
                            if !raw.is_empty() {
                                duration_div = parse_int(raw);
                            }
                        }
                    }

                    if let Some(rest_elem) = child(child_elem, "rest") {
                        if duration_div.is_none() {
                            let measure_attr = rest_elem
                                .attribute("measure")
                                .unwrap_or("")
                                .trim()
                                .to_lowercase();
                            if matches!(measure_attr.as_str(), "yes" | "true" | "1") {
                                let bar_div = (bar_beats * divisions as f64).max(0.0);
                                let remaining = bar_div - cursor;
                                duration_div =
                                    Some(remaining.max(0.0).round_ties_even() as i64);
                            } else {
                                duration_div = Some(0);
                            }
                        }
                        if !is_chord {
                            cursor += duration_div.unwrap_or(0) as f64;
                            if cursor > max_pos {
                                max_pos = cursor;
                            }
                        }
                        continue;
                    }

                    let duration_div = match duration_div {
                        Some(value) => value,
                        None => {
                            invalid_duration_notes += 1;
                            0
                        }
                    };

                    let onset_div;
                    if is_chord {
                        match last_note_onset {
                            Some(onset) => onset_div = onset,
                            None => {
                                unresolved_chords += 1;
                                onset_div = cursor;
                            }
                        }
                    } else {
                        onset_div = cursor;
                        last_note_onset = Some(cursor);
                        cursor += duration_div as f64;
                        if cursor > max_pos {
                            max_pos = cursor;
                        }
                    }

                    let mut instrument_id = String::new();
                    if let Some(instrument_elem) = child(child_elem, "instrument") {
                        instrument_id = instrument_elem
                            .attribute("id")
                            .unwrap_or("")
                            .trim()
                            .to_string();
                    }
                    let instrument_info = if !instrument_id.is_empty() {
                        selected_info.instruments.get(&instrument_id)
                    } else {
                        None
                    };
                    let mut instrument_name = instrument_info
                        .map(|info| info.name.clone())
                        .unwrap_or_default();
                    if instrument_name.is_empty() {
                        let names: Vec<String> = selected_info
                            .instruments
                            .values()
                            .filter(|inst| !inst.name.is_empty())
                            .map(|inst| inst.name.clone())
                            .collect();
                        if names.len() == 1 {
                            instrument_name = names[0].clone();
                        }
                    }

                    let mut midi_note: Option<i64> = None;
                    let mut used_fallback = false;
                    if let Some(info) = instrument_info {
                        if let Some(note) = info.midi_note {
                            midi_note = Some(note as i64);
                        }
                    }
                    if midi_note.is_none() {
                        let unpitched_elem = child(child_elem, "unpitched");
                        let pitch_elem = child(child_elem, "pitch");
                        if let Some(unpitched_elem) = unpitched_elem {
                            let name_for_lookup = if !instrument_name.is_empty() {
                                instrument_name.as_str()
                            } else {
                                selected_info.name.as_str()
                            };
                            midi_note = midi_note_from_name(name_for_lookup);
                            if midi_note.is_none() {
                                let step = child_text(unpitched_elem, "display-step");
                                let octave =
                                    child_text(unpitched_elem, "display-octave");
                                midi_note =
                                    midi_note_from_display(&step, &octave);
                            }
                            if midi_note.is_some() {
                                used_fallback = true;
                            }
                        } else if let Some(pitch_elem) = pitch_elem {
                            midi_note = midi_from_pitch(pitch_elem);
                        }
                    }

                    let midi_note = match midi_note {
                        Some(note) if (0..=127).contains(&note) => note as i32,
                        _ => {
                            unresolved_unpitched += 1;
                            continue;
                        }
                    };

                    let spec = profile.lookup_note(midi_note);
                    if spec.group == "unmapped" {
                        *unmapped.entry(midi_note).or_insert(0) += 1;
                        continue;
                    }
                    if used_fallback {
                        fallback_used += 1;
                    }

                    let mut beat_offset =
                        round_digits(onset_div / divisions as f64, 9);
                    if onset_div < 0.0 || beat_offset < 0.0 {
                        negative_onsets += 1;
                        beat_offset = 0.0;
                    }
                    if beat_offset >= bar_beats - 1e-6 {
                        out_of_bar += 1;
                        continue;
                    }

                    let mut lyrics: Vec<String> = Vec::new();
                    for lyric in child_elem
                        .children()
                        .filter(|c| c.is_element() && local_tag(*c) == "lyric")
                    {
                        let lyric_text = child_text(lyric, "text");
                        if !lyric_text.is_empty() {
                            lyrics.push(lyric_text);
                        }
                    }
                    let mut sticking = sticking_from_lyrics(&lyrics);
                    if sticking.is_empty() {
                        sticking = if spec.group == "kick"
                            || spec.pad.to_lowercase().contains("pedal")
                        {
                            "F".to_string()
                        } else {
                            "R".to_string()
                        };
                    }

                    let mut accent = false;
                    if let Some(notations) = child(child_elem, "notations") {
                        for elem in notations.descendants() {
                            if !elem.is_element() || local_tag(elem) != "articulations" {
                                continue;
                            }
                            for articulation in
                                elem.children().filter(|c| c.is_element())
                            {
                                if matches!(
                                    local_tag(articulation),
                                    "accent" | "strong-accent" | "marcato"
                                ) {
                                    accent = true;
                                }
                            }
                        }
                    }

                    let mut ghost = false;
                    if let Some(notehead_elem) = child(child_elem, "notehead") {
                        let parentheses = notehead_elem
                            .attribute("parentheses")
                            .unwrap_or("")
                            .trim()
                            .to_lowercase();
                        if matches!(parentheses.as_str(), "yes" | "true" | "1") {
                            ghost = true;
                        }
                    }

                    let duration_beats =
                        round_digits((duration_div as f64 / divisions as f64).max(0.0), 9);
                    let event = ChartEvent {
                        bar: 0,
                        beat_offset,
                        target_group: spec.group,
                        target_pad: spec.pad,
                        sticking,
                        accent,
                        ghost,
                        midi_note,
                        velocity: None,
                        duration_beats,
                    };
                    if event.validate().is_ok() {
                        raw_events.push(event);
                    } else {
                        unresolved_unpitched += 1;
                    }
                }
                _ => {}
            }
        }

        let expected_beats = bar_beats;
        let actual_beats = max_pos / divisions as f64;
        if (actual_beats - expected_beats).abs() > 1e-3 {
            duration_mismatches.push(format!(
                "measure {} lasts {} beat(s), expected {}",
                measure_no,
                format_g(actual_beats),
                format_g(expected_beats)
            ));
        }

        parsed_measures.push(ParsedMeasure {
            events: raw_events,
            repeat_start,
            repeat_end,
            measure_repeat,
        });
    }

    // Approximate <measure-repeat> by copying the previous measure.
    let mut measure_repeat_notes: Vec<usize> = Vec::new();
    for index in 0..parsed_measures.len() {
        if parsed_measures[index].measure_repeat.is_none() {
            continue;
        }
        if index == 0 {
            warnings
                .push("measure-repeat at measure 1 ignored (no previous measure)".to_string());
            parsed_measures[index].measure_repeat = None;
            continue;
        }
        let previous_events = parsed_measures[index - 1].events.clone();
        parsed_measures[index].events = previous_events;
        measure_repeat_notes.push(index + 1);
        parsed_measures[index].measure_repeat = None;
    }

    // Expand simple (non-nested) repeats.
    let mut expanded: Vec<Vec<ChartEvent>> = Vec::new();
    let mut repeat_expansions: Vec<(usize, i64)> = Vec::new();
    let mut nested_repeat_measures: Vec<usize> = Vec::new();
    let mut open_start: Option<usize> = None;
    for index in 0..parsed_measures.len() {
        let measure_no = index + 1;
        let repeat_start = parsed_measures[index].repeat_start;
        let repeat_end = parsed_measures[index].repeat_end;
        if repeat_start {
            if open_start.is_some() {
                nested_repeat_measures.push(measure_no);
            }
            open_start = Some(expanded.len());
        }
        expanded.push(parsed_measures[index].events.clone());
        if let Some(repeat_end) = repeat_end {
            let times = repeat_end.max(1);
            let start = open_start.unwrap_or(0);
            let segment = expanded[start..].to_vec();
            let extra = times - 1;
            if extra > 0 && !segment.is_empty() {
                for _ in 0..extra {
                    expanded.extend(segment.iter().cloned());
                }
                repeat_expansions.push((measure_no, times));
            }
            open_start = None;
        }
        parsed_measures[index].repeat_end = None;
    }

    let mut events: Vec<ChartEvent> = Vec::new();
    for (bar_index, block) in expanded.iter().enumerate() {
        for event in block {
            let mut event = event.clone();
            event.bar = bar_index as i32;
            events.push(event);
        }
    }
    events.sort_by(|left, right| {
        left.bar
            .cmp(&right.bar)
            .then_with(|| {
                left.beat_offset
                    .partial_cmp(&right.beat_offset)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| left.midi_note.cmp(&right.midi_note))
            .then_with(|| left.target_group.cmp(&right.target_group))
            .then_with(|| left.target_pad.cmp(&right.target_pad))
    });
    let bars = expanded.len().max(1) as i32;

    // Resolve default time signature after parsing (first seen wins).
    let (time_sig_num, time_sig_den) = time_sig.unwrap_or((4, 4));

    // Warnings summary.
    if !unmapped.is_empty() {
        let total: i64 = unmapped.values().sum();
        let breakdown = unmapped
            .iter()
            .map(|(note, count)| format!("{note} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "skipped {total} unmapped note(s): {breakdown}"
        ));
    }
    if unresolved_unpitched > 0 {
        warnings.push(format!(
            "skipped {unresolved_unpitched} unpitched note(s) without a usable instrument mapping"
        ));
    }
    if unresolved_chords > 0 {
        warnings.push(format!(
            "skipped chord onset(s) without a preceding note x{unresolved_chords}"
        ));
    }
    if fallback_used > 0 {
        warnings.push(format!(
            "used instrument-name/position fallback for {fallback_used} note(s) without midi-unpitched"
        ));
    }
    if grace_skipped > 0 {
        warnings.push(format!("skipped {grace_skipped} grace note(s)"));
    }
    if invalid_duration_notes > 0 {
        warnings.push(format!(
            "treated {invalid_duration_notes} note(s) without duration as zero-length"
        ));
    }
    if out_of_bar > 0 {
        warnings.push(format!(
            "skipped {out_of_bar} note(s) starting at or beyond the end of a bar"
        ));
    }
    if negative_onsets > 0 {
        warnings.push(format!(
            "clamped {negative_onsets} negative note onset(s) to beat 0"
        ));
    }
    if invalid_tempo > 0 {
        warnings.push(format!(
            "ignored {invalid_tempo} invalid tempo value(s)"
        ));
    }
    if !time_sig_changes.is_empty() {
        let nums = time_sig_changes
            .iter()
            .take(8)
            .map(|no| no.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let suffix_text = if time_sig_changes.len() > 8 {
            format!(" (and {} more)", time_sig_changes.len() - 8)
        } else {
            String::new()
        };
        warnings.push(format!(
            "time signature change at measure {nums}{suffix_text} ignored (keeping {time_sig_num}/{time_sig_den})"
        ));
    }
    if !duration_mismatches.is_empty() {
        warnings.extend(duration_mismatches.iter().take(8).cloned());
        if duration_mismatches.len() > 8 {
            warnings.push(format!(
                "and {} more measure duration warnings",
                duration_mismatches.len() - 8
            ));
        }
    }
    if !measure_repeat_notes.is_empty() {
        let nums = measure_repeat_notes
            .iter()
            .take(8)
            .map(|no| no.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "measure-repeat at measure {nums} approximated by copying the previous measure"
        ));
    }
    if !repeat_expansions.is_empty() {
        let detail = repeat_expansions
            .iter()
            .take(8)
            .map(|(no, times)| format!("measure {no} x{times}"))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!("expanded repeat ending at {detail}"));
    }
    if !nested_repeat_measures.is_empty() {
        let nums = nested_repeat_measures
            .iter()
            .take(8)
            .map(|no| no.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "nested repeats flattened at measure {nums} (not fully supported)"
        ));
    }

    let offsets: Vec<f64> = events.iter().map(|event| event.beat_offset).collect();
    let subdivisions = infer_subdivisions(&offsets, 4, 48)?;

    let explicit_name = name.trim().to_string();
    let mut work_title = String::new();
    if let Some(work_elem) = child(root, "work") {
        work_title = child_text(work_elem, "work-title");
    }
    let movement_title = child_text(root, "movement-title");
    let first_part_name = part_list_names
        .iter()
        .find(|pname| !pname.is_empty())
        .cloned()
        .unwrap_or_default();
    let fallback_name = source_path
        .map(|path| {
            Path::new(path)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_default();

    let resolved_name = [
        explicit_name,
        work_title,
        movement_title,
        selected_info.name.clone(),
        first_part_name,
        fallback_name,
    ]
    .into_iter()
    .find(|candidate| !candidate.is_empty())
    .unwrap_or_else(|| "musicxml chart".to_string());

    let chart = Chart {
        name: resolved_name,
        description: String::new(),
        time_sig_num,
        time_sig_den,
        bars,
        subdivisions_per_beat: subdivisions,
        events,
        tempo_bpm,
        book: String::new(),
        page: None,
        source: "musicxml".to_string(),
        source_path: source_path.map(|path| path.to_string()),
        tags: Vec::new(),
        notes: String::new(),
        id: String::new(),
    };

    Ok((chart, warnings))
}

/// Parse a MusicXML document passed as a string.
///
/// *name* overrides the title when non-empty. *part* selects a part by id,
/// 1-based index or id/name substring (case-insensitive). *source_path* is
/// used for the naming fallback and stored on the resulting chart.
pub fn parse_musicxml_text(
    text: &str,
    profile: &KitProfile,
    name: &str,
    part: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    parse_xml_bytes(text.as_bytes(), profile, name, part, source_path)
}

/// Parse a MusicXML `.musicxml`/`.xml` path or an `.mxl` compressed archive.
///
/// When a file has an `.mxl` suffix or starts with zip magic it is treated as
/// an MXL container; otherwise it is parsed as XML text. The path string is
/// stored on the resulting chart as `source_path`.
pub fn parse_musicxml_chart(
    path: &Path,
    profile: &KitProfile,
    name: &str,
    part: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    if !path.exists() {
        return Err(format!("MusicXML file not found: {}", path.display()));
    }
    let raw = fs::read(path)
        .map_err(|error| format!("failed to read MusicXML file {}: {error}", path.display()))?;
    let is_mxl = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("mxl"))
        .unwrap_or(false);
    let xml_bytes = if is_mxl || is_zip(&raw) {
        extract_mxl(&raw)?
    } else {
        raw
    };
    let source_path = path.to_string_lossy().into_owned();
    parse_xml_bytes(
        &xml_bytes,
        profile,
        name,
        part,
        Some(source_path.as_str()),
    )
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

fn is_cymbal_group(group: &str) -> bool {
    let lowered = group.trim().to_lowercase();
    lowered == "hihat"
        || lowered == "ride"
        || lowered.starts_with("crash")
        || lowered.contains("cymbal")
}

fn display_position(group: &str) -> (&'static str, &'static str) {
    match group.trim().to_lowercase().as_str() {
        "kick" => ("F", "4"),
        "snare" => ("C", "5"),
        "hihat" => ("G", "5"),
        "ride" => ("F", "5"),
        value if value.starts_with("crash") => ("A", "5"),
        "tom1" => ("D", "5"),
        "tom2" => ("E", "5"),
        "tom3" => ("B", "4"),
        _ => ("C", "5"),
    }
}

fn title_case(text: &str) -> String {
    let mut result = String::new();
    let mut start_of_word = true;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            if start_of_word {
                for upper in ch.to_uppercase() {
                    result.push(upper);
                }
            } else {
                for lower in ch.to_lowercase() {
                    result.push(lower);
                }
            }
            start_of_word = false;
        } else {
            result.push(ch);
            start_of_word = true;
        }
    }
    result
}

fn instrument_label(group: &str, pad: &str) -> String {
    let base = if !pad.is_empty() {
        pad
    } else if !group.is_empty() {
        group
    } else {
        "Percussion"
    };
    let replaced = base.replace('_', " ");
    let trimmed = replaced.trim();
    if trimmed.is_empty() {
        "Percussion".to_string()
    } else {
        title_case(trimmed)
    }
}

fn musicxml_type(duration_beats: f64) -> Option<&'static str> {
    for (beats, type_name) in NOTE_TYPES.iter() {
        if (duration_beats - beats).abs() <= 1e-6 {
            return Some(type_name);
        }
    }
    None
}

struct XmlElem {
    tag: String,
    attrs: Vec<(String, String)>,
    text: Option<String>,
    children: Vec<XmlElem>,
}

impl XmlElem {
    fn new(tag: &str) -> Self {
        Self {
            tag: tag.to_string(),
            attrs: Vec::new(),
            text: None,
            children: Vec::new(),
        }
    }

    fn attr(mut self, name: &str, value: impl Into<String>) -> Self {
        self.attrs.push((name.to_string(), value.into()));
        self
    }

    fn text(mut self, value: impl Into<String>) -> Self {
        self.text = Some(value.into());
        self
    }

    fn sub(&mut self, child: XmlElem) {
        self.children.push(child);
    }
}

fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn escape_attr(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\r', "&#13;")
        .replace('\n', "&#10;")
        .replace('\t', "&#09;")
}

fn serialize_xml(elem: &XmlElem, depth: usize, out: &mut Vec<String>) {
    let indent = "  ".repeat(depth);
    let mut attrs = String::new();
    for (name, value) in &elem.attrs {
        attrs.push(' ');
        attrs.push_str(name);
        attrs.push_str("=\"");
        attrs.push_str(&escape_attr(value));
        attrs.push('"');
    }
    let has_children = !elem.children.is_empty();
    let has_text = elem
        .text
        .as_ref()
        .map(|text| !text.is_empty())
        .unwrap_or(false);
    if !has_children && !has_text {
        out.push(format!("{indent}<{}{}/>", elem.tag, attrs));
    } else if !has_children {
        out.push(format!(
            "{indent}<{}{}>{}</{}>",
            elem.tag,
            attrs,
            escape_text(elem.text.as_deref().unwrap_or("")),
            elem.tag
        ));
    } else {
        out.push(format!("{indent}<{}{}>", elem.tag, attrs));
        for child in &elem.children {
            serialize_xml(child, depth + 1, out);
        }
        out.push(format!("{indent}</{}>", elem.tag));
    }
}

/// Serialize *chart* to a compact ``score-partwise`` MusicXML 4.0 document.
///
/// ``P1`` is a single drum part with one ``P1-I<n>`` score/midi instrument per
/// unique ``(target_group, target_pad, midi_note)`` target. Each bar puts every
/// instrument in its own voice separated by ``<backup>`` elements so
/// simultaneous hits round-trip through the importer. Sticking is written as a
/// ``<lyric>``, accents as ``<accent/>`` articulations and ghost notes via
/// ``<notehead parentheses="yes">``. Empty bars emit a measure rest and the
/// chart is validated first, returning a clear error on invalid input.
pub fn emit_musicxml(chart: &Chart) -> Result<String, String> {
    chart.validate()?;
    let bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den);

    let offsets: Vec<f64> = chart.events.iter().map(|event| event.beat_offset).collect();
    let mut divisions = chart.subdivisions_per_beat;
    if !offsets.is_empty()
        && offsets.iter().any(|offset| {
            let scaled = *offset * divisions as f64;
            (scaled - scaled.round_ties_even()).abs() > 1e-4
        })
    {
        divisions = infer_subdivisions(&offsets, chart.subdivisions_per_beat, 96)?;
    }
    let bar_div = ((bar_beats * divisions as f64).round_ties_even() as i64).max(1);

    let mut unique_targets: Vec<(String, String, i32)> = chart
        .events
        .iter()
        .map(|event| {
            (
                event.target_group.clone(),
                event.target_pad.clone(),
                event.midi_note,
            )
        })
        .collect();
    unique_targets.sort_by(|left, right| {
        left.2
            .cmp(&right.2)
            .then_with(|| left.0.cmp(&right.0))
            .then_with(|| left.1.cmp(&right.1))
    });
    unique_targets.dedup();

    let instruments: Vec<((String, String, i32), String)> = unique_targets
        .into_iter()
        .enumerate()
        .map(|(index, target)| (target, format!("P1-I{}", index + 1)))
        .collect();
    let instrument_map: BTreeMap<(String, String, i32), String> = instruments
        .iter()
        .map(|(target, inst_id)| (target.clone(), inst_id.clone()))
        .collect();
    let voice_by_inst: BTreeMap<String, usize> = instruments
        .iter()
        .enumerate()
        .map(|(index, (_, inst_id))| (inst_id.clone(), index + 1))
        .collect();

    let mut root = XmlElem::new("score-partwise").attr("version", "4.0");
    if !chart.name.is_empty() {
        let mut work = XmlElem::new("work");
        work.sub(XmlElem::new("work-title").text(chart.name.clone()));
        root.sub(work);
    }

    let mut part_list = XmlElem::new("part-list");
    let mut score_part = XmlElem::new("score-part").attr("id", "P1");
    score_part.sub(XmlElem::new("part-name").text("Drums"));
    for ((group, pad, _midi_note), inst_id) in &instruments {
        let mut score_inst = XmlElem::new("score-instrument").attr("id", inst_id.clone());
        score_inst.sub(
            XmlElem::new("instrument-name").text(instrument_label(group, pad)),
        );
        score_part.sub(score_inst);
    }
    for ((_, _, midi_note), inst_id) in &instruments {
        let mut midi_inst = XmlElem::new("midi-instrument").attr("id", inst_id.clone());
        midi_inst.sub(XmlElem::new("midi-channel").text("10"));
        midi_inst.sub(XmlElem::new("midi-program").text("1"));
        midi_inst.sub(XmlElem::new("midi-unpitched").text((*midi_note + 1).to_string()));
        score_part.sub(midi_inst);
    }
    part_list.sub(score_part);
    root.sub(part_list);

    let mut part = XmlElem::new("part").attr("id", "P1");
    for bar in 0..chart.bars {
        let mut measure = XmlElem::new("measure").attr("number", (bar + 1).to_string());
        if bar == 0 {
            let mut attributes = XmlElem::new("attributes");
            attributes.sub(XmlElem::new("divisions").text(divisions.to_string()));
            let mut time = XmlElem::new("time");
            time.sub(XmlElem::new("beats").text(chart.time_sig_num.to_string()));
            time.sub(
                XmlElem::new("beat-type").text(chart.time_sig_den.to_string()),
            );
            attributes.sub(time);
            let mut clef = XmlElem::new("clef");
            clef.sub(XmlElem::new("sign").text("percussion"));
            attributes.sub(clef);
            measure.sub(attributes);
            if let Some(tempo_bpm) = chart.tempo_bpm {
                measure.sub(XmlElem::new("sound").attr("tempo", format_g(tempo_bpm)));
            }
        }

        let mut bar_events: Vec<(&ChartEvent, String)> = chart
            .events
            .iter()
            .filter(|event| event.bar == bar)
            .map(|event| {
                let target = (
                    event.target_group.clone(),
                    event.target_pad.clone(),
                    event.midi_note,
                );
                let inst_id = instrument_map
                    .get(&target)
                    .cloned()
                    .unwrap_or_else(|| "P1-I1".to_string());
                (event, inst_id)
            })
            .collect();
        bar_events.sort_by(|(left_event, left_inst), (right_event, right_inst)| {
            let left_onset =
                (left_event.beat_offset * divisions as f64).round_ties_even() as i64;
            let right_onset =
                (right_event.beat_offset * divisions as f64).round_ties_even() as i64;
            left_onset
                .cmp(&right_onset)
                .then_with(|| left_inst.cmp(right_inst))
                .then_with(|| {
                    left_event
                        .duration_beats
                        .partial_cmp(&right_event.duration_beats)
                        .unwrap_or(Ordering::Equal)
                })
        });

        if bar_events.is_empty() {
            let mut rest_note = XmlElem::new("note");
            rest_note.sub(XmlElem::new("rest").attr("measure", "yes"));
            rest_note.sub(XmlElem::new("duration").text(bar_div.to_string()));
            rest_note.sub(XmlElem::new("voice").text("1"));
            measure.sub(rest_note);
            part.sub(measure);
            continue;
        }

        let mut by_instrument: BTreeMap<String, Vec<&ChartEvent>> = BTreeMap::new();
        for (event, inst_id) in &bar_events {
            by_instrument
                .entry(inst_id.clone())
                .or_default()
                .push(*event);
        }
        let mut voice_keys: Vec<String> = by_instrument.keys().cloned().collect();
        voice_keys.sort_by_key(|inst_id| {
            *voice_by_inst.get(inst_id).unwrap_or(&usize::MAX)
        });

        for (voice_pos, inst_id) in voice_keys.iter().enumerate() {
            let voice = *voice_by_inst.get(inst_id).unwrap_or(&1);
            let mut cursor_div: i64 = 0;
            let events_for_inst = &by_instrument[inst_id];
            for event in events_for_inst {
                let mut onset =
                    (event.beat_offset * divisions as f64).round_ties_even() as i64;
                onset = onset.clamp(0, bar_div - 1);
                let mut duration_div =
                    ((event.duration_beats * divisions as f64).round_ties_even() as i64)
                        .max(1);
                duration_div = duration_div.min(bar_div - onset);

                if onset > cursor_div {
                    let mut forward = XmlElem::new("forward");
                    forward
                        .sub(XmlElem::new("duration").text((onset - cursor_div).to_string()));
                    measure.sub(forward);
                } else if onset < cursor_div {
                    let mut backup = XmlElem::new("backup");
                    backup
                        .sub(XmlElem::new("duration").text((cursor_div - onset).to_string()));
                    measure.sub(backup);
                }

                let mut note = XmlElem::new("note");
                let (step, octave) = display_position(&event.target_group);
                let mut unpitched = XmlElem::new("unpitched");
                unpitched.sub(XmlElem::new("display-step").text(step));
                unpitched.sub(XmlElem::new("display-octave").text(octave));
                note.sub(unpitched);
                note.sub(XmlElem::new("duration").text(duration_div.to_string()));
                note.sub(XmlElem::new("instrument").attr("id", inst_id.clone()));
                note.sub(XmlElem::new("voice").text(voice.to_string()));
                if let Some(type_name) = musicxml_type(event.duration_beats) {
                    note.sub(XmlElem::new("type").text(type_name));
                }
                let mut notehead = XmlElem::new("notehead").text(
                    if is_cymbal_group(&event.target_group) {
                        "x"
                    } else {
                        "normal"
                    },
                );
                if event.ghost {
                    notehead = notehead.attr("parentheses", "yes");
                }
                note.sub(notehead);
                if event.accent {
                    let mut notations = XmlElem::new("notations");
                    let mut articulations = XmlElem::new("articulations");
                    articulations.sub(XmlElem::new("accent"));
                    notations.sub(articulations);
                    note.sub(notations);
                }
                if !event.sticking.is_empty() {
                    let mut lyric = XmlElem::new("lyric").attr("number", "1");
                    lyric.sub(XmlElem::new("syllabic").text("single"));
                    lyric.sub(XmlElem::new("text").text(event.sticking.clone()));
                    note.sub(lyric);
                }
                measure.sub(note);
                cursor_div = onset + duration_div;
            }
            if cursor_div < bar_div {
                let mut forward = XmlElem::new("forward");
                forward
                    .sub(XmlElem::new("duration").text((bar_div - cursor_div).to_string()));
                measure.sub(forward);
            }
            if voice_pos < voice_keys.len() - 1 {
                let mut backup = XmlElem::new("backup");
                backup.sub(XmlElem::new("duration").text(bar_div.to_string()));
                measure.sub(backup);
            }
        }

        part.sub(measure);
    }
    root.sub(part);

    let mut lines: Vec<String> = Vec::new();
    serialize_xml(&root, 0, &mut lines);
    Ok(format!("{}\n{}\n", XML_DECLARATION, lines.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::model::ChartEvent;
    use crate::profiles::load_builtin_profile;
    use std::io::Write;

    fn profile() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn signature(event: &ChartEvent) -> (i32, i64, String, i32, String, bool, bool) {
        (
            event.bar,
            (event.beat_offset * 1_000_000.0).round() as i64,
            event.target_group.clone(),
            event.midi_note,
            event.sticking.clone(),
            event.accent,
            event.ghost,
        )
    }

    fn build_mxl(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut cursor);
            for (name, contents) in entries {
                writer
                    .start_file(*name, zip::write::SimpleFileOptions::default())
                    .unwrap();
                writer.write_all(contents).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    const BASIC_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Practice Groove</work-title></work>
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
      <score-instrument id="P1-I1"><instrument-name>Piano</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-unpitched>61</midi-unpitched></midi-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>Drum Kit</part-name>
      <score-instrument id="P2-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P2-I2"><instrument-name>Kick</instrument-name></score-instrument>
      <score-instrument id="P2-I3"><instrument-name>Closed Hi-Hat</instrument-name></score-instrument>
      <midi-instrument id="P2-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
      <midi-instrument id="P2-I2"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
      <midi-instrument id="P2-I3"><midi-channel>10</midi-channel><midi-unpitched>43</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign></clef>
      </attributes>
      <direction><sound tempo="132"/></direction>
      <note>
        <unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I3"/>
        <lyric number="1"><text>R</text></lyric>
        <notations><articulations><accent/></articulations></notations>
      </note>
      <note>
        <chord/>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I2"/>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I1"/>
        <notehead parentheses="yes">normal</notehead>
        <lyric number="1"><text>L</text></lyric>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>2</duration>
        <instrument id="P2-I1"/>
      </note>
      <note><grace/><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><instrument id="P2-I1"/></note>
      <note><rest/><duration>2</duration></note>
    </measure>
    <measure number="2">
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>8</duration>
        <instrument id="P2-I1"/>
      </note>
    </measure>
  </part>
</score-partwise>
"#;

    #[test]
    fn parses_drum_part_maps_events_and_flags() {
        let profile = profile();
        let (chart, warnings) =
            parse_musicxml_text(BASIC_XML, &profile, "", None, None).unwrap();
        assert_eq!(chart.name, "Practice Groove");
        assert_eq!(chart.source, "musicxml");
        assert_eq!(chart.description, "");
        assert_eq!(chart.time_sig_num, 4);
        assert_eq!(chart.time_sig_den, 4);
        assert_eq!(chart.bars, 2);
        assert_eq!(chart.tempo_bpm, Some(132.0));
        assert_eq!(chart.subdivisions_per_beat, 4);
        assert!(chart.source_path.is_none());
        assert_eq!(chart.events.len(), 5);
        assert!(chart.validate().is_ok());

        let bar0: Vec<&ChartEvent> =
            chart.events.iter().filter(|e| e.bar == 0).collect();
        assert_eq!(
            bar0.iter()
                .map(|e| (e.beat_offset, e.target_group.as_str(), e.sticking.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (0.0, "kick", "F"),
                (0.0, "hihat", "R"),
                (1.0, "snare", "L"),
                (2.0, "snare", "R"),
            ]
        );
        let hihat = bar0
            .iter()
            .find(|e| e.target_group == "hihat")
            .unwrap();
        assert_eq!(hihat.midi_note, 42);
        assert_eq!(hihat.target_pad, "hihat_closed_bow");
        assert!(hihat.accent);
        assert!(!hihat.ghost);
        assert_eq!(hihat.duration_beats, 1.0);
        let ghost_snare = bar0
            .iter()
            .find(|e| e.target_group == "snare" && e.beat_offset == 1.0)
            .unwrap();
        assert!(ghost_snare.ghost);
        assert!(!ghost_snare.accent);
        assert_eq!(ghost_snare.midi_note, 38);
        let kick = bar0.iter().find(|e| e.target_group == "kick").unwrap();
        assert_eq!(kick.midi_note, 36);
        assert_eq!(kick.beat_offset, 0.0);

        let bar1: Vec<&ChartEvent> =
            chart.events.iter().filter(|e| e.bar == 1).collect();
        assert_eq!(bar1.len(), 1);
        assert_eq!(bar1[0].beat_offset, 0.0);
        assert_eq!(bar1[0].target_group, "snare");
        assert_eq!(bar1[0].duration_beats, 4.0);
        assert!(chart.events.iter().all(|e| e.velocity.is_none()));
        assert!(chart.events.iter().all(|e| e.midi_note != 61));

        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("grace"));
    }

    const MUSICXML_DOCTYPE: &str = r#"<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">"#;

    #[test]
    fn accepts_musicxml_with_doctype_and_mxl_with_doctype() {
        let profile = profile();
        let xml_with_doctype = BASIC_XML.replace(
            r#"<?xml version="1.0" encoding="UTF-8"?>"#,
            &format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{MUSICXML_DOCTYPE}"),
        );
        assert!(xml_with_doctype.contains("<!DOCTYPE score-partwise"));

        let (chart, warnings) =
            parse_musicxml_text(&xml_with_doctype, &profile, "", None, None).unwrap();
        assert_eq!(chart.name, "Practice Groove");
        assert_eq!(chart.bars, 2);
        assert_eq!(chart.events.len(), 5);
        assert_eq!(warnings.len(), 1);

        let container_with_doctype = format!(
            r#"<?xml version="1.0"?>{MUSICXML_DOCTYPE}<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="scores/main.musicxml"/></rootfiles></container>"#
        );
        let mxl_bytes = build_mxl(&[
            ("META-INF/container.xml", container_with_doctype.as_bytes()),
            ("scores/main.musicxml", xml_with_doctype.as_bytes()),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let mxl_path = dir.path().join("doctype.mxl");
        fs::write(&mxl_path, &mxl_bytes).unwrap();
        let (mxl_chart, mxl_warnings) =
            parse_musicxml_chart(&mxl_path, &profile, "", None).unwrap();
        assert_eq!(mxl_chart.name, "Practice Groove");
        assert_eq!(mxl_chart.bars, 2);
        assert_eq!(mxl_chart.events.len(), 5);
        assert_eq!(mxl_warnings.len(), 1);
    }

    #[test]
    fn explicit_part_selection_and_part_errors() {
        let profile = profile();
        for selector in ["P2", "p2", "2", "drum", "kit"] {
            let (chart, _) =
                parse_musicxml_text(BASIC_XML, &profile, "", Some(selector), None)
                    .unwrap();
            assert_eq!(chart.bars, 2);
            assert_eq!(chart.events.len(), 5);
        }

        let error =
            parse_musicxml_text(BASIC_XML, &profile, "", Some("missing"), None)
                .unwrap_err();
        assert!(error.contains("not found"), "{error}");
        assert!(error.contains("P1 (Piano)"), "{error}");
        assert!(error.contains("P2 (Drum Kit)"), "{error}");

        let error =
            parse_musicxml_text(BASIC_XML, &profile, "", Some("P1"), None)
                .unwrap_err();
        assert!(
            error.contains("no unpitched percussion/drum part found"),
            "{error}"
        );
        assert!(error.contains("Piano"), "{error}");
    }

    #[test]
    fn rejects_timewise_pitched_only_and_bad_roots() {
        let profile = profile();
        let error = parse_musicxml_text(
            "<score-timewise version='4.0'></score-timewise>",
            &profile,
            "",
            None,
            None,
        )
        .unwrap_err();
        assert!(error.contains("score-timewise"), "{error}");

        let error = parse_musicxml_text(
            "<score-foo></score-foo>",
            &profile,
            "",
            None,
            None,
        )
        .unwrap_err();
        assert!(error.contains("unsupported MusicXML root"), "{error}");

        let error = parse_musicxml_text(
            "<score-partwise>",
            &profile,
            "",
            None,
            None,
        )
        .unwrap_err();
        assert!(error.contains("invalid MusicXML"), "{error}");

        let pitched_only = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name>
      <score-instrument id="P1-I1"><instrument-name>Piano</instrument-name></score-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>"#;
        let error = parse_musicxml_text(pitched_only, &profile, "", None, None)
            .unwrap_err();
        assert!(
            error.contains("no unpitched percussion/drum part found"),
            "{error}"
        );
    }

    #[test]
    fn fallback_instrument_names_display_positions_and_invalid_midi_unpitched() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <movement-title>Movement Name</movement-title>
  <part-list>
    <score-part id="P1"><part-name>Percussion</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare Drum</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Bass Drum</instrument-name></score-instrument>
      <score-instrument id="P1-I3"><instrument-name>Closed Hi-Hat</instrument-name></score-instrument>
      <score-instrument id="P1-I4"><instrument-name>Ride Cymbal</instrument-name></score-instrument>
      <score-instrument id="P1-I5"><instrument-name>Crash Cymbal</instrument-name></score-instrument>
      <score-instrument id="P1-I6"><instrument-name>Floor Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I7"><instrument-name>High Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I8"><instrument-name>Mid Tom</instrument-name></score-instrument>
      <score-instrument id="P1-I9"><instrument-name>Mystery Perc</instrument-name></score-instrument>
      <score-instrument id="P1-I10"><instrument-name>Bad Value</instrument-name></score-instrument>
      <midi-instrument id="P1-I10"><midi-channel>10</midi-channel><midi-unpitched>200</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>1</duration><instrument id="P1-I2"/></note>
      <note><unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I3"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I4"/></note>
      <note><unpitched><display-step>A</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I5"/></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I6"/></note>
      <note><unpitched><display-step>D</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I7"/></note>
      <note><unpitched><display-step>E</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I8"/></note>
    </measure>
    <measure number="2">
      <note><unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched><duration>8</duration><instrument id="P1-I9"/></note>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.name, "Movement Name");
        assert_eq!(chart.bars, 2);
        let notes: BTreeSet<i32> =
            chart.events.iter().map(|event| event.midi_note).collect();
        assert_eq!(notes, BTreeSet::from([36, 38, 42, 43, 45, 48, 49, 51]));
        assert_eq!(chart.events.len(), 9);
        assert!(chart
            .events
            .iter()
            .all(|event| event.sticking
                == if event.target_group == "kick" { "F" } else { "R" }));
        let joined = warnings.join(" | ");
        assert!(joined.contains("midi-unpitched"), "{joined}");
        assert!(joined.contains("200"), "{joined}");
        assert!(joined.contains("fallback for 9 note(s)"), "{joined}");
        assert!(!joined.contains("measure"), "{joined}");
    }

    #[test]
    fn unmapped_and_unresolved_notes_are_counted() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Unknown</instrument-name></score-instrument>
      <score-instrument id="P1-I3"><instrument-name>Mystery</instrument-name></score-instrument>
      <midi-instrument id="P1-I3"><midi-channel>10</midi-channel><midi-unpitched>101</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>X</display-step><display-octave>9</display-octave></unpitched><duration>1</duration><instrument id="P1-I2"/></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I3"/></note>
      <forward><duration>1</duration></forward>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.events.len(), 1);
        assert_eq!(chart.events[0].target_group, "snare");
        let joined = warnings.join(" | ");
        assert!(joined.contains("unmapped") && joined.contains("100 x1"), "{joined}");
        assert!(
            joined.contains("without a usable instrument mapping"),
            "{joined}"
        );
        assert!(joined.contains("fallback for 1 note(s)"), "{joined}");
        assert!(!joined.contains("lasts"), "{joined}");
    }

    #[test]
    fn pitched_notes_and_unmapped_breakdown() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>1</duration></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <note><pitch><step>C</step><octave>5</octave><alter>1</alter></pitch><duration>1</duration></note>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(
            chart
                .events
                .iter()
                .map(|e| (e.beat_offset, e.target_group.as_str()))
                .collect::<Vec<_>>(),
            vec![(0.0, "kick"), (2.0, "kick")]
        );
        let joined = warnings.join(" | ");
        assert!(joined.contains("72 x1"), "{joined}");
        assert!(joined.contains("73 x1"), "{joined}");
    }

    #[test]
    fn time_signature_change_invalid_time_and_invalid_tempo_warnings() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <sound tempo="0"/>
      <sound tempo="120"/>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
    </measure>
    <measure number="2">
      <attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
    </measure>
    <measure number="3">
      <attributes><time><beats>abc</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.tempo_bpm, Some(120.0));
        assert_eq!(chart.time_sig_num, 4);
        assert_eq!(chart.time_sig_den, 4);
        assert_eq!(chart.bars, 3);
        assert_eq!(chart.events.len(), 3);
        let joined = warnings.join(" | ");
        assert!(joined.contains("ignored 1 invalid tempo value(s)"), "{joined}");
        assert!(
            joined.contains("time signature change at measure 2 ignored (keeping 4/4)"),
            "{joined}"
        );
        assert!(
            joined.contains("invalid time signature 'abc'/'4'"),
            "{joined}"
        );
    }

    #[test]
    fn repeats_backup_forward_and_measure_repeat() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Kick</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
      <midi-instrument id="P1-I2"><midi-channel>10</midi-channel><midi-unpitched>37</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <barline location="left"><repeat direction="forward"/></barline>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><instrument id="P1-I2"/></note>
      <forward><duration>4</duration></forward>
      <backup><duration>8</duration></backup>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><instrument id="P1-I2"/></note>
      <forward><duration>4</duration></forward>
      <barline location="right"><repeat direction="backward" times="3"/></barline>
    </measure>
    <measure number="2">
      <measure-repeat type="start">1</measure-repeat>
    </measure>
    <measure number="3">
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>16</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.bars, 5);
        for bar in 0..4 {
            let events: Vec<(f64, &str)> = chart
                .events
                .iter()
                .filter(|e| e.bar == bar)
                .map(|e| (e.beat_offset, e.target_group.as_str()))
                .collect();
            assert_eq!(
                events,
                vec![
                    (0.0, "snare"),
                    (1.0, "kick"),
                    (1.0, "snare"),
                    (2.0, "kick")
                ],
                "bar {bar}"
            );
        }
        let last: Vec<&ChartEvent> =
            chart.events.iter().filter(|e| e.bar == 4).collect();
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].target_group, "snare");
        let joined = warnings.join(" | ");
        assert!(joined.contains("expanded repeat"), "{joined}");
        assert!(joined.contains("measure 1 x3"), "{joined}");
        assert!(joined.contains("measure-repeat"), "{joined}");
        assert!(joined.contains("measure 2"), "{joined}");
    }

    #[test]
    fn nested_repeats_out_of_bar_and_negative_onsets() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <barline location="left"><repeat direction="forward"/></barline>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <forward><duration>3</duration></forward>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
    </measure>
    <measure number="2">
      <barline location="left"><repeat direction="forward"/></barline>
      <backup><duration>2</duration></backup>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><instrument id="P1-I1"/></note>
      <forward><duration>5</duration></forward>
      <barline location="right"><repeat direction="backward" times="2"/></barline>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.bars, 3);
        for bar in 0..3 {
            assert!(chart
                .events
                .iter()
                .any(|e| e.bar == bar && e.beat_offset == 0.0));
        }
        assert!(chart.events.iter().all(|e| e.beat_offset == 0.0));
        let joined = warnings.join(" | ");
        assert!(joined.contains("end of a bar"), "{joined}");
        assert!(joined.contains("negative note onset"), "{joined}");
        assert!(
            joined.contains("nested repeats flattened at measure 2"),
            "{joined}"
        );
        assert!(joined.contains("expanded repeat ending at measure 2 x2"), "{joined}");
    }

    #[test]
    fn measure_repeat_at_first_measure_is_ignored() {
        let profile = profile();
        let xml = r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <measure-repeat type="start">1</measure-repeat>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I1"/></note>
    </measure>
  </part>
</score-partwise>"#;
        let (chart, warnings) =
            parse_musicxml_text(xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.bars, 1);
        assert_eq!(chart.events.len(), 1);
        assert!(warnings
            .iter()
            .any(|w| w.contains("measure-repeat at measure 1 ignored")));
    }

    #[test]
    fn parses_three_four_tuplets_and_measure_rests() {
        let profile = profile();
        let mut notes = String::new();
        for _ in 0..9 {
            notes.push_str(
                r#"<note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>1</duration><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><type>eighth</type><instrument id="P1-I1"/></note>
"#,
            );
        }
        let xml = format!(
            r#"<?xml version="1.0"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Drums</part-name>
      <score-instrument id="P1-I1"><instrument-name>Snare</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>10</midi-channel><midi-unpitched>39</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>3</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      {notes}
    </measure>
    <measure number="2">
      <note><rest measure="yes"/><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#
        );
        let (chart, warnings) =
            parse_musicxml_text(&xml, &profile, "", None, None).unwrap();
        assert_eq!(chart.time_sig_num, 3);
        assert_eq!(chart.time_sig_den, 4);
        assert_eq!(chart.bars, 2);
        assert_eq!(chart.events.len(), 9);
        assert_eq!(chart.subdivisions_per_beat, 6);
        assert!(warnings.is_empty(), "warnings: {:?}", warnings);
        assert!((chart.events[0].beat_offset - 0.0).abs() < 1e-9);
        assert!((chart.events[1].beat_offset - 1.0 / 3.0).abs() < 1e-6);
        assert!((chart.events[8].beat_offset - 8.0 / 3.0).abs() < 1e-6);
        assert!((chart.events[0].duration_beats - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn parses_from_path_mxl_containers_and_errors() {
        let profile = profile();
        let dir = tempfile::tempdir().unwrap();

        let xml_path = dir.path().join("groove.musicxml");
        fs::write(&xml_path, BASIC_XML).unwrap();
        let (chart, _) =
            parse_musicxml_chart(&xml_path, &profile, "", None).unwrap();
        assert_eq!(chart.name, "Practice Groove");
        assert_eq!(
            chart.source_path.as_deref(),
            Some(xml_path.to_string_lossy().as_ref())
        );

        let no_title = BASIC_XML
            .replace(
                "<work><work-title>Practice Groove</work-title></work>",
                "",
            )
            .replace("<part-name>Drum Kit</part-name>", "<part-name></part-name>")
            .replace("<part-name>Piano</part-name>", "<part-name></part-name>");
        let no_title_path = dir.path().join("my_groove.xml");
        fs::write(&no_title_path, no_title).unwrap();
        let (chart, _) =
            parse_musicxml_chart(&no_title_path, &profile, "", None).unwrap();
        assert_eq!(chart.name, "my_groove");

        let missing = dir.path().join("missing.musicxml");
        let error = parse_musicxml_chart(&missing, &profile, "", None)
            .unwrap_err();
        assert!(error.contains("missing.musicxml"), "{error}");

        let container = r#"<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="scores/main.musicxml"/></rootfiles></container>"#;
        let mxl_bytes = build_mxl(&[
            ("META-INF/container.xml", container.as_bytes()),
            ("scores/main.musicxml", BASIC_XML.as_bytes()),
        ]);
        let mxl_path = dir.path().join("groove.mxl");
        fs::write(&mxl_path, &mxl_bytes).unwrap();
        let (mxl_chart, _) =
            parse_musicxml_chart(&mxl_path, &profile, "", None).unwrap();
        assert_eq!(mxl_chart.name, "Practice Groove");
        assert_eq!(mxl_chart.events.len(), 5);
        assert_eq!(
            mxl_chart.source_path.as_deref(),
            Some(mxl_path.to_string_lossy().as_ref())
        );

        let no_container = build_mxl(&[("notes/other.xml", BASIC_XML.as_bytes())]);
        let no_container_path = dir.path().join("fallback.mxl");
        fs::write(&no_container_path, &no_container).unwrap();
        assert_eq!(
            parse_musicxml_chart(&no_container_path, &profile, "", None)
                .unwrap()
                .0
                .bars,
            2
        );

        let disguised = dir.path().join("compressed.xml");
        fs::write(&disguised, &mxl_bytes).unwrap();
        assert_eq!(
            parse_musicxml_chart(&disguised, &profile, "", None)
                .unwrap()
                .0
                .bars,
            2
        );

        let bad_mxl = dir.path().join("bad.mxl");
        fs::write(&bad_mxl, b"not a zip").unwrap();
        let error = parse_musicxml_chart(&bad_mxl, &profile, "", None)
            .unwrap_err();
        assert!(error.contains("invalid MXL archive"), "{error}");

        let empty_mxl = build_mxl(&[("readme.txt", b"hello")]);
        let empty_mxl_path = dir.path().join("empty.mxl");
        fs::write(&empty_mxl_path, empty_mxl).unwrap();
        let error = parse_musicxml_chart(&empty_mxl_path, &profile, "", None)
            .unwrap_err();
        assert!(error.contains("contains no MusicXML document"), "{error}");
    }

    #[test]
    fn emits_musicxml_and_round_trips_three_four() {
        let profile = profile();
        let chart = Chart {
            name: "XML <Test>".to_string(),
            description: String::new(),
            time_sig_num: 3,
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
                    beat_offset: 1.0,
                    target_group: "hihat".into(),
                    target_pad: "hihat_closed".into(),
                    sticking: "L".into(),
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
                    accent: true,
                    ghost: false,
                    midi_note: 51,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 1,
                    beat_offset: 0.0,
                    target_group: "crash1".into(),
                    target_pad: "crash1_bow".into(),
                    sticking: "R".into(),
                    accent: false,
                    ghost: false,
                    midi_note: 49,
                    velocity: None,
                    duration_beats: 0.25,
                },
            ],
            tempo_bpm: Some(100.0),
            book: String::new(),
            page: None,
            source: "musicxml".to_string(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: String::new(),
        };
        let xml = emit_musicxml(&chart).unwrap();
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(xml.contains("<score-partwise version=\"4.0\">"));
        assert!(xml.contains("<work-title>XML &lt;Test&gt;</work-title>"));
        assert!(xml.contains("<part-name>Drums</part-name>"));
        assert!(xml.contains("<midi-channel>10</midi-channel>"));
        assert!(xml.contains("<midi-unpitched>39</midi-unpitched>"));
        assert!(xml.contains("<midi-unpitched>37</midi-unpitched>"));
        assert!(xml.contains("<divisions>4</divisions>"));
        assert!(xml.contains("<beats>3</beats>"));
        assert!(xml.contains("<sign>percussion</sign>"));
        assert!(xml.contains("<sound tempo=\"100\"/>"));
        assert!(xml.contains("<notehead parentheses=\"yes\">x</notehead>"));
        assert!(xml.contains("<accent/>"));
        assert!(xml.contains("<text>L</text>"));
        assert!(xml.contains("<backup>") && xml.contains("<forward>"));

        let (parsed, warnings) =
            parse_musicxml_text(&xml, &profile, "", None, None).unwrap();
        assert!(warnings.is_empty(), "warnings: {:?}", warnings);
        assert_eq!(parsed.name, "XML <Test>");
        assert_eq!(parsed.bars, 2);
        assert_eq!(parsed.time_sig_num, 3);
        assert_eq!(parsed.time_sig_den, 4);
        assert_eq!(parsed.tempo_bpm, Some(100.0));
        let mut expected =
            chart.events.iter().map(signature).collect::<Vec<_>>();
        let mut actual = parsed.events.iter().map(signature).collect::<Vec<_>>();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected);
        for original in &chart.events {
            let restored = parsed
                .events
                .iter()
                .find(|event| {
                    event.bar == original.bar
                        && (event.beat_offset - original.beat_offset).abs() < 1e-9
                        && event.midi_note == original.midi_note
                })
                .unwrap();
            assert!(
                (restored.duration_beats - original.duration_beats).abs() < 1e-9
            );
        }
    }

    #[test]
    fn emits_empty_bars_and_infers_divisions() {
        let profile = profile();
        let chart = Chart {
            name: "Odd Offset".to_string(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![ChartEvent {
                bar: 0,
                beat_offset: 1.0 / 3.0,
                target_group: "snare".into(),
                target_pad: "snare_head".into(),
                sticking: "R".into(),
                accent: false,
                ghost: false,
                midi_note: 38,
                velocity: None,
                duration_beats: 0.25,
            }],
            tempo_bpm: None,
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: String::new(),
        };
        let xml = emit_musicxml(&chart).unwrap();
        assert!(xml.contains("measure=\"yes\""));
        assert!(xml.contains("<divisions>6</divisions>"));
        let (parsed, warnings) =
            parse_musicxml_text(&xml, &profile, "", None, None).unwrap();
        assert!(warnings.is_empty(), "warnings: {:?}", warnings);
        assert_eq!(parsed.bars, 2);
        assert_eq!(parsed.events.len(), 1);
        assert!((parsed.events[0].beat_offset - 1.0 / 3.0).abs() < 1e-6);

        let mut invalid = chart.clone();
        invalid.bars = 0;
        let error = emit_musicxml(&invalid).unwrap_err();
        assert!(error.contains("bars"), "{error}");
    }

    #[test]
    fn helper_functions_match_python_semantics() {
        assert_eq!(parse_int(" 42 "), Some(42));
        assert_eq!(parse_int("4.9"), Some(4));
        assert_eq!(parse_int("inf"), None);
        assert_eq!(parse_int("x"), None);
        assert_eq!(parse_beats_text("3+2"), Some(5));
        assert_eq!(parse_beats_text("3+"), None);
        assert_eq!(parse_beats_text("0"), None);
        assert_eq!(parse_beats_text("4"), Some(4));

        assert_eq!(midi_note_from_name("Snare Drum"), Some(38));
        assert_eq!(midi_note_from_name("Cross-stick"), Some(37));
        assert_eq!(midi_note_from_name("Open Hi-Hat"), Some(46));
        assert_eq!(midi_note_from_name("Pedal Hi-Hat"), Some(44));
        assert_eq!(midi_note_from_name("Closed Hi-Hat"), Some(42));
        assert_eq!(midi_note_from_name("Ride Cymbal"), Some(51));
        assert_eq!(midi_note_from_name("Crash Cymbal"), Some(49));
        assert_eq!(midi_note_from_name("Bass Drum"), Some(36));
        assert_eq!(midi_note_from_name("Floor Tom"), Some(43));
        assert_eq!(midi_note_from_name("Mid Tom"), Some(45));
        assert_eq!(midi_note_from_name("High Tom"), Some(48));
        assert_eq!(midi_note_from_name("Tom"), Some(45));
        assert_eq!(midi_note_from_name("Clap"), Some(39));
        assert_eq!(midi_note_from_name("Mystery Perc"), None);
        assert_eq!(midi_note_from_display("G", "5"), Some(42));
        assert_eq!(midi_note_from_display("X", "9"), None);

        assert_eq!(sticking_from_lyrics(&["(R)".to_string()]), "R");
        assert_eq!(sticking_from_lyrics(&["l.".to_string()]), "L");
        assert_eq!(sticking_from_lyrics(&["F".to_string()]), "F");
        assert_eq!(sticking_from_lyrics(&["RLR".to_string()]), "R");
        assert_eq!(sticking_from_lyrics(&["tap".to_string()]), "");

        assert_eq!(format_g(100.0), "100");
        assert_eq!(format_g(132.5), "132.5");
        assert_eq!(format_g(1.0 / 3.0), "0.333333");
        assert_eq!(format_g(1e6), "1e+06");
        assert_eq!(format_g(0.0), "0");

        assert_eq!(musicxml_type(1.0), Some("quarter"));
        assert_eq!(musicxml_type(0.25), Some("16th"));
        assert_eq!(musicxml_type(0.3), None);
        assert_eq!(instrument_label("snare", "snare_head"), "Snare Head");
        assert_eq!(instrument_label("crash1", "crash1_bow"), "Crash1 Bow");
        assert_eq!(instrument_label("", ""), "Percussion");
        assert!(is_cymbal_group("hihat"));
        assert!(is_cymbal_group("ride"));
        assert!(is_cymbal_group("crash2"));
        assert!(is_cymbal_group("splash_cymbal"));
        assert!(!is_cymbal_group("snare"));
        assert_eq!(display_position("kick"), ("F", "4"));
        assert_eq!(display_position("snare"), ("C", "5"));
        assert_eq!(display_position("crash1"), ("A", "5"));
        assert_eq!(display_position("tom3"), ("B", "4"));
        assert_eq!(display_position("unknown"), ("C", "5"));
    }
}
