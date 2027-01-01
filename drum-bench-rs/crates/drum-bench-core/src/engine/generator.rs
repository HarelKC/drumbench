//! Built-in drill pattern generators and grid construction.
//!
//! This mirrors the Python `drum_bench.midi.generator` presets. Each preset
//! builder returns one bar of steps with `bar_offset_beats` relative to that
//! bar; [`generate_pattern`] repeats the builder per bar and offsets the steps
//! into absolute pattern time.

use crate::charts::model::beats_per_bar;
use crate::models::{DrillPattern, GridSlot, PatternStep};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::{SystemTime, UNIX_EPOCH};

// Standard General MIDI / Roland-default note numbers used by the presets.
pub const NOTE_KICK: i32 = 36;
pub const NOTE_SNARE: i32 = 38;
pub const NOTE_HIHAT_CLOSED: i32 = 42;
pub const NOTE_HIHAT_PEDAL: i32 = 44;
pub const NOTE_HIHAT_OPEN: i32 = 46;
pub const NOTE_RIDE: i32 = 51;
pub const NOTE_CRASH: i32 = 49;
pub const NOTE_TOM1: i32 = 48;

pub const VEL_ACCENT: i32 = 112;
pub const VEL_NORMAL: i32 = 76;
pub const VEL_GHOST: i32 = 32;
pub const VEL_KICK: i32 = 104;

pub const TIME_SIG_NUM: i32 = 4;
pub const TIME_SIG_DEN: i32 = 4;
pub const BEATS_PER_BAR: f64 = TIME_SIG_NUM as f64 * (4.0 / TIME_SIG_DEN as f64);

/// Stable public ordering of the built-in presets, followed by every
/// recognized rudiment under its `rudiment_`-prefixed generator name.
pub static PATTERN_NAMES: &[&str] = &[
    "single_stroke",
    "double_stroke",
    "paradiddle",
    "paradiddle_diddle",
    "polyrhythm_3_2",
    "polyrhythm_5_4",
    "syncopated_groove",
    // 40 PAS International Drum Rudiments
    "rudiment_single_stroke_roll",
    "rudiment_single_stroke_four",
    "rudiment_single_stroke_seven",
    "rudiment_multiple_bounce_roll",
    "rudiment_triple_stroke_roll",
    "rudiment_double_stroke_roll",
    "rudiment_five_stroke_roll",
    "rudiment_six_stroke_roll",
    "rudiment_seven_stroke_roll",
    "rudiment_nine_stroke_roll",
    "rudiment_ten_stroke_roll",
    "rudiment_eleven_stroke_roll",
    "rudiment_thirteen_stroke_roll",
    "rudiment_fifteen_stroke_roll",
    "rudiment_seventeen_stroke_roll",
    "rudiment_single_paradiddle",
    "rudiment_double_paradiddle",
    "rudiment_triple_paradiddle",
    "rudiment_single_paradiddle_diddle",
    "rudiment_flam",
    "rudiment_flam_accent",
    "rudiment_flam_tap",
    "rudiment_flamacue",
    "rudiment_flam_paradiddle",
    "rudiment_single_flammed_mill",
    "rudiment_flam_paradiddle_diddle",
    "rudiment_pataflafla",
    "rudiment_swiss_army_triplet",
    "rudiment_inverted_flam_tap",
    "rudiment_flam_drag",
    "rudiment_drag",
    "rudiment_single_drag_tap",
    "rudiment_double_drag_tap",
    "rudiment_lesson_25",
    "rudiment_single_dragadiddle",
    "rudiment_drag_paradiddle_no_1",
    "rudiment_drag_paradiddle_no_2",
    "rudiment_single_ratamacue",
    "rudiment_double_ratamacue",
    "rudiment_triple_ratamacue",
];

const SINGLE_SUBDIVISIONS: i32 = 4;
const DOUBLE_SUBDIVISIONS: i32 = 4;
const PARADIDDLE_SUBDIVISIONS: i32 = 4;
const PARADIDDLE_STICKING: &str = "RLRRLRLL";
const DIDDLE_STICKING: &str = "RLRRLL";
const DIDDLE_SUBDIVISIONS: i32 = 6;
const POLY_3_2_SUBDIVISIONS: i32 = 6;
const POLY_5_4_SUBDIVISIONS: i32 = 5;
const SYNCOPATED_SUBDIVISIONS: i32 = 4;
const SYNCOPATED_KICK_CANDIDATES: [i32; 11] = [2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15];

/// Small reproducible SplitMix64 RNG for procedural presets.
///
/// Python uses `random.Random(seed)`; exact stream parity is not required for
/// the only procedural preset (`syncopated_groove`), but a given seed must
/// always produce the same pattern.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(entropy_seed);
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() % upper as u64) as usize
    }
}

fn entropy_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let nanos = now.as_nanos() as u64;
    let seq = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let pid = std::process::id() as u64;
    nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (pid << 32)
        ^ seq
}

fn sample_without_replacement(pool: &[i32], k: usize, rng: &mut Rng) -> Vec<i32> {
    let mut items = pool.to_vec();
    let k = k.min(items.len());
    for index in 0..k {
        let swap_with = index + rng.below(items.len() - index);
        items.swap(index, swap_with);
    }
    items.truncate(k);
    items
}

#[allow(clippy::too_many_arguments)]
fn make_step(
    offset_beats: f64,
    subdivisions_per_beat: i32,
    group: &str,
    pad: &str,
    sticking: &str,
    accent: bool,
    note: i32,
    velocity: i32,
) -> PatternStep {
    PatternStep {
        bar_offset_beats: offset_beats,
        subdivision_index: (offset_beats * subdivisions_per_beat as f64).round_ties_even()
            as i32,
        target_group: group.to_string(),
        target_pad: pad.to_string(),
        sticking: sticking.to_string(),
        accent,
        midi_note: note,
        cue_velocity: velocity.clamp(1, 127),
    }
}

fn snare_step(
    index: i32,
    sticking: &str,
    accent: bool,
    subdivisions_per_beat: i32,
    velocity: Option<i32>,
) -> PatternStep {
    let velocity = velocity.unwrap_or(if accent { VEL_ACCENT } else { VEL_NORMAL });
    make_step(
        index as f64 / subdivisions_per_beat as f64,
        subdivisions_per_beat,
        "snare",
        "snare_head",
        sticking,
        accent,
        NOTE_SNARE,
        velocity,
    )
}

fn kick_step(offset_beats: f64, subdivisions_per_beat: i32) -> PatternStep {
    make_step(
        offset_beats,
        subdivisions_per_beat,
        "kick",
        "kick",
        "F",
        true,
        NOTE_KICK,
        VEL_KICK,
    )
}

fn singles_accents(index: i32, level: i32) -> bool {
    if level >= 2 {
        // Displace the backbeat accents by one sixteenth on beats 2 and 4.
        matches!(index, 0 | 5 | 8 | 13)
    } else {
        index % 4 == 0
    }
}

fn build_single_stroke(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    for index in 0..16 {
        let accent = singles_accents(index, level);
        if level >= 3 && matches!(index, 0 | 8) {
            steps.push(kick_step(index as f64 / 4.0, SINGLE_SUBDIVISIONS));
        }
        let sticking = if index % 2 == 0 { "R" } else { "L" };
        steps.push(snare_step(
            index,
            sticking,
            accent,
            SINGLE_SUBDIVISIONS,
            None,
        ));
    }
    steps
}

fn build_double_stroke(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    for index in 0..16 {
        let accent = singles_accents(index, level);
        if level >= 3 && matches!(index, 0 | 8) {
            steps.push(kick_step(index as f64 / 4.0, DOUBLE_SUBDIVISIONS));
        }
        let sticking = if matches!(index % 4, 0 | 1) {
            "R"
        } else {
            "L"
        };
        steps.push(snare_step(
            index,
            sticking,
            accent,
            DOUBLE_SUBDIVISIONS,
            None,
        ));
    }
    steps
}

fn paradiddle_target(index: i32, accent: bool, level: i32) -> (&'static str, &'static str, i32) {
    if accent && level >= 4 {
        // Higher levels orchestrate accents around the kit.
        if index % 16 < 8 {
            ("crash1", "crash1_bow", NOTE_CRASH)
        } else {
            ("tom1", "tom1_head", NOTE_TOM1)
        }
    } else {
        ("snare", "snare_head", NOTE_SNARE)
    }
}

fn build_paradiddle(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    let accent_indices: &[i32] = if level <= 1 {
        &[0, 8]
    } else if level == 2 {
        &[1, 9]
    } else if level == 3 {
        &[2, 10]
    } else if level == 4 {
        &[3, 11]
    } else {
        &[0, 5, 10, 15]
    };

    for index in 0..16 {
        let accent = accent_indices.contains(&index);
        let sticking = &PARADIDDLE_STICKING[index as usize % 8..index as usize % 8 + 1];
        if level >= 3 && matches!(index, 0 | 8) {
            steps.push(kick_step(
                index as f64 / 4.0,
                PARADIDDLE_SUBDIVISIONS,
            ));
        }
        let (group, pad, note) = paradiddle_target(index, accent, level);
        steps.push(make_step(
            index as f64 / 4.0,
            PARADIDDLE_SUBDIVISIONS,
            group,
            pad,
            sticking,
            accent,
            note,
            if accent { VEL_ACCENT } else { VEL_NORMAL },
        ));
    }
    steps
}

fn build_paradiddle_diddle(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    for index in 0..24 {
        let in_group = index % 6;
        let accent = in_group == 0 || (level >= 2 && in_group == 3);
        if level >= 3 && matches!(index, 0 | 12) {
            steps.push(kick_step(
                index as f64 / DIDDLE_SUBDIVISIONS as f64,
                DIDDLE_SUBDIVISIONS,
            ));
        }
        let (group, pad, note) = if accent && level >= 4 {
            if index < 12 {
                ("crash1", "crash1_bow", NOTE_CRASH)
            } else {
                ("tom1", "tom1_head", NOTE_TOM1)
            }
        } else {
            ("snare", "snare_head", NOTE_SNARE)
        };
        let sticking = &DIDDLE_STICKING[in_group as usize..in_group as usize + 1];
        steps.push(make_step(
            index as f64 / DIDDLE_SUBDIVISIONS as f64,
            DIDDLE_SUBDIVISIONS,
            group,
            pad,
            sticking,
            accent,
            note,
            if accent { VEL_ACCENT } else { VEL_NORMAL },
        ));
    }
    steps
}

fn build_polyrhythm_3_2(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    let cycle_beats = 2.0;
    let accent_pulse = if level < 3 { 0 } else { 1 };
    for cycle in 0..2 {
        let cycle_start = cycle as f64 * cycle_beats;
        for pulse in 0..3 {
            let offset = cycle_start + pulse as f64 * (cycle_beats / 3.0);
            let accent = pulse == accent_pulse;
            steps.push(make_step(
                offset,
                POLY_3_2_SUBDIVISIONS,
                "ride",
                "ride_bow",
                "R",
                accent,
                NOTE_RIDE,
                if accent { VEL_ACCENT } else { VEL_NORMAL },
            ));
        }
        steps.push(make_step(
            cycle_start,
            POLY_3_2_SUBDIVISIONS,
            "kick",
            "kick",
            "F",
            true,
            NOTE_KICK,
            VEL_KICK,
        ));
        steps.push(make_step(
            cycle_start + 1.0,
            POLY_3_2_SUBDIVISIONS,
            "snare",
            "snare_head",
            "L",
            true,
            NOTE_SNARE,
            VEL_ACCENT,
        ));
        if level >= 2 {
            steps.push(make_step(
                cycle_start + 1.0,
                POLY_3_2_SUBDIVISIONS,
                "hihat",
                "hihat_pedal",
                "F",
                false,
                NOTE_HIHAT_PEDAL,
                72,
            ));
        }
        if level >= 3 {
            steps.push(make_step(
                cycle_start + 1.5,
                POLY_3_2_SUBDIVISIONS,
                "kick",
                "kick",
                "F",
                false,
                NOTE_KICK,
                86,
            ));
        }
        if level >= 4 {
            steps.push(make_step(
                cycle_start + 0.5,
                POLY_3_2_SUBDIVISIONS,
                "snare",
                "snare_head",
                "L",
                false,
                NOTE_SNARE,
                VEL_GHOST,
            ));
        }
    }
    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.target_group.cmp(&right.target_group))
    });
    steps
}

fn build_polyrhythm_5_4(level: i32, _rng: &mut Rng) -> Vec<PatternStep> {
    let mut steps = Vec::new();
    let ride_accents: &[i32] = if level < 3 { &[0] } else { &[0, 2] };
    for pulse in 0..5 {
        let offset = pulse as f64 * (4.0 / 5.0);
        let accent = ride_accents.contains(&pulse);
        steps.push(make_step(
            offset,
            POLY_5_4_SUBDIVISIONS,
            "ride",
            "ride_bow",
            "R",
            accent,
            NOTE_RIDE,
            if accent { VEL_ACCENT } else { VEL_NORMAL },
        ));
    }
    for beat in 0..4 {
        if beat % 2 == 0 {
            steps.push(make_step(
                beat as f64,
                POLY_5_4_SUBDIVISIONS,
                "kick",
                "kick",
                "F",
                beat == 0,
                NOTE_KICK,
                VEL_KICK,
            ));
        } else {
            steps.push(make_step(
                beat as f64,
                POLY_5_4_SUBDIVISIONS,
                "snare",
                "snare_head",
                "L",
                true,
                NOTE_SNARE,
                VEL_ACCENT,
            ));
            if level >= 2 {
                steps.push(make_step(
                    beat as f64,
                    POLY_5_4_SUBDIVISIONS,
                    "hihat",
                    "hihat_pedal",
                    "F",
                    false,
                    NOTE_HIHAT_PEDAL,
                    72,
                ));
            }
        }
    }
    if level >= 3 {
        steps.push(make_step(
            2.5,
            POLY_5_4_SUBDIVISIONS,
            "kick",
            "kick",
            "F",
            false,
            NOTE_KICK,
            86,
        ));
    }
    if level >= 4 {
        steps.push(make_step(
            3.5,
            POLY_5_4_SUBDIVISIONS,
            "snare",
            "snare_head",
            "L",
            false,
            NOTE_SNARE,
            VEL_GHOST,
        ));
    }
    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.target_group.cmp(&right.target_group))
    });
    steps
}

fn build_syncopated_groove(level: i32, rng: &mut Rng) -> Vec<PatternStep> {
    let level = level.clamp(1, 5);
    let mut steps = Vec::new();

    let backbeats = [4, 12];
    let downbeats = [0, 8];

    // Hi-hat: eighths at low levels, sixteenths from level 3 upward.
    let hihat_step = if level >= 3 { 1 } else { 2 };
    let mut index = 0;
    while index < 16 {
        let accent = index % 4 == 0;
        steps.push(make_step(
            index as f64 / 4.0,
            SYNCOPATED_SUBDIVISIONS,
            "hihat",
            "hihat_closed",
            if index % 2 == 0 { "R" } else { "L" },
            accent,
            NOTE_HIHAT_CLOSED,
            if accent { 88 } else { 64 },
        ));
        index += hihat_step;
    }

    for &index in &downbeats {
        steps.push(kick_step(
            index as f64 / 4.0,
            SYNCOPATED_SUBDIVISIONS,
        ));
    }

    let syncopated = sample_without_replacement(
        &SYNCOPATED_KICK_CANDIDATES,
        level as usize,
        rng,
    );
    let mut sorted_syncopated = syncopated;
    sorted_syncopated.sort_unstable();
    for index in sorted_syncopated {
        steps.push(make_step(
            index as f64 / 4.0,
            SYNCOPATED_SUBDIVISIONS,
            "kick",
            "kick",
            "F",
            false,
            NOTE_KICK,
            82,
        ));
    }

    for &index in &backbeats {
        let sticking = if index == 4 { "R" } else { "L" };
        steps.push(snare_step(
            index,
            sticking,
            true,
            SYNCOPATED_SUBDIVISIONS,
            None,
        ));
    }

    if level >= 3 {
        let ghost_candidates: Vec<i32> = (1..16)
            .step_by(2)
            .filter(|index| !backbeats.contains(index))
            .collect();
        let ghost_count = ((level - 2) as usize).min(ghost_candidates.len());
        let mut ghosts = sample_without_replacement(&ghost_candidates, ghost_count, rng);
        ghosts.sort_unstable();
        for index in ghosts {
            let sticking = if index % 4 == 1 { "R" } else { "L" };
            steps.push(snare_step(
                index,
                sticking,
                false,
                SYNCOPATED_SUBDIVISIONS,
                Some(VEL_GHOST),
            ));
        }
    }

    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.target_group.cmp(&right.target_group))
    });
    steps
}

type Builder = fn(i32, &mut Rng) -> Vec<PatternStep>;

fn pattern_definition(name: &str) -> Option<(&'static str, i32, Builder)> {
    match name {
        "single_stroke" => Some((
            "16th-note RLRL single strokes with beat accents",
            SINGLE_SUBDIVISIONS,
            build_single_stroke,
        )),
        "double_stroke" => Some((
            "16th-note RRLL double strokes with beat accents",
            DOUBLE_SUBDIVISIONS,
            build_double_stroke,
        )),
        "paradiddle" => Some((
            "16th-note RLRRLRLL paradiddles with shifting accents",
            PARADIDDLE_SUBDIVISIONS,
            build_paradiddle,
        )),
        "paradiddle_diddle" => Some((
            "6-note RLRRLL paradiddle-diddle groupings",
            DIDDLE_SUBDIVISIONS,
            build_paradiddle_diddle,
        )),
        "polyrhythm_3_2" => Some((
            "3-over-2 polyrhythm: ride triplet against kick/snare duplet",
            POLY_3_2_SUBDIVISIONS,
            build_polyrhythm_3_2,
        )),
        "polyrhythm_5_4" => Some((
            "5-over-4 polyrhythm: five ride pulses against four kick/snare pulses",
            POLY_5_4_SUBDIVISIONS,
            build_polyrhythm_5_4,
        )),
        "syncopated_groove" => Some((
            "Procedural syncopated kick/snare/hi-hat groove scaling with level",
            SYNCOPATED_SUBDIVISIONS,
            build_syncopated_groove,
        )),
        _ => None,
    }
}

/// Return the names of all built-in drill patterns in stable order.
pub fn list_patterns() -> Vec<String> {
    PATTERN_NAMES.iter().map(|name| name.to_string()).collect()
}

/// Build a [`DrillPattern`] for one of the built-in presets.
///
/// `bars` must be >= 1 and `level` must be >= 1. `seed` makes the procedural
/// `syncopated_groove` preset deterministic. Returns an error for an unknown
/// pattern name or invalid arguments.
pub fn generate_pattern(
    name: &str,
    bars: i32,
    level: i32,
    seed: Option<u64>,
) -> Result<DrillPattern, String> {
    let (description, subdivisions, builder) = match pattern_definition(name) {
        Some(definition) => definition,
        None => {
            if name.starts_with("rudiment_")
                && super::rudiments::find_rudiment(name).is_some()
            {
                return super::rudiments::build_rudiment(name, level, bars, seed);
            }
            let available = PATTERN_NAMES.join(", ");
            return Err(format!(
                "unknown pattern '{name}'; available patterns: {available}"
            ));
        }
    };
    if bars < 1 {
        return Err(format!("bars must be >= 1, got {bars}"));
    }
    if level < 1 {
        return Err(format!("level must be >= 1, got {level}"));
    }

    let mut rng = Rng::new(seed);
    let mut steps: Vec<PatternStep> = Vec::new();
    for bar in 0..bars {
        let mut bar_steps = builder(level, &mut rng);
        if bar > 0 {
            let offset = bar as f64 * BEATS_PER_BAR;
            for step in &mut bar_steps {
                step.bar_offset_beats += offset;
            }
        }
        steps.extend(bar_steps);
    }

    Ok(DrillPattern {
        name: name.to_string(),
        description: description.to_string(),
        time_sig_num: TIME_SIG_NUM,
        time_sig_den: TIME_SIG_DEN,
        subdivisions_per_beat: subdivisions,
        bars,
        level,
        steps,
    })
}

/// Convert a pattern's steps into absolute nanosecond grid slots.
///
/// `PatternStep::bar_offset_beats` is absolute pattern time (bar 0 starts at
/// 0 beats), so every slot is placed at
/// `start_ns + bar_offset_beats * (60e9 / bpm)`.
///
/// Returns an error if `bpm` is not positive or `start_bar_index` is negative.
pub fn build_grid_slots(
    pattern: &DrillPattern,
    start_ns: i64,
    bpm: f64,
    start_bar_index: i32,
) -> Result<Vec<GridSlot>, String> {
    if bpm <= 0.0 {
        return Err(format!("bpm must be positive, got {bpm:?}"));
    }
    if start_bar_index < 0 {
        return Err(format!(
            "start_bar_index must be non-negative, got {start_bar_index}"
        ));
    }
    let time_sig_den = if pattern.time_sig_den > 0 {
        pattern.time_sig_den
    } else {
        4
    };
    let bar_beats = beats_per_bar(pattern.time_sig_num, time_sig_den);
    let beat_ns = 60_000_000_000.0 / bpm;

    let mut slots = Vec::with_capacity(pattern.steps.len());
    for (slot_index, step) in pattern.steps.iter().enumerate() {
        let bar_offset = if bar_beats > 0.0 {
            (step.bar_offset_beats / bar_beats).floor() as i32
        } else {
            0
        };
        let expected_ns =
            start_ns + (step.bar_offset_beats * beat_ns).round_ties_even() as i64;
        slots.push(GridSlot {
            slot_index: slot_index as i32,
            bar_index: start_bar_index + bar_offset,
            expected_ns,
            step: step.clone(),
        });
    }
    Ok(slots)
}

/// Names of all built-in patterns as a borrowed slice.
pub fn pattern_names() -> &'static [&'static str] {
    PATTERN_NAMES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_patterns_contains_all_presets_in_order() {
        let names = list_patterns();
        assert_eq!(
            &names[..7],
            &[
                "single_stroke",
                "double_stroke",
                "paradiddle",
                "paradiddle_diddle",
                "polyrhythm_3_2",
                "polyrhythm_5_4",
                "syncopated_groove",
            ]
        );
        assert_eq!(names.len(), 7 + super::super::rudiments::rudiment_infos().len());
        assert_eq!(names.len(), PATTERN_NAMES.len());
        for (name, info) in names[7..]
            .iter()
            .zip(super::super::rudiments::rudiment_infos())
        {
            assert_eq!(name, &format!("rudiment_{}", info.name));
        }
        assert_eq!(pattern_names(), PATTERN_NAMES);
    }

    #[test]
    fn every_pattern_is_structurally_valid() {
        for &name in PATTERN_NAMES {
            let pattern = generate_pattern(name, 3, 2, Some(7)).unwrap();
            assert_eq!(pattern.name, name);
            assert_eq!(pattern.bars, 3);
            assert_eq!(pattern.level, 2);
            assert!((3..=4).contains(&pattern.time_sig_num));
            assert_eq!(pattern.time_sig_den, 4);
            assert!(pattern.subdivisions_per_beat > 0);
            assert!(!pattern.steps.is_empty());

            let single_bar = generate_pattern(name, 1, 2, Some(7)).unwrap();
            assert_eq!(pattern.steps.len(), single_bar.steps.len() * 3);

            let bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
            for step in &pattern.steps {
                assert!(step.bar_offset_beats >= 0.0);
                assert!(step.bar_offset_beats < bar_beats * pattern.bars as f64);
                assert!(step.subdivision_index >= 0);
                assert!(!step.target_group.is_empty());
                assert!(!step.target_pad.is_empty());
                assert!(!step.sticking.is_empty());
                assert!((0..=127).contains(&step.midi_note));
                assert!((1..=127).contains(&step.cue_velocity));
            }
        }
        for &name in &PATTERN_NAMES[..7] {
            let pattern = generate_pattern(name, 1, 2, Some(7)).unwrap();
            assert_eq!(pattern.time_sig_num, 4);
            assert_eq!(pattern.time_sig_den, 4);
        }
    }

    #[test]
    fn single_and_double_stroke_sticking_and_levels() {
        let singles = generate_pattern("single_stroke", 1, 1, None).unwrap();
        assert_eq!(singles.description, "16th-note RLRL single strokes with beat accents");
        let snare: Vec<_> = singles
            .steps
            .iter()
            .filter(|step| step.target_group == "snare")
            .collect();
        assert_eq!(snare.len(), 16);
        let sticking: String = snare.iter().map(|step| step.sticking.as_str()).collect();
        assert_eq!(sticking, "RL".repeat(8));
        let accents: Vec<_> = singles
            .steps
            .iter()
            .filter(|step| step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![0, 4, 8, 12]);
        assert!(singles.steps.iter().all(|step| !step.target_group.starts_with("kick")));

        let doubles = generate_pattern("double_stroke", 1, 1, None).unwrap();
        let snare_doubles: Vec<_> = doubles
            .steps
            .iter()
            .filter(|step| step.target_group == "snare")
            .collect();
        let sticking: String = snare_doubles
            .iter()
            .map(|step| step.sticking.as_str())
            .collect();
        assert_eq!(sticking, "RRLL".repeat(4));

        let level_three = generate_pattern("single_stroke", 1, 3, None).unwrap();
        let kick_indices: Vec<_> = level_three
            .steps
            .iter()
            .filter(|step| step.target_group == "kick")
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(kick_indices, vec![0, 8]);
        // The kick is inserted before the coincident snare.
        assert_eq!(level_three.steps[0].target_group, "kick");
        assert_eq!(level_three.steps[0].cue_velocity, VEL_KICK);
        assert_eq!(level_three.steps[1].target_group, "snare");

        let level_two = generate_pattern("single_stroke", 1, 2, None).unwrap();
        let accents: Vec<_> = level_two
            .steps
            .iter()
            .filter(|step| step.accent && step.target_group == "snare")
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![0, 5, 8, 13]);
    }

    #[test]
    fn paradiddle_presets() {
        let level_one = generate_pattern("paradiddle", 1, 1, None).unwrap();
        let snare: Vec<_> = level_one
            .steps
            .iter()
            .filter(|step| step.target_group == "snare")
            .collect();
        let sticking: String = snare.iter().map(|step| step.sticking.as_str()).collect();
        assert_eq!(sticking, "RLRRLRLL".repeat(2));
        let accents: Vec<_> = level_one
            .steps
            .iter()
            .filter(|step| step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![0, 8]);

        let level_two = generate_pattern("paradiddle", 1, 2, None).unwrap();
        let accents: Vec<_> = level_two
            .steps
            .iter()
            .filter(|step| step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![1, 9]);

        let level_three = generate_pattern("paradiddle", 1, 3, None).unwrap();
        let kick_indices: Vec<_> = level_three
            .steps
            .iter()
            .filter(|step| step.target_group == "kick")
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(kick_indices, vec![0, 8]);

        let level_four = generate_pattern("paradiddle", 1, 4, None).unwrap();
        let accent_groups: std::collections::BTreeSet<_> = level_four
            .steps
            .iter()
            .filter(|step| step.accent && step.target_group != "kick")
            .map(|step| step.target_group.clone())
            .collect();
        assert_eq!(
            accent_groups,
            ["crash1", "tom1"].into_iter().map(String::from).collect()
        );

        let level_five = generate_pattern("paradiddle", 1, 5, None).unwrap();
        let accents: Vec<_> = level_five
            .steps
            .iter()
            .filter(|step| step.accent && step.target_group != "kick")
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![0, 5, 10, 15]);
    }

    #[test]
    fn paradiddle_diddle_grouping() {
        let pattern = generate_pattern("paradiddle_diddle", 1, 1, None).unwrap();
        let sticking: String = pattern
            .steps
            .iter()
            .filter(|step| step.target_group == "snare")
            .map(|step| step.sticking.as_str())
            .collect();
        assert_eq!(sticking, "RLRRLL".repeat(4));
        assert_eq!(sticking.len(), 24);

        let level_two = generate_pattern("paradiddle_diddle", 1, 2, None).unwrap();
        let accents: Vec<_> = level_two
            .steps
            .iter()
            .filter(|step| step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![0, 3, 6, 9, 12, 15, 18, 21]);

        let level_four = generate_pattern("paradiddle_diddle", 1, 4, None).unwrap();
        let groups: std::collections::BTreeSet<_> = level_four
            .steps
            .iter()
            .filter(|step| step.accent && step.target_group != "kick")
            .map(|step| step.target_group.clone())
            .collect();
        assert_eq!(
            groups,
            ["crash1", "tom1"].into_iter().map(String::from).collect()
        );
    }

    #[test]
    fn polyrhythm_pulse_counts_and_levels() {
        let three_two = generate_pattern("polyrhythm_3_2", 1, 1, None).unwrap();
        assert_eq!(
            three_two
                .steps
                .iter()
                .filter(|step| step.target_group == "ride")
                .count(),
            6
        );
        assert_eq!(
            three_two
                .steps
                .iter()
                .filter(|step| step.target_group == "kick" || step.target_group == "snare")
                .count(),
            4
        );
        // Sorted by offset then target group.
        let keys: Vec<(f64, String)> = three_two
            .steps
            .iter()
            .map(|step| (step.bar_offset_beats, step.target_group.clone()))
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_by(|left, right| {
            left.0
                .partial_cmp(&right.0)
                .unwrap()
                .then_with(|| left.1.cmp(&right.1))
        });
        assert_eq!(keys, sorted);

        let three_two_level4 = generate_pattern("polyrhythm_3_2", 1, 4, None).unwrap();
        assert!(three_two_level4
            .steps
            .iter()
            .any(|step| step.target_group == "hihat"));
        assert_eq!(
            three_two_level4
                .steps
                .iter()
                .filter(|step| step.cue_velocity == VEL_GHOST)
                .count(),
            2
        );
        // Ride accent shifts to pulse 1 from level 3 upward.
        let accents: Vec<_> = three_two_level4
            .steps
            .iter()
            .filter(|step| step.target_group == "ride" && step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(accents, vec![4, 16]);

        let five_four = generate_pattern("polyrhythm_5_4", 1, 1, None).unwrap();
        assert_eq!(
            five_four
                .steps
                .iter()
                .filter(|step| step.target_group == "ride")
                .count(),
            5
        );
        assert_eq!(
            five_four
                .steps
                .iter()
                .filter(|step| step.target_group == "kick" || step.target_group == "snare")
                .count(),
            4
        );
        let ride_accents: Vec<_> = five_four
            .steps
            .iter()
            .filter(|step| step.target_group == "ride" && step.accent)
            .map(|step| step.subdivision_index)
            .collect();
        assert_eq!(ride_accents, vec![0]);
        let five_four_level4 = generate_pattern("polyrhythm_5_4", 1, 4, None).unwrap();
        assert!(five_four_level4
            .steps
            .iter()
            .any(|step| step.cue_velocity == VEL_GHOST));
        assert!(five_four_level4
            .steps
            .iter()
            .any(|step| step.cue_velocity == 86));
    }

    #[test]
    fn syncopated_groove_is_deterministic_and_scales() {
        let first = generate_pattern("syncopated_groove", 1, 3, Some(123)).unwrap();
        let second = generate_pattern("syncopated_groove", 1, 3, Some(123)).unwrap();
        assert_eq!(first.steps, second.steps);

        let mut syncopated_counts = Vec::new();
        for level in 1..=5 {
            let pattern = generate_pattern("syncopated_groove", 1, level, Some(99)).unwrap();
            syncopated_counts.push(
                pattern
                    .steps
                    .iter()
                    .filter(|step| step.target_group == "kick" && !step.accent)
                    .count(),
            );
        }
        assert_eq!(syncopated_counts, vec![1, 2, 3, 4, 5]);

        let level_one = generate_pattern("syncopated_groove", 1, 1, Some(99)).unwrap();
        assert_eq!(
            level_one
                .steps
                .iter()
                .filter(|step| step.target_group == "hihat")
                .count(),
            8
        );
        let level_three = generate_pattern("syncopated_groove", 1, 3, Some(99)).unwrap();
        assert_eq!(
            level_three
                .steps
                .iter()
                .filter(|step| step.target_group == "hihat")
                .count(),
            16
        );
        assert_eq!(
            level_three
                .steps
                .iter()
                .filter(|step| step.cue_velocity == VEL_GHOST)
                .count(),
            1
        );
        let level_five = generate_pattern("syncopated_groove", 1, 5, Some(99)).unwrap();
        assert_eq!(
            level_five
                .steps
                .iter()
                .filter(|step| step.cue_velocity == VEL_GHOST)
                .count(),
            3
        );
        // Backbeat stickings are R on beat 2, L on beat 4.
        let backbeat: Vec<(i32, String)> = level_one
            .steps
            .iter()
            .filter(|step| step.target_group == "snare" && step.accent)
            .map(|step| (step.subdivision_index, step.sticking.clone()))
            .collect();
        assert_eq!(
            backbeat,
            vec![(4, "R".to_string()), (12, "L".to_string())]
        );

        // Level above 5 is clamped internally but preserved on the pattern.
        let capped = generate_pattern("syncopated_groove", 1, 9, Some(5)).unwrap();
        assert_eq!(capped.level, 9);
        let level_five_again = generate_pattern("syncopated_groove", 1, 5, Some(5)).unwrap();
        assert_eq!(capped.steps, level_five_again.steps);
    }

    #[test]
    fn generate_pattern_validation() {
        let err = generate_pattern("nope", 4, 1, None).unwrap_err();
        assert!(err.contains("unknown pattern 'nope'"), "{err}");
        assert!(err.contains("paradiddle"), "{err}");
        let err = generate_pattern("single_stroke", 0, 1, None).unwrap_err();
        assert!(err.contains("bars must be >= 1"), "{err}");
        let err = generate_pattern("single_stroke", 4, 0, None).unwrap_err();
        assert!(err.contains("level must be >= 1"), "{err}");
    }

    #[test]
    fn build_grid_slots_spans_all_bars() {
        let pattern = generate_pattern("single_stroke", 2, 1, None).unwrap();
        let start_ns = 5_000_000i64;
        let slots = build_grid_slots(&pattern, start_ns, 120.0, 0).unwrap();
        assert_eq!(slots.len(), pattern.steps.len());
        assert_eq!(
            slots.iter().map(|slot| slot.slot_index).collect::<Vec<_>>(),
            (0..slots.len() as i32).collect::<Vec<_>>()
        );
        let step_ns = 125_000_000i64; // 16th at 120 bpm
        assert_eq!(slots[0].expected_ns, start_ns);
        assert_eq!(slots[1].expected_ns, start_ns + step_ns);
        let first_bar_steps = generate_pattern("single_stroke", 1, 1, None)
            .unwrap()
            .steps
            .len();
        assert_eq!(slots[first_bar_steps].expected_ns, start_ns + 2_000_000_000);
        let bars: std::collections::BTreeSet<_> =
            slots.iter().map(|slot| slot.bar_index).collect();
        assert_eq!(bars, [0, 1].into_iter().collect());

        let shifted = build_grid_slots(&pattern, start_ns, 120.0, 4).unwrap();
        let bars: std::collections::BTreeSet<_> =
            shifted.iter().map(|slot| slot.bar_index).collect();
        assert_eq!(bars, [4, 5].into_iter().collect());
        assert_eq!(shifted[0].step, pattern.steps[0]);
    }

    #[test]
    fn build_grid_slots_validates_and_handles_non_four_four() {
        let pattern = generate_pattern("single_stroke", 1, 1, None).unwrap();
        assert!(build_grid_slots(&pattern, 0, 0.0, 0).is_err());
        assert!(build_grid_slots(&pattern, 0, 120.0, -1).is_err());
        let waltz = DrillPattern {
            name: "waltz".to_string(),
            description: String::new(),
            time_sig_num: 3,
            time_sig_den: 4,
            subdivisions_per_beat: 4,
            bars: 2,
            level: 1,
            steps: vec![
                make_step(0.0, 4, "snare", "snare_head", "R", false, 38, 76),
                make_step(3.0, 4, "snare", "snare_head", "L", false, 38, 76),
            ],
        };
        let slots = build_grid_slots(&waltz, 0, 60.0, 0).unwrap();
        assert_eq!(slots[0].bar_index, 0);
        assert_eq!(slots[1].bar_index, 1);
        assert_eq!(slots[1].expected_ns, 3_000_000_000);
    }
}
