//! Deterministic mock drummers for demo mode.
//!
//! Everything here is a pure function of time, the kit profile and an index,
//! so tests can advance drills with explicit timestamps and get repeatable
//! hits. No randomness is drawn at runtime.

use drum_bench_core::models::{GridSlot, HitEvent, KitProfile};

/// Demo groove tempo: a relaxed 96 BPM.
pub const DEMO_BPM: f64 = 96.0;
/// One beat at [`DEMO_BPM`] in nanoseconds.
pub const DEMO_BEAT_NS: i64 = 625_000_000;
/// One sixteenth-note grid step at [`DEMO_BPM`] in nanoseconds.
pub const DEMO_GRID_NS: i64 = 156_250_000;
/// Steps per 4/4 bar on the sixteenth grid.
pub const DEMO_STEPS_PER_BAR: u64 = 16;

const NOTE_KICK: i32 = 36;
const NOTE_SNARE: i32 = 38;
const NOTE_HAT: i32 = 42;
const NOTE_HAT_OPEN: i32 = 46;

/// A mock hit scheduled to be ingested at `at_ns`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledHit {
    pub at_ns: i64,
    pub hit: HitEvent,
}

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn hash(a: u64, b: u64, c: u64) -> u64 {
    mix64(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mix64(b) ^ mix64(c))
}

fn jitter(h: u64, half_range_ns: i64) -> i64 {
    let span = (half_range_ns * 2 + 1) as u64;
    (h % span) as i64 - half_range_ns
}

fn velocity_delta(h: u64, half_range: i32) -> i32 {
    let span = (half_range * 2 + 1) as u64;
    (h % span) as i32 - half_range
}

fn make_hit(
    profile: &KitProfile,
    note: i32,
    timestamp_ns: i64,
    session_start_ns: i64,
    velocity: i32,
) -> HitEvent {
    let spec = profile.lookup_note(note);
    HitEvent {
        timestamp_ns,
        session_time_s: (timestamp_ns - session_start_ns) as f64 / 1_000_000_000.0,
        note,
        velocity: velocity.clamp(1, 127),
        pad: spec.pad,
        group: spec.group,
        zone: spec.zone,
        hihat_cc4: None,
        position_cc: None,
    }
}

/// Hits produced by the demo groove on one sixteenth-note grid step.
///
/// The groove is a simple 96 BPM rock beat: eighth-note hi-hats (open hat on
/// the last "and" of every second bar), kick on 1 and 3 with occasional
/// syncopation, snare backbeat on 2 and 4, and a few ghost notes.
pub fn demo_step_hits(
    profile: &KitProfile,
    step_index: u64,
    grid_time_ns: i64,
    session_start_ns: i64,
) -> Vec<HitEvent> {
    let bar = step_index / DEMO_STEPS_PER_BAR;
    let pos = (step_index % DEMO_STEPS_PER_BAR) as i64;
    let mut hits = Vec::new();

    // Hi-hats on every eighth note; feel accents on the beats.
    if pos % 2 == 0 {
        let beat = pos / 4;
        let is_offbeat = pos % 4 == 2;
        let open_hat = pos == 14 && bar % 2 == 1;
        let note = if open_hat { NOTE_HAT_OPEN } else { NOTE_HAT };
        let base = if open_hat {
            92
        } else if is_offbeat {
            62
        } else {
            72
        };
        let h = hash(0x4841_5453, step_index, bar);
        let ts = grid_time_ns + jitter(h, 5_000_000);
        hits.push(make_hit(
            profile,
            note,
            ts,
            session_start_ns,
            base + velocity_delta(hash(h, 1, beat as u64), 4),
        ));
    }

    // Kick: 1 and 3, with a syncopated push on two-bar phrases.
    let kick = match pos {
        0 | 8 => true,
        10 => bar % 2 == 1,
        6 => bar % 4 == 3,
        _ => false,
    };
    if kick {
        let h = hash(0x4B49434B, step_index, bar);
        let ts = grid_time_ns + jitter(h, 4_000_000);
        hits.push(make_hit(
            profile,
            NOTE_KICK,
            ts,
            session_start_ns,
            102 + velocity_delta(hash(h, 2, 0), 5),
        ));
    }

    // Snare: backbeat on 2 and 4, plus occasional ghost notes.
    let backbeat = pos == 4 || pos == 12;
    let ghost = (pos == 7 && bar % 2 == 0) || (pos == 15 && bar % 4 == 1);
    if backbeat || ghost {
        let h = hash(0x534E_4152, step_index, bar);
        let ts = grid_time_ns + jitter(h, if ghost { 6_000_000 } else { 5_000_000 });
        let velocity = if backbeat {
            103 + velocity_delta(hash(h, 3, 0), 5)
        } else {
            30 + velocity_delta(hash(h, 4, 0), 6)
        };
        hits.push(make_hit(profile, NOTE_SNARE, ts, session_start_ns, velocity));
    }

    hits
}

/// Pre-generate a deterministic mock response for one drill cycle.
///
/// Every response slot gets a small human jitter (mostly tight/good) plus a
/// deterministic sprinkle of late loose hits and missed strokes. Slot zero is
/// never dropped so even a one-note pattern has something to score.
pub fn generate_drill_hits(
    response_slots: &[GridSlot],
    cycle_index: i32,
    seed: u64,
    session_start_ns: i64,
) -> Vec<ScheduledHit> {
    let mut scheduled = Vec::with_capacity(response_slots.len());
    let cycle = cycle_index.max(0) as u64;
    for slot in response_slots {
        let slot_id = slot.slot_index.max(0) as u64;
        let h = hash(cycle.wrapping_add(1), slot_id, seed ^ 0xD411_1157);
        if slot.slot_index > 0 && h % 37 == 0 {
            continue; // missed stroke
        }
        let h_jitter = hash(h, 0x101, slot_id);
        let mut offset_ns = jitter(h_jitter, 9_000_000);
        let h_loose = hash(h, 0x202, cycle);
        if h_loose % 23 == 0 {
            // A handful of noticeably late or early strokes.
            offset_ns += if h_loose & 1 == 0 {
                21_000_000
            } else {
                -21_000_000
            };
        }
        // Slight tempo-dependent drift per cycle keeps successive cycles from
        // looking identical without moving the mean much.
        if cycle > 0 {
            offset_ns += ((cycle % 3) as i64 - 1) * 800_000;
        }
        let at_ns = slot.expected_ns + offset_ns;
        let velocity =
            (slot.step.cue_velocity + velocity_delta(hash(h, 0x303, slot_id), 5)).clamp(1, 127);
        let hit = HitEvent {
            timestamp_ns: at_ns,
            session_time_s: (at_ns - session_start_ns) as f64 / 1_000_000_000.0,
            note: slot.step.midi_note,
            velocity,
            pad: slot.step.target_pad.clone(),
            group: slot.step.target_group.clone(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        };
        scheduled.push(ScheduledHit { at_ns, hit });
    }
    scheduled.sort_by_key(|scheduled| scheduled.at_ns);
    scheduled
}

#[cfg(test)]
mod tests {
    use super::*;
    use drum_bench_core::engine::generator::generate_pattern;
    use drum_bench_core::profiles::load_builtin_profile;
    use std::collections::BTreeMap;

    #[test]
    fn demo_groove_produces_kick_snare_hats() {
        let profile = load_builtin_profile("roland_default").unwrap();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for step in 0..64u64 {
            let hits = demo_step_hits(&profile, step, step as i64 * DEMO_GRID_NS, 0);
            for hit in hits {
                *counts.entry(hit.group).or_default() += 1;
            }
        }
        // Four bars of eighth-note hats = 32, plus backbeats/ghosts and kicks.
        assert_eq!(counts.get("hihat").copied().unwrap_or(0), 32);
        assert!(counts.get("snare").copied().unwrap_or(0) >= 8);
        assert!(counts.get("kick").copied().unwrap_or(0) >= 8);
    }

    #[test]
    fn demo_is_deterministic() {
        let profile = load_builtin_profile("roland_default").unwrap();
        let first = demo_step_hits(&profile, 12, 1_000_000_000, 0);
        let second = demo_step_hits(&profile, 12, 1_000_000_000, 0);
        assert_eq!(first, second);
        assert!(!first.is_empty());
    }

    #[test]
    fn drill_mock_hits_are_deterministic_and_mostly_near_grid() {
        let pattern = generate_pattern("single_stroke", 1, 1, Some(7)).unwrap();
        let slots = drum_bench_core::engine::generator::build_grid_slots(
            &pattern,
            1_000_000_000,
            100.0,
            0,
        )
        .unwrap();
        let a = generate_drill_hits(&slots, 1, 99, 0);
        let b = generate_drill_hits(&slots, 1, 99, 0);
        assert_eq!(a, b);
        assert!(a.len() >= slots.len() / 2);
        let on_grid = a
            .iter()
            .filter(|scheduled| {
                slots.iter().any(|slot| {
                    (scheduled.hit.timestamp_ns - slot.expected_ns).abs() <= 35_000_000
                })
            })
            .count();
        assert!(on_grid * 2 >= a.len());
    }
}
