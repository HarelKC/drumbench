//! Recognized drum rudiments rendered as deterministic drill patterns.
//!
//! Every rudiment is described by a stick cycle with explicit grid-step
//! offsets. The cycle is repeated until it fills one bar, so a bar always
//! loops cleanly. Flams and drags use tightly spaced grid steps for their
//! grace notes, while rolls use repeated diddles and single strokes.

use crate::models::{DrillPattern, PatternStep};
use std::cmp::Ordering;

const NOTE_SNARE: i32 = 38;
const NOTE_KICK: i32 = 36;
const NOTE_HIHAT_PEDAL: i32 = 44;

const VEL_ACCENT: i32 = 112;
const VEL_NORMAL: i32 = 76;
const VEL_GHOST: i32 = 32;
const VEL_KICK: i32 = 104;
const VEL_KICK_SOFT: i32 = 86;
const VEL_HIHAT_PEDAL: i32 = 72;

/// Broad family a rudiment belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RudimentCategory {
    Roll,
    Diddle,
    Flam,
    Drag,
}

impl RudimentCategory {
    /// Lowercase stable label for the category.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Roll => "roll",
            Self::Diddle => "diddle",
            Self::Flam => "flam",
            Self::Drag => "drag",
        }
    }
}

/// Catalog metadata for one recognized rudiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RudimentInfo {
    pub name: &'static str,
    pub title: &'static str,
    pub category: RudimentCategory,
    pub description: &'static str,
}

/// Stable catalog of the 40 PAS International Drum Rudiments.
pub static RUDIMENTS: &[RudimentInfo] = &[
    // Roll rudiments (15)
    RudimentInfo {
        name: "single_stroke_roll",
        title: "Single Stroke Roll",
        category: RudimentCategory::Roll,
        description: "Continuous alternating 16th-note single strokes with beat accents",
    },
    RudimentInfo {
        name: "single_stroke_four",
        title: "Single Stroke Four",
        category: RudimentCategory::Roll,
        description: "Four alternating single strokes per beat, accented on the downbeat",
    },
    RudimentInfo {
        name: "single_stroke_seven",
        title: "Single Stroke Seven",
        category: RudimentCategory::Roll,
        description: "Seven alternating single strokes per cycle, accented on the first stroke",
    },
    RudimentInfo {
        name: "multiple_bounce_roll",
        title: "Multiple Bounce Roll",
        category: RudimentCategory::Roll,
        description: "Alternating multiple-bounce hand groups with steady buzz dynamics",
    },
    RudimentInfo {
        name: "triple_stroke_roll",
        title: "Triple Stroke Roll",
        category: RudimentCategory::Roll,
        description: "Continuous RRR LLL triple-stroke hand groups with group accents",
    },
    RudimentInfo {
        name: "double_stroke_roll",
        title: "Double Stroke Open Roll",
        category: RudimentCategory::Roll,
        description: "Continuous RRLL open double strokes with beat accents",
    },
    RudimentInfo {
        name: "five_stroke_roll",
        title: "Five Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RRLLR five-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "six_stroke_roll",
        title: "Six Stroke Roll",
        category: RudimentCategory::Roll,
        description: "R LL RR L six-stroke roll with accents on the first and last strokes",
    },
    RudimentInfo {
        name: "seven_stroke_roll",
        title: "Seven Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR L seven-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "nine_stroke_roll",
        title: "Nine Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL R nine-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "ten_stroke_roll",
        title: "Ten Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL R L ten-stroke roll with accents on the first and last strokes",
    },
    RudimentInfo {
        name: "eleven_stroke_roll",
        title: "Eleven Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL RR L eleven-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "thirteen_stroke_roll",
        title: "Thirteen Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL RR LL R thirteen-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "fifteen_stroke_roll",
        title: "Fifteen Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL RR LL RR L fifteen-stroke roll cycle with a final accent",
    },
    RudimentInfo {
        name: "seventeen_stroke_roll",
        title: "Seventeen Stroke Roll",
        category: RudimentCategory::Roll,
        description: "RR LL RR LL RR LL RR LL R seventeen-stroke roll cycle with a final accent",
    },
    // Diddle rudiments (4)
    RudimentInfo {
        name: "single_paradiddle",
        title: "Single Paradiddle",
        category: RudimentCategory::Diddle,
        description: "RLRR LRLL single paradiddles with group accents",
    },
    RudimentInfo {
        name: "double_paradiddle",
        title: "Double Paradiddle",
        category: RudimentCategory::Diddle,
        description: "RLRLRR LRLRLL double paradiddles in three-four time",
    },
    RudimentInfo {
        name: "triple_paradiddle",
        title: "Triple Paradiddle",
        category: RudimentCategory::Diddle,
        description: "RLRLRLRR LRLRLRLL triple paradiddles",
    },
    RudimentInfo {
        name: "single_paradiddle_diddle",
        title: "Single Paradiddle-Diddle",
        category: RudimentCategory::Diddle,
        description: "RLRRLL LRLLRR single paradiddle-diddle groupings",
    },
    // Flam rudiments (11)
    RudimentInfo {
        name: "flam",
        title: "Flam",
        category: RudimentCategory::Flam,
        description: "Alternating right and left flams with accented primary strokes",
    },
    RudimentInfo {
        name: "flam_accent",
        title: "Flam Accent",
        category: RudimentCategory::Flam,
        description: "Flammed triplet accents alternating hands",
    },
    RudimentInfo {
        name: "flam_tap",
        title: "Flam Tap",
        category: RudimentCategory::Flam,
        description: "Flam followed by a same-hand tap, alternating hands",
    },
    RudimentInfo {
        name: "flamacue",
        title: "Flamacue",
        category: RudimentCategory::Flam,
        description: "Flammed cue pattern with a displaced accent",
    },
    RudimentInfo {
        name: "flam_paradiddle",
        title: "Flam Paradiddle",
        category: RudimentCategory::Flam,
        description: "Single paradiddle with a flam grace note on each group start",
    },
    RudimentInfo {
        name: "single_flammed_mill",
        title: "Single Flammed Mill",
        category: RudimentCategory::Flam,
        description: "Flammed inverted paradiddles RRLR LLRL alternating hands",
    },
    RudimentInfo {
        name: "flam_paradiddle_diddle",
        title: "Flam Paradiddle-Diddle",
        category: RudimentCategory::Flam,
        description: "Flammed single paradiddle-diddles alternating hands",
    },
    RudimentInfo {
        name: "pataflafla",
        title: "Pataflafla",
        category: RudimentCategory::Flam,
        description: "Flammed R L R L pattern with a flam on the last stroke",
    },
    RudimentInfo {
        name: "swiss_army_triplet",
        title: "Swiss Army Triplet",
        category: RudimentCategory::Flam,
        description: "Flammed triplets with R R L / L L R groupings",
    },
    RudimentInfo {
        name: "inverted_flam_tap",
        title: "Inverted Flam Tap",
        category: RudimentCategory::Flam,
        description: "Alternating RRLL taps with the flam on the second note of each diddle",
    },
    RudimentInfo {
        name: "flam_drag",
        title: "Flam Drag",
        category: RudimentCategory::Flam,
        description: "Alternating flam-drag-tap groups: lR rrL R / rL llR L",
    },
    // Drag rudiments (10)
    RudimentInfo {
        name: "drag",
        title: "Drag",
        category: RudimentCategory::Drag,
        description: "Alternating single drags (ruffs): llR rrL",
    },
    RudimentInfo {
        name: "single_drag_tap",
        title: "Single Drag Tap",
        category: RudimentCategory::Drag,
        description: "Single drag followed by a tap, alternating hands: llR L rrL R",
    },
    RudimentInfo {
        name: "double_drag_tap",
        title: "Double Drag Tap",
        category: RudimentCategory::Drag,
        description: "Two drags followed by a tap, alternating hands",
    },
    RudimentInfo {
        name: "lesson_25",
        title: "Lesson 25",
        category: RudimentCategory::Drag,
        description: "Drag, tap, tap pattern alternating hands",
    },
    RudimentInfo {
        name: "single_dragadiddle",
        title: "Single Dragadiddle",
        category: RudimentCategory::Drag,
        description: "Paradiddle with a single drag grace before each group",
    },
    RudimentInfo {
        name: "drag_paradiddle_no_1",
        title: "Drag Paradiddle No. 1",
        category: RudimentCategory::Drag,
        description: "Single stroke, drag, then paradiddle tail: R llR L R R",
    },
    RudimentInfo {
        name: "drag_paradiddle_no_2",
        title: "Drag Paradiddle No. 2",
        category: RudimentCategory::Drag,
        description: "Two single strokes, drag, then paradiddle tail: R R llR L R R",
    },
    RudimentInfo {
        name: "single_ratamacue",
        title: "Single Ratamacue",
        category: RudimentCategory::Drag,
        description: "Single drag leading into a L R L / R L R ratamacue",
    },
    RudimentInfo {
        name: "double_ratamacue",
        title: "Double Ratamacue",
        category: RudimentCategory::Drag,
        description: "Double drag leading into a ratamacue",
    },
    RudimentInfo {
        name: "triple_ratamacue",
        title: "Triple Ratamacue",
        category: RudimentCategory::Drag,
        description: "Triple drag leading into a ratamacue",
    },
];

/// Return the full rudiment catalog.
pub fn rudiment_infos() -> &'static [RudimentInfo] {
    RUDIMENTS
}

/// Look up a rudiment by plain name or `rudiment_`-prefixed name.
pub fn find_rudiment(name: &str) -> Option<&'static RudimentInfo> {
    let plain = name.strip_prefix("rudiment_").unwrap_or(name);
    let canonical = match plain {
        // Backwards-compatible aliases for the old catalog spellings.
        "paradigm_diddle" => "single_paradiddle_diddle",
        "double_stroke_open_roll" => "double_stroke_roll",
        _ => plain,
    };
    RUDIMENTS.iter().find(|info| info.name == canonical)
}

#[derive(Debug, Clone, Copy)]
struct Stroke {
    /// Offset inside the cycle in grid steps.
    offset_steps: i32,
    sticking: &'static str,
    accent: bool,
    velocity: i32,
    ghost: bool,
}

const fn hit(offset_steps: i32, sticking: &'static str, accent: bool) -> Stroke {
    Stroke {
        offset_steps,
        sticking,
        accent,
        velocity: if accent { VEL_ACCENT } else { VEL_NORMAL },
        ghost: false,
    }
}

const fn soft_hit(offset_steps: i32, sticking: &'static str, velocity: i32) -> Stroke {
    Stroke {
        offset_steps,
        sticking,
        accent: false,
        velocity,
        ghost: false,
    }
}

const fn grace(offset_steps: i32, sticking: &'static str) -> Stroke {
    Stroke {
        offset_steps,
        sticking,
        accent: false,
        velocity: VEL_GHOST,
        ghost: true,
    }
}

struct RudimentDef {
    subdivisions_per_beat: i32,
    time_sig_num: i32,
    cycle_steps: i32,
    strokes: &'static [Stroke],
}

fn definition(name: &str) -> Option<RudimentDef> {
    let def = match name {
        "single_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "L", false),
                hit(4, "R", true),
                hit(5, "L", false),
                hit(6, "R", false),
                hit(7, "L", false),
                hit(8, "R", true),
                hit(9, "L", false),
                hit(10, "R", false),
                hit(11, "L", false),
                hit(12, "R", true),
                hit(13, "L", false),
                hit(14, "R", false),
                hit(15, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "single_stroke_four" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 4,
                strokes: STROKES,
            }
        }
        "single_stroke_seven" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "L", false),
                hit(6, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 7,
            time_sig_num: 4,
            cycle_steps: 7,
                strokes: STROKES,
            }
        }
        "multiple_bounce_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                soft_hit(1, "R", 64),
                soft_hit(2, "R", 72),
                soft_hit(3, "R", 64),
                hit(4, "L", true),
                soft_hit(5, "L", 64),
                soft_hit(6, "L", 72),
                soft_hit(7, "L", 64),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "triple_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "R", false),
                hit(2, "R", false),
                hit(3, "L", true),
                hit(4, "L", false),
                hit(5, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 6,
            time_sig_num: 4,
            cycle_steps: 6,
                strokes: STROKES,
            }
        }
        "double_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", true),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "five_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 5,
            time_sig_num: 4,
            cycle_steps: 5,
                strokes: STROKES,
            }
        }
        "six_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "L", false),
                hit(3, "R", false),
                hit(4, "R", false),
                hit(5, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 6,
            time_sig_num: 4,
            cycle_steps: 6,
                strokes: STROKES,
            }
        }
        "seven_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 7,
            time_sig_num: 4,
            cycle_steps: 7,
                strokes: STROKES,
            }
        }
        "nine_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 9,
            time_sig_num: 4,
            cycle_steps: 9,
                strokes: STROKES,
            }
        }
        "ten_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", false),
                hit(9, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 10,
            time_sig_num: 4,
            cycle_steps: 10,
                strokes: STROKES,
            }
        }
        "eleven_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", false),
                hit(9, "R", false),
                hit(10, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 11,
            time_sig_num: 4,
            cycle_steps: 11,
                strokes: STROKES,
            }
        }
        "thirteen_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", false),
                hit(9, "R", false),
                hit(10, "L", false),
                hit(11, "L", false),
                hit(12, "R", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 13,
            time_sig_num: 4,
            cycle_steps: 13,
                strokes: STROKES,
            }
        }
        "fifteen_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", false),
                hit(9, "R", false),
                hit(10, "L", false),
                hit(11, "L", false),
                hit(12, "R", false),
                hit(13, "R", false),
                hit(14, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 15,
            time_sig_num: 4,
            cycle_steps: 15,
                strokes: STROKES,
            }
        }
        "seventeen_stroke_roll" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                hit(1, "R", false),
                hit(2, "L", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
                hit(8, "R", false),
                hit(9, "R", false),
                hit(10, "L", false),
                hit(11, "L", false),
                hit(12, "R", false),
                hit(13, "R", false),
                hit(14, "L", false),
                hit(15, "L", false),
                hit(16, "R", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 17,
            time_sig_num: 4,
            cycle_steps: 17,
                strokes: STROKES,
            }
        }
        "single_paradiddle" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "R", false),
                hit(4, "L", true),
                hit(5, "R", false),
                hit(6, "L", false),
                hit(7, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "double_paradiddle" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "R", false),
                hit(6, "L", true),
                hit(7, "R", false),
                hit(8, "L", false),
                hit(9, "R", false),
                hit(10, "L", false),
                hit(11, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 3,
            cycle_steps: 12,
                strokes: STROKES,
            }
        }
        "triple_paradiddle" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "L", false),
                hit(4, "R", false),
                hit(5, "L", false),
                hit(6, "R", false),
                hit(7, "R", false),
                hit(8, "L", true),
                hit(9, "R", false),
                hit(10, "L", false),
                hit(11, "R", false),
                hit(12, "L", false),
                hit(13, "R", false),
                hit(14, "L", false),
                hit(15, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "single_paradiddle_diddle" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(1, "L", false),
                hit(2, "R", false),
                hit(3, "R", false),
                hit(4, "L", false),
                hit(5, "L", false),
                hit(6, "L", true),
                hit(7, "R", false),
                hit(8, "L", false),
                hit(9, "L", false),
                hit(10, "R", false),
                hit(11, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 6,
            time_sig_num: 4,
            cycle_steps: 12,
                strokes: STROKES,
            }
        }
        "flam" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                grace(4, "R"),
                hit(5, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "flam_accent" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(2, "L", false),
                hit(3, "R", false),
                grace(4, "R"),
                hit(5, "L", true),
                hit(6, "R", false),
                hit(7, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "flam_tap" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(2, "R", false),
                grace(4, "R"),
                hit(5, "L", true),
                hit(6, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "flamacue" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(2, "L", false),
                hit(3, "R", false),
                hit(4, "L", false),
                hit(6, "R", true),
                grace(8, "R"),
                hit(9, "L", true),
                hit(10, "R", false),
                hit(11, "L", false),
                hit(12, "R", false),
                hit(14, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "flam_paradiddle" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(3, "L", false),
                hit(5, "R", false),
                hit(7, "R", false),
                grace(8, "R"),
                hit(9, "L", true),
                hit(11, "R", false),
                hit(13, "L", false),
                hit(15, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "single_flammed_mill" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(3, "R", false),
                hit(5, "L", false),
                hit(7, "R", false),
                grace(8, "R"),
                hit(9, "L", true),
                hit(11, "L", false),
                hit(13, "R", false),
                hit(15, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "flam_paradiddle_diddle" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(3, "L", false),
                hit(5, "R", false),
                hit(7, "R", false),
                hit(9, "L", false),
                hit(11, "L", false),
                grace(16, "R"),
                hit(17, "L", true),
                hit(19, "R", false),
                hit(21, "L", false),
                hit(23, "L", false),
                hit(25, "R", false),
                hit(27, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "swiss_army_triplet" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(2, "R", false),
                hit(3, "L", false),
                grace(4, "R"),
                hit(5, "L", true),
                hit(6, "L", false),
                hit(7, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "pataflafla" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                hit(2, "L", false),
                hit(3, "R", false),
                grace(4, "R"),
                hit(5, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "inverted_flam_tap" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", false),
                grace(1, "L"),
                hit(2, "R", true),
                hit(3, "L", false),
                grace(4, "R"),
                hit(5, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "flam_drag" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                hit(1, "R", true),
                grace(2, "R"),
                grace(3, "R"),
                hit(4, "L", false),
                hit(6, "R", false),
                grace(8, "R"),
                hit(9, "L", true),
                grace(10, "L"),
                grace(11, "L"),
                hit(12, "R", false),
                hit(14, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "drag" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                grace(4, "R"),
                grace(5, "R"),
                hit(6, "L", true),
            ];
            RudimentDef {
            subdivisions_per_beat: 4,
            time_sig_num: 4,
            cycle_steps: 8,
                strokes: STROKES,
            }
        }
        "single_drag_tap" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                hit(4, "L", false),
                grace(8, "R"),
                grace(9, "R"),
                hit(10, "L", true),
                hit(12, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "double_drag_tap" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                grace(3, "L"),
                grace(4, "L"),
                hit(5, "R", true),
                hit(6, "L", false),
                grace(8, "R"),
                grace(9, "R"),
                hit(10, "L", true),
                grace(11, "R"),
                grace(12, "R"),
                hit(13, "L", true),
                hit(14, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "lesson_25" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                hit(4, "L", false),
                hit(6, "R", false),
                grace(8, "R"),
                grace(9, "R"),
                hit(10, "L", true),
                hit(12, "R", false),
                hit(14, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 16,
                strokes: STROKES,
            }
        }
        "single_dragadiddle" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                hit(6, "L", false),
                hit(10, "R", false),
                hit(14, "R", false),
                grace(16, "R"),
                grace(17, "R"),
                hit(18, "L", true),
                hit(22, "R", false),
                hit(26, "L", false),
                hit(30, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "drag_paradiddle_no_1" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                grace(2, "L"),
                grace(3, "L"),
                hit(4, "R", false),
                hit(6, "L", false),
                hit(8, "R", false),
                hit(10, "R", false),
                hit(16, "L", true),
                grace(18, "R"),
                grace(19, "R"),
                hit(20, "L", false),
                hit(22, "R", false),
                hit(24, "L", false),
                hit(26, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "drag_paradiddle_no_2" => {
            const STROKES: &[Stroke] = &[
                hit(0, "R", true),
                hit(2, "R", false),
                grace(4, "L"),
                grace(5, "L"),
                hit(6, "R", false),
                hit(8, "L", false),
                hit(10, "R", false),
                hit(12, "R", false),
                hit(16, "L", true),
                hit(18, "L", false),
                grace(20, "R"),
                grace(21, "R"),
                hit(22, "L", false),
                hit(24, "R", false),
                hit(26, "L", false),
                hit(28, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "single_ratamacue" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                hit(4, "L", false),
                hit(6, "R", false),
                hit(8, "L", false),
                grace(16, "R"),
                grace(17, "R"),
                hit(18, "L", true),
                hit(20, "R", false),
                hit(22, "L", false),
                hit(24, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "double_ratamacue" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                grace(4, "L"),
                grace(5, "L"),
                hit(6, "R", true),
                hit(8, "L", false),
                hit(10, "R", false),
                hit(12, "L", false),
                grace(16, "R"),
                grace(17, "R"),
                hit(18, "L", true),
                grace(20, "R"),
                grace(21, "R"),
                hit(22, "L", true),
                hit(24, "R", false),
                hit(26, "L", false),
                hit(28, "R", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        "triple_ratamacue" => {
            const STROKES: &[Stroke] = &[
                grace(0, "L"),
                grace(1, "L"),
                hit(2, "R", true),
                grace(3, "L"),
                grace(4, "L"),
                hit(5, "R", true),
                grace(6, "L"),
                grace(7, "L"),
                hit(8, "R", true),
                hit(10, "L", false),
                hit(12, "R", false),
                grace(16, "R"),
                grace(17, "R"),
                hit(18, "L", true),
                grace(19, "R"),
                grace(20, "R"),
                hit(21, "L", true),
                grace(22, "R"),
                grace(23, "R"),
                hit(24, "L", true),
                hit(26, "R", false),
                hit(28, "L", false),
            ];
            RudimentDef {
            subdivisions_per_beat: 8,
            time_sig_num: 4,
            cycle_steps: 32,
                strokes: STROKES,
            }
        }
        _ => return None,
    };
    Some(def)
}

fn foot_step(
    bar_offset_beats: f64,
    beats_per_bar: f64,
    beat: i32,
    subdivisions_per_beat: i32,
    group: &str,
    pad: &str,
    note: i32,
    velocity: i32,
    accent: bool,
) -> PatternStep {
    let _ = beats_per_bar;
    PatternStep {
        bar_offset_beats: bar_offset_beats + beat as f64,
        subdivision_index: beat * subdivisions_per_beat,
        target_group: group.to_string(),
        target_pad: pad.to_string(),
        sticking: "F".to_string(),
        accent,
        midi_note: note,
        cue_velocity: velocity.clamp(1, 127),
    }
}

/// Build a [`DrillPattern`] for a recognized rudiment.
///
/// `name` accepts either the plain catalog name (for example
/// `"single_paradiddle"`) or its generator form (`"rudiment_single_paradiddle"`).
/// `levels` 1..=5 add foot-layer dynamics while preserving the stick cycle.
pub fn build_rudiment(
    name: &str,
    level: i32,
    bars: i32,
    seed: Option<u64>,
) -> Result<DrillPattern, String> {
    let info = find_rudiment(name)
        .ok_or_else(|| format!("unknown rudiment '{name}'"))?;
    if bars < 1 {
        return Err(format!("bars must be >= 1, got {bars}"));
    }
    if level < 1 {
        return Err(format!("level must be >= 1, got {level}"));
    }
    let def = definition(info.name)
        .ok_or_else(|| format!("missing rudiment definition for '{}'", info.name))?;

    let _ = seed;
    let effective_level = level.clamp(1, 5);
    let grid_steps = def.time_sig_num * def.subdivisions_per_beat;
    if def.cycle_steps <= 0 || grid_steps % def.cycle_steps != 0 {
        return Err(format!(
            "rudiment '{}' cycle does not fill the bar grid",
            info.name
        ));
    }
    let repeats = grid_steps / def.cycle_steps;
    let bar_beats = def.time_sig_num as f64;
    let mut steps = Vec::new();

    for bar in 0..bars {
        let bar_base = bar as f64 * bar_beats;
        for repeat in 0..repeats {
            for stroke in def.strokes {
                let local_step = repeat * def.cycle_steps + stroke.offset_steps;
                let offset_beats =
                    bar_base + local_step as f64 / def.subdivisions_per_beat as f64;
                steps.push(PatternStep {
                    bar_offset_beats: offset_beats,
                    subdivision_index: local_step,
                    target_group: "snare".to_string(),
                    target_pad: "snare_head".to_string(),
                    sticking: stroke.sticking.to_string(),
                    accent: stroke.accent,
                    midi_note: NOTE_SNARE,
                    cue_velocity: if stroke.ghost {
                        stroke.velocity.min(VEL_GHOST)
                    } else {
                        stroke.velocity
                    }
                    .clamp(1, 127),
                });
            }
        }

        if effective_level >= 3 {
            let kick_beats: &[i32] = &[0, 2];
            for &beat in kick_beats {
                steps.push(foot_step(
                    bar_base,
                    bar_beats,
                    beat,
                    def.subdivisions_per_beat,
                    "kick",
                    "kick",
                    NOTE_KICK,
                    VEL_KICK,
                    true,
                ));
            }
        }
        if effective_level >= 4 {
            for beat in 0..def.time_sig_num {
                steps.push(foot_step(
                    bar_base,
                    bar_beats,
                    beat,
                    def.subdivisions_per_beat,
                    "hihat",
                    "hihat_pedal",
                    NOTE_HIHAT_PEDAL,
                    VEL_HIHAT_PEDAL,
                    false,
                ));
            }
        }
        if effective_level >= 5 {
            let extra_kicks: &[i32] = if def.time_sig_num >= 4 {
                &[1, 3]
            } else {
                &[1]
            };
            for &beat in extra_kicks {
                steps.push(foot_step(
                    bar_base,
                    bar_beats,
                    beat,
                    def.subdivisions_per_beat,
                    "kick",
                    "kick",
                    NOTE_KICK,
                    VEL_KICK_SOFT,
                    false,
                ));
            }
        }
    }

    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.target_group.cmp(&right.target_group))
            .then_with(|| left.subdivision_index.cmp(&right.subdivision_index))
    });

    Ok(DrillPattern {
        name: name.to_string(),
        description: info.description.to_string(),
        time_sig_num: def.time_sig_num,
        time_sig_den: 4,
        subdivisions_per_beat: def.subdivisions_per_beat,
        bars,
        level,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::generator::{generate_pattern, list_patterns};
    use std::collections::{BTreeMap, BTreeSet};

    fn snare(step: &PatternStep) -> bool {
        step.target_group == "snare"
    }

    fn is_grace(step: &PatternStep) -> bool {
        snare(step) && step.cue_velocity == VEL_GHOST
    }

    fn all_sticking(pattern: &DrillPattern) -> String {
        pattern
            .steps
            .iter()
            .filter(|step| snare(step))
            .map(|step| step.sticking.as_str())
            .collect()
    }

    fn primary_sticking(pattern: &DrillPattern) -> String {
        pattern
            .steps
            .iter()
            .filter(|step| snare(step) && !is_grace(step))
            .map(|step| step.sticking.as_str())
            .collect()
    }

    fn snare_accent_steps(pattern: &DrillPattern) -> Vec<i32> {
        pattern
            .steps
            .iter()
            .filter(|step| snare(step) && step.accent)
            .map(|step| step.subdivision_index)
            .collect()
    }

    #[test]
    fn catalog_has_exact_official_forty_rudiments_across_all_categories() {
        let infos = rudiment_infos();
        assert_eq!(infos.len(), 40, "catalog must contain the official 40 rudiments");

        let names: BTreeSet<&str> = infos.iter().map(|info| info.name).collect();
        assert_eq!(names.len(), infos.len(), "rudiment names must be unique");

        let expected_names: BTreeSet<&str> = [
            "single_stroke_roll",
            "single_stroke_four",
            "single_stroke_seven",
            "multiple_bounce_roll",
            "triple_stroke_roll",
            "double_stroke_roll",
            "five_stroke_roll",
            "six_stroke_roll",
            "seven_stroke_roll",
            "nine_stroke_roll",
            "ten_stroke_roll",
            "eleven_stroke_roll",
            "thirteen_stroke_roll",
            "fifteen_stroke_roll",
            "seventeen_stroke_roll",
            "single_paradiddle",
            "double_paradiddle",
            "triple_paradiddle",
            "single_paradiddle_diddle",
            "flam",
            "flam_accent",
            "flam_tap",
            "flamacue",
            "flam_paradiddle",
            "single_flammed_mill",
            "flam_paradiddle_diddle",
            "pataflafla",
            "swiss_army_triplet",
            "inverted_flam_tap",
            "flam_drag",
            "drag",
            "single_drag_tap",
            "double_drag_tap",
            "lesson_25",
            "single_dragadiddle",
            "drag_paradiddle_no_1",
            "drag_paradiddle_no_2",
            "single_ratamacue",
            "double_ratamacue",
            "triple_ratamacue",
        ]
        .into_iter()
        .collect();
        assert_eq!(names, expected_names);

        let mut category_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for info in infos {
            *category_counts.entry(info.category.as_str()).or_default() += 1;
        }
        assert_eq!(category_counts.get("roll"), Some(&15));
        assert_eq!(category_counts.get("diddle"), Some(&4));
        assert_eq!(category_counts.get("flam"), Some(&11));
        assert_eq!(category_counts.get("drag"), Some(&10));
        assert_eq!(
            category_counts.keys().copied().collect::<BTreeSet<_>>(),
            ["roll", "diddle", "flam", "drag"].into_iter().collect()
        );

        assert!(infos.iter().all(|info| !info.name.starts_with("rudiment_")));
        assert!(infos.iter().all(|info| !info.title.is_empty()));
        assert!(infos.iter().all(|info| !info.description.is_empty()));

        let titles: BTreeSet<&str> = infos.iter().map(|info| info.title).collect();
        assert_eq!(titles.len(), infos.len(), "rudiment titles should be unique");
    }

    #[test]
    fn legacy_rudiment_aliases_still_resolve() {
        assert_eq!(
            find_rudiment("paradigm_diddle").map(|info| info.name),
            Some("single_paradiddle_diddle")
        );
        assert_eq!(
            find_rudiment("rudiment_paradigm_diddle").map(|info| info.name),
            Some("single_paradiddle_diddle")
        );
        assert_eq!(
            find_rudiment("double_stroke_open_roll").map(|info| info.name),
            Some("double_stroke_roll")
        );
        let legacy = generate_pattern("rudiment_paradigm_diddle", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&legacy), "RLRRLLLRLLRR".repeat(2));
    }

    #[test]
    fn every_rudiment_is_valid_for_one_and_two_bars_at_levels_one_and_five() {
        for info in rudiment_infos() {
            for bars in [1, 2] {
                for level in [1, 5] {
                    let pattern = build_rudiment(info.name, level, bars, Some(42)).unwrap();
                    assert_eq!(pattern.name, info.name);
                    assert_eq!(pattern.description, info.description);
                    assert_eq!(pattern.bars, bars);
                    assert_eq!(pattern.level, level);
                    assert_eq!(pattern.time_sig_den, 4);
                    assert!((3..=4).contains(&pattern.time_sig_num));
                    assert!(pattern.subdivisions_per_beat > 0);
                    assert!(!pattern.steps.is_empty());

                    let bar_beats = pattern.time_sig_num as f64;
                    let mut keys = Vec::new();
                    for step in &pattern.steps {
                        assert!(step.bar_offset_beats >= 0.0);
                        assert!(step.bar_offset_beats < bar_beats * bars as f64);
                        assert!(step.subdivision_index >= 0);
                        assert!(!step.target_group.is_empty());
                        assert!(!step.target_pad.is_empty());
                        assert!(
                            matches!(step.sticking.as_str(), "R" | "L" | "F"),
                            "invalid sticking '{}'",
                            step.sticking
                        );
                        assert!((0..=127).contains(&step.midi_note));
                        assert!((1..=127).contains(&step.cue_velocity));
                        keys.push((
                            step.bar_offset_beats.to_bits(),
                            step.target_group.clone(),
                            step.subdivision_index,
                        ));
                    }
                    let mut sorted = keys.clone();
                    sorted.sort();
                    assert_eq!(keys, sorted, "steps must be sorted");
                }
            }
        }
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        assert!(build_rudiment("nope", 1, 1, None).is_err());
        assert!(build_rudiment("single_paradiddle", 1, 0, None).is_err());
        assert!(build_rudiment("single_paradiddle", 1, -1, None).is_err());
        assert!(build_rudiment("single_paradiddle", 0, 1, None).is_err());
        let err = generate_pattern("rudiment_nope", 1, 1, None).unwrap_err();
        assert!(err.contains("unknown pattern 'rudiment_nope'"), "{err}");
    }

    #[test]
    fn generator_lists_existing_patterns_then_all_rudiments() {
        let names = list_patterns();
        let existing = [
            "single_stroke",
            "double_stroke",
            "paradiddle",
            "paradiddle_diddle",
            "polyrhythm_3_2",
            "polyrhythm_5_4",
            "syncopated_groove",
        ];
        assert_eq!(&names[..7], &existing);
        assert_eq!(names.len(), 7 + 40);
        assert_eq!(names.len(), 7 + rudiment_infos().len());
        for (actual, info) in names[7..].iter().zip(rudiment_infos()) {
            assert_eq!(actual, &format!("rudiment_{}", info.name));
        }
        let rudiment = generate_pattern("rudiment_single_paradiddle", 1, 1, None).unwrap();
        assert_eq!(rudiment.name, "rudiment_single_paradiddle");
        assert_eq!(primary_sticking(&rudiment), "RLRRLRLL".repeat(2));
    }

    #[test]
    fn representative_sticking_patterns_are_preserved() {
        let singles = build_rudiment("single_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&singles), "RL".repeat(8));

        let doubles = build_rudiment("double_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&doubles), "RRLL".repeat(4));
        assert_eq!(&all_sticking(&doubles)[..4], "RRLL");

        let paradise = build_rudiment("single_paradiddle", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&paradise), "RLRRLRLL".repeat(2));
        assert_eq!(&all_sticking(&paradise)[..4], "RLRR");
        assert_eq!(&all_sticking(&paradise)[4..8], "LRLL");

        let double_par = build_rudiment("double_paradiddle", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&double_par), "RLRLRRLRLRLL");

        let five = build_rudiment("five_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(&all_sticking(&five)[..5], "RRLLR");
        assert_eq!(all_sticking(&five), "RRLLR".repeat(4));

        let flam_accent = build_rudiment("flam_accent", 1, 1, None).unwrap();
        let accents = snare_accent_steps(&flam_accent);
        assert_eq!(accents, vec![1, 5, 9, 13]);
        assert_eq!(all_sticking(&flam_accent), "LRLRRLRL".repeat(2));

        let flam = build_rudiment("flam", 1, 1, None).unwrap();
        let grace_count = flam.steps.iter().filter(|step| is_grace(step)).count();
        assert!(grace_count > 0);
        assert!(flam.steps.iter().any(|step| snare(step) && step.accent));

        let ratamacue = build_rudiment("single_ratamacue", 1, 1, None).unwrap();
        let rat_sticking = all_sticking(&ratamacue);
        assert!(rat_sticking.contains("LLRLRL"), "{rat_sticking}");
        assert!(rat_sticking.contains("RRLRLR"), "{rat_sticking}");
        let drag_graces = ratamacue.steps.iter().filter(|step| is_grace(step)).count();
        assert!(drag_graces >= 4);
        assert!(ratamacue.steps.iter().any(|step| step.accent && snare(step)));

        let drag_tap = build_rudiment("single_drag_tap", 1, 1, None).unwrap();
        assert!(all_sticking(&drag_tap).contains("LLRL"));
        assert!(all_sticking(&drag_tap).contains("RRLR"));
    }

    #[test]
    fn added_roll_stickings_and_stroke_counts_are_official() {
        let triple = build_rudiment("triple_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&triple), "RRRLLL".repeat(4));
        assert_eq!(&snare_accent_steps(&triple)[..2], &[0, 3]);

        let six = build_rudiment("six_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(all_sticking(&six), "RLLRRL".repeat(4));
        assert_eq!(snare_accent_steps(&six), vec![0, 5, 6, 11, 12, 17, 18, 23]);

        let rolls = [
            ("seven_stroke_roll", "RRLLRRL".repeat(4)),
            ("nine_stroke_roll", "RRLLRRLLR".repeat(4)),
            ("ten_stroke_roll", "RRLLRRLLRL".repeat(4)),
            ("eleven_stroke_roll", "RRLLRRLLRRL".repeat(4)),
            ("thirteen_stroke_roll", "RRLLRRLLRRLLR".repeat(4)),
            ("fifteen_stroke_roll", "RRLLRRLLRRLLRRL".repeat(4)),
            ("seventeen_stroke_roll", "RRLLRRLLRRLLRRLLR".repeat(4)),
        ];
        for (name, expected) in rolls {
            let pattern = build_rudiment(name, 1, 1, None).unwrap();
            assert_eq!(all_sticking(&pattern), expected, "{name}");
            let steps = snare_accent_steps(&pattern);
            assert!(!steps.is_empty(), "{name} should have an accent");
        }

        let ten = build_rudiment("ten_stroke_roll", 1, 1, None).unwrap();
        assert_eq!(&snare_accent_steps(&ten)[..2], &[0, 9]);
    }

    #[test]
    fn added_flam_stickings_match_official_patterns() {
        let paradigm = build_rudiment("single_paradiddle_diddle", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&paradigm), "RLRRLLLRLLRR".repeat(2));
        assert_eq!(snare_accent_steps(&paradigm), vec![0, 6, 12, 18]);

        let mill = build_rudiment("single_flammed_mill", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&mill), "RRLRLLRL".repeat(2));
        assert_eq!(mill.steps.iter().filter(|step| is_grace(step)).count(), 4);
        assert!(all_sticking(&mill).contains("LRRLR"));
        assert!(all_sticking(&mill).contains("RLLRL"));

        let flam_diddle = build_rudiment("flam_paradiddle_diddle", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&flam_diddle), "RLRRLLLRLLRR");
        assert_eq!(snare_accent_steps(&flam_diddle), vec![1, 17]);
        assert_eq!(flam_diddle.steps.iter().filter(|step| is_grace(step)).count(), 2);

        let inverted = build_rudiment("inverted_flam_tap", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&inverted), "RRLLRRLL");
        assert_eq!(all_sticking(&inverted), "RLRLRL".repeat(2));
        assert_eq!(snare_accent_steps(&inverted), vec![2, 5, 10, 13]);

        let flam_drag = build_rudiment("flam_drag", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&flam_drag), "RLRLRL".repeat(2));
        assert_eq!(flam_drag.steps.iter().filter(|step| is_grace(step)).count(), 12);
        assert_eq!(snare_accent_steps(&flam_drag), vec![1, 9, 17, 25]);
        assert!(all_sticking(&flam_drag).contains("LRRRLR"));
        assert!(all_sticking(&flam_drag).contains("RLLLRL"));
    }

    #[test]
    fn added_drag_stickings_match_official_patterns() {
        let drag = build_rudiment("drag", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&drag), "RLRL");
        assert!(all_sticking(&drag).contains("LLR"));
        assert!(all_sticking(&drag).contains("RRL"));
        assert_eq!(drag.steps.iter().filter(|step| is_grace(step)).count(), 8);
        assert_eq!(snare_accent_steps(&drag), vec![2, 6, 10, 14]);

        let no1 = build_rudiment("drag_paradiddle_no_1", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&no1), "RRLRRLLRLL");
        assert_eq!(no1.steps.iter().filter(|step| is_grace(step)).count(), 4);
        assert_eq!(snare_accent_steps(&no1), vec![0, 16]);

        let no2 = build_rudiment("drag_paradiddle_no_2", 1, 1, None).unwrap();
        assert_eq!(primary_sticking(&no2), "RRRLRRLLLRLL");
        assert_eq!(no2.steps.iter().filter(|step| is_grace(step)).count(), 4);
        assert_eq!(snare_accent_steps(&no2), vec![0, 16]);
    }

    #[test]
    fn levels_add_foot_layers_without_changing_stick_cycle() {
        for info in rudiment_infos() {
            let level_one = build_rudiment(info.name, 1, 1, None).unwrap();
            let level_three = build_rudiment(info.name, 3, 1, None).unwrap();
            let level_four = build_rudiment(info.name, 4, 1, None).unwrap();
            let level_five = build_rudiment(info.name, 5, 1, None).unwrap();

            let base_sticks: Vec<(u64, String, bool, i32)> = level_one
                .steps
                .iter()
                .filter(|step| snare(step))
                .map(|step| {
                    (
                        step.bar_offset_beats.to_bits(),
                        step.sticking.clone(),
                        step.accent,
                        step.cue_velocity,
                    )
                })
                .collect();
            for advanced in [&level_three, &level_four, &level_five] {
                let sticks: Vec<(u64, String, bool, i32)> = advanced
                    .steps
                    .iter()
                    .filter(|step| snare(step))
                    .map(|step| {
                        (
                            step.bar_offset_beats.to_bits(),
                            step.sticking.clone(),
                            step.accent,
                            step.cue_velocity,
                        )
                    })
                    .collect();
                assert_eq!(sticks, base_sticks, "{} stick cycle changed", info.name);
            }
            assert!(level_one.steps.iter().all(|step| snare(step)));
            assert!(level_three.steps.iter().any(|step| step.target_group == "kick"));
            assert!(level_four.steps.iter().any(|step| step.target_group == "hihat"));
            assert!(
                level_five
                    .steps
                    .iter()
                    .filter(|step| step.target_group == "kick")
                    .count()
                    > level_three
                        .steps
                        .iter()
                        .filter(|step| step.target_group == "kick")
                        .count()
            );
        }
    }
}
