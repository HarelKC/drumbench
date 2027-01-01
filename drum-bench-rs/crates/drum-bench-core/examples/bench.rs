//! Fair micro-benchmark of drum-bench-core workloads.
//!
//! Inputs are generated deterministically in the same way as bench_py.py so
//! checksums can be compared between the Rust port and Python reference.

use drum_bench_core::analysis::dynamics::compute_dynamic_metrics;
use drum_bench_core::analysis::report::build_drill_report;
use drum_bench_core::analysis::timing::{align_hits_to_grid, score_bar};
use drum_bench_core::charts::ascii_tab::{emit_ascii_chart, parse_ascii_chart};
use drum_bench_core::charts::compile::compile_chart;
use drum_bench_core::charts::model::{Chart, ChartEvent};
use drum_bench_core::models::{
    DrillBarResult, DrillHitRecord, GridSlot, HitEvent, PatternStep,
};
use std::hint::black_box;
use std::time::Instant;

const TRIALS: usize = 5;

const TIMING_ITERS: usize = 30;
const DYNAMICS_ITERS: usize = 50;
const REPORT_ITERS: usize = 200;
const ASCII_ITERS: usize = 50;
const COMPILE_ITERS: usize = 50;

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn make_hit(timestamp_ns: i64, velocity: i32, note: i32, pad: &str, group: &str) -> HitEvent {
    HitEvent {
        timestamp_ns,
        session_time_s: timestamp_ns as f64 / 1_000_000_000.0,
        note,
        velocity,
        pad: pad.to_string(),
        group: group.to_string(),
        zone: "head".to_string(),
        hihat_cc4: None,
        position_cc: None,
    }
}

fn build_timing_inputs() -> (Vec<GridSlot>, Vec<HitEvent>) {
    const BARS: usize = 125;
    const SUBS: usize = 16;
    const STEP_NS: i64 = 125_000_000;

    let mut slots = Vec::with_capacity(BARS * SUBS);
    let mut hits = Vec::with_capacity(2000);
    let mut state: u64 = 0x1234_5678_9ABC_DEF1;

    for bar in 0..BARS {
        for sub in 0..SUBS {
            let idx = bar * SUBS + sub;
            let expected_ns = idx as i64 * STEP_NS;
            let accent = sub % 4 == 0;
            let step = PatternStep {
                bar_offset_beats: bar as f64 * 4.0 + sub as f64 * 0.25,
                subdivision_index: sub as i32,
                target_group: "snare".to_string(),
                target_pad: "snare_head".to_string(),
                sticking: if (bar + sub) % 2 == 0 {
                    "L".to_string()
                } else {
                    "R".to_string()
                },
                accent,
                midi_note: 38,
                cue_velocity: if accent { 112 } else { 76 },
            };
            slots.push(GridSlot {
                slot_index: idx as i32,
                bar_index: bar as i32,
                expected_ns,
                step,
            });

            let r = lcg_next(&mut state);
            if r % 100 < 4 {
                continue; // miss
            }
            let jitter_ms = (lcg_next(&mut state) % 11) as i64 - 5;
            let ts = expected_ns + jitter_ms * 1_000_000;
            let velocity = 70 + (lcg_next(&mut state) % 30) as i32;
            hits.push(make_hit(ts, velocity, 38, "snare_head", "snare"));

            if lcg_next(&mut state) % 70 == 0 {
                let extra_ts = expected_ns + 62_000_000;
                let extra_vel = 50 + (lcg_next(&mut state) % 40) as i32;
                hits.push(make_hit(extra_ts, extra_vel, 38, "snare_head", "snare"));
            }
        }
    }
    (slots, hits)
}

fn build_dynamics_inputs() -> Vec<HitEvent> {
    const N: usize = 20_000;
    let mut events = Vec::with_capacity(N);
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;

    for i in 0..N {
        let pos = i % 40;
        let (velocity, note, pad, group) = if (8..16).contains(&pos) {
            let k = pos - 8;
            let velocity = if k % 2 == 0 {
                24 + (i % 9) as i32
            } else {
                98 + (i % 13) as i32
            };
            (velocity, 38, "snare_head", "snare")
        } else if pos % 4 == 0 {
            (90 + (i % 25) as i32, 36, "kick", "kick")
        } else {
            (60 + (i % 35) as i32, 42, "hihat_closed", "hihat")
        };
        let jitter_ms = (lcg_next(&mut state) % 7) as i64 - 3;
        let ts_ms = 10_000 + i as i64 * 125 + jitter_ms;
        events.push(make_hit(
            ts_ms * 1_000_000,
            velocity,
            note,
            pad,
            group,
        ));
    }
    events
}

fn report_pattern(bar_index: i32) -> &'static str {
    match bar_index {
        0 => "single_stroke",
        1 => "double_stroke",
        2 => "paradiddle",
        3 => "funk",
        _ => "rock",
    }
}

fn build_report_inputs() -> (Vec<DrillBarResult>, Vec<DrillHitRecord>) {
    let mut bars = Vec::with_capacity(50);
    for i in 0..50usize {
        let bar_index = (i % 5) as i32;
        let expected = 16usize;
        let miss = match bar_index {
            0 => 6usize,
            1 => 2,
            2 => 0,
            3 => 5,
            _ => 1,
        };
        let matched = expected - miss;
        let good = matched / 3;
        let tight = matched - good;
        let extra = if i % 4 == 0 { 1usize } else { 0 };
        let accuracy_pct = 100.0 * (tight + good) as f64 / expected as f64;
        let mean_offset_ms = ((i % 11) as f64 - 5.0) * 0.5;
        let jitter_ms = 4.0 + (i % 4) as f64;
        bars.push(DrillBarResult {
            bar_index,
            pattern_name: report_pattern(bar_index).to_string(),
            bpm: 90.0 + bar_index as f64 * 5.0,
            level: 1 + bar_index % 3,
            expected_count: expected,
            matched_count: matched,
            tight_count: tight,
            good_count: good,
            miss_count: miss,
            extra_count: extra,
            accuracy_pct,
            mean_offset_ms,
            jitter_ms,
            rmse_ms: jitter_ms + 0.5,
            hand_balance_ratio: Some(0.85 + bar_index as f64 * 0.02),
            left_offset_ms: Some(-1.0 + (i % 3) as f64 * 0.5),
            right_offset_ms: Some(1.0 + (i % 2) as f64 * 0.5),
        });
    }

    let mut hits = Vec::with_capacity(1000);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..1000usize {
        let bar_cycle = i / 20;
        let bar_index = (bar_cycle % 5) as i32;
        let slot_index = (i % 20) as i32;
        let pattern_name = report_pattern(bar_index).to_string();
        let sticking = if (i + bar_index as usize) % 2 == 0 {
            "L"
        } else {
            "R"
        }
        .to_string();
        let pad_kind = i % 3;
        let (target_pad, target_group) = match pad_kind {
            0 => ("snare_head", "snare"),
            1 => ("kick", "kick"),
            _ => ("hihat_closed", "hihat"),
        };

        let r = lcg_next(&mut state);
        let is_miss = r % 19 == 0;
        let (pad, delta_ms, velocity, classification) = if is_miss {
            (None, None, None, "miss".to_string())
        } else {
            let base = ((lcg_next(&mut state) % 401) as f64 - 200.0) / 10.0;
            let pad_bias = match pad_kind {
                0 => 13.0,
                1 => -4.0,
                _ => 1.0,
            };
            let stick_bias = if sticking == "R" { 6.0 } else { -6.0 };
            let delta = base + pad_bias + stick_bias;
            let was_loose = delta.abs() > 30.0;
            let was_tight = delta.abs() <= 15.0;
            let classification = if was_loose {
                "loose".to_string()
            } else if was_tight {
                "tight".to_string()
            } else {
                "good".to_string()
            };
            let velocity = Some(50 + (lcg_next(&mut state) % 70) as i32);
            (
                Some(target_pad.to_string()),
                Some(delta),
                velocity,
                classification,
            )
        };

        hits.push(DrillHitRecord {
            session_id: "session-bench".to_string(),
            bar_index,
            slot_index,
            pattern_name,
            expected_sticking: sticking,
            target_pad: target_pad.to_string(),
            target_group: target_group.to_string(),
            pad,
            delta_ms,
            velocity,
            classification,
            expected_offset_beats: Some(slot_index as f64 * 0.25),
        });
    }
    (bars, hits)
}

fn build_ascii_text() -> String {
    const BARS: usize = 200;
    let mut hh_bars: Vec<String> = Vec::with_capacity(BARS);
    let mut sd_bars: Vec<String> = Vec::with_capacity(BARS);
    let mut bd_bars: Vec<String> = Vec::with_capacity(BARS);

    for bar in 0..BARS {
        let mut hh = String::with_capacity(16);
        let mut sd = String::with_capacity(16);
        let mut bd = String::with_capacity(16);
        for col in 0..16 {
            let hch = if col % 2 == 0 {
                if col == 0 && bar % 4 == 0 {
                    'X'
                } else if col == 8 && bar % 8 == 3 {
                    'g'
                } else {
                    'x'
                }
            } else {
                '-'
            };
            let sch = if col == 4 || col == 12 {
                if bar % 4 == 0 {
                    'X'
                } else {
                    'o'
                }
            } else if (col == 7 || col == 15) && bar % 2 == 1 {
                if bar % 6 == 1 {
                    'g'
                } else {
                    '-'
                }
            } else if col == 10 && bar % 3 == 0 {
                'o'
            } else {
                '-'
            };
            let bch = if col == 0 || col == 8 {
                'o'
            } else if col == 6 && bar % 2 == 0 {
                'o'
            } else if col == 10 && bar % 3 == 0 {
                'o'
            } else {
                '-'
            };
            hh.push(hch);
            sd.push(sch);
            bd.push(bch);
        }
        hh_bars.push(hh);
        sd_bars.push(sd);
        bd_bars.push(bd);
    }

    let mut lines: Vec<String> = vec![
        "NAME: Bench 200".to_string(),
        "M: 4/4".to_string(),
        "BPM: 120".to_string(),
        "SUB: 4".to_string(),
        String::new(),
    ];
    lines.push(format!("HH|{}|", hh_bars.join("|")));
    lines.push(format!("SD|{}|", sd_bars.join("|")));
    lines.push(format!("BD|{}|", bd_bars.join("|")));
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

fn main() {
    println!("rust drum-bench-core benchmark (median of {TRIALS} trials)");
    let mut total_ms = 0.0;

    // ---------------- Timing ----------------
    {
        let (slots, hits) = build_timing_inputs();
        let run_once = || {
            let results = align_hits_to_grid(
                black_box(&slots),
                black_box(&hits),
                Some(50.0),
                15.0,
                30.0,
                false,
            );
            let bar = score_bar(0, "bench", 120.0, 1, black_box(&slots), black_box(&results));
            black_box(&bar);
            (
                bar.matched_count,
                bar.accuracy_pct,
                bar.mean_offset_ms,
                bar.tight_count,
                bar.miss_count,
                bar.extra_count,
            )
        };
        let _ = run_once(); // warmup
        let mut times = Vec::with_capacity(TRIALS);
        let mut checksum = (0usize, 0.0, 0.0, 0usize, 0usize, 0usize);
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..TIMING_ITERS {
                checksum = run_once();
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let med = median(&mut times);
        total_ms += med;
        println!(
            "timing {:.3} ms checksum matched={} accuracy_pct={:.6} mean_offset_ms={:.4} tight={} miss={} extra={}",
            med,
            checksum.0,
            checksum.1,
            checksum.2,
            checksum.3,
            checksum.4,
            checksum.5
        );
    }

    // ---------------- Dynamics ----------------
    {
        let events = build_dynamics_inputs();
        let run_once = || {
            let metrics = compute_dynamic_metrics(black_box(&events), None, None, None);
            black_box(&metrics);
            (
                metrics.ghost_ratio,
                metrics.alternating_runs,
                metrics.ghost_hits,
                metrics.snare_hits,
                metrics.dynamic_spread,
            )
        };
        let _ = run_once(); // warmup
        let mut times = Vec::with_capacity(TRIALS);
        let mut checksum = (0.0, 0usize, 0usize, 0usize, 0.0);
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..DYNAMICS_ITERS {
                checksum = run_once();
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let med = median(&mut times);
        total_ms += med;
        println!(
            "dynamics {:.3} ms checksum ghost_ratio={:.9} alternating_runs={} ghost_hits={} snare_hits={} spread={:.4}",
            med, checksum.0, checksum.1, checksum.2, checksum.3, checksum.4
        );
    }

    // ---------------- Report ----------------
    {
        let (bars, hits) = build_report_inputs();
        let run_once = || {
            let report = build_drill_report(
                "session-bench",
                black_box(&bars),
                black_box(&hits),
                2,
            );
            black_box(&report);
            (
                report.overall_accuracy_pct,
                report.recurring.len(),
                report.pad_errors.len(),
                report.expected_count,
                report.matched_count,
            )
        };
        let _ = run_once(); // warmup
        let mut times = Vec::with_capacity(TRIALS);
        let mut checksum = (0.0, 0usize, 0usize, 0usize, 0usize);
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..REPORT_ITERS {
                checksum = run_once();
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let med = median(&mut times);
        total_ms += med;
        println!(
            "report {:.3} ms checksum overall_accuracy_pct={:.6} recurring={} pad_errors={} expected={} matched={}",
            med,
            checksum.0,
            checksum.1,
            checksum.2,
            checksum.3,
            checksum.4
        );
    }

    // ---------------- ASCII parse + emit ----------------
    let ascii_text = build_ascii_text();
    let parsed_chart: Chart = parse_ascii_chart(&ascii_text).expect("bench ascii chart parses");
    {
        let run_once = || {
            let chart = parse_ascii_chart(black_box(&ascii_text)).expect("parse ok");
            let text = emit_ascii_chart(black_box(&chart)).expect("emit ok");
            black_box(&text);
            (
                chart.events.len(),
                text.len(),
                chart.bars,
                chart.subdivisions_per_beat,
            )
        };
        let _ = run_once(); // warmup
        let mut times = Vec::with_capacity(TRIALS);
        let mut checksum = (0usize, 0usize, 0i32, 0i32);
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..ASCII_ITERS {
                checksum = run_once();
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let med = median(&mut times);
        total_ms += med;
        println!(
            "ascii_parse_emit {:.3} ms checksum events={} emitted_chars={} bars={} sub={}",
            med, checksum.0, checksum.1, checksum.2, checksum.3
        );
    }

    // ---------------- Compile ----------------
    {
        let run_once = || {
            let pattern = compile_chart(black_box(&parsed_chart), 1, None).expect("compile ok");
            black_box(&pattern);
            (
                pattern.steps.len(),
                pattern.bars,
                pattern.subdivisions_per_beat,
            )
        };
        let _ = run_once(); // warmup
        let mut times = Vec::with_capacity(TRIALS);
        let mut checksum = (0usize, 0i32, 0i32);
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..COMPILE_ITERS {
                checksum = run_once();
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let med = median(&mut times);
        total_ms += med;
        println!(
            "compile {:.3} ms checksum steps={} bars={} sub={}",
            med, checksum.0, checksum.1, checksum.2
        );
    }

    // Keep ChartEvent import used for documentation of the input model.
    let _ = std::mem::size_of::<ChartEvent>();

    println!("TOTAL {:.3} ms", total_ms);
}
