use drum_bench_core::analysis::records::build_records;
use drum_bench_core::analysis::report::build_drill_report;
use drum_bench_core::analysis::timing::{align_hits_to_grid, score_bar};
use drum_bench_core::charts::ascii_tab::parse_ascii_chart;
use drum_bench_core::charts::midi_chart::{emit_midi_chart, parse_midi_bytes};
use drum_bench_core::charts::musicxml::{emit_musicxml, parse_musicxml_text};
use drum_bench_core::charts::compile_chart;
use drum_bench_core::models::{
    DrillHitRecord, GridSlot, HitEvent, SessionSummary, TIMING_GOOD, TIMING_TIGHT,
};
use drum_bench_core::profiles::load_builtin_profile;

const TAB: &str = "NAME: E2E Groove
M: 4/4
BPM: 100
SUB: 4
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----X-------o---|----o-------o---|
BD|o-------o-------|o-------o-------|
";

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} +- {tolerance}, got {actual}"
    );
}

fn build_slots(
    pattern: &drum_bench_core::DrillPattern,
    start_ns: i64,
    bpm: f64,
) -> Vec<GridSlot> {
    let beat_ns = 60_000_000_000.0 / bpm;
    let bar_beats = drum_bench_core::beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    pattern
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| GridSlot {
            slot_index: index as i32,
            bar_index: (step.bar_offset_beats / bar_beats).floor() as i32,
            expected_ns: start_ns + (step.bar_offset_beats * beat_ns).round() as i64,
            step: step.clone(),
        })
        .collect()
}

#[test]
fn end_to_end_drill_report_and_records() {
    let profile = load_builtin_profile("roland_default").unwrap();
    let chart = parse_ascii_chart(TAB).unwrap();
    assert_eq!(chart.bars, 2);
    assert_eq!(chart.events.len(), 24);

    let pattern = compile_chart(&chart, 2, None).unwrap();
    assert_eq!(pattern.name, "E2E Groove");
    assert_eq!(pattern.bars, 2);
    assert_eq!(pattern.level, 2);
    assert_eq!(pattern.steps.len(), 24);

    let bpm = 100.0;
    let start_ns = 1_000_000_000i64;
    let slots = build_slots(&pattern, start_ns, bpm);
    assert_eq!(slots.len(), 24);
    assert_eq!(slots[0].expected_ns, start_ns);

    // Match the first four slots of bar 0 with small, mostly tight jitters.
    let jitters_ms: [f64; 4] = [-2.0, 1.5, 3.0, -1.0];
    let hits: Vec<HitEvent> = slots
        .iter()
        .take(4)
        .zip(jitters_ms)
        .map(|(slot, jitter_ms)| {
            let timestamp_ns = slot.expected_ns + (jitter_ms * 1_000_000.0).round() as i64;
            HitEvent {
                timestamp_ns,
                session_time_s: (timestamp_ns - start_ns) as f64 / 1_000_000_000.0,
                note: slot.step.midi_note,
                velocity: if slot.step.accent { 115 } else { 95 },
                pad: slot.step.target_pad.clone(),
                group: slot.step.target_group.clone(),
                zone: "head".to_string(),
                hihat_cc4: None,
                position_cc: None,
            }
        })
        .collect();

    let results = align_hits_to_grid(&slots, &hits, Some(50.0), 10.0, 25.0, true);
    let matched = results
        .iter()
        .filter(|result| result.slot.is_some() && result.hit.is_some())
        .count();
    assert_eq!(matched, 4);
    assert_eq!(
        results
            .iter()
            .filter(|result| result.classification == TIMING_TIGHT)
            .count(),
        4
    );
    assert_eq!(
        results
            .iter()
            .filter(|result| result.classification == TIMING_GOOD)
            .count(),
        0
    );
    assert_eq!(
        results
            .iter()
            .filter(|result| result.classification == "miss")
            .count(),
        20
    );

    let session_id = "e2e-session";
    let drill_hits: Vec<DrillHitRecord> = results
        .iter()
        .filter_map(|result| {
            let slot = result.slot.as_ref()?;
            Some(DrillHitRecord {
                session_id: session_id.to_string(),
                bar_index: slot.bar_index,
                slot_index: slot.slot_index,
                pattern_name: pattern.name.clone(),
                expected_sticking: slot.step.sticking.clone(),
                target_pad: slot.step.target_pad.clone(),
                target_group: slot.step.target_group.clone(),
                pad: result.hit.as_ref().map(|hit| hit.pad.clone()),
                delta_ms: result.delta_ms,
                velocity: result.hit.as_ref().map(|hit| hit.velocity),
                classification: result.classification.clone(),
                expected_offset_beats: Some(slot.step.bar_offset_beats),
            })
        })
        .collect();
    assert_eq!(drill_hits.len(), 24);

    let mut bars = Vec::new();
    for bar_index in 0..pattern.bars {
        let bar_slots: Vec<GridSlot> = slots
            .iter()
            .filter(|slot| slot.bar_index == bar_index)
            .cloned()
            .collect();
        let bar_results: Vec<_> = results
            .iter()
            .filter(|result| {
                result
                    .slot
                    .as_ref()
                    .map(|slot| slot.bar_index == bar_index)
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        bars.push(score_bar(
            bar_index as usize,
            &pattern.name,
            bpm,
            pattern.level,
            &bar_slots,
            &bar_results,
        ));
    }
    assert_eq!(bars.len(), 2);
    assert_eq!(bars[0].expected_count, 12);
    assert_eq!(bars[0].matched_count, 4);
    assert_eq!(bars[0].tight_count, 4);
    assert_eq!(bars[0].miss_count, 8);
    assert_close(bars[0].accuracy_pct, 100.0 * 4.0 / 12.0, 1e-9);
    assert_close(bars[0].mean_offset_ms, 0.375, 1e-9);
    assert!(bars[0].jitter_ms > 0.0);
    assert_eq!(bars[1].expected_count, 12);
    assert_eq!(bars[1].matched_count, 0);
    assert_eq!(bars[1].miss_count, 12);
    assert_eq!(bars[1].accuracy_pct, 0.0);

    let report = build_drill_report(session_id, &bars, &drill_hits, 4);
    assert_eq!(report.session_id, session_id);
    assert_eq!(report.expected_count, 24);
    assert_eq!(report.matched_count, 4);
    assert_eq!(report.tight_count, 4);
    assert_eq!(report.miss_count, 20);
    assert_eq!(report.extra_count, 0);
    assert_close(report.overall_accuracy_pct, 100.0 * 4.0 / 24.0, 1e-9);
    assert_close(report.mean_offset_ms.unwrap(), 0.375, 1e-9);
    assert!(report.jitter_ms.unwrap() > 0.0);
    assert_eq!(report.early_count, 0);
    assert_eq!(report.late_count, 0);
    assert_eq!(report.best_bar.as_ref().unwrap().bar_index, 0);
    assert_eq!(report.worst_bar.as_ref().unwrap().bar_index, 1);
    assert_eq!(report.pad_errors.len(), 3);
    assert_eq!(report.hits.len(), 24);

    let summary = SessionSummary {
        session_id: session_id.to_string(),
        mode: "drill".to_string(),
        profile: profile.name.clone(),
        started_at: "2026-06-01T10:00:00Z".to_string(),
        ended_at: "2026-06-01T10:01:00Z".to_string(),
        duration_s: 60.0,
        total_hits: 4,
        bpm_start: Some(bpm),
        bpm_peak: Some(bpm),
        mean_jitter_ms: report.jitter_ms,
        ghost_ratio: None,
        hand_balance: None,
        fatigue_onset_s: None,
        notes: String::new(),
        chart_id: None,
        next_step: String::new(),
        audio_path: None,
    };
    let history = vec![(summary, bars)];
    let records = build_records(&history, 90.0);
    assert_eq!(records.session_count, 1);
    assert_eq!(records.drill_session_count, 1);
    let best = records.best_session_accuracy.as_ref().unwrap();
    assert_close(best.value, 100.0 * 4.0 / 24.0, 1e-9);
    assert_eq!(best.session_id, session_id);
    assert!(records.highest_clean_bpm.is_none());
    assert_eq!(records.longest_clean_streak.bars, 0);
    assert_eq!(records.current_clean_streak.bars, 0);
    assert_eq!(records.longest_practice_day_streak.days, 1);
    assert_eq!(records.current_practice_day_streak.days, 1);
    assert!(records.per_pattern_best_bpm.is_empty());
}

#[test]
fn chart_round_trips_through_musicxml_and_midi() {
    let profile = load_builtin_profile("roland_default").unwrap();
    let chart = parse_ascii_chart(TAB).unwrap();

    let xml = emit_musicxml(&chart).unwrap();
    let (xml_chart, xml_warnings) =
        parse_musicxml_text(&xml, &profile, "", None, Some("roundtrip.musicxml")).unwrap();
    assert!(xml_warnings.is_empty(), "{xml_warnings:?}");
    assert_eq!(xml_chart.bars, chart.bars);
    assert_eq!(
        (xml_chart.time_sig_num, xml_chart.time_sig_den),
        (chart.time_sig_num, chart.time_sig_den)
    );
    assert_eq!(xml_chart.events.len(), chart.events.len());
    // Pad names are canonicalized through the kit profile on re-import
    // (e.g. ASCII "hihat_closed" becomes profile "hihat_closed_bow"), so
    // compare the semantic key: bar, offset, group, MIDI note, accent, sticking.
    let mut expected_summary: Vec<(i32, i64, String, i32, bool, String)> = chart
        .events
        .iter()
        .map(|event| {
            (
                event.bar,
                (event.beat_offset * 1_000_000.0).round() as i64,
                event.target_group.clone(),
                event.midi_note,
                event.accent,
                event.sticking.clone(),
            )
        })
        .collect();
    expected_summary.sort();
    let mut actual_summary: Vec<(i32, i64, String, i32, bool, String)> = xml_chart
        .events
        .iter()
        .map(|event| {
            (
                event.bar,
                (event.beat_offset * 1_000_000.0).round() as i64,
                event.target_group.clone(),
                event.midi_note,
                event.accent,
                event.sticking.clone(),
            )
        })
        .collect();
    actual_summary.sort();
    assert_eq!(actual_summary, expected_summary);

    let midi = emit_midi_chart(&chart).unwrap();
    let (midi_chart, midi_warnings) = parse_midi_bytes(&midi, &profile, None).unwrap();
    assert!(midi_warnings.is_empty(), "{midi_warnings:?}");
    assert_eq!(midi_chart.bars, chart.bars);
    assert_eq!(
        (midi_chart.time_sig_num, midi_chart.time_sig_den),
        (chart.time_sig_num, chart.time_sig_den)
    );
    assert_eq!(midi_chart.tempo_bpm, chart.tempo_bpm);
    assert_eq!(midi_chart.events.len(), chart.events.len());
    let mut expected_midi: Vec<(i32, i64, i32, String, bool, String)> = chart
        .events
        .iter()
        .map(|event| {
            (
                event.bar,
                (event.beat_offset * 1_000_000.0).round() as i64,
                event.midi_note,
                event.target_group.clone(),
                event.accent,
                event.sticking.clone(),
            )
        })
        .collect();
    expected_midi.sort();
    let mut actual_midi: Vec<(i32, i64, i32, String, bool, String)> = midi_chart
        .events
        .iter()
        .map(|event| {
            (
                event.bar,
                (event.beat_offset * 1_000_000.0).round() as i64,
                event.midi_note,
                event.target_group.clone(),
                event.accent,
                event.sticking.clone(),
            )
        })
        .collect();
    actual_midi.sort();
    assert_eq!(actual_midi, expected_midi);
}
