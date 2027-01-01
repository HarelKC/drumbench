//! Compile charts to drill patterns and slice charts/patterns by bar.

use crate::charts::model::{beats_per_bar, derive_event_velocity, Chart};
use crate::models::{DrillPattern, PatternStep};
use std::cmp::Ordering;

/// Compile a [`Chart`] into a [`DrillPattern`].
///
/// Each chart event is placed at `bar * beats_per_bar + beat_offset` beats.
/// Its `subdivision_index` is the bar-local rounding of
/// `beat_offset * chart.subdivisions_per_beat` and the cue velocity is
/// derived from the event's explicit velocity/accent/ghost flags. Steps are
/// sorted by `(bar_offset_beats, target_group, subdivision_index)`.
pub fn compile_chart(
    chart: &Chart,
    level: i32,
    name: Option<&str>,
) -> Result<DrillPattern, String> {
    chart.validate()?;
    let bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den);
    let mut steps: Vec<PatternStep> = Vec::with_capacity(chart.events.len());
    for event in &chart.events {
        steps.push(PatternStep {
            bar_offset_beats: event.bar as f64 * bar_beats + event.beat_offset,
            subdivision_index: (event.beat_offset * chart.subdivisions_per_beat as f64)
                .round_ties_even() as i32,
            target_group: event.target_group.clone(),
            target_pad: event.target_pad.clone(),
            sticking: event.sticking.clone(),
            accent: event.accent,
            midi_note: event.midi_note,
            cue_velocity: derive_event_velocity(event),
        });
    }
    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.target_group.cmp(&right.target_group))
            .then_with(|| left.subdivision_index.cmp(&right.subdivision_index))
    });

    let description = if !chart.description.is_empty() {
        chart.description.clone()
    } else if !chart.source.is_empty() {
        format!("Imported chart ({})", chart.source)
    } else {
        "Custom chart".to_string()
    };

    let resolved_name = match name {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => chart.name.clone(),
    };

    Ok(DrillPattern {
        name: resolved_name,
        description,
        time_sig_num: chart.time_sig_num,
        time_sig_den: chart.time_sig_den,
        subdivisions_per_beat: chart.subdivisions_per_beat,
        bars: chart.bars,
        level,
        steps,
    })
}

/// Validate a 1-based inclusive bar range and return `(start, end)`.
fn validate_bar_range(
    start_bar: i32,
    end_bar: Option<i32>,
    total_bars: i32,
) -> Result<(i32, i32), String> {
    let resolved_end = match end_bar {
        None => total_bars,
        Some(end_bar) => end_bar,
    };
    if start_bar < 1 || start_bar > total_bars {
        return Err(format!(
            "start_bar must be between 1 and {total_bars}, got {start_bar}"
        ));
    }
    if resolved_end < start_bar || resolved_end > total_bars {
        return Err(format!(
            "end_bar must be between {start_bar} and {total_bars}, got {resolved_end}"
        ));
    }
    Ok((start_bar, resolved_end))
}

/// Return bars `start_bar..end_bar` of *chart* (1-based, inclusive).
///
/// When `end_bar` is omitted it defaults to the chart's last bar. Events are
/// reindexed so that the first selected bar becomes bar 0. All metadata
/// (description, time signature, subdivisions, tempo, book/page, source, tags,
/// notes) is preserved, except that `name` is replaced when `rename` is
/// provided.
pub fn slice_chart(
    chart: &Chart,
    start_bar: i32,
    end_bar: Option<i32>,
    rename: Option<&str>,
) -> Result<Chart, String> {
    chart.validate()?;
    let (start, end) = validate_bar_range(start_bar, end_bar, chart.bars)?;
    if start == 1 && end == chart.bars && rename.is_none() {
        return Ok(chart.clone());
    }

    let offset = start - 1;
    let mut sliced = chart.clone();
    sliced.bars = end - start + 1;
    sliced.events = chart
        .events
        .iter()
        .filter(|event| offset <= event.bar && event.bar <= end - 1)
        .map(|event| {
            let mut event = event.clone();
            event.bar -= offset;
            event
        })
        .collect();
    if let Some(rename) = rename {
        sliced.name = rename.to_string();
    }
    sliced.validate()?;
    Ok(sliced)
}

/// Return bars `start_bar..end_bar` of *pattern* (1-based, inclusive).
///
/// Steps outside the range are dropped; remaining steps have their
/// `bar_offset_beats` shifted so the first selected bar starts at beat 0.
/// `subdivision_index` and all targets are preserved.
pub fn slice_pattern(
    pattern: &DrillPattern,
    start_bar: i32,
    end_bar: Option<i32>,
    rename: Option<&str>,
) -> Result<DrillPattern, String> {
    let (start, end) = validate_bar_range(start_bar, end_bar, pattern.bars)?;
    let bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    let offset = (start - 1) as f64 * bar_beats;
    let mut steps = Vec::new();
    for step in &pattern.steps {
        let bar_index = ((step.bar_offset_beats + 1e-9) / bar_beats).floor() as i32;
        if start - 1 <= bar_index && bar_index <= end - 1 {
            let mut step = step.clone();
            step.bar_offset_beats -= offset;
            steps.push(step);
        }
    }
    let resolved_name = match rename {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => pattern.name.clone(),
    };
    Ok(DrillPattern {
        name: resolved_name,
        description: pattern.description.clone(),
        time_sig_num: pattern.time_sig_num,
        time_sig_den: pattern.time_sig_den,
        subdivisions_per_beat: pattern.subdivisions_per_beat,
        bars: end - start + 1,
        level: pattern.level,
        steps,
    })
}

/// Pick the smallest subdivision count that aligns every beat offset.
///
/// Starts at `default` and tests integers up to `max_value` until
/// `offset * subdivisions` is within `1e-4` of an integer for every offset.
/// Returns `max_value` when nothing aligns (or when the sequence is empty and
/// no smaller value exists, which yields `default`).
pub fn infer_subdivisions(
    offsets: &[f64],
    default: i32,
    max_value: i32,
) -> Result<i32, String> {
    if default < 1 {
        return Err(format!("default must be an integer >= 1, got {default}"));
    }
    if max_value < default {
        return Err(format!(
            "max_value must be an integer >= default ({default}), got {max_value}"
        ));
    }
    let tolerance = 1e-4;
    for subdivisions in default..=max_value {
        let subdivisions_f = subdivisions as f64;
        let all_aligned = offsets.iter().all(|offset| {
            let scaled = offset * subdivisions_f;
            (scaled - scaled.round_ties_even()).abs() <= tolerance
        });
        if all_aligned {
            return Ok(subdivisions);
        }
    }
    Ok(max_value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::model::ChartEvent;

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

    fn chart(events: Vec<ChartEvent>, bars: i32) -> Chart {
        Chart {
            name: "Test Chart".to_string(),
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
    fn compile_chart_sorts_and_maps_events() {
        let mut late = event(1, 2.5, "kick", "kick");
        late.sticking = "F".to_string();
        late.midi_note = 36;
        late.velocity = Some(90);
        let mut snare = event(0, 1.0, "snare", "snare_head");
        snare.sticking = "L".to_string();
        snare.accent = true;
        let mut hihat = event(0, 0.0, "hihat", "hihat_closed");
        hihat.ghost = true;
        hihat.midi_note = 42;
        let mut kick = event(0, 0.0, "kick", "kick");
        kick.sticking = "F".to_string();
        kick.midi_note = 36;

        let compiled = Chart {
            name: "Compile".to_string(),
            description: "My chart".to_string(),
            time_sig_num: 3,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![late, snare, hihat, kick],
            tempo_bpm: None,
            book: String::new(),
            page: None,
            source: "musicxml".to_string(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: String::new(),
        };

        let pattern = compile_chart(&compiled, 3, Some("Compiled")).unwrap();
        assert_eq!(pattern.name, "Compiled");
        assert_eq!(pattern.description, "My chart");
        assert_eq!((pattern.time_sig_num, pattern.time_sig_den), (3, 4));
        assert_eq!(pattern.bars, 2);
        assert_eq!(pattern.subdivisions_per_beat, 4);
        assert_eq!(pattern.level, 3);

        let keys: Vec<(f64, String, i32)> = pattern
            .steps
            .iter()
            .map(|step| {
                (
                    step.bar_offset_beats,
                    step.target_group.clone(),
                    step.subdivision_index,
                )
            })
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap()
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        assert_eq!(keys, sorted);

        let first = &pattern.steps[0];
        assert_eq!(first.bar_offset_beats, 0.0);
        assert_eq!(first.target_group, "hihat");
        assert!(!first.accent);
        assert_eq!(first.cue_velocity, 32);
        let kick_zero = &pattern.steps[1];
        assert_eq!(kick_zero.target_group, "kick");
        assert_eq!(kick_zero.sticking, "F");
        assert_eq!(kick_zero.cue_velocity, 76);
        let snare_step = pattern
            .steps
            .iter()
            .find(|step| step.target_group == "snare")
            .unwrap();
        assert_eq!(snare_step.bar_offset_beats, 1.0);
        assert_eq!(snare_step.subdivision_index, 4);
        assert_eq!(snare_step.sticking, "L");
        assert_eq!(snare_step.cue_velocity, 112);
        let late_kick = pattern.steps.last().unwrap();
        assert_eq!(late_kick.bar_offset_beats, 5.5);
        assert_eq!(late_kick.subdivision_index, 10);
        assert_eq!(late_kick.cue_velocity, 90);
    }

    #[test]
    fn compile_chart_description_fallbacks_and_empty() {
        let from_ascii = Chart {
            source: "ascii".to_string(),
            ..chart(vec![], 1)
        };
        assert_eq!(
            compile_chart(&from_ascii, 1, None).unwrap().description,
            "Imported chart (ascii)"
        );
        let custom = Chart {
            name: "B".to_string(),
            ..chart(vec![], 1)
        };
        assert_eq!(
            compile_chart(&custom, 1, None).unwrap().description,
            "Custom chart"
        );
        let given = Chart {
            name: "C".to_string(),
            description: "Given".to_string(),
            source: "ascii".to_string(),
            ..chart(vec![], 1)
        };
        assert_eq!(
            compile_chart(&given, 1, None).unwrap().description,
            "Given"
        );
        let empty = compile_chart(&chart(vec![], 2), 1, None).unwrap();
        assert!(empty.steps.is_empty());
        assert_eq!(empty.bars, 2);
        assert_eq!(
            compile_chart(&given, 1, Some("")).unwrap().name,
            "C" // Python `name or chart.name`
        );
    }

    #[test]
    fn compile_chart_does_not_mutate() {
        let source = chart(
            vec![event(0, 0.0, "snare", "snare_head")],
            2,
        );
        let before = source.to_value().unwrap();
        compile_chart(&source, 1, None).unwrap();
        assert_eq!(source.to_value().unwrap(), before);
    }

    #[test]
    fn compile_rounds_subdivision_indices_half_to_even() {
        let source = Chart {
            subdivisions_per_beat: 4,
            ..chart(vec![event(0, 0.125, "snare", "snare_head")], 1)
        };
        let pattern = compile_chart(&source, 1, None).unwrap();
        // Python round(0.125 * 4) == round(0.5) == 0.
        assert_eq!(pattern.steps[0].subdivision_index, 0);
    }

    #[test]
    fn slice_chart_inclusive_and_metadata() {
        let mut events: Vec<ChartEvent> = (0..4)
            .map(|bar| event(bar, 0.0, "snare", "snare_head"))
            .collect();
        let mut late_kick = event(3, 2.0, "kick", "kick");
        late_kick.sticking = "F".to_string();
        late_kick.midi_note = 36;
        events.push(late_kick);
        let source = Chart {
            name: "Long".to_string(),
            description: "desc".to_string(),
            bars: 4,
            events,
            tempo_bpm: Some(110.0),
            book: "Book".to_string(),
            page: Some(4),
            source: "generated".to_string(),
            source_path: Some("p".to_string()),
            tags: vec!["a".to_string()],
            notes: "notes".to_string(),
            id: "long-id".to_string(),
            ..chart(vec![], 4)
        };

        let sliced = slice_chart(&source, 2, Some(3), None).unwrap();
        assert_eq!(sliced.name, "Long");
        assert_eq!(sliced.id, "long-id");
        assert_eq!(sliced.bars, 2);
        assert_eq!(
            sliced.events.iter().map(|event| event.bar).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(sliced.description, "desc");
        assert_eq!(sliced.tempo_bpm, Some(110.0));
        assert_eq!(sliced.book, "Book");
        assert_eq!(sliced.page, Some(4));
        assert_eq!(sliced.source, "generated");
        assert_eq!(sliced.source_path.as_deref(), Some("p"));
        assert_eq!(sliced.tags, vec!["a".to_string()]);
        assert_eq!(sliced.notes, "notes");

        let renamed = slice_chart(&source, 2, None, Some("Renamed")).unwrap();
        assert_eq!(renamed.bars, 3);
        assert_eq!(renamed.name, "Renamed");
        assert_eq!(
            renamed.events.iter().map(|event| event.bar).collect::<Vec<_>>(),
            vec![0, 1, 2, 2]
        );

        let whole = slice_chart(&source, 1, Some(4), None).unwrap();
        assert_eq!(whole, source);
        assert_eq!(
            slice_chart(&source, 1, Some(4), Some("New")).unwrap().name,
            "New"
        );
        assert_eq!(
            slice_chart(&source, 1, Some(4), Some("")).unwrap().name,
            ""
        );
    }

    #[test]
    fn slice_chart_errors() {
        let source = chart(vec![], 4);
        for (start, end) in [
            (0, Some(1)),
            (5, None),
            (3, Some(2)),
            (1, Some(5)),
        ] {
            assert!(slice_chart(&source, start, end, None).is_err());
        }
    }

    #[test]
    fn slice_pattern_one_based_inclusive() {
        let mut steps = Vec::new();
        for bar in 0..4 {
            for step_index in 0..8 {
                steps.push(PatternStep {
                    bar_offset_beats: bar as f64 * 4.0 + step_index as f64 * 0.5,
                    subdivision_index: step_index as i32 * 2,
                    target_group: "snare".to_string(),
                    target_pad: "snare_head".to_string(),
                    sticking: if step_index % 2 == 0 { "R" } else { "L" }.to_string(),
                    accent: false,
                    midi_note: 38,
                    cue_velocity: 76,
                });
            }
        }
        let pattern = DrillPattern {
            name: "paradiddle".to_string(),
            description: "desc".to_string(),
            time_sig_num: 4,
            time_sig_den: 4,
            subdivisions_per_beat: 2,
            bars: 4,
            level: 1,
            steps,
        };

        let sliced = slice_pattern(&pattern, 2, Some(3), None).unwrap();
        assert_eq!(sliced.bars, 2);
        assert_eq!(sliced.name, "paradiddle");
        assert_eq!(sliced.steps.len(), 16);
        let min = sliced
            .steps
            .iter()
            .map(|step| step.bar_offset_beats)
            .fold(f64::INFINITY, f64::min);
        let max = sliced
            .steps
            .iter()
            .map(|step| step.bar_offset_beats)
            .fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(min, 0.0);
        assert!(max < 8.0);

        let original_second_bar: Vec<_> = pattern
            .steps
            .iter()
            .filter(|step| (4.0..8.0).contains(&step.bar_offset_beats))
            .map(|step| {
                (
                    step.bar_offset_beats,
                    step.subdivision_index,
                    step.target_pad.clone(),
                    step.sticking.clone(),
                )
            })
            .collect();
        let actual: Vec<_> = sliced
            .steps
            .iter()
            .take(original_second_bar.len())
            .map(|step| {
                (
                    step.bar_offset_beats,
                    step.subdivision_index,
                    step.target_pad.clone(),
                    step.sticking.clone(),
                )
            })
            .collect();
        let expected: Vec<_> = original_second_bar
            .into_iter()
            .map(|(offset, idx, pad, sticking)| (offset - 4.0, idx, pad, sticking))
            .collect();
        assert_eq!(actual, expected);

        let renamed = slice_pattern(&pattern, 4, None, Some("Tail")).unwrap();
        assert_eq!(renamed.bars, 1);
        assert_eq!(renamed.name, "Tail");
        assert_eq!(
            slice_pattern(&pattern, 4, None, Some(""))
                .unwrap()
                .name,
            "paradiddle"
        );
    }

    #[test]
    fn slice_pattern_errors() {
        let pattern = DrillPattern {
            name: "p".to_string(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            subdivisions_per_beat: 4,
            bars: 2,
            level: 1,
            steps: vec![],
        };
        assert!(slice_pattern(&pattern, 0, None, None).is_err());
        assert!(slice_pattern(&pattern, 1, Some(3), None).is_err());
        assert!(slice_pattern(&pattern, 2, Some(1), None).is_err());
    }

    #[test]
    fn slice_pattern_handles_non_four_four() {
        let waltz = Chart {
            name: "Waltz".to_string(),
            time_sig_num: 3,
            time_sig_den: 4,
            bars: 2,
            events: vec![event(1, 1.0, "snare", "snare_head")],
            ..chart(vec![], 2)
        };
        let pattern = compile_chart(&waltz, 1, None).unwrap();
        let sliced = slice_pattern(&pattern, 2, Some(2), None).unwrap();
        assert_eq!(sliced.bars, 1);
        assert_eq!(sliced.steps[0].bar_offset_beats, 1.0);
    }

    #[test]
    fn infer_subdivisions_cases() {
        let cases: [(&[f64], i32, i32, i32); 5] = [
            (&[], 4, 48, 4),
            (&[0.0, 0.5, 1.0], 4, 48, 4),
            (&[0.0, 1.0 / 3.0, 2.0 / 3.0], 4, 48, 6),
            (&[0.0, 0.25, 0.5], 1, 48, 4),
            (&[0.0, 0.1, 0.2], 4, 48, 10),
        ];
        for (offsets, default, max_value, expected) in cases {
            assert_eq!(
                infer_subdivisions(offsets, default, max_value).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn infer_subdivisions_falls_back_to_max_and_validates() {
        assert_eq!(
            infer_subdivisions(&[0.123456], 4, 8).unwrap(),
            8
        );
        assert!(infer_subdivisions(&[], 0, 48).is_err());
        assert!(infer_subdivisions(&[], 8, 4).is_err());
    }
}
