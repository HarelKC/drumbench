//! Drill: adaptive call/response practice with a mock or live drummer.

use crate::app::{DrillRun, DrillSource, DrumBenchApp};
use crate::format;
use crate::theme;
use crate::views::{self, patterns};
use drum_bench_core::charts::model::beats_per_bar;
use drum_bench_core::engine::{list_patterns, DrillPhase};
use drum_bench_core::models::DrillBarResult;
use eframe::egui::{self, Align, Color32, Layout, RichText, Ui};

fn phase_label(phase: DrillPhase) -> (&'static str, Color32) {
    match phase {
        DrillPhase::Idle => ("READY", theme::TEXT_SECONDARY),
        DrillPhase::CountIn => ("COUNT IN", theme::TEAL),
        DrillPhase::Call => ("LISTEN", theme::AMBER),
        DrillPhase::Response => ("PLAY", theme::GREEN),
        DrillPhase::Evaluate => ("EVALUATE", theme::TEAL),
        DrillPhase::Paused => ("PAUSED", theme::YELLOW),
        DrillPhase::Finished => ("DONE", theme::TEXT),
    }
}

fn classification_word(classification: &str) -> (&'static str, Color32) {
    match classification {
        "tight" => ("Tight", theme::GREEN),
        "good" => ("Good", theme::YELLOW),
        "loose" => ("Loose", theme::RED),
        "miss" => ("Miss", theme::RED),
        "extra" => ("Extra", theme::RED),
        _ => ("Hit", theme::TEXT_SECONDARY),
    }
}

fn accuracy_color(accuracy: f64) -> Color32 {
    if accuracy >= 90.0 {
        theme::GREEN
    } else if accuracy >= 75.0 {
        theme::YELLOW
    } else {
        theme::RED
    }
}

fn accuracy_grade(accuracy: f64) -> &'static str {
    if accuracy >= 90.0 {
        "clean"
    } else if accuracy >= 75.0 {
        "near"
    } else {
        "weak"
    }
}

fn current_highlight(run: &DrillRun, now_ns: i64) -> Option<(usize, usize)> {
    let engine = &run.engine;
    let (phase_start, bar_ns) = match engine.phase {
        DrillPhase::Call => (engine.call_start_ns?, engine.cycle_bar_ns?),
        DrillPhase::Response => (engine.response_start_ns?, engine.cycle_bar_ns?),
        _ => return None,
    };
    let pattern = &engine.pattern;
    if bar_ns <= 0 {
        return None;
    }
    let bars = pattern.bars.max(1);
    let bar = engine.current_bar.clamp(0, bars - 1) as usize;
    let beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    let cols = ((beats * pattern.subdivisions_per_beat as f64).round() as usize).max(1);
    let elapsed = (now_ns - phase_start).max(0);
    let bar_elapsed = elapsed - bar as i64 * bar_ns;
    let fraction = (bar_elapsed as f64 / bar_ns as f64).clamp(0.0, 0.999_9);
    Some((bar, (fraction * cols as f64).floor() as usize))
}

fn phase_fraction(run: &DrillRun, now_ns: i64) -> f32 {
    let engine = &run.engine;
    let range = match engine.phase {
        DrillPhase::CountIn => (engine.cycle_start_ns, engine.call_start_ns),
        DrillPhase::Call => (engine.call_start_ns, engine.call_end_ns),
        DrillPhase::Response => (engine.response_start_ns, engine.response_end_ns),
        DrillPhase::Evaluate | DrillPhase::Finished => return 1.0,
        _ => return 0.0,
    };
    let (Some(start), Some(end)) = range else {
        return 0.0;
    };
    if end <= start {
        return 1.0;
    }
    ((now_ns - start) as f32 / (end - start) as f32).clamp(0.0, 1.0)
}

/// Draw the Drill screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    views::page(ui, |ui| {
        if let Some(recap) = app.drill.recap.clone() {
            views::header_row(
                ui,
                "Drill",
                "Call, respond, repeat. Clean bars raise the tempo; rough ones bring it back.",
                |_ui| {},
            );
            ui.add_space(16.0);
            recap_view(app, ui, &recap);
            return;
        }
        if app.drill.run.is_some() {
            active_view(app, ui, now_ns);
            return;
        }
        setup_view(app, ui, now_ns);
    });
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

fn setup_view(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let live = app.is_live();
    let mode_text = if live {
        format!(
            "Live MIDI input ({})",
            app.midi
                .selected_input
                .clone()
                .unwrap_or_else(|| "connected".to_string())
        )
    } else if app.settings.mock_mode {
        "Demo drummer (no kit connected)".to_string()
    } else {
        "No MIDI input — connect a kit or enable the demo drummer".to_string()
    };
    views::header_row(
        ui,
        "Drill",
        "Call, respond, repeat. Clean bars raise the tempo; rough ones bring it back.",
        |ui| {
            if live {
                theme::badge(ui, "● Live MIDI", theme::GREEN);
            } else {
                theme::badge(ui, "○ Demo drummer", theme::TEAL);
            }
        },
    );
    ui.add_space(16.0);

    if let Some(error) = app.drill.error.clone() {
        theme::flash(ui, false, &error);
        ui.add_space(10.0);
    }
    if let Some(warning) = app.drill.cue_warning.clone() {
        theme::flash(ui, false, &warning);
        ui.add_space(10.0);
    }

    let chart_options: Vec<(String, String, usize)> = app
        .library
        .charts
        .iter()
        .map(|chart| {
            (
                chart.id.clone(),
                format::chart_display_name(&chart.name, &chart.id),
                chart.bars.max(1) as usize,
            )
        })
        .collect();
    let pattern_names = list_patterns();
    let is_chart = app.drill.source.is_chart();
    let selected_chart_bars = match &app.drill.source {
        DrillSource::Chart { id, .. } => chart_options
            .iter()
            .find(|(chart_id, _, _)| chart_id == id)
            .map(|(_, _, bars)| *bars),
        DrillSource::Pattern(_) => None,
    };

    theme::card(ui, |ui| {
        theme::section_title(ui, "Session setup", Some("Pick a pattern or chart, set the tempo, then start. Live drills send click and call cues to your MIDI output."));
        ui.add_space(12.0);

        // Source row.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            theme::field_label(ui, "Pattern");
            let selected = app.drill.source.label();
            egui::ComboBox::from_id_salt("drill_source_combo")
                .selected_text(selected)
                .width(280.0)
                .show_ui(ui, |ui| {
                    for name in &pattern_names {
                        let is_selected = matches!(&app.drill.source, DrillSource::Pattern(current) if current == name);
                        if ui.selectable_label(is_selected, name).clicked() {
                            app.drill.source = DrillSource::Pattern(name.clone());
                            app.drill.recap = None;
                            app.drill.error = None;
                        }
                    }
                    ui.separator();
                    ui.label(RichText::new("Library charts").size(11.0).color(theme::TEXT_MUTED));
                    if chart_options.is_empty() {
                        ui.label(
                            RichText::new("No charts yet — import one in Library")
                                .size(13.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                    for (id, name, bars) in &chart_options {
                        let is_selected = matches!(
                            &app.drill.source,
                            DrillSource::Chart { id: current, .. } if current == id
                        );
                        if ui.selectable_label(is_selected, name).clicked() {
                            app.drill.source = DrillSource::Chart {
                                id: id.clone(),
                                name: name.clone(),
                            };
                            app.drill.section_start_bar =
                                app.drill.section_start_bar.clamp(1, (*bars).max(1));
                            app.drill.section_end_bar = app
                                .drill
                                .section_end_bar
                                .clamp(app.drill.section_start_bar, (*bars).max(1));
                            app.drill.recap = None;
                            app.drill.error = None;
                        }
                    }
                });
            ui.add_space(8.0);
            theme::caption(ui, &format!("Input: {mode_text}"));
        });

        ui.add_space(12.0);
        theme::divider(ui);
        ui.add_space(10.0);

        // Tempo row.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            theme::field_label(ui, "Tempo");
            if theme::secondary_button(ui, "-5").clicked() {
                app.drill.bpm = (app.drill.bpm - 5.0).clamp(40.0, 240.0);
            }
            ui.label(
                RichText::new(format!("{} BPM", format::fmt_bpm(app.drill.bpm)))
                    .size(theme::FONT_HERO)
                    .strong()
                    .color(theme::AMBER),
            );
            if theme::secondary_button(ui, "+5").clicked() {
                app.drill.bpm = (app.drill.bpm + 5.0).clamp(40.0, 240.0);
            }
            ui.add(
                egui::DragValue::new(&mut app.drill.bpm)
                    .range(40.0..=240.0)
                    .speed(1.0)
                    .suffix(" BPM"),
            );
            ui.add_space(6.0);
            if theme::secondary_button(ui, "Tap tempo").clicked() {
                app.tap_tempo(now_ns);
            }
        });
        ui.add_space(4.0);
        theme::caption(
            ui,
            &format!(
                "{} tap(s) captured · median of recent taps, fast double-taps ignored, auto-reset after 2 s idle",
                app.drill.tap_tempo.tap_count()
            ),
        );

        ui.add_space(10.0);

        // Level / bars / toggles.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(16.0, 8.0);
            ui.horizontal(|ui| {
                theme::field_label(ui, "Level");
                ui.add(
                    egui::DragValue::new(&mut app.drill.level)
                        .range(1..=5)
                        .speed(1.0),
                );
            });
            ui.horizontal(|ui| {
                theme::field_label(ui, "Bars");
                ui.add_enabled_ui(!is_chart, |ui| {
                    ui.add(
                        egui::DragValue::new(&mut app.drill.bars)
                            .range(1..=8)
                            .speed(1.0),
                    );
                });
                if is_chart {
                    theme::caption(ui, "from chart");
                }
            });
            ui.checkbox(
                &mut app.drill.adaptive,
                RichText::new("Adaptive tempo")
                    .size(theme::FONT_BODY)
                    .color(theme::TEXT),
            );
            ui.checkbox(
                &mut app.drill.play_along,
                RichText::new("Play-along (skip listen)")
                    .size(theme::FONT_BODY)
                    .color(theme::TEXT),
            );
        });

        // Adaptive tempo-trainer controls.
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(16.0, 8.0);
            ui.horizontal(|ui| {
                theme::field_label(ui, "BPM step");
                ui.add(
                    egui::DragValue::new(&mut app.drill.bpm_step)
                        .range(1.0..=20.0)
                        .speed(1.0)
                        .suffix(" BPM"),
                );
            });
            ui.horizontal(|ui| {
                theme::field_label(ui, "Clean bars");
                ui.add(
                    egui::DragValue::new(&mut app.drill.promote_bars)
                        .range(1..=8)
                        .speed(1.0),
                );
            });
            ui.horizontal(|ui| {
                theme::field_label(ui, "Max BPM");
                ui.add(
                    egui::DragValue::new(&mut app.drill.max_bpm)
                        .range(40.0..=240.0)
                        .speed(1.0)
                        .suffix(" BPM"),
                );
            });
        });
        theme::caption(
            ui,
            &format!(
                "Adaptive trainer: +{} BPM after {} clean bar(s), capped at {} BPM; rough bars demote by the same step.",
                app.drill.bpm_step, app.drill.promote_bars, app.drill.max_bpm
            ),
        );

        if is_chart {
            let chart_bars = selected_chart_bars.unwrap_or(1).max(1);
            let (start, end) = app.drill.normalized_section(chart_bars);
            app.drill.section_start_bar = start;
            app.drill.section_end_bar = end;
            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(12.0, 8.0);
                ui.checkbox(
                    &mut app.drill.loop_section,
                    RichText::new("Loop section")
                        .size(theme::FONT_BODY)
                        .color(theme::TEXT),
                );
                ui.add_enabled_ui(app.drill.loop_section, |ui| {
                    ui.horizontal(|ui| {
                        theme::field_label(ui, "From bar");
                        ui.add(
                            egui::DragValue::new(&mut app.drill.section_start_bar)
                                .range(1..=chart_bars)
                                .speed(1.0),
                        );
                    });
                    if app.drill.section_end_bar < app.drill.section_start_bar {
                        app.drill.section_end_bar = app.drill.section_start_bar;
                    }
                    ui.horizontal(|ui| {
                        theme::field_label(ui, "To bar");
                        ui.add(
                            egui::DragValue::new(&mut app.drill.section_end_bar)
                                .range(app.drill.section_start_bar..=chart_bars)
                                .speed(1.0),
                        );
                    });
                });
                theme::caption(
                    ui,
                    &format!(
                        "Chart has {chart_bars} bar(s) · 1-based inclusive bars {}–{}",
                        app.drill.section_start_bar, app.drill.section_end_bar
                    ),
                );
            });
            if app.drill.loop_section {
                theme::caption(
                    ui,
                    "Only the selected bars are compiled, scored and looped for this drill.",
                );
            }
        }

        ui.add_space(14.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            if theme::primary_button(ui, "Start Drill").clicked() {
                let _ = app.start_drill(now_ns);
            }
            theme::caption(
                ui,
                "Space starts or pauses · adaptive settings apply when Adaptive tempo is on",
            );
        });
        if let Some(error) = app.drill.error.clone() {
            ui.add_space(10.0);
            theme::flash(ui, false, &error);
        }
    });

    ui.add_space(20.0);
    theme::section_title(ui, "Pattern preview", Some("Sticking letters across each bar — accents are amber, current position lights up while playing."));
    ui.add_space(10.0);
    theme::card(ui, |ui| match app.drill_preview_pattern() {
        Ok(pattern) => {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(pattern.description.clone())
                        .size(13.0)
                        .color(theme::TEXT_SECONDARY),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    theme::badge(
                        ui,
                        &format!(
                            "{}/{} · {} bars",
                            pattern.time_sig_num, pattern.time_sig_den, pattern.bars
                        ),
                        theme::TEXT_SECONDARY,
                    );
                });
            });
            ui.add_space(8.0);
            patterns::pattern_strip(ui, &pattern, None);
            ui.add_space(6.0);
            theme::caption(
                ui,
                "Lanes: HH hi-hat · OH open hat · RD ride · SD snare · HT/MT/FT toms · BD kick",
            );
        }
        Err(error) => {
            theme::flash(ui, false, &error);
        }
    });

    ui.add_space(20.0);
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            let steps = [
                (
                    "1 · COUNT IN",
                    "One bar of clicks to settle in.",
                    theme::TEAL,
                ),
                ("2 · LISTEN", "Hear the pattern once.", theme::AMBER),
                ("3 · PLAY", "Answer with the same pattern.", theme::GREEN),
                (
                    "4 · EVALUATE",
                    "Score the bars and adapt tempo.",
                    theme::TEAL,
                ),
            ];
            for (title, detail, color) in steps {
                ui.vertical(|ui| {
                    theme::pill(ui, title, color, theme::SURFACE);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(detail)
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_MUTED),
                    );
                });
            }
        });
    });
}

// ---------------------------------------------------------------------------
// Active run
// ---------------------------------------------------------------------------

struct ActiveData {
    paused: bool,
    snapshot: drum_bench_core::engine::DrillSnapshot,
    last_bar_accuracy: Option<f64>,
    accuracy_mean: Option<f64>,
    is_mock: bool,
    highlight: Option<(usize, usize)>,
    fraction: f32,
    toast: Option<crate::app::Toast>,
    last_delta: Option<f64>,
    last_classification: Option<String>,
    last_pad: Option<String>,
    cycle_bpm: f64,
    cycle_index: i32,
    completed_cycles: usize,
    promote_bars: usize,
    source_label: String,
}

fn active_view(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let Some(data) = app.drill.run.as_ref().map(|run_ref| {
        let source_label = match &app.drill.source {
            DrillSource::Pattern(name) => name.clone(),
            DrillSource::Chart { name, .. } => name.clone(),
        };
        let last_pad = run_ref
            .last_feedback
            .as_ref()
            .and_then(|result| {
                result
                    .slot
                    .as_ref()
                    .map(|slot| slot.step.target_pad.clone())
            })
            .or_else(|| {
                run_ref
                    .last_feedback
                    .as_ref()
                    .and_then(|result| result.hit.as_ref().map(|hit| hit.pad.clone()))
            });
        let snapshot = run_ref.engine.snapshot();
        let accuracy_mean = format::mean_bar_accuracy(&snapshot.bar_results);
        let last_bar_accuracy = snapshot
            .bar_results
            .last()
            .map(|bar| bar.accuracy_pct)
            .or(accuracy_mean);
        ActiveData {
            paused: run_ref.engine.paused,
            snapshot,
            last_bar_accuracy,
            accuracy_mean,
            is_mock: run_ref.is_mock,
            highlight: current_highlight(run_ref, now_ns),
            fraction: phase_fraction(run_ref, now_ns),
            toast: run_ref.toast.clone(),
            last_delta: run_ref.last_delta_ms(),
            last_classification: run_ref.last_classification().map(|value| value.to_string()),
            last_pad,
            cycle_bpm: run_ref.engine.bpm,
            cycle_index: run_ref.engine.cycle_index.max(1),
            completed_cycles: run_ref.completed_cycles,
            promote_bars: run_ref.engine.config.promote_bars.max(1) as usize,
            source_label,
        }
    }) else {
        return;
    };
    let ActiveData {
        paused,
        snapshot,
        last_bar_accuracy,
        accuracy_mean,
        is_mock,
        highlight,
        fraction,
        toast,
        last_delta,
        last_classification,
        last_pad,
        cycle_bpm,
        cycle_index,
        completed_cycles,
        promote_bars,
        source_label,
    } = data;
    let mode_label = if is_mock { "Demo drummer" } else { "Live MIDI" };

    views::header_row(
        ui,
        "Drill",
        &format!("{source_label} · {mode_label}"),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if theme::primary_button(ui, "Finish & Save").clicked() {
                let _ = app.stop_drill();
            }
            let pause_label = if paused { "Resume" } else { "Pause" };
            if theme::secondary_button(ui, pause_label).clicked() {
                app.toggle_drill_pause(now_ns);
            }
        },
    );

    // stop_drill may have taken the run; re-check before using snapshot data.
    if app.drill.run.is_none() {
        return;
    }

    if let Some(warning) = app.drill.cue_warning.clone() {
        ui.add_space(10.0);
        theme::flash(ui, false, &warning);
    }

    ui.add_space(14.0);

    if let Some(toast) = toast {
        let color = theme::AMBER;
        theme::card_frame()
            .fill(theme::AMBER_SOFT)
            .stroke(egui::Stroke::new(1.0, color))
            .inner_margin(egui::Margin::symmetric(16, 10))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    theme::badge(ui, "PROGRESSION", color);
                    ui.label(
                        RichText::new(toast.message)
                            .size(theme::FONT_BODY)
                            .strong()
                            .color(theme::TEXT),
                    );
                });
            });
        ui.add_space(12.0);
    }

    // Main phase / tempo / accuracy card.
    theme::card(ui, |ui| {
        let (phase_text, phase_color) = phase_label(snapshot.phase);
        ui.columns(3, |cols| {
            // Phase.
            cols[0].vertical(|ui| {
                theme::field_label(ui, "Phase");
                ui.label(
                    RichText::new(phase_text)
                        .size(theme::FONT_HERO)
                        .strong()
                        .color(phase_color),
                );
                ui.add_space(4.0);
                theme::secondary(
                    ui,
                    &format!(
                        "Bar {} / {} · Cycle {}",
                        (snapshot.current_bar + 1).min(snapshot.pattern.bars.max(1)),
                        snapshot.pattern.bars.max(1),
                        cycle_index
                    ),
                );
            });
            // Tempo.
            cols[1].vertical(|ui| {
                theme::field_label(
                    ui,
                    if snapshot.phase == DrillPhase::Evaluate {
                        "Next BPM"
                    } else {
                        "Tempo"
                    },
                );
                ui.label(
                    RichText::new(format::fmt_bpm(cycle_bpm))
                        .size(theme::FONT_STAGE)
                        .strong()
                        .color(theme::AMBER),
                );
                let start_bpm = snapshot.bpm_start;
                theme::caption(
                    ui,
                    &format!(
                        "BPM · start {} · peak {} · level {}",
                        format::fmt_bpm(start_bpm),
                        format::fmt_bpm(snapshot.bpm_peak),
                        snapshot.level
                    ),
                );
            });
            // Accuracy + streak.
            cols[2].vertical(|ui| {
                theme::field_label(ui, "Accuracy");
                let (acc_text, acc_color) = match last_bar_accuracy {
                    Some(acc) => (format!("{acc:.0}%"), accuracy_color(acc)),
                    None => ("-".to_string(), theme::TEXT_MUTED),
                };
                ui.label(
                    RichText::new(acc_text)
                        .size(theme::FONT_STAGE)
                        .strong()
                        .color(acc_color),
                );
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    theme::streak_dots(
                        ui,
                        snapshot.streak_good_bars.max(0) as usize,
                        promote_bars,
                        theme::AMBER,
                        5.0,
                    );
                    theme::caption(
                        ui,
                        &format!(
                            "{}/{} clean bars",
                            snapshot.streak_good_bars.max(0),
                            promote_bars
                        ),
                    );
                });
            });
        });
        ui.add_space(10.0);
        let bar_color = match snapshot.phase {
            DrillPhase::CountIn => theme::TEAL,
            DrillPhase::Call => theme::AMBER,
            DrillPhase::Response => theme::GREEN,
            DrillPhase::Evaluate => theme::TEAL,
            DrillPhase::Paused => theme::YELLOW,
            _ => theme::TEXT_MUTED,
        };
        theme::progress_bar(ui, if paused { 0.0 } else { fraction }, bar_color, 8.0);
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            theme::caption(
                ui,
                &format!(
                    "Completed cycles: {completed_cycles} · Hits: {} · Evaluate hold: 1.1s before next cycle",
                    snapshot.total_hits
                ),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::caption(ui, if is_mock { "Mock hits injected on a deterministic clock" } else { "Listening to live MIDI input" });
            });
        });
    });

    ui.add_space(16.0);

    // Pattern strip.
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::section_text("Pattern"));
            ui.add_space(8.0);
            theme::caption(ui, &snapshot.pattern.description);
        });
        ui.add_space(8.0);
        patterns::pattern_strip(ui, &snapshot.pattern, highlight);
        ui.add_space(6.0);
        theme::caption(ui, "R / L / F sticking · amber underline = accent · dimmed = ghost · teal outline = current position");
    });

    ui.add_space(16.0);

    // Feedback + bar history.
    ui.columns(2, |cols| {
        // Last timing feedback.
        theme::card(&mut cols[0], |ui| {
            theme::section_title(ui, "Last timing", None);
            ui.add_space(8.0);
            match (last_delta, last_classification.as_deref()) {
                (Some(delta), classification) => {
                    let color = theme::timing_color(delta.abs());
                    let word = classification
                        .map(classification_word)
                        .unwrap_or(("Hit", theme::TEXT_SECONDARY));
                    ui.label(
                        RichText::new(theme::feedback_label(delta))
                            .size(theme::FONT_HERO)
                            .strong()
                            .color(color),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        theme::pill(ui, word.0, word.1, theme::SURFACE);
                        ui.label(
                            RichText::new(format!("{:+.1} ms offset", delta))
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT_SECONDARY)
                                .monospace(),
                        );
                    });
                    if let Some(pad) = &last_pad {
                        ui.add_space(8.0);
                        theme::caption(ui, &format!("Pad: {}", pad.replace('_', " ")));
                    }
                    theme::caption(ui, "Negative = early · positive = late · tight ±15 ms · good ±30 ms");
                }
                _ => {
                    theme::secondary(
                        ui,
                        match snapshot.phase {
                            DrillPhase::CountIn => "Count-in clicks are playing — get ready.",
                            DrillPhase::Call => "Listen to the call, then answer on PLAY.",
                            _ => "Waiting for your first hit…",
                        },
                    );
                    ui.add_space(8.0);
                    theme::caption(ui, "Feedback turns green within ±15 ms, yellow within ±30 ms, red beyond.");
                }
            }
            ui.add_space(8.0);
            theme::divider(ui);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 20.0;
                mini_stat(ui, "Last bar", &format!("{:.0}%", last_bar_accuracy.unwrap_or(0.0)));
                mini_stat(
                    ui,
                    "Session acc.",
                    &format::fmt_pct_opt(accuracy_mean),
                );
                mini_stat(ui, "Bars scored", &snapshot.bar_results.len().to_string());
            });
        });

        // Bar history.
        theme::card(&mut cols[1], |ui| {
            theme::section_title(ui, "Bar history", Some("Newest at the bottom."));
            ui.add_space(8.0);
            if snapshot.bar_results.is_empty() {
                theme::secondary(ui, "No bars scored yet. Finish a cycle to see accuracy, mean offset and jitter here.");
            } else {
                let widths = [54.0, 70.0, 132.0, 96.0, 84.0];
                theme::table_header(ui, &widths, &["Bar", "BPM", "Accuracy", "Mean Δ", "Jitter"]);
                let start = snapshot.bar_results.len().saturating_sub(8);
                for bar in &snapshot.bar_results[start..] {
                    history_row(ui, &widths, bar);
                }
            }
        });
    });
}

fn mini_stat(ui: &mut Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        theme::field_label(ui, label);
        ui.label(
            RichText::new(value)
                .size(theme::FONT_EMPHASIS)
                .strong()
                .color(theme::TEXT),
        );
    });
}

fn history_row(ui: &mut Ui, widths: &[f32], bar: &DrillBarResult) {
    let acc_color = accuracy_color(bar.accuracy_pct);
    let offset_color = theme::timing_color(bar.mean_offset_ms.abs());
    let cells = [
        theme::Cell::right(format!("{}", bar.bar_index + 1)),
        theme::Cell::right_colored(format::fmt_bpm(bar.bpm), theme::TEXT_SECONDARY),
        theme::Cell::right_colored(
            format!(
                "{:.0}% {}",
                bar.accuracy_pct,
                accuracy_grade(bar.accuracy_pct)
            ),
            acc_color,
        ),
        theme::Cell::right_colored(format::fmt_signed_ms(bar.mean_offset_ms), offset_color),
        theme::Cell::right_colored(format!("{:.1} ms", bar.jitter_ms), theme::TEXT_SECONDARY),
    ];
    theme::table_row(ui, widths, &cells);
}

// ---------------------------------------------------------------------------
// Recap
// ---------------------------------------------------------------------------

fn recap_view(app: &mut DrumBenchApp, ui: &mut Ui, recap: &crate::app::DrillRecap) {
    let acc_color = accuracy_color(recap.accuracy_pct);
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            theme::badge(ui, "DONE", theme::TEAL);
            ui.label(
                RichText::new(recap.pattern_name.clone())
                    .size(theme::FONT_EMPHASIS)
                    .strong()
                    .color(theme::TEXT),
            );
            theme::caption(
                ui,
                &format!("Session {}", format::shorten_path(&recap.session_id, 18)),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if recap.saved {
                    theme::badge(ui, "Saved to history", theme::GREEN);
                } else {
                    theme::badge(ui, "Not saved", theme::RED);
                }
            });
        });
        ui.add_space(14.0);
        ui.columns(3, |cols| {
            cols[0].vertical(|ui| {
                theme::field_label(ui, "Accuracy");
                ui.label(
                    RichText::new(format!("{:.1}%", recap.accuracy_pct))
                        .size(theme::FONT_STAGE)
                        .strong()
                        .color(acc_color),
                );
                theme::caption(
                    ui,
                    &format!(
                        "{} matched of {} expected · {} clean bars",
                        recap.matched_count,
                        recap.expected_count,
                        recap
                            .bars
                            .iter()
                            .filter(|bar| bar.accuracy_pct >= 90.0)
                            .count()
                    ),
                );
            });
            cols[1].vertical(|ui| {
                theme::field_label(ui, "Timing");
                ui.label(
                    RichText::new(format::fmt_signed_ms(recap.mean_offset_ms.unwrap_or(0.0)))
                        .size(theme::FONT_HERO)
                        .strong()
                        .color(
                            recap
                                .mean_offset_ms
                                .map(|value| theme::timing_color(value.abs()))
                                .unwrap_or(theme::TEXT_MUTED),
                        ),
                );
                ui.add_space(2.0);
                theme::caption(
                    ui,
                    &format!(
                        "Mean offset · Jitter {} · Tight {} / Good {} / Miss {}",
                        format::fmt_ms_opt(recap.jitter_ms),
                        recap.tight_count,
                        recap.good_count,
                        recap.miss_count
                    ),
                );
            });
            cols[2].vertical(|ui| {
                theme::field_label(ui, "Run");
                ui.label(
                    RichText::new(format!(
                        "{} → {} BPM",
                        format::fmt_bpm(recap.bpm_start),
                        format::fmt_bpm(recap.bpm_end)
                    ))
                    .size(theme::FONT_SECTION)
                    .strong()
                    .color(theme::TEXT),
                );
                ui.add_space(2.0);
                theme::caption(
                    ui,
                    &format!(
                        "Peak {} BPM · {} cycle(s) · {} hits · {}",
                        format::fmt_bpm(recap.bpm_peak),
                        recap.completed_cycles,
                        recap.total_hits,
                        format::fmt_duration(recap.duration_s)
                    ),
                );
            });
        });

        ui.add_space(12.0);
        theme::divider(ui);
        ui.add_space(8.0);
        ui.columns(2, |cols| {
            best_worst(
                &mut cols[0],
                "Best bar",
                recap.best_bar.as_ref(),
                theme::GREEN,
            );
            best_worst(
                &mut cols[1],
                "Worst bar",
                recap.worst_bar.as_ref(),
                theme::YELLOW,
            );
        });

        ui.add_space(12.0);
        theme::card_frame()
            .fill(theme::TEAL_SOFT)
            .stroke(egui::Stroke::new(1.0, theme::TEAL))
            .inner_margin(egui::Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                theme::field_label(ui, "Next session");
                ui.add_space(2.0);
                ui.label(
                    RichText::new(recap.next_step.clone())
                        .size(theme::FONT_EMPHASIS)
                        .color(theme::TEXT),
                );
            });

        if let Some(error) = &recap.save_error {
            ui.add_space(10.0);
            theme::flash(ui, false, error);
        }

        ui.add_space(14.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if theme::primary_button(ui, "Start Again").clicked() {
                let _ = app.start_drill(app.now_ns());
            }
            if theme::secondary_button(ui, "Back to setup").clicked() {
                app.clear_drill_recap();
            }
            theme::caption(ui, "Space starts again");
        });
    });

    if !recap.bars.is_empty() {
        ui.add_space(20.0);
        theme::section_title(
            ui,
            "Scored bars",
            Some("Every bar from the session, in order."),
        );
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            let widths = [54.0, 70.0, 132.0, 96.0, 84.0];
            theme::table_header(ui, &widths, &["Bar", "BPM", "Accuracy", "Mean Δ", "Jitter"]);
            for bar in &recap.bars {
                history_row(ui, &widths, bar);
            }
        });
    }
}

fn best_worst(ui: &mut Ui, label: &str, bar: Option<&DrillBarResult>, color: Color32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        theme::field_label(ui, label);
        match bar {
            Some(bar) => {
                ui.label(
                    RichText::new(format!(
                        "Bar {} · {:.1}% at {} BPM",
                        bar.bar_index + 1,
                        bar.accuracy_pct,
                        format::fmt_bpm(bar.bpm)
                    ))
                    .size(theme::FONT_BODY)
                    .strong()
                    .color(color),
                );
                theme::caption(
                    ui,
                    &format!(
                        "mean {} · jitter {:.1} ms",
                        format::fmt_signed_ms(bar.mean_offset_ms),
                        bar.jitter_ms
                    ),
                );
            }
            None => {
                ui.label(
                    RichText::new("-")
                        .size(theme::FONT_BODY)
                        .color(theme::TEXT_MUTED),
                );
            }
        }
    });
}
