//! Stage mode: full-screen, glanceable telemetry for drilling or monitoring.

use crate::app::{DrumBenchApp, DrillRun, DrillSource};
use crate::format;
use crate::theme;
use crate::views::patterns;
use drum_bench_core::analysis::dynamics::compute_pad_stats;
use drum_bench_core::analysis::timing::estimate_bpm;
use drum_bench_core::engine::DrillPhase;
use eframe::egui::{Align, Color32, Layout, RichText, Ui};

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

fn accuracy_color(accuracy: f64) -> Color32 {
    if accuracy >= 90.0 {
        theme::GREEN
    } else if accuracy >= 75.0 {
        theme::YELLOW
    } else {
        theme::RED
    }
}

/// Position within the active drill cycle in pattern beats.
///
/// Count-in and evaluation preview from the top; paused drills use the frozen
/// pause timestamp so cues stay where the player stopped.
fn drill_position_beats(run: &DrillRun, now_ns: i64) -> f64 {
    let engine = &run.engine;
    let pattern = &engine.pattern;
    let bars = pattern.bars.max(1) as usize;
    let bar_ns = engine.cycle_bar_ns.unwrap_or(0).max(1);
    let at_ns = if engine.paused {
        run.paused_at_ns.unwrap_or(now_ns)
    } else {
        now_ns
    };
    let origin = match engine.phase {
        DrillPhase::Call => engine.call_start_ns,
        DrillPhase::Response => engine.response_start_ns,
        DrillPhase::Paused => {
            if engine
                .response_start_ns
                .map_or(false, |start| at_ns >= start)
            {
                engine.response_start_ns
            } else if engine.call_start_ns.map_or(false, |start| at_ns >= start) {
                engine.call_start_ns
            } else {
                None
            }
        }
        _ => None,
    };
    let Some(origin) = origin else {
        return patterns::pattern_position_beats(pattern, 0, 0.0);
    };
    let elapsed = (at_ns - origin).max(0);
    let bar = ((elapsed / bar_ns) as usize).min(bars - 1);
    let bar_elapsed = elapsed - bar as i64 * bar_ns;
    let fraction = (bar_elapsed as f64 / bar_ns as f64).clamp(0.0, 0.9999);
    patterns::pattern_position_beats(pattern, bar, fraction)
}

/// Draw the Stage overlay. Nav and footer are hidden by the caller.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let show_drill = app.stage_shows_drill();
    let mode_tag = if show_drill { "DRILL STAGE" } else { "MONITOR STAGE" };
    let live = app.is_live();

    ui.add_space(24.0);
    ui.horizontal(|ui| {
        ui.add_space(28.0);
        ui.vertical(|ui| {
            ui.set_width((ui.available_width() - 28.0).max(240.0));
            ui.horizontal(|ui| {
                theme::badge(ui, mode_tag, theme::AMBER);
                if live {
                    theme::badge(ui, "● LIVE", theme::GREEN);
                } else {
                    theme::badge(ui, "○ MOCK", theme::TEAL);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Esc / S to exit · Space start or pause")
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });
            ui.add_space(24.0);
            if show_drill {
                drill_stage(app, ui, now_ns);
            } else {
                monitor_stage(app, ui, now_ns);
            }
        });
    });
}

fn big_label(ui: &mut Ui, text: &str, size: f32, color: Color32, strong: bool) {
    let mut rich = RichText::new(text).size(size).color(color);
    if strong {
        rich = rich.strong();
    }
    ui.label(rich);
}

fn drill_stage(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    if let Some(run) = app.drill.run.as_ref() {
        let snapshot = run.engine.snapshot();
        let (phase_text, phase_color) = phase_label(snapshot.phase);
        let source = match &app.drill.source {
            DrillSource::Pattern(name) => name.clone(),
            DrillSource::Chart { name, .. } => name.clone(),
        };
        big_label(ui, &source, theme::FONT_SECTION, theme::TEXT_SECONDARY, false);
        ui.add_space(4.0);
        big_label(ui, phase_text, theme::FONT_STAGE, phase_color, true);
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Cycle {} · Bar {} / {} · Level {}",
                run.engine.cycle_index.max(1),
                (snapshot.current_bar + 1).min(snapshot.pattern.bars.max(1)),
                snapshot.pattern.bars.max(1),
                snapshot.level
            ))
            .size(theme::FONT_EMPHASIS)
            .color(theme::TEXT_SECONDARY),
        );
        ui.add_space(10.0);

        // Giant tempo.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            big_label(ui, &format::fmt_bpm(run.engine.bpm), 110.0, theme::AMBER, true);
            ui.vertical(|ui| {
                ui.add_space(30.0);
                big_label(ui, "BPM", theme::FONT_HEADING, theme::TEXT_MUTED, true);
                ui.label(
                    RichText::new(format!(
                        "start {} · peak {}",
                        format::fmt_bpm(snapshot.bpm_start),
                        format::fmt_bpm(snapshot.bpm_peak)
                    ))
                    .size(theme::FONT_BODY)
                    .color(theme::TEXT_SECONDARY),
                );
            });
        });

        ui.add_space(8.0);

        // Accuracy + streak dots + last feedback.
        let accuracy = snapshot
            .bar_results
            .last()
            .map(|bar| bar.accuracy_pct)
            .or_else(|| format::mean_bar_accuracy(&snapshot.bar_results));
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 48.0;
            ui.vertical(|ui| {
                theme::field_label(ui, "Accuracy");
                match accuracy {
                    Some(acc) => big_label(ui, &format!("{acc:.0}%"), theme::FONT_STAGE, accuracy_color(acc), true),
                    None => big_label(ui, "-", theme::FONT_STAGE, theme::TEXT_MUTED, true),
                }
            });
            ui.vertical(|ui| {
                theme::field_label(ui, "Clean streak");
                ui.add_space(10.0);
                let total = run.engine.config.promote_bars.max(1) as usize;
                ui.horizontal(|ui| {
                    theme::streak_dots(
                        ui,
                        snapshot.streak_good_bars.max(0) as usize,
                        total,
                        theme::AMBER,
                        12.0,
                    );
                    ui.add_space(8.0);
                    big_label(
                        ui,
                        &format!("{}/{}", snapshot.streak_good_bars.max(0), total),
                        theme::FONT_HERO,
                        theme::TEXT,
                        true,
                    );
                });
            });
            ui.vertical(|ui| {
                theme::field_label(ui, "Last hit");
                match run.last_delta_ms() {
                    Some(delta) => {
                        let color = theme::timing_color(delta.abs());
                        let classification = run
                            .last_classification()
                            .map(|c| match c {
                                "tight" => "Tight",
                                "good" => "Good",
                                "loose" => "Loose",
                                "extra" => "Extra",
                                _ => "Hit",
                            })
                            .unwrap_or("Hit");
                        big_label(
                            ui,
                            &format!("{} · {classification}", theme::feedback_label(delta)),
                            theme::FONT_HERO,
                            color,
                            true,
                        );
                    }
                    None => big_label(ui, "Waiting…", theme::FONT_HERO, theme::TEXT_MUTED, false),
                }
            });
        });

        ui.add_space(16.0);

        // Thick phase progress bar.
        let fraction = match snapshot.phase {
            DrillPhase::CountIn => (run.engine.cycle_start_ns, run.engine.call_start_ns),
            DrillPhase::Call => (run.engine.call_start_ns, run.engine.call_end_ns),
            DrillPhase::Response => (run.engine.response_start_ns, run.engine.response_end_ns),
            DrillPhase::Evaluate | DrillPhase::Finished => (None, None),
            _ => (None, None),
        };
        let progress = match (fraction.0, fraction.1) {
            (Some(start), Some(end)) if end > start => {
                ((now_ns - start) as f32 / (end - start) as f32).clamp(0.0, 1.0)
            }
            _ if matches!(snapshot.phase, DrillPhase::Evaluate | DrillPhase::Finished) => 1.0,
            _ => 0.0,
        };
        theme::progress_bar(ui, if snapshot.paused { 0.0 } else { progress }, phase_color, 12.0);
        if snapshot.paused {
            ui.add_space(10.0);
            big_label(ui, "PAUSED — press Space to resume", theme::FONT_SECTION, theme::YELLOW, true);
        }
        if let Some(toast) = &run.toast {
            ui.add_space(10.0);
            ui.label(
                RichText::new(toast.message.clone())
                    .size(theme::FONT_SECTION)
                    .strong()
                    .color(theme::AMBER),
            );
        }
        ui.add_space(14.0);
        let status = match snapshot.phase {
            DrillPhase::CountIn => ("COUNT IN · cues from bar 1", theme::TEAL),
            DrillPhase::Call => ("LISTEN · follow the sticking", theme::AMBER),
            DrillPhase::Response => ("PLAY · upcoming strokes", theme::GREEN),
            DrillPhase::Evaluate => ("CYCLE COMPLETE · next cycle soon", theme::TEAL),
            DrillPhase::Paused => ("PAUSED · Space to resume", theme::YELLOW),
            DrillPhase::Finished => ("FINISHED", theme::TEXT),
            DrillPhase::Idle => ("READY", theme::TEXT_SECONDARY),
        };
        let position_beats = drill_position_beats(run, now_ns);
        patterns::pad_view(
            ui,
            &snapshot.pattern,
            position_beats,
            5,
            now_ns,
            Some(status),
        );
        return;
    }

    // No active run: either recap or idle setup.
    if let Some(recap) = app.drill.recap.clone() {
        big_label(ui, "DONE", theme::FONT_STAGE, theme::TEAL, true);
        ui.add_space(8.0);
        ui.label(
            RichText::new(recap.pattern_name.clone())
                .size(theme::FONT_SECTION)
                .color(theme::TEXT_SECONDARY),
        );
        ui.add_space(8.0);
        big_label(
            ui,
            &format!("{:.1}%", recap.accuracy_pct),
            110.0,
            accuracy_color(recap.accuracy_pct),
            true,
        );
        ui.label(
            RichText::new(format!(
                "{} matched of {} expected · {} clean bars",
                recap.matched_count,
                recap.expected_count,
                recap.bars.iter().filter(|bar| bar.accuracy_pct >= 90.0).count()
            ))
            .size(theme::FONT_SECTION)
            .color(theme::TEXT_SECONDARY),
        );
        ui.add_space(16.0);
        big_label(ui, &recap.next_step, theme::FONT_EMPHASIS, theme::TEXT, false);
        ui.add_space(14.0);
        if let Ok(pattern) = app.drill_preview_pattern() {
            patterns::pad_view(
                ui,
                &pattern,
                0.0,
                5,
                now_ns,
                Some(("FINISHED · next run preview", theme::TEAL)),
            );
            ui.add_space(10.0);
        }
        ui.label(
            RichText::new("Press Space to start again, or leave stage to review the recap.")
                .size(theme::FONT_BODY)
                .color(theme::TEXT_MUTED),
        );
        return;
    }

    // Idle drill stage shows the planned setup large.
    let source = match &app.drill.source {
        DrillSource::Pattern(name) => name.clone(),
        DrillSource::Chart { name, .. } => name.clone(),
    };
    big_label(ui, "DRILL READY", theme::FONT_STAGE, theme::TEXT_SECONDARY, true);
    ui.add_space(8.0);
    ui.label(
        RichText::new(source)
            .size(theme::FONT_SECTION)
            .color(theme::TEXT_SECONDARY),
    );
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        big_label(
            ui,
            &format!("{} BPM", format::fmt_bpm(app.drill.bpm)),
            110.0,
            theme::AMBER,
            true,
        );
    });
    ui.add_space(8.0);
    ui.label(
        RichText::new(format!(
            "Level {} · {} bars · {}{}",
            app.drill.level,
            app.drill.bars,
            if app.drill.adaptive { "adaptive tempo" } else { "fixed tempo" },
            if app.drill.play_along { " · play-along" } else { "" }
        ))
        .size(theme::FONT_SECTION)
        .color(theme::TEXT_SECONDARY),
    );
    ui.add_space(10.0);
    if let Ok(pattern) = app.drill_preview_pattern() {
        patterns::pad_view(
            ui,
            &pattern,
            0.0,
            5,
            now_ns,
            Some(("READY · preview from bar 1", theme::TEXT_SECONDARY)),
        );
        ui.add_space(10.0);
    }
    ui.label(
        RichText::new("Press Space to start the drill · Esc or S to leave stage")
            .size(theme::FONT_BODY)
            .color(theme::TEXT_MUTED),
    );
}

fn monitor_stage(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let hits: Vec<_> = app.monitor.hits.iter().cloned().collect();
    let elapsed = app
        .monitor
        .session_start_ns
        .map(|start| ((now_ns - start).max(0) as f64) / 1_000_000_000.0)
        .unwrap_or(0.0);
    let pad_stats = compute_pad_stats(&hits, 8).unwrap_or_default();
    let bpm = estimate_bpm(&hits, 60.0, 200.0).ok().flatten();

    big_label(ui, "FREE PLAY", theme::FONT_STAGE, theme::TEXT_SECONDARY, true);
    ui.add_space(6.0);
    big_label(ui, &format::fmt_clock(elapsed), 110.0, theme::TEXT, true);
    ui.add_space(4.0);
    ui.label(
        RichText::new(if app.is_live() {
            "Live MIDI input"
        } else if app.monitor.demo_running {
            "Demo drummer · 96 BPM"
        } else {
            "Demo stopped — press Space or start from Monitor"
        })
        .size(theme::FONT_SECTION)
        .color(theme::TEXT_SECONDARY),
    );
    ui.add_space(20.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 56.0;
        ui.vertical(|ui| {
            theme::field_label(ui, "Hits");
            big_label(ui, &hits.len().to_string(), theme::FONT_STAGE, theme::TEAL, true);
        });
        ui.vertical(|ui| {
            theme::field_label(ui, "Est. BPM");
            big_label(
                ui,
                &bpm.map(format::fmt_bpm).unwrap_or_else(|| "-".to_string()),
                theme::FONT_STAGE,
                theme::AMBER,
                true,
            );
        });
        ui.vertical(|ui| {
            theme::field_label(ui, "Active pads");
            let count = pad_stats.len();
            big_label(ui, &count.to_string(), theme::FONT_STAGE, theme::TEAL, true);
        });
    });
    ui.add_space(16.0);
    if hits.is_empty() {
        big_label(
            ui,
            "Waiting for hits…",
            theme::FONT_HERO,
            theme::TEXT_MUTED,
            false,
        );
    } else {
        let latest = hits.last().map(|hit| format::pad_label(&hit.group, &hit.pad));
        if let Some(latest) = latest {
            big_label(
                ui,
                &format!("Last pad: {latest}"),
                theme::FONT_HERO,
                theme::TEXT,
                true,
            );
        }
    }
    ui.add_space(16.0);
    ui.label(
        RichText::new(if app.is_live() {
            "Esc or S to leave stage"
        } else {
            "Space toggles the demo · Esc or S to leave stage"
        })
        .size(theme::FONT_BODY)
        .color(theme::TEXT_MUTED),
    );
}
