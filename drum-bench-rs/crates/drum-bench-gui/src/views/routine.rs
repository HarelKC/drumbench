//! Routine: structured timed practice plans with block timeline and quick jumps.

use crate::app::DrumBenchApp;
use crate::format;
use crate::theme;
use crate::views;
use drum_bench_core::engine::{
    list_routine_plans, RoutineAction, RoutineBlock, RoutineBlockStatus, RoutineCategory,
    RoutineTimerState,
};
use eframe::egui::{self, Color32, RichText, Ui};

fn fmt_countdown_ns(ns: i64) -> String {
    let secs = ((ns.max(0) as f64) / 1_000_000_000.0).ceil() as u64;
    format::fmt_clock(secs as f64)
}

fn category_color(category: RoutineCategory) -> Color32 {
    match category {
        RoutineCategory::Warmup => theme::AMBER,
        RoutineCategory::Technique => theme::TEAL,
        RoutineCategory::Timing => theme::YELLOW,
        RoutineCategory::Chart => theme::GREEN,
        RoutineCategory::Groove => theme::AMBER,
        RoutineCategory::CoolDown => theme::TEXT_SECONDARY,
    }
}

fn state_label(state: RoutineTimerState) -> (&'static str, Color32) {
    match state {
        RoutineTimerState::Idle => ("READY", theme::TEXT_SECONDARY),
        RoutineTimerState::Running => ("RUNNING", theme::GREEN),
        RoutineTimerState::Paused => ("PAUSED", theme::YELLOW),
        RoutineTimerState::Finished => ("COMPLETE", theme::TEAL),
    }
}

#[derive(Debug, Clone)]
struct BlockRow {
    index: usize,
    block: RoutineBlock,
    status: RoutineBlockStatus,
    is_current: bool,
    elapsed_ns: i64,
    remaining_ns: i64,
}

fn action_button(app: &mut DrumBenchApp, ui: &mut Ui, action: &RoutineAction) {
    if theme::secondary_button(ui, action.label()).clicked() {
        app.apply_routine_action(action);
    }
}

/// Draw the Routine screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let plans = list_routine_plans();
    let plan = app.routine.session.plan().clone();
    let state = app.routine.session.state();
    let current_index = app.routine.session.current_index();
    let completed_blocks = app.routine.session.completed_blocks();
    let skipped_blocks = app.routine.session.skipped_blocks();
    let elapsed_total_ns = app.routine.session.elapsed_total_ns();
    let remaining_total_ns = app.routine.session.remaining_total_ns();
    let overall_fraction = app.routine.session.overall_fraction();
    let current_block = app.routine.session.current_block().cloned();
    let current_remaining_ns = app.routine.session.remaining_in_block_ns();
    let current_fraction = app.routine.session.current_block_fraction();
    let flash = app.routine.flash.clone();
    let rows: Vec<BlockRow> = plan
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| BlockRow {
            index,
            block: block.clone(),
            status: app
                .routine
                .session
                .block_status(index)
                .unwrap_or(RoutineBlockStatus::Pending),
            is_current: current_index == Some(index) && state != RoutineTimerState::Finished,
            elapsed_ns: app.routine.session.elapsed_block_ns(index),
            remaining_ns: app.routine.session.remaining_block_ns(index),
        })
        .collect();

    views::page(ui, |ui| {
        let (state_text, state_color) = state_label(state);
        views::header_row(
            ui,
            "Routine",
            "A clear plan for every session: warm-up, technique, timing, chart work, groove and cool-down with a timed block clock.",
            |ui| {
                theme::badge(ui, state_text, state_color);
                if state != RoutineTimerState::Idle {
                    ui.add_space(6.0);
                    theme::badge(
                        ui,
                        &format!("{} / {} blocks", completed_blocks, plan.block_count()),
                        theme::TEAL,
                    );
                }
            },
        );
        ui.add_space(16.0);

        if let Some(flash) = &flash {
            theme::flash(ui, flash.ok, &flash.text);
            ui.add_space(10.0);
        }

        // Plan selector cards.
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Choose a routine",
                Some("Built-in plans mix categories and have exact total durations. Selecting a new plan resets the clock to the first block."),
            );
            ui.add_space(12.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(10.0, 8.0);
                for option in &plans {
                    let selected = option.id == plan.id;
                    let label = format!(
                        "{}  ·  {} min  ·  {} blocks",
                        option.title,
                        option.total_duration_minutes(),
                        option.block_count()
                    );
                    if theme::selected_button(ui, label, selected)
                        .on_hover_text(option.description.clone())
                        .clicked()
                    {
                        let _ = app.select_routine_plan(&option.id);
                    }
                }
            });
            ui.add_space(10.0);
            theme::secondary(ui, &plan.description);
            ui.add_space(4.0);
            theme::caption(
                ui,
                &format!(
                    "Selected: {} · {} exact · {} blocks · plan id '{}'",
                    plan.title,
                    format!(
                        "{}m {:02}s",
                        plan.total_duration_secs() / 60,
                        plan.total_duration_secs() % 60
                    ),
                    plan.block_count(),
                    plan.id
                ),
            );
        });

        ui.add_space(16.0);

        // Current block card with countdown, progress and controls.
        theme::card(ui, |ui| {
            match &current_block {
                Some(block) => {
                    let color = category_color(block.category);
                    ui.horizontal(|ui| {
                        theme::field_label(
                            ui,
                            &format!(
                                "Current block · {}/{}",
                                current_index.unwrap_or(0) + 1,
                                plan.block_count()
                            ),
                        );
                        theme::badge(ui, block.category.label(), color);
                    });
                    ui.add_space(6.0);
                    ui.label(theme::heading_text(&block.title));
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&block.description)
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.add_space(14.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 22.0;
                        ui.vertical(|ui| {
                            theme::field_label(ui, "Remaining");
                            ui.label(
                                RichText::new(fmt_countdown_ns(current_remaining_ns))
                                    .size(64.0)
                                    .strong()
                                    .monospace()
                                    .color(color),
                            );
                        });
                        ui.vertical(|ui| {
                            theme::field_label(ui, "Block status");
                            ui.add_space(6.0);
                            let (label, status_color) = state_label(state);
                            theme::badge(ui, label, status_color);
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(format!(
                                    "{} / {}",
                                    format::fmt_clock(block.duration_secs as f64),
                                    "planned"
                                ))
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT_SECONDARY),
                            );
                        });
                    });
                    ui.add_space(10.0);
                    theme::progress_bar(ui, current_fraction, color, 12.0);
                    ui.add_space(12.0);
                    if let Some(action) = &block.action {
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "Quick jump");
                            action_button(app, ui, action);
                        });
                        ui.add_space(8.0);
                    }
                }
                None => {
                    theme::field_label(ui, "Routine complete");
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("All done — {}", plan.title))
                            .size(theme::FONT_HERO)
                            .strong()
                            .color(theme::TEAL),
                    );
                    ui.add_space(6.0);
                    theme::secondary(
                        ui,
                        "You reached the end of the plan. Restart to run it again or pick another routine above.",
                    );
                    ui.add_space(10.0);
                    theme::progress_bar(ui, 1.0, theme::TEAL, 12.0);
                    ui.add_space(12.0);
                }
            }

            ui.add_space(6.0);
            theme::divider(ui);
            ui.add_space(10.0);
            let has_current = current_block.is_some();
            let can_resolve = has_current
                && matches!(
                    state,
                    RoutineTimerState::Running | RoutineTimerState::Paused
                );
            let can_previous = !plan.blocks.is_empty()
                && (state == RoutineTimerState::Finished
                    || current_index.map_or(false, |index| index > 0));
            let can_restart = !plan.blocks.is_empty();

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let primary_label = match state {
                    RoutineTimerState::Idle => "Start",
                    RoutineTimerState::Running => "Pause",
                    RoutineTimerState::Paused => "Resume",
                    RoutineTimerState::Finished => "Restart",
                };
                if theme::primary_button(ui, primary_label).clicked() {
                    match state {
                        RoutineTimerState::Idle => {
                            let _ = app.routine_start(now_ns);
                        }
                        RoutineTimerState::Running => {
                            let _ = app.routine_pause(now_ns);
                        }
                        RoutineTimerState::Paused => {
                            let _ = app.routine_resume(now_ns);
                        }
                        RoutineTimerState::Finished => app.routine_restart(now_ns),
                    }
                }
                ui.add_enabled_ui(can_previous, |ui| {
                    if theme::secondary_button(ui, "Previous").clicked() {
                        app.routine_previous(now_ns);
                    }
                });
                ui.add_enabled_ui(can_resolve, |ui| {
                    if theme::secondary_button(ui, "Next").clicked() {
                        app.routine_next(now_ns);
                    }
                });
                ui.add_enabled_ui(can_resolve, |ui| {
                    if theme::secondary_button(ui, "Mark done").clicked() {
                        app.routine_mark_complete(now_ns);
                    }
                });
                ui.add_enabled_ui(can_resolve, |ui| {
                    if theme::secondary_button(ui, "Skip").clicked() {
                        app.routine_skip(now_ns);
                    }
                });
                if state != RoutineTimerState::Finished && can_restart {
                    if theme::secondary_button(ui, "Restart").clicked() {
                        app.routine_restart(now_ns);
                    }
                }
            });
            ui.add_space(6.0);
            theme::caption(
                ui,
                "Space starts or pauses the routine timer. Paused time never counts toward a block.",
            );
        });

        ui.add_space(16.0);

        // Daily / focus summary.
        ui.columns(3, |cols| {
            theme::stat_card(
                &mut cols[0],
                "Completed blocks",
                &format!("{} / {}", completed_blocks, plan.block_count()),
                Some(&format!(
                    "{} skipped · {} current",
                    skipped_blocks,
                    match state {
                        RoutineTimerState::Idle => "ready".to_string(),
                        RoutineTimerState::Finished => "done".to_string(),
                        RoutineTimerState::Running => "running".to_string(),
                        RoutineTimerState::Paused => "paused".to_string(),
                    }
                )),
                theme::GREEN,
            );
            theme::stat_card(
                &mut cols[1],
                "Remaining time",
                &format::fmt_clock(remaining_total_ns as f64 / 1_000_000_000.0),
                Some(&format!(
                    "{} elapsed of {}",
                    format::fmt_clock(elapsed_total_ns as f64 / 1_000_000_000.0),
                    format::fmt_clock(plan.total_duration_ns() as f64 / 1_000_000_000.0)
                )),
                theme::AMBER,
            );
            theme::stat_card(
                &mut cols[2],
                "Routine progress",
                &format!("{:.0}%", overall_fraction * 100.0),
                Some(&format!(
                    "{} min plan · {} blocks",
                    plan.total_duration_minutes(),
                    plan.block_count()
                )),
                theme::TEAL,
            );
        });

        ui.add_space(20.0);

        // Full block timeline.
        theme::section_title(
            ui,
            "Block timeline",
            Some("Jump to any block or use its quick-jump hint. Completed and skipped blocks are marked."),
        );
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            for row in &rows {
                let row_color = if row.is_current {
                    theme::AMBER
                } else if row.status == RoutineBlockStatus::Completed {
                    theme::GREEN
                } else if row.status == RoutineBlockStatus::Skipped {
                    theme::YELLOW
                } else {
                    theme::TEXT_SECONDARY
                };
                let marker = if row.is_current {
                    "▶"
                } else if row.status == RoutineBlockStatus::Completed {
                    "✓"
                } else if row.status == RoutineBlockStatus::Skipped {
                    "↷"
                } else {
                    "○"
                };
                let status_text = if row.is_current {
                    format!("ACTIVE · {} left", fmt_countdown_ns(row.remaining_ns))
                } else if row.status == RoutineBlockStatus::Completed {
                    "DONE".to_string()
                } else if row.status == RoutineBlockStatus::Skipped {
                    "SKIPPED".to_string()
                } else if row.elapsed_ns > 0 {
                    format!("{} elapsed", fmt_countdown_ns(row.elapsed_ns))
                } else {
                    "UP NEXT".to_string()
                };
                let fill = if row.is_current {
                    theme::AMBER_SOFT
                } else if row.status == RoutineBlockStatus::Completed {
                    theme::TEAL_SOFT
                } else {
                    theme::SURFACE
                };
                egui::Frame::new()
                    .fill(fill)
                    .stroke(egui::Stroke::new(
                        1.0,
                        if row.is_current {
                            theme::AMBER
                        } else {
                            theme::BORDER
                        },
                    ))
                    .corner_radius(egui::CornerRadius::same(theme::RADIUS_CONTROL))
                    .inner_margin(egui::Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            ui.label(
                                RichText::new(format!("{} {:02}", marker, row.index + 1))
                                    .size(theme::FONT_BODY)
                                    .strong()
                                    .color(row_color)
                                    .monospace(),
                            );
                            ui.label(
                                RichText::new(&row.block.title)
                                    .size(theme::FONT_BODY)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            theme::badge(
                                ui,
                                row.block.category.label(),
                                category_color(row.block.category),
                            );
                            ui.label(
                                RichText::new(format::fmt_clock(row.block.duration_secs as f64))
                                    .size(theme::FONT_BODY)
                                    .monospace()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(status_text)
                                    .size(theme::FONT_CAPTION)
                                    .color(row_color),
                            );
                            if theme::subtle_button(ui, "Jump").clicked() {
                                app.routine_goto(row.index, now_ns);
                            }
                            if let Some(action) = &row.block.action {
                                action_button(app, ui, action);
                            }
                        });
                        ui.add_space(3.0);
                        ui.label(
                            RichText::new(&row.block.description)
                                .size(theme::FONT_CAPTION)
                                .color(theme::TEXT_SECONDARY),
                        );
                    });
                ui.add_space(8.0);
            }
        });
    });
}
