//! Progress: aggregate KPIs, per-chart progress and recent session history.

use crate::app::{DrumBenchApp, Screen};
use crate::format;
use crate::theme;
use crate::views;
use drum_bench_core::analysis::insights::{
    build_insights_default, BiasClassification, DailyPractice, InsightConfidence, JitterTrend,
    PracticeInsights,
};
use drum_bench_core::analysis::records::{build_records_default, SessionBars};
use drum_bench_core::analysis::song_report::{SongBpmTrend, SongPerformanceReport};
use drum_bench_core::charts::model::Chart;
use drum_bench_core::models::SessionSummary;
use drum_bench_storage::{SessionRecord, SongRecord};
use eframe::egui::{self, Align, Layout, RichText, Ui};
use std::collections::BTreeMap;

/// Per-chart progress computed from that chart's stored sessions.
#[derive(Debug, Clone, PartialEq)]
pub struct ChartProgress {
    pub sessions: usize,
    pub best_accuracy: Option<f64>,
    pub best_clean_bpm: Option<f64>,
    pub clean_streak: usize,
    pub weak_bars: Vec<(i32, f64)>,
    pub last_practiced: Option<String>,
    pub next_suggestion: String,
}

impl Default for ChartProgress {
    fn default() -> Self {
        Self {
            sessions: 0,
            best_accuracy: None,
            best_clean_bpm: None,
            clean_streak: 0,
            weak_bars: Vec::new(),
            last_practiced: None,
            next_suggestion: "Start a drill with this chart at a comfortable tempo.".to_string(),
        }
    }
}

/// Summarize one chart's practice history. Sessions may be in any order.
pub fn compute_chart_progress(chart: Option<&Chart>, sessions: &[SessionRecord]) -> ChartProgress {
    if sessions.is_empty() {
        return ChartProgress::default();
    }
    let chart_bars = chart.map(|chart| chart.bars.max(1));
    let mut ordered: Vec<&SessionRecord> = sessions.iter().collect();
    ordered.sort_by(|a, b| {
        a.summary
            .started_at
            .cmp(&b.summary.started_at)
            .then_with(|| a.summary.session_id.cmp(&b.summary.session_id))
    });

    let mut best_accuracy: Option<f64> = None;
    let mut best_clean_bpm: Option<f64> = None;
    let mut best_streak = 0usize;
    let mut current_streak = 0usize;
    let mut weak_accum: BTreeMap<i32, (f64, usize)> = BTreeMap::new();

    for record in &ordered {
        let bars = &record.drill_bars;
        if !bars.is_empty() {
            let mean_acc = bars.iter().map(|bar| bar.accuracy_pct).sum::<f64>() / bars.len() as f64;
            best_accuracy = Some(best_accuracy.map_or(mean_acc, |best| best.max(mean_acc)));
        }
        let mut sorted_bars = bars.clone();
        sorted_bars.sort_by_key(|bar| bar.bar_index);
        for bar in &sorted_bars {
            let clean = bar.accuracy_pct >= 90.0;
            if clean {
                current_streak += 1;
                best_streak = best_streak.max(current_streak);
                best_clean_bpm = Some(best_clean_bpm.map_or(bar.bpm, |best: f64| best.max(bar.bpm)));
            } else {
                current_streak = 0;
            }
            let local_bar = match chart_bars {
                Some(count) if count > 0 => bar.bar_index.rem_euclid(count),
                _ => bar.bar_index.max(0),
            };
            let entry = weak_accum.entry(local_bar).or_insert((0.0, 0));
            entry.0 += bar.accuracy_pct;
            entry.1 += 1;
        }
    }

    let mut weak_bars: Vec<(i32, f64)> = weak_accum
        .into_iter()
        .filter_map(|(bar, (sum, count))| {
            if count == 0 {
                None
            } else {
                let avg = sum / count as f64;
                if avg < 90.0 {
                    Some((bar, avg))
                } else {
                    None
                }
            }
        })
        .collect();
    weak_bars.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));

    let last_practiced = ordered
        .last()
        .map(|record| record.summary.started_at.clone());

    let next_suggestion = if let Some((bar, avg)) = weak_bars.first() {
        let base = best_clean_bpm.unwrap_or(90.0);
        let target = (base - 5.0).max(40.0);
        format!(
            "Bar {} averages {:.0}% — loop it slowly around {} BPM, then reconnect the full chart.",
            bar + 1,
            avg,
            format::fmt_bpm(target)
        )
    } else if let Some(bpm) = best_clean_bpm {
        format!(
            "Every bar is clean at {} BPM — try {} BPM next or chase a longer clean streak.",
            format::fmt_bpm(bpm),
            format::fmt_bpm((bpm + 5.0).min(240.0))
        )
    } else {
        "No clean bar yet — aim for 90%+ on each bar to set a clean BPM.".to_string()
    };

    ChartProgress {
        sessions: ordered.len(),
        best_accuracy,
        best_clean_bpm,
        clean_streak: best_streak,
        weak_bars,
        last_practiced,
        next_suggestion,
    }
}

#[derive(Debug, Clone)]
struct RecentRow {
    session_id: String,
    date: String,
    mode: String,
    label: String,
    hits: String,
    accuracy_jitter: String,
    peak_bpm: String,
    note: String,
    accuracy_color: eframe::egui::Color32,
    audio_path: Option<String>,
}

fn chart_name(charts: &[Chart], chart_id: &str) -> String {
    charts
        .iter()
        .find(|chart| chart.id == chart_id)
        .map(|chart| format::chart_display_name(&chart.name, &chart.id))
        .unwrap_or_else(|| chart_id.to_string())
}

/// Draw the Progress screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui) {
    let charts = app.library.charts.clone();
    let selected_chart_id = app.progress.selected_chart.clone();

    let aggregate = match app.store.aggregate_stats(None, None) {
        Ok(stats) => stats,
        Err(error) => {
            views::page(ui, |ui| {
                views::header_row(
                    ui,
                    "Progress",
                    "Practice history, clean tempos and what to work on next.",
                    |_ui| {},
                );
                ui.add_space(16.0);
                theme::card(ui, |ui| {
                    theme::flash(ui, false, &format!("Could not read session history: {error}"));
                });
            });
            return;
        }
    };

    if aggregate.session_count == 0 {
        views::page(ui, |ui| {
            views::header_row(
                ui,
                "Progress",
                "Practice history, clean tempos and what to work on next.",
                |_ui| {},
            );
            ui.add_space(16.0);
            theme::card(ui, |ui| {
                ui.add_space(8.0);
                ui.label(theme::section_text("No sessions yet"));
                ui.add_space(6.0);
                theme::secondary(
                    ui,
                    "Finish a drill or save a monitor summary and it will show up here with accuracy, tempos and next steps.",
                );
                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if theme::primary_button(ui, "Go to Drill").clicked() {
                        app.set_screen(Screen::Drill);
                    }
                    if theme::secondary_button(ui, "Import a chart").clicked() {
                        app.set_screen(Screen::Library);
                    }
                });
                ui.add_space(8.0);
            });
        });
        return;
    }

    // Recent sessions plus hydrated bars for records and the table.
    let recent: Vec<SessionSummary> = app
        .store
        .list_sessions(None, None, None, 20)
        .unwrap_or_default();
    let mut session_bars: Vec<SessionBars> = Vec::with_capacity(recent.len());
    let mut recent_rows: Vec<RecentRow> = Vec::with_capacity(recent.len());
    let mut recent_bars: BTreeMap<String, Vec<drum_bench_core::models::DrillBarResult>> =
        BTreeMap::new();
    for summary in &recent {
        let record = app.store.get_session(&summary.session_id).ok().flatten();
        let bars = record
            .as_ref()
            .map(|record| record.drill_bars.clone())
            .unwrap_or_default();
        recent_bars.insert(summary.session_id.clone(), bars.clone());
        session_bars.push((summary.clone(), bars.clone()));
        let accuracy = format::mean_bar_accuracy(&bars);
        let accuracy_color = accuracy
            .map(|value| {
                if value >= 90.0 {
                    theme::GREEN
                } else if value >= 75.0 {
                    theme::YELLOW
                } else {
                    theme::RED
                }
            })
            .unwrap_or(theme::TEXT_SECONDARY);
        let (acc_text, jitter_text) = (
            accuracy.map(format::fmt_pct).unwrap_or_else(|| "-".to_string()),
            format::fmt_ms_opt(summary.mean_jitter_ms),
        );
        let label = match &summary.chart_id {
            Some(id) if !id.is_empty() => chart_name(&charts, id),
            _ => {
                if summary.notes.trim().is_empty() {
                    summary.mode.clone()
                } else {
                    summary.notes.clone()
                }
            }
        };
        let note = if !summary.next_step.trim().is_empty() {
            summary.next_step.clone()
        } else if !summary.notes.trim().is_empty() {
            summary.notes.clone()
        } else {
            "-".to_string()
        };
        recent_rows.push(RecentRow {
            session_id: summary.session_id.clone(),
            date: format::fmt_timestamp(&summary.started_at),
            mode: format::mode_label(&summary.mode),
            label,
            hits: summary.total_hits.to_string(),
            accuracy_jitter: format!("{acc_text} / {jitter_text}"),
            peak_bpm: format::fmt_bpm_opt(summary.bpm_peak),
            note,
            accuracy_color,
            audio_path: summary.audio_path.clone(),
        });
    }
    let records = build_records_default(&session_bars);

    // Per-chart progress for the selected chart.
    let mut selected_scope: Vec<SessionBars> = Vec::new();
    let mut selected_chart_bars: Option<usize> = None;
    let selected_progress: Option<(Chart, ChartProgress)> = selected_chart_id.as_ref().and_then(|id| {
        let chart = charts.iter().find(|chart| &chart.id == id)?.clone();
        let summaries = app.store.list_sessions_for_chart(id).unwrap_or_default();
        let records: Vec<SessionRecord> = summaries
            .iter()
            .filter_map(|summary| app.store.get_session(&summary.session_id).ok().flatten())
            .collect();
        let progress = compute_chart_progress(Some(&chart), &records);
        selected_chart_bars = Some(chart.bars.max(1) as usize);
        // Store returns newest first; insights expect chronological history.
        selected_scope = records
            .iter()
            .rev()
            .map(|record| (record.summary.clone(), record.drill_bars.clone()))
            .collect();
        Some((chart, progress))
    });

    // All-time history in chronological order for the insights card. Reuse
    // the already hydrated recent sessions to avoid duplicate lookups.
    let all_scope: Vec<SessionBars> = aggregate
        .sessions
        .iter()
        .rev()
        .map(|summary| {
            let bars = recent_bars.get(&summary.session_id).cloned().unwrap_or_else(|| {
                app.store
                    .get_session(&summary.session_id)
                    .ok()
                    .flatten()
                    .map(|record| record.drill_bars)
                    .unwrap_or_default()
            });
            (summary.clone(), bars)
        })
        .collect();
    let has_selected_scope = selected_progress.is_some();
    let (insights_scope, insights_chart_bars): (&[SessionBars], Option<usize>) =
        if has_selected_scope {
            (&selected_scope, selected_chart_bars)
        } else {
            (&all_scope, None)
        };
    let insights = build_insights_default(insights_scope, insights_chart_bars);
    let insights_scope_label = if has_selected_scope {
        selected_progress
            .as_ref()
            .map(|(chart, _)| format::chart_display_name(&chart.name, &chart.id))
            .unwrap_or_else(|| "Selected chart".to_string())
    } else {
        "All sessions".to_string()
    };

    views::page(ui, |ui| {
        views::header_row(
            ui,
            "Progress",
            "Practice history, clean tempos and what to work on next.",
            |ui| {
                theme::badge(ui, "All time", theme::TEXT_SECONDARY);
            },
        );
        ui.add_space(16.0);

        // KPI cards: 6 cards in two rows of three.
        let drill_count = aggregate
            .sessions
            .iter()
            .filter(|session| session.mode == "drill")
            .count();
        let monitor_count = aggregate.session_count.saturating_sub(drill_count);
        let top_pad = aggregate
            .top_pads
            .first()
            .map(|(pad, _hits)| {
                let (group, name) = pad
                    .split_once('_')
                    .map(|(group, _)| (group.to_string(), pad.clone()))
                    .unwrap_or((String::new(), pad.clone()));
                format!("top pad: {}", format::pad_label(&group, &name))
            })
            .unwrap_or_else(|| "no pad data yet".to_string());
        let avg_session = if aggregate.session_count > 0 {
            aggregate.total_duration_s / aggregate.session_count as f64
        } else {
            0.0
        };
        ui.columns(3, |cols| {
            theme::stat_card(
                &mut cols[0],
                "Sessions",
                &aggregate.session_count.to_string(),
                Some(&format!("{drill_count} drill · {monitor_count} monitor")),
                theme::TEXT,
            );
            theme::stat_card(
                &mut cols[1],
                "Total hits",
                &aggregate.total_hits.to_string(),
                Some(&top_pad),
                theme::TEAL,
            );
            theme::stat_card(
                &mut cols[2],
                "Practice time",
                &format::fmt_duration(aggregate.total_duration_s),
                Some(&format!("avg {} per session", format::fmt_duration(avg_session))),
                theme::TEAL,
            );
        });
        ui.add_space(4.0);
        ui.columns(3, |cols| {
            theme::stat_card(
                &mut cols[0],
                "Peak BPM",
                &format::fmt_bpm_opt(aggregate.peak_bpm),
                Some("highest tempo recorded"),
                theme::AMBER,
            );
            theme::stat_card(
                &mut cols[1],
                "Avg jitter",
                &format::fmt_ms_opt(aggregate.avg_jitter_ms),
                Some("mean bar timing spread"),
                theme::GREEN,
            );
            theme::stat_card(
                &mut cols[2],
                "Avg hand balance",
                &format::fmt_hand_balance(aggregate.avg_hand_balance),
                Some("left / right velocity ratio"),
                theme::TEAL,
            );
        });

        ui.add_space(16.0);

        // Records from analysis::records.
        theme::card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(28.0, 8.0);
                let best_acc = records
                    .best_session_accuracy
                    .as_ref()
                    .map(|best| format!("{:.1}% ({} {})", best.value, best.label, best.detail))
                    .unwrap_or_else(|| "-".to_string());
                let best_bpm = records
                    .highest_clean_bpm
                    .as_ref()
                    .map(|best| format!("{:.0} BPM ({})", best.value, best.label))
                    .unwrap_or_else(|| "-".to_string());
                record_stat(ui, "Best session accuracy", &best_acc, theme::GREEN);
                record_stat(ui, "Highest clean BPM", &best_bpm, theme::AMBER);
                record_stat(
                    ui,
                    "Longest clean streak",
                    &format!("{} bars", records.longest_clean_streak.bars),
                    theme::TEAL,
                );
                record_stat(
                    ui,
                    "Practice-day streak",
                    &format!("{} day(s)", records.current_practice_day_streak.days),
                    theme::TEAL,
                );
            });
        });

        ui.add_space(20.0);

        // Practice insights card.
        practice_insights_card(ui, &insights, &insights_scope_label);

        ui.add_space(20.0);

        // Chart progress selector card.
        theme::section_title(ui, "Chart progress", Some("Clean BPM counts bars at 90% accuracy or better."));
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                theme::field_label(ui, "Chart");
                let selected_text = selected_chart_id
                    .as_ref()
                    .and_then(|id| charts.iter().find(|chart| &chart.id == id))
                    .map(|chart| format::chart_display_name(&chart.name, &chart.id))
                    .unwrap_or_else(|| {
                        if charts.is_empty() {
                            "No charts yet".to_string()
                        } else {
                            "Select a chart".to_string()
                        }
                    });
                egui::ComboBox::from_id_salt("progress_chart_combo")
                    .selected_text(selected_text)
                    .width(280.0)
                    .show_ui(ui, |ui| {
                        let options: Vec<(String, String)> = charts
                            .iter()
                            .map(|chart| {
                                (
                                    chart.id.clone(),
                                    format::chart_display_name(&chart.name, &chart.id),
                                )
                            })
                            .collect();
                        for (id, name) in options {
                            ui.selectable_value(&mut app.progress.selected_chart, Some(id), name);
                        }
                    });
                if let Some((chart, progress)) = &selected_progress {
                    if progress.sessions > 0 {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if theme::secondary_button(ui, "Drill this chart").clicked() {
                                app.set_chart_for_drill(&chart.id, &chart.name);
                            }
                        });
                    }
                }
            });
            ui.add_space(10.0);
            theme::divider(ui);
            ui.add_space(10.0);
            match &selected_progress {
                None => {
                    theme::secondary(
                        ui,
                        if charts.is_empty() {
                            "Your library is empty. Import a chart in Library to track progress for it here."
                        } else {
                            "Choose a chart above to see its best accuracy, clean BPM and weak bars."
                        },
                    );
                    ui.add_space(8.0);
                    if theme::secondary_button(ui, "Import a chart").clicked() {
                        app.set_screen(Screen::Library);
                    }
                }
                Some((chart, progress)) if progress.sessions == 0 => {
                    theme::secondary(
                        ui,
                        &format!(
                            "'{}' has no drill sessions yet. Run a drill to start tracking clean bars and weak spots.",
                            chart.name
                        ),
                    );
                    ui.add_space(10.0);
                    if theme::secondary_button(ui, "Drill this chart").clicked() {
                        app.set_chart_for_drill(&chart.id, &chart.name);
                    }
                }
                Some((_chart, progress)) => {
                    ui.columns(4, |cols| {
                        theme::stat_card(
                            &mut cols[0],
                            "Sessions",
                            &progress.sessions.to_string(),
                            Some("drill runs on this chart"),
                            theme::TEXT,
                        );
                        theme::stat_card(
                            &mut cols[1],
                            "Best accuracy",
                            &format::fmt_pct_opt(progress.best_accuracy),
                            Some("best mean accuracy"),
                            theme::GREEN,
                        );
                        theme::stat_card(
                            &mut cols[2],
                            "Best clean BPM",
                            &format::fmt_bpm_opt(progress.best_clean_bpm),
                            Some("bars at 90% or better"),
                            theme::AMBER,
                        );
                        theme::stat_card(
                            &mut cols[3],
                            "Clean-bar streak",
                            &progress.clean_streak.to_string(),
                            Some("consecutive clean bars"),
                            theme::TEAL,
                        );
                    });
                    ui.add_space(10.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(20.0, 6.0);
                        theme::field_label(ui, "Weak bars (avg < 90%)");
                        if progress.weak_bars.is_empty() {
                            ui.label(
                                RichText::new("None — every bar averages 90%+")
                                    .size(theme::FONT_BODY)
                                    .strong()
                                    .color(theme::GREEN),
                            );
                        } else {
                            let text = progress
                                .weak_bars
                                .iter()
                                .map(|(bar, avg)| format!("Bar {} ({:.0}%)", bar + 1, avg))
                                .collect::<Vec<_>>()
                                .join(" · ");
                            ui.label(
                                RichText::new(text)
                                    .size(theme::FONT_BODY)
                                    .strong()
                                    .color(theme::YELLOW),
                            );
                        }
                        if let Some(last) = &progress.last_practiced {
                            theme::field_label(ui, "Last practiced");
                            ui.label(
                                RichText::new(format::fmt_timestamp(last))
                                    .size(theme::FONT_BODY)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        }
                    });
                    ui.add_space(10.0);
                    theme::card_frame()
                        .fill(theme::TEAL_SOFT)
                        .stroke(egui::Stroke::new(1.0, theme::TEAL))
                        .inner_margin(egui::Margin::symmetric(14, 10))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            theme::field_label(ui, "Next suggestion");
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(progress.next_suggestion.clone())
                                    .size(theme::FONT_BODY)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                        });
                }
            }
        });

        ui.add_space(20.0);

        // Recent sessions table.
        theme::section_title(ui, "Recent sessions", Some("Newest first, up to 20 sessions."));
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            let available = ui.available_width();
            let note_width = (available - 120.0 - 78.0 - 240.0 - 56.0 - 150.0 - 76.0 - 72.0).max(140.0);
            let widths = [120.0, 78.0, 240.0, -56.0, -150.0, -76.0, note_width];
            theme::table_header(
                ui,
                &widths,
                &["Date", "Mode", "Chart / Pattern", "Hits", "Accuracy / Jitter", "Peak BPM", "Note / Next"],
            );
            if recent_rows.is_empty() {
                theme::secondary(ui, "No sessions recorded yet.");
            }
            let mut open_audio: Option<String> = None;
            let mut scan_session: Option<String> = None;
            for row in &recent_rows {
                let cells = [
                    theme::Cell::colored(row.date.clone(), theme::TEXT_SECONDARY),
                    theme::Cell::new(row.mode.clone()),
                    theme::Cell::new(row.label.clone()),
                    theme::Cell::right(row.hits.clone()),
                    theme::Cell::right_colored(row.accuracy_jitter.clone(), row.accuracy_color),
                    theme::Cell::right_colored(row.peak_bpm.clone(), theme::AMBER),
                    theme::Cell::colored(row.note.clone(), theme::TEXT_SECONDARY),
                ];
                theme::table_row(ui, &widths, &cells);
                ui.horizontal(|ui| {
                    ui.add_space(12.0);
                    if let Some(audio_path) = &row.audio_path {
                        theme::badge(ui, "WAV", theme::TEAL);
                        if theme::subtle_button(ui, "Play in Play-Along").clicked() {
                            open_audio = Some(audio_path.clone());
                        }
                    }
                    if theme::subtle_button(ui, "Scan takes / match song").clicked() {
                        scan_session = Some(row.session_id.clone());
                    }
                });
            }
            if let Some(audio_error) = app.progress.audio_error.clone() {
                theme::flash(ui, false, &audio_error);
                ui.add_space(6.0);
            }
            if let Some(audio_path) = open_audio {
                let _ = app.open_session_audio_in_play_along(&audio_path);
            }
            if let Some(sid) = scan_session {
                let _ = app.analyze_and_match_session_takes(&sid);
            }
        });

        ui.add_space(20.0);
        song_library_and_report_section(app, ui);
    });
}

fn song_library_and_report_section(app: &mut DrumBenchApp, ui: &mut Ui) {
    theme::section_title(
        ui,
        "Songs & per-song report",
        Some("Offline audio fingerprinting with MIDI-hit masking. Tag a take once to auto-match future sessions."),
    );
    ui.add_space(10.0);

    if let Some(flash) = app.progress.song_flash.clone() {
        theme::flash(ui, flash.ok, &flash.text);
        ui.add_space(8.0);
    }

    let songs: Vec<SongRecord> = app.store.list_songs().unwrap_or_default();
    if app.progress.selected_song_id.is_none() {
        app.progress.selected_song_id = songs.first().map(|s| s.song_id.clone());
    }

    // Inspected session take-tagger (shown after clicking Scan takes).
    if let Some(inspected_sid) = app.progress.inspected_session_id.clone() {
        let takes = app
            .store
            .list_session_takes(&inspected_sid)
            .unwrap_or_default();
        if !takes.is_empty() {
            let song_names: BTreeMap<String, String> = songs
                .iter()
                .map(|s| (s.song_id.clone(), s.title.clone()))
                .collect();
            theme::card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(theme::section_text("Detected takes"));
                    theme::caption(
                        ui,
                        &format!("Session {}", format::shorten_path(&inspected_sid, 18)),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::subtle_button(ui, "Close").clicked() {
                            app.progress.inspected_session_id = None;
                        }
                    });
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    theme::field_label(ui, "Tag as");
                    ui.add(
                        egui::TextEdit::singleline(&mut app.progress.song_title_draft)
                            .desired_width(200.0)
                            .hint_text("Song title"),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut app.progress.song_artist_draft)
                            .desired_width(150.0)
                            .hint_text("Artist (optional)"),
                    );
                });
                ui.add_space(8.0);
                let mut tag_action: Option<i32> = None;
                let mut identify_action: Option<i32> = None;
                let acoustid_ready = !app.settings.acoustid_api_key.trim().is_empty();
                for take in &takes {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        theme::badge(
                            ui,
                            &format!("#{}", take.take_index + 1),
                            theme::TEXT_SECONDARY,
                        );
                        theme::caption(
                            ui,
                            &format!(
                                "{} · {} hits · BPM {}",
                                format::fmt_duration(take.active_duration_s),
                                take.hit_count,
                                format::fmt_bpm_opt(take.estimated_bpm)
                            ),
                        );
                        if let Some(sid) = &take.song_id {
                            let label = song_names
                                .get(sid)
                                .cloned()
                                .unwrap_or_else(|| sid.clone());
                            let conf = take
                                .match_confidence
                                .map(|c| format!(" ({:.0}%)", c * 100.0))
                                .unwrap_or_default();
                            theme::badge(ui, &format!("{label}{conf}"), theme::GREEN);
                        } else {
                            theme::badge(ui, "Unknown", theme::AMBER);
                        }
                        if theme::subtle_button(ui, "Save song").clicked() {
                            tag_action = Some(take.take_index);
                        }
                        if acoustid_ready && theme::subtle_button(ui, "Auto-identify").clicked() {
                            identify_action = Some(take.take_index);
                        }
                    });
                }
                if let Some(take_idx) = tag_action {
                    let title = app.progress.song_title_draft.clone();
                    let artist = app.progress.song_artist_draft.clone();
                    let _ = app.tag_take_as_song(&inspected_sid, take_idx, &title, &artist);
                }
                if let Some(take_idx) = identify_action {
                    let _ = app.identify_take_with_acoustid(&inspected_sid, take_idx);
                }
            });
            ui.add_space(12.0);
        }
    }

    // Song selector + clean reference import card.
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            theme::field_label(ui, "Song");
            let selected_label = app
                .progress
                .selected_song_id
                .as_ref()
                .and_then(|id| songs.iter().find(|s| &s.song_id == id))
                .map(|s| s.title.clone())
                .unwrap_or_else(|| "No songs yet".to_string());
            egui::ComboBox::from_id_salt("progress_song_picker")
                .selected_text(selected_label)
                .width(240.0)
                .show_ui(ui, |ui| {
                    for song in &songs {
                        ui.selectable_value(
                            &mut app.progress.selected_song_id,
                            Some(song.song_id.clone()),
                            &song.title,
                        );
                    }
                });
            if let Some(selected_id) = app.progress.selected_song_id.clone() {
                if theme::subtle_button(ui, "Delete song").clicked() {
                    let _ = app.delete_song(&selected_id);
                }
            }
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            theme::field_label(ui, "Import track");
            ui.add(
                egui::TextEdit::singleline(&mut app.progress.song_import_path)
                    .desired_width(240.0)
                    .hint_text("Path to clean backing track (WAV/MP3/FLAC)"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut app.progress.import_title_draft)
                    .desired_width(130.0)
                    .hint_text("Title (optional)"),
            );
            ui.add(
                egui::TextEdit::singleline(&mut app.progress.import_artist_draft)
                    .desired_width(120.0)
                    .hint_text("Artist (optional)"),
            );
            if theme::secondary_button(ui, "Add to library").clicked() {
                let path = app.progress.song_import_path.clone();
                let title = app.progress.import_title_draft.clone();
                let artist = app.progress.import_artist_draft.clone();
                let _ = app.import_song_reference(&path, &title, &artist);
            }
        });
    });

    if let Some(song_id) = app.progress.selected_song_id.clone() {
        if let Ok(report) = app.build_song_performance_report(&song_id) {
            ui.add_space(12.0);
            song_report_card(ui, &report);
        }
    }
}

fn song_report_card(ui: &mut Ui, report: &SongPerformanceReport) {
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::section_text(&report.title));
            if !report.artist.trim().is_empty() {
                theme::caption(ui, &report.artist);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (trend_label, trend_color) = match report.bpm_trend {
                    SongBpmTrend::Faster => ("Tempo trending up", theme::GREEN),
                    SongBpmTrend::Steady => ("Tempo steady", theme::TEAL),
                    SongBpmTrend::Slower => ("Tempo slower", theme::YELLOW),
                    SongBpmTrend::Insufficient => ("Need 2+ takes", theme::TEXT_MUTED),
                };
                theme::badge(ui, trend_label, trend_color);
            });
        });
        ui.add_space(10.0);
        ui.columns(4, |cols| {
            theme::stat_card(
                &mut cols[0],
                "Takes",
                &format!("{} ({} sess)", report.take_count, report.session_count),
                Some(&format::fmt_duration(report.total_active_s)),
                theme::TEXT,
            );
            theme::stat_card(
                &mut cols[1],
                "Best / Latest BPM",
                &format::fmt_bpm_opt(report.best_bpm),
                Some(&format!("Latest {}", format::fmt_bpm_opt(report.latest_bpm))),
                theme::AMBER,
            );
            theme::stat_card(
                &mut cols[2],
                "Avg Jitter",
                &format::fmt_ms_opt(report.avg_jitter_ms),
                Some(&format!("{} hits", report.total_hits)),
                theme::TEAL,
            );
            theme::stat_card(
                &mut cols[3],
                "Ghost Ratio",
                &report
                    .avg_ghost_ratio
                    .map(|g| format!("{:.0}%", g * 100.0))
                    .unwrap_or_else(|| "-".to_string()),
                Some("Across linked takes"),
                theme::GREEN,
            );
        });
        ui.add_space(10.0);
        theme::secondary(ui, &report.next_step);
        if !report.timeline.is_empty() {
            ui.add_space(10.0);
            theme::caption(ui, "Aligned song timeline (by fingerprint offset):");
            ui.add_space(4.0);
            for bucket in report.timeline.iter().take(12) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    let s0 = bucket.start_s.max(0.0).round() as u32;
                    let s1 = bucket.end_s.max(0.0).round() as u32;
                    theme::caption(
                        ui,
                        &format!(
                            "{}:{:02}–{}:{:02}",
                            s0 / 60,
                            s0 % 60,
                            s1 / 60,
                            s1 % 60,
                        ),
                    );
                    theme::caption(
                        ui,
                        &format!(
                            "{} takes · {} hits · BPM {} · jitter {}",
                            bucket.take_count,
                            bucket.hit_count,
                            format::fmt_bpm_opt(bucket.avg_bpm),
                            format::fmt_ms_opt(bucket.avg_jitter_ms),
                        ),
                    );
                });
            }
        }
    });
}

fn practice_insights_card(ui: &mut Ui, insights: &PracticeInsights, scope_label: &str) {
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::section_text("Practice insights"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::badge(ui, scope_label, theme::TEAL);
            });
        });
        ui.add_space(2.0);
        theme::secondary(
            ui,
            "Timing bias, jitter consistency and late-session drift from scored drill bars.",
        );
        ui.add_space(12.0);

        let bias = &insights.timing_bias;
        let bias_color = match bias.classification {
            BiasClassification::Centered => theme::GREEN,
            BiasClassification::Rushing | BiasClassification::Dragging => theme::YELLOW,
            BiasClassification::Insufficient => theme::TEXT_SECONDARY,
        };
        let bias_detail = match bias.mean_offset_ms {
            Some(mean) => format!(
                "{} · {:.0}% early · {:.0}% late · {:.0}% centered",
                format::fmt_signed_ms(mean),
                bias.early_pct,
                bias.late_pct,
                bias.centered_pct
            ),
            None => "No scored drill bars yet".to_string(),
        };

        let consistency = &insights.consistency;
        let trend_color = match consistency.trend {
            JitterTrend::Improved | JitterTrend::Stable => theme::GREEN,
            JitterTrend::Worse => theme::YELLOW,
            JitterTrend::Insufficient => theme::TEXT_SECONDARY,
        };
        let consistency_detail = match (consistency.mean_jitter_ms, consistency.median_jitter_ms) {
            (Some(mean), Some(median)) => {
                let base = format!("{:.1} ms mean · {:.1} ms median", mean, median);
                match consistency.delta_ms {
                    Some(delta) => format!("{base} · recent {:+.1} ms", delta),
                    None => base,
                }
            }
            _ => "No jitter samples yet".to_string(),
        };

        let drift = &insights.late_session_drift;
        let (drift_value, drift_detail, drift_color) = if drift.confidence == InsightConfidence::None {
            (
                "Insufficient data",
                format!(
                    "Latest session needs at least 4 ordered bars (has {}).",
                    drift.bar_count
                ),
                theme::TEXT_SECONDARY,
            )
        } else if drift.fatigue_like {
            (
                "Fatigue drift",
                drift.reasons.join("; "),
                theme::YELLOW,
            )
        } else {
            let mut parts = Vec::new();
            if let (Some(first), Some(second)) =
                (drift.first_half_mean_offset_ms, drift.second_half_mean_offset_ms)
            {
                parts.push(format!(
                    "offset {} → {}",
                    format::fmt_signed_ms(first),
                    format::fmt_signed_ms(second)
                ));
            }
            if let (Some(first), Some(second)) = (drift.first_half_jitter_ms, drift.second_half_jitter_ms) {
                parts.push(format!("jitter {:.1} → {:.1} ms", first, second));
            }
            if let (Some(first), Some(second)) =
                (drift.first_half_accuracy_pct, drift.second_half_accuracy_pct)
            {
                parts.push(format!("accuracy {:.0}% → {:.0}%", first, second));
            }
            (
                "Stable",
                if parts.is_empty() {
                    "No drift detected".to_string()
                } else {
                    parts.join(" · ")
                },
                theme::GREEN,
            )
        };

        ui.columns(3, |cols| {
            insight_stat(
                &mut cols[0],
                "Timing bias",
                bias.classification.label(),
                &bias_detail,
                bias_color,
            );
            insight_stat(
                &mut cols[1],
                "Consistency trend",
                consistency.trend.label(),
                &consistency_detail,
                trend_color,
            );
            insight_stat(
                &mut cols[2],
                "Late-session drift",
                drift_value,
                &drift_detail,
                drift_color,
            );
        });

        ui.add_space(12.0);
        theme::divider(ui);
        ui.add_space(10.0);

        ui.horizontal(|ui| {
            theme::field_label(ui, "Last 7 days");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let summary = format!(
                    "{}/7 active days · {} sessions · {} · {} hits",
                    insights.daily.active_days,
                    insights.daily.total_sessions,
                    format::fmt_duration(insights.daily.total_duration_seconds),
                    insights.daily.total_hits
                );
                ui.label(
                    RichText::new(summary)
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT_SECONDARY),
                );
            });
        });
        ui.add_space(6.0);
        practice_days_chart(ui, &insights.daily);

        ui.add_space(12.0);
        theme::field_label(ui, "Recommendations");
        ui.add_space(4.0);
        if insights.recommendations.is_empty() {
            theme::secondary(
                ui,
                "Run a scored drill session to unlock evidence-based recommendations.",
            );
        } else {
            for rec in &insights.recommendations {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        RichText::new("•")
                            .size(theme::FONT_BODY)
                            .strong()
                            .color(theme::TEAL),
                    );
                    ui.vertical(|ui| {
                        ui.add_space(0.0);
                        ui.label(
                            RichText::new(&rec.title)
                                .size(theme::FONT_BODY)
                                .strong()
                                .color(theme::TEXT),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(&rec.detail)
                                    .size(theme::FONT_CAPTION)
                                    .color(theme::TEXT_SECONDARY),
                            )
                            .wrap(),
                        );
                    });
                });
                ui.add_space(4.0);
            }
        }
    });
}

fn insight_stat(
    ui: &mut Ui,
    label: &str,
    value: &str,
    detail: &str,
    color: eframe::egui::Color32,
) {
    ui.vertical(|ui| {
        theme::field_label(ui, label);
        ui.label(
            RichText::new(value)
                .size(theme::FONT_EMPHASIS)
                .strong()
                .color(color),
        );
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(
                RichText::new(detail)
                    .size(theme::FONT_CAPTION)
                    .color(theme::TEXT_SECONDARY),
            )
            .wrap(),
        );
    });
}

/// Simple 7-day practice bar chart drawn directly with the egui painter.
fn practice_days_chart(ui: &mut Ui, daily: &DailyPractice) {
    let height = 86.0;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), height),
        egui::Sense::hover(),
    );
    let painter = ui.painter();
    painter.rect_filled(rect, egui::CornerRadius::same(8), theme::BG);
    if daily.days.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No dated sessions yet",
            egui::FontId::proportional(theme::FONT_CAPTION),
            theme::TEXT_MUTED,
        );
        return;
    }

    let max_duration = daily
        .days
        .iter()
        .map(|day| day.duration_seconds)
        .fold(0.0_f64, f64::max);
    let max_sessions = daily
        .days
        .iter()
        .map(|day| day.session_count)
        .max()
        .unwrap_or(0);
    let left = rect.left() + 10.0;
    let right = rect.right() - 10.0;
    let top = rect.top() + 14.0;
    let baseline = rect.bottom() - 18.0;
    let max_bar_height = (baseline - top).max(8.0);
    let slot_width = ((right - left) / daily.days.len() as f32).max(1.0);
    let last_index = daily.days.len().saturating_sub(1);

    for (index, day) in daily.days.iter().enumerate() {
        let center_x = left + slot_width * (index as f32 + 0.5);
        let bar_width = (slot_width * 0.52).clamp(10.0, 34.0);
        let fraction = if max_duration > 0.0 {
            (day.duration_seconds / max_duration) as f32
        } else if max_sessions > 0 {
            day.session_count as f32 / max_sessions as f32
        } else {
            0.0
        };
        let bar_height = if day.active {
            (max_bar_height * fraction.max(0.12)).max(4.0)
        } else {
            2.0
        };
        let bar_rect = egui::Rect::from_min_max(
            egui::pos2(center_x - bar_width / 2.0, baseline - bar_height),
            egui::pos2(center_x + bar_width / 2.0, baseline),
        );
        let color = if day.active {
            if index == last_index {
                theme::AMBER
            } else {
                theme::TEAL
            }
        } else {
            theme::BORDER
        };
        painter.rect_filled(
            bar_rect,
            egui::CornerRadius::same((bar_width / 4.0).round().max(1.0) as u8),
            color,
        );
        if day.active {
            painter.text(
                egui::pos2(center_x, bar_rect.top() - 7.0),
                egui::Align2::CENTER_CENTER,
                day.session_count.to_string(),
                egui::FontId::proportional(10.0),
                theme::TEXT_SECONDARY,
            );
        }
        let label = day.date.get(5..).unwrap_or(day.date.as_str());
        painter.text(
            egui::pos2(center_x, baseline + 10.0),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(11.0),
            if day.active {
                theme::TEXT_SECONDARY
            } else {
                theme::TEXT_MUTED
            },
        );
    }
}

fn record_stat(ui: &mut Ui, label: &str, value: &str, color: eframe::egui::Color32) {
    ui.vertical(|ui| {
        theme::field_label(ui, label);
        ui.label(
            RichText::new(value.to_string())
                .size(theme::FONT_BODY)
                .strong()
                .color(color),
        );
    });
}
