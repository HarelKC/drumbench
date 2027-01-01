//! Monitor: live free-play telemetry with a built-in mock drummer or MIDI.

use crate::app::{DrumBenchApp, Flash};
use crate::format;
use crate::theme;
use crate::views;
use drum_bench_core::analysis::dynamics::{compute_dynamic_metrics, compute_pad_stats};
use drum_bench_core::analysis::timing::estimate_bpm;
use drum_bench_core::models::{DynamicMetrics, HitEvent, PadStats};
use eframe::egui::{self, Align, Layout, RichText, Ui};

/// Draw the Monitor screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let live = app.is_live();
    let mock_mode = app.settings.mock_mode;
    let demo_running = app.monitor.demo_running;

    views::page(ui, |ui| {
        views::header_row(
            ui,
            "Monitor",
            "Live free-play telemetry. Live free play auto-saves every 15s, after 5s idle, and on exit; demo sessions require manual Save summary.",
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if live {
                    if theme::primary_button(ui, "Save summary").clicked() {
                        let _ = app.save_monitor_summary();
                    }
                } else if demo_running {
                    if theme::primary_button(ui, "Save summary").clicked() {
                        let _ = app.save_monitor_summary();
                    }
                    if theme::secondary_button(ui, "Stop demo").clicked() {
                        app.stop_monitor_demo();
                    }
                } else {
                    if theme::primary_button(ui, "Start demo").clicked() {
                        let now = app.now_ns();
                        let _ = app.start_monitor_demo(now);
                    }
                    if theme::secondary_button(ui, "Save summary").clicked() {
                        let _ = app.save_monitor_summary();
                    }
                }
                if theme::subtle_button(ui, "Reset").clicked() {
                    let now = app.now_ns();
                    app.reset_monitor(now);
                }
            },
        );

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            autosave_status(app, ui, now_ns);
            audio_capture_strip(app, ui);
        });
        ui.add_space(8.0);
        theme::secondary(
            ui,
            "Long pauses (>5s) and sustained tempo or song switches are segmented as separate takes and excluded from active timing, error and fatigue analysis.",
        );

        ui.add_space(16.0);

        // Input / MIDI connection card.
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                theme::field_label(ui, "Input");
                if live {
                    theme::badge(ui, "● Live MIDI", theme::GREEN);
                    let port = app.midi.selected_input.clone().unwrap_or_default();
                    ui.label(
                        RichText::new(port)
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT_SECONDARY),
                    );
                } else {
                    theme::badge(ui, "○ No MIDI", theme::TEXT_MUTED);
                    let hint = if mock_mode {
                        "No kit connected · plug in MIDI or start the demo drummer"
                    } else {
                        "No kit connected · plug in MIDI and press Refresh"
                    };
                    ui.label(
                        RichText::new(hint)
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT_SECONDARY),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if live {
                        if theme::secondary_button(ui, "Disconnect").clicked() {
                            app.disconnect_midi();
                        }
                    } else if theme::secondary_button(ui, "Connect").clicked() {
                        let _ = app.connect_midi(None);
                    }
                    let port_label = app
                        .midi
                        .selected_input
                        .clone()
                        .unwrap_or_else(|| "No MIDI ports".to_string());
                    egui::ComboBox::from_id_salt("monitor_midi_port")
                        .selected_text(port_label)
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            if app.midi.input_ports.is_empty() {
                                ui.label(
                                    RichText::new("No input ports found")
                                        .size(theme::FONT_BODY)
                                        .color(theme::TEXT_MUTED),
                                );
                            }
                            let ports = app.midi.input_ports.clone();
                            for port in ports {
                                ui.selectable_value(
                                    &mut app.midi.selected_input,
                                    Some(port.clone()),
                                    port,
                                );
                            }
                        });
                    if theme::subtle_button(ui, "Refresh").clicked() {
                        app.refresh_midi_ports();
                    }
                    theme::field_label(ui, "MIDI in");
                });
            });
            if let Some(error) = &app.midi.error {
                ui.add_space(8.0);
                theme::flash(ui, false, error);
            }
            if let Some(Flash { ok, text }) = &app.midi.flash {
                ui.add_space(8.0);
                theme::flash(ui, *ok, text);
            }
            if !live && !mock_mode {
                ui.add_space(8.0);
                theme::secondary(
                    ui,
                    "No MIDI input connected and the demo drummer is off. Connect a kit or enable the demo drummer in Settings.",
                );
                if theme::secondary_button(ui, "Start demo drummer").clicked() {
                    app.settings.mock_mode = true;
                    let now = app.now_ns();
                    let _ = app.start_monitor_demo(now);
                }
            }
        });

        if let Some(Flash { ok, text }) = app.monitor.flash.clone() {
            ui.add_space(10.0);
            theme::flash(ui, ok, &text);
        }

        ui.add_space(16.0);

        let hits: Vec<HitEvent> = app.monitor.hits.iter().cloned().collect();
        if hits.is_empty() {
            empty_state(app, ui, live, mock_mode);
            return;
        }

        let pad_stats_map = compute_pad_stats(&hits, 8).unwrap_or_default();
        let metrics: DynamicMetrics = compute_dynamic_metrics(&hits, None, None, None);
        let bpm = estimate_bpm(&hits, 60.0, 200.0).ok().flatten();
        let active_pads = pad_stats_map.len();

        // KPI row.
        let ghost_percent = metrics.ghost_ratio * 100.0;
        ui.columns(4, |cols| {
            let detail = format!("{} snare strokes", metrics.snare_hits);
            theme::stat_card(
                &mut cols[0],
                "Hits",
                &hits.len().to_string(),
                Some(&detail),
                theme::TEXT,
            );
            let bpm_detail = if bpm.is_some() {
                "Estimated from pulse"
            } else {
                "Need a few more hits"
            };
            theme::stat_card(
                &mut cols[1],
                "Est. BPM",
                &fmt_bpm_display(bpm),
                Some(bpm_detail),
                theme::AMBER,
            );
            theme::stat_card(
                &mut cols[2],
                "Active pads",
                &active_pads.to_string(),
                Some(&format!("of {} mapped zones", app.profile.notes.len().max(active_pads))),
                theme::TEAL,
            );
            let ghost_detail = format!("{} ghost / {} soft", metrics.ghost_hits, metrics.soft_hits);
            theme::stat_card(
                &mut cols[3],
                "Ghost ratio",
                &format!("{ghost_percent:.0}%"),
                Some(&ghost_detail),
                theme::TEAL,
            );
        });

        ui.add_space(20.0);

        // Pad heatmap cards.
        theme::section_title(ui, "Pad heatmap", Some("Velocity centre and range per pad."));
        ui.add_space(10.0);
        let mut pads: Vec<PadStats> = pad_stats_map.into_values().collect();
        pads.sort_by(|a, b| b.hit_count.cmp(&a.hit_count).then(a.pad.cmp(&b.pad)));
        for chunk in pads.chunks(3) {
            ui.columns(3, |cols| {
                for (index, pad) in chunk.iter().enumerate() {
                    pad_card(&mut cols[index], pad);
                }
            });
            ui.add_space(4.0);
        }

        ui.add_space(16.0);

        // Dynamics card.
        theme::card(ui, |ui| {
            theme::section_title(ui, "Dynamics", Some("Snare velocity bands and stroke consistency."));
            ui.add_space(10.0);
            ui.columns(4, |cols| {
                dynamic_band(&mut cols[0], "Ghost", metrics.ghost_hits, theme::TEXT_MUTED, &format!("< {}", metrics.ghost_threshold));
                dynamic_band(&mut cols[1], "Soft", metrics.soft_hits, theme::TEAL, &format!("{}–{}", metrics.ghost_threshold, metrics.backbeat_min));
                dynamic_band(&mut cols[2], "Backbeat", metrics.backbeat_hits, theme::AMBER, &format!("{}–{}", metrics.backbeat_min, metrics.backbeat_max));
                dynamic_band(&mut cols[3], "Accent", metrics.accent_hits, theme::GREEN, &format!("> {}", metrics.backbeat_max));
            });
            ui.add_space(10.0);
            theme::divider(ui);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 24.0;
                inline_stat(ui, "Dynamic spread", &format!("{:.0} vel", metrics.dynamic_spread));
                inline_stat(
                    ui,
                    "Stroke symmetry",
                    &metrics
                        .stroke_symmetry
                        .map(|value| format!("{value:.2}"))
                        .unwrap_or_else(|| "-".to_string()),
                );
                inline_stat(
                    ui,
                    "Alternating runs",
                    &format!("{} ({} strokes)", metrics.alternating_runs, metrics.alternating_strokes),
                );
            });
        });

        ui.add_space(20.0);

        // Recent hits feed.
        theme::section_title(ui, "Recent hits", Some("Last 12 strokes, newest first."));
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                theme::fixed_label(ui, 66.0, RichText::new("AGO").size(11.0).color(theme::TEXT_MUTED), false);
                theme::fixed_label(ui, 150.0, RichText::new("PAD").size(11.0).color(theme::TEXT_MUTED), false);
                ui.add_space(140.0);
                theme::fixed_label(ui, 46.0, RichText::new("VEL").size(11.0).color(theme::TEXT_MUTED), true);
                theme::fixed_label(ui, 120.0, RichText::new("DELTA").size(11.0).color(theme::TEXT_MUTED), true);
            });
            theme::divider(ui);
            let total = hits.len();
            let latest_ts = hits.last().map(|hit| hit.timestamp_ns).unwrap_or(0);
            let first_index = total.saturating_sub(12);
            let mut items: Vec<(usize, &HitEvent, Option<f64>)> = Vec::new();
            for index in (first_index..total).rev() {
                let previous = if index > 0 {
                    Some((hits[index].timestamp_ns - hits[index - 1].timestamp_ns) as f64 / 1_000_000.0)
                } else {
                    None
                };
                items.push((index, &hits[index], previous));
            }
            for (index, hit, interval_ms) in items {
                let ago = (latest_ts - hit.timestamp_ns).max(0) as f64 / 1_000_000_000.0;
                let ago_text = if ago < 1.2 {
                    format!("{:.1}s", ago)
                } else {
                    format!("{:.0}s", ago)
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    theme::fixed_label(
                        ui,
                        66.0,
                        RichText::new(ago_text).size(13.0).color(theme::TEXT_MUTED).monospace(),
                        false,
                    );
                    let pad_text = format::pad_label(&hit.group, &hit.pad);
                    theme::fixed_label(
                        ui,
                        150.0,
                        RichText::new(pad_text).size(theme::FONT_BODY).color(theme::TEXT),
                        false,
                    );
                    ui.allocate_ui_with_layout(
                        egui::Vec2::new(140.0, 22.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            let fraction = hit.velocity as f32 / 127.0;
                            let color = if hit.velocity < 50 {
                                theme::TEXT_MUTED
                            } else if hit.velocity < 70 {
                                theme::TEAL
                            } else {
                                theme::AMBER
                            };
                            theme::mini_bar(ui, 120.0, fraction, color, 6.0);
                        },
                    );
                    theme::fixed_label(
                        ui,
                        46.0,
                        RichText::new(hit.velocity.to_string())
                            .size(13.0)
                            .color(theme::TEXT_SECONDARY)
                            .monospace(),
                        true,
                    );
                    let (delta_text, delta_color) = match interval_ms {
                        Some(ms) => {
                            let color = if ms <= 200.0 {
                                theme::GREEN
                            } else if ms <= 500.0 {
                                theme::YELLOW
                            } else {
                                theme::RED
                            };
                            (format!("Δ {ms:.0} ms"), color)
                        }
                        None => ("Δ -".to_string(), theme::TEXT_MUTED),
                    };
                    theme::fixed_label(
                        ui,
                        120.0,
                        RichText::new(delta_text).size(13.0).color(delta_color).monospace(),
                        true,
                    );
                });
                if index + 1 < total {
                    // Keep rows visually light: a single hairline between rows.
                    let (rect, _) = ui.allocate_exact_size(
                        egui::Vec2::new(ui.available_width(), 1.0),
                        egui::Sense::hover(),
                    );
                    ui.painter().rect_filled(rect, egui::CornerRadius::ZERO, theme::BORDER);
                }
            }
        });
    });
}

fn autosave_status(app: &DrumBenchApp, ui: &mut Ui, now_ns: i64) {
    let pending_events = app
        .monitor
        .events
        .len()
        .saturating_sub(app.monitor_persisted_events);
    let pending_hits = app
        .monitor
        .hits
        .len()
        .saturating_sub(app.monitor_persisted_hits);
    let has_pending = pending_events > 0 || pending_hits > 0;
    let (label, color, detail) = if let Some(error) = &app.monitor_last_save_error {
        (
            "Auto-save failed".to_string(),
            theme::RED,
            format!("Last auto-save failed: {error}"),
        )
    } else if app.monitor_session_is_demo && has_pending {
        (
            "Demo · manual save".to_string(),
            theme::TEXT_MUTED,
            "Demo sessions are not auto-saved. Use Save summary to keep them.".to_string(),
        )
    } else if let Some(last_saved) = app.monitor_last_saved_ns {
        let elapsed_s = now_ns.saturating_sub(last_saved) as f64 / 1_000_000_000.0;
        let elapsed_text = if elapsed_s < 2.0 {
            "just now".to_string()
        } else {
            format!("{}s ago", elapsed_s.floor() as i64)
        };
        if has_pending {
            let count_text = if pending_hits > 0 {
                format!("{pending_hits} new hits")
            } else {
                format!("{pending_events} new events")
            };
            (
                format!(
                    "{count_text} · saved {}s ago",
                    elapsed_s.floor() as i64
                ),
                theme::AMBER,
                "Live free play auto-saves every 15s, after 5s idle, and on exit.".to_string(),
            )
        } else {
            (
                format!("Saved {elapsed_text}"),
                theme::GREEN,
                "Live free play auto-saves every 15s, after 5s idle, and on exit.".to_string(),
            )
        }
    } else if has_pending {
        let label = if pending_hits > 0 {
            format!("Unsaved · {pending_hits} hits")
        } else {
            format!("Unsaved · {pending_events} events")
        };
        (
            label,
            theme::AMBER,
            "Live free play auto-saves every 15s, after 5s idle, and on exit.".to_string(),
        )
    } else {
        (
            "Auto-save ready".to_string(),
            theme::TEXT_MUTED,
            "Live free play auto-saves every 15s, after 5s idle, and on exit. Demo sessions require manual Save summary.".to_string(),
        )
    };
    let response = theme::badge(ui, &label, color);
    response.on_hover_text(detail);
}

fn audio_capture_strip(app: &mut DrumBenchApp, ui: &mut Ui) {
    if app.audio_capture.is_recording() {
        let device = app
            .audio_capture
            .device()
            .unwrap_or("USB audio")
            .to_string();
        let dur = format::fmt_duration(app.audio_capture.duration_s());
        let meter = app.audio_capture.meter();
        let label = format!("● REC {dur} · {device}");
        let badge = theme::badge(ui, &label, theme::RED);
        if let Some(path) = app.audio_capture.output_path() {
            badge.on_hover_text(format!(
                "Streaming PCM-16 WAV to {} (header flushed every {}s)",
                path.display(),
                drum_bench_audio::DEFAULT_FLUSH_INTERVAL.as_secs()
            ));
        }
        if let Some(err) = app.audio_capture.last_error() {
            let err_badge = theme::badge(ui, "Audio error", theme::RED);
            err_badge.on_hover_text(err);
        } else if app.audio_capture.dropped_chunks() > 0 {
            let dropped = app.audio_capture.dropped_chunks();
            let drop_badge = theme::badge(ui, &format!("{dropped} drops"), theme::AMBER);
            drop_badge.on_hover_text("Audio writer fell behind and dropped chunks.");
        }
        theme::mini_bar(
            ui,
            64.0,
            meter.peak.clamp(0.0, 1.0),
            if meter.peak > 0.92 {
                theme::RED
            } else if meter.peak > 0.55 {
                theme::AMBER
            } else {
                theme::GREEN
            },
            6.0,
        );
        if theme::subtle_button(ui, "Stop audio").clicked() {
            app.stop_audio_capture();
        }
    } else {
        if let Some(error) = app.audio_capture_error.clone() {
            let badge = theme::badge(ui, "Audio unavailable", theme::AMBER);
            badge.on_hover_text(error);
        } else if let Some(path) = app.audio_capture_path.as_ref() {
            let badge = theme::badge(ui, "Audio linked", theme::TEAL);
            badge.on_hover_text(format!("Linked WAV: {}", path.display()));
        }
        let button_label = if app.audio_capture_path.is_some() {
            "Record new audio"
        } else {
            "Record audio"
        };
        if theme::subtle_button(ui, button_label).clicked() {
            let _ = app.start_audio_capture(false);
        }
    }
}

fn fmt_bpm_display(bpm: Option<f64>) -> String {
    bpm.map(format::fmt_bpm).unwrap_or_else(|| "-".to_string())
}

fn empty_state(app: &mut DrumBenchApp, ui: &mut Ui, live: bool, mock_mode: bool) {
    theme::card(ui, |ui| {
        ui.add_space(8.0);
        ui.label(theme::section_text(if live {
            "Waiting for your first hit"
        } else {
            "The kit is ready when you are"
        }));
        ui.add_space(4.0);
        let message = if live {
            "Play a pad on your connected MIDI kit and hits will appear here in real time."
        } else if mock_mode {
            "No kit connected. Connect a MIDI input above, or start the demo drummer to see pad heat, velocity balance and recent hits fill in live."
        } else {
            "No MIDI input connected. Plug in your kit above, or enable the demo drummer to use the built-in drummer."
        };
        theme::secondary(ui, message);
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if live {
                theme::caption(ui, "Live MIDI input · waiting for hits");
            } else if theme::primary_button(ui, "Start demo drummer").clicked() {
                app.settings.mock_mode = true;
                let now = app.now_ns();
                let _ = app.start_monitor_demo(now);
            }
        });
        ui.add_space(8.0);
    });
}

fn pad_card(ui: &mut Ui, pad: &PadStats) {
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format::pad_label(&pad.group, &pad.pad))
                    .size(theme::FONT_EMPHASIS)
                    .strong()
                    .color(theme::TEXT),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::badge(ui, &format!("{} hits", pad.hit_count), theme::TEXT_SECONDARY);
            });
        });
        ui.add_space(8.0);
        theme::field_label(ui, &format!("Avg velocity {:.0}", pad.vel_avg));
        ui.add_space(2.0);
        theme::progress_bar(ui, pad.vel_avg as f32 / 127.0, theme::TEAL, 8.0);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            small_value(ui, "Min", &pad.vel_min.to_string());
            small_value(ui, "P10", &format!("{:.0}", pad.vel_p10));
            small_value(ui, "P90", &format!("{:.0}", pad.vel_p90));
            small_value(ui, "Max", &pad.vel_max.to_string());
        });
    });
}

fn small_value(ui: &mut Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label.to_uppercase()).size(10.0).color(theme::TEXT_MUTED));
        ui.label(
            RichText::new(value)
                .size(theme::FONT_BODY)
                .strong()
                .color(theme::TEXT_SECONDARY),
        );
    });
}

fn dynamic_band(ui: &mut Ui, label: &str, count: usize, color: Color32, range: &str) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label.to_uppercase()).size(11.0).color(theme::TEXT_MUTED));
        ui.label(
            RichText::new(count.to_string())
                .size(theme::FONT_HERO)
                .strong()
                .color(color),
        );
        ui.label(RichText::new(range).size(theme::FONT_CAPTION).color(theme::TEXT_MUTED));
    });
}

fn inline_stat(ui: &mut Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        theme::field_label(ui, label);
        ui.label(
            RichText::new(value)
                .size(theme::FONT_EMPHASIS)
                .color(theme::TEXT),
        );
    });
}

use eframe::egui::Color32;
