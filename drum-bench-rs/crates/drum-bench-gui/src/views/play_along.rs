//! Play-Along: import a backing track, slow it down without changing pitch,
//! loop a section and practice along.

use crate::app::{DrumBenchApp, Flash};
use crate::format;
use crate::theme;
use crate::views;
use drum_bench_audio::{MAX_SPEED, MIN_SPEED};
use eframe::egui::{self, Align, Layout, RichText, Ui};

/// Draw the Play-Along screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui) {
    // Drag-and-drop audio import onto this screen.
    let dropped: Vec<std::path::PathBuf> = ui.ctx().input(|input| {
        input
            .raw
            .dropped_files
            .iter()
            .map(|file| file.path().to_path_buf())
            .filter(|path| !path.as_os_str().is_empty())
            .collect()
    });
    for path in dropped {
        let path_text = path.to_string_lossy().to_string();
        let _ = app.load_play_along_file(&path_text);
    }

    let snapshot = app.play_along_snapshot();
    let track = app.play_along.track.clone();
    let loaded_name = app.play_along.loaded_name.clone();
    let loaded_path = app.play_along.loaded_path.clone();
    let output_status = app.play_along_output_status();
    let output_ready = app.play_along.output.has_device();
    let flash = app.play_along.flash.clone();

    views::page(ui, |ui| {
        views::header_row(
            ui,
            "Play-Along",
            "Import a song or backing track, slow it down while keeping pitch, and loop the bars you are learning.",
            |ui| {
                theme::badge(
                    ui,
                    &format!("{:.2}x", app.play_along.speed),
                    theme::AMBER,
                );
                if theme::subtle_button(ui, "Save defaults").clicked() {
                    let _ = app.save_play_along_settings();
                }
            },
        );

        if let Some(Flash { ok, text }) = flash {
            ui.add_space(12.0);
            theme::flash(ui, ok, &text);
        }
        ui.add_space(16.0);

        // --------------------------------------------------------------
        // Import + track metadata
        // --------------------------------------------------------------
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Backing track",
                Some("Decode WAV, FLAC, MP3 or OGG/Vorbis locally — or drop an audio file onto this window."),
            );
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(
                    egui::TextEdit::singleline(&mut app.play_along.path_input)
                        .hint_text("/path/to/song.wav")
                        .desired_width((ui.available_width() - 180.0).max(220.0)),
                );
                if theme::primary_button(ui, "Load").clicked() {
                    let path = app.play_along.path_input.clone();
                    let _ = app.load_play_along_file(&path);
                }
                if track.is_some() && theme::subtle_button(ui, "Clear path").clicked() {
                    app.play_along.path_input.clear();
                    app.sync_play_along_settings();
                }
            });
            ui.add_space(10.0);
            match &track {
                Some(info) => {
                    let channel_label = if info.channels == 1 {
                        "mono".to_string()
                    } else if info.channels == 2 {
                        "stereo".to_string()
                    } else {
                        format!("{} ch", info.channels)
                    };
                    let name = loaded_name.clone().unwrap_or_else(|| "audio".to_string());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        theme::badge(ui, "Loaded", theme::GREEN);
                        ui.label(theme::section_text(name));
                        ui.label(
                            RichText::new(format!(
                                "{} · {} · {} Hz · {} frames",
                                format::fmt_duration(info.duration_s),
                                channel_label,
                                info.sample_rate,
                                info.frames
                            ))
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT_SECONDARY),
                        );
                    });
                    if let Some(path) = &loaded_path {
                        ui.add_space(4.0);
                        theme::caption(ui, &format!("Source: {}", format::shorten_path(path, 96)));
                    }
                    ui.add_space(4.0);
                    theme::caption(
                        ui,
                        &format!(
                            "Original duration {:.2}s · stretched at {:.2}x = {:.2}s · pitch preserved with WSOLA.",
                            info.duration_s, snapshot.speed, snapshot.stretched_duration_s
                        ),
                    );
                }
                None => {
                    theme::secondary(
                        ui,
                        "No track loaded yet. Choose a WAV, FLAC, MP3 or OGG file and press Load.",
                    );
                }
            }
        });

        ui.add_space(16.0);

        // --------------------------------------------------------------
        // Transport + seek
        // --------------------------------------------------------------
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Transport",
                Some("Play, pause, stop or seek in original song seconds. Space toggles playback on this screen."),
            );
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let play_label = if snapshot.playing { "Pause" } else { "Play" };
                if theme::primary_button(ui, play_label).clicked() {
                    let _ = app.play_along_toggle();
                }
                if theme::secondary_button(ui, "Stop").clicked() {
                    app.play_along_stop();
                }
                let transport = if !snapshot.has_audio {
                    "No audio loaded"
                } else if snapshot.playing {
                    "Playing"
                } else if snapshot.finished {
                    "Finished"
                } else if snapshot.position_s > 0.0 {
                    "Paused"
                } else {
                    "Ready"
                };
                theme::badge(
                    ui,
                    transport,
                    if snapshot.playing {
                        theme::GREEN
                    } else {
                        theme::TEXT_MUTED
                    },
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{:.2} / {:.2} s",
                            snapshot.position_s, snapshot.duration_s
                        ))
                        .size(theme::FONT_BODY)
                        .color(theme::TEXT_SECONDARY)
                        .monospace(),
                    );
                });
            });
            ui.add_space(10.0);
            let duration = snapshot.duration_s.max(0.001);
            let mut seek_to = snapshot.position_s.clamp(0.0, duration);
            ui.add_enabled_ui(snapshot.has_audio, |ui| {
                let response = ui.add(
                    egui::Slider::new(&mut seek_to, 0.0..=duration)
                        .show_value(false)
                        .text("Seek"),
                );
                if response.changed() {
                    app.play_along_seek(seek_to);
                }
            });
            ui.add_space(6.0);
            theme::caption(
                ui,
                &format!(
                    "Position {} / {} · {}%",
                    format::fmt_clock(snapshot.position_s),
                    format::fmt_clock(snapshot.duration_s),
                    if snapshot.duration_s > 0.0 {
                        (snapshot.position_s / snapshot.duration_s * 100.0).clamp(0.0, 100.0)
                    } else {
                        0.0
                    }
                ),
            );
        });

        ui.add_space(16.0);

        // --------------------------------------------------------------
        // Speed + volume
        // --------------------------------------------------------------
        ui.columns(2, |cols| {
            let left = &mut cols[0];
            theme::card(left, |ui| {
                theme::section_title(
                    ui,
                    "Speed (pitch preserved)",
                    Some("Deterministic WSOLA time-stretch · range 0.50x–1.50x."),
                );
                ui.add_space(10.0);
                let mut speed = app.play_along.speed.clamp(MIN_SPEED, MAX_SPEED);
                let slider_response = ui.add(
                    egui::Slider::new(&mut speed, MIN_SPEED..=MAX_SPEED)
                        .fixed_decimals(2)
                        .text("Speed")
                        .suffix("x"),
                );
                if slider_response.changed() {
                    let _ = app.set_play_along_speed(speed);
                }
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let mut preset: Option<f64> = None;
                    for value in [0.5f64, 0.75, 1.0, 1.25, 1.5] {
                        let label = format!("{value:.2}x");
                        let selected = (app.play_along.speed - value).abs() < 0.005;
                        if theme::selected_button(ui, label, selected).clicked() {
                            preset = Some(value);
                        }
                    }
                    if let Some(value) = preset {
                        let _ = app.set_play_along_speed(value);
                    }
                    if theme::subtle_button(ui, "−0.05").clicked() {
                        let current = app.play_along.speed;
                        let _ = app.set_play_along_speed(current - 0.05);
                    }
                    if theme::subtle_button(ui, "+0.05").clicked() {
                        let current = app.play_along.speed;
                        let _ = app.set_play_along_speed(current + 0.05);
                    }
                });
                ui.add_space(6.0);
                theme::caption(
                    ui,
                    &format!(
                        "Current multiplier: {:.2}x · source {:.2}s → stretched {:.2}s",
                        app.play_along.speed, snapshot.duration_s, snapshot.stretched_duration_s
                    ),
                );
            });

            let right = &mut cols[1];
            theme::card(right, |ui| {
                theme::section_title(
                    ui,
                    "Volume",
                    Some("Applied to the rendered playback stream in real time."),
                );
                ui.add_space(10.0);
                let mut volume = app.play_along.volume.clamp(0.0, 1.0);
                let response = ui.add(
                    egui::Slider::new(&mut volume, 0.0..=1.0)
                        .fixed_decimals(2)
                        .text("Volume"),
                );
                if response.changed() {
                    app.set_play_along_volume(volume);
                }
                ui.add_space(6.0);
                theme::caption(ui, &format!("Gain: {:.0}%", app.play_along.volume * 100.0));
                ui.add_space(8.0);
                theme::divider(ui);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Output device")
                            .size(theme::FONT_BODY)
                            .strong()
                            .color(theme::TEXT),
                    );
                    theme::badge(
                        ui,
                        if output_ready { "Open" } else { "On play" },
                        if output_ready {
                            theme::GREEN
                        } else {
                            theme::TEXT_MUTED
                        },
                    );
                });
                ui.add_space(4.0);
                theme::secondary(ui, &output_status);
            });
        });

        ui.add_space(16.0);

        // --------------------------------------------------------------
        // Loop section
        // --------------------------------------------------------------
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Loop section",
                Some("Loop bounds are entered in original song seconds and mapped onto the stretched audio."),
            );
            ui.add_space(12.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let mut loop_enabled = app.play_along.loop_enabled;
                if ui
                    .checkbox(
                        &mut loop_enabled,
                        RichText::new("Loop enabled")
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT),
                    )
                    .changed()
                {
                    app.set_play_along_loop_enabled(loop_enabled);
                }
                theme::badge(
                    ui,
                    if snapshot.loop_active {
                        "Loop active"
                    } else if snapshot.loop_enabled {
                        "Loop range empty"
                    } else {
                        "Loop off"
                    },
                    if snapshot.loop_active {
                        theme::TEAL
                    } else {
                        theme::TEXT_MUTED
                    },
                );
                if theme::subtle_button(ui, "Set A at position").clicked() {
                    app.set_play_along_loop_start_to_position();
                }
                if theme::subtle_button(ui, "Set B at position").clicked() {
                    app.set_play_along_loop_end_to_position();
                }
            });
            ui.add_space(10.0);
            let max_s = app.play_along.loop_max_s();
            let mut loop_start = app.play_along.loop_start_s.clamp(0.0, max_s);
            let mut loop_end = app.play_along.loop_end_s.clamp(0.0, max_s);
            let mut changed_start = false;
            let mut changed_end = false;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                theme::field_label(ui, "Loop Start");
                let start_response = ui.add(
                    egui::DragValue::new(&mut loop_start)
                        .range(0.0..=max_s)
                        .speed(0.05)
                        .suffix(" s"),
                );
                changed_start = start_response.changed();
                theme::field_label(ui, "Loop End");
                let end_response = ui.add(
                    egui::DragValue::new(&mut loop_end)
                        .range(0.0..=max_s)
                        .speed(0.05)
                        .suffix(" s"),
                );
                changed_end = end_response.changed();
            });
            if changed_start {
                app.set_play_along_loop_start(loop_start);
            } else if changed_end {
                app.set_play_along_loop_end(loop_end);
            }
            ui.add_space(6.0);
            theme::caption(
                ui,
                &format!(
                    "Range: {:.2}s–{:.2}s ({:.2}s long). Seeking outside the loop plays to the loop end before wrapping.",
                    app.play_along.loop_start_s,
                    app.play_along.loop_end_s,
                    (app.play_along.loop_end_s - app.play_along.loop_start_s).max(0.0)
                ),
            );
        });

        ui.add_space(16.0);

        // --------------------------------------------------------------
        // Tips
        // --------------------------------------------------------------
        theme::card(ui, |ui| {
            theme::section_title(ui, "Practice tips", None);
            ui.add_space(6.0);
            theme::secondary(
                ui,
                "• Start around 0.75x, loop your hardest 2–4 bars, then raise speed toward 1.0x while keeping pitch stable.",
            );
            ui.add_space(5.0);
            theme::secondary(
                ui,
                "• Supported formats: WAV, FLAC, MP3 and OGG/Vorbis. Files are decoded locally; no upload or external binary is used.",
            );
            ui.add_space(5.0);
            theme::secondary(
                ui,
                "• Loading and decoding work even without an audio device; pressing Play reports a clear inline error when no output is available.",
            );
            ui.add_space(5.0);
            theme::secondary(
                ui,
                "• Shortcut: 7 opens Play-Along; Space toggles play/pause. Settings save the last path, speed, volume and loop points.",
            );
        });
    });
}
