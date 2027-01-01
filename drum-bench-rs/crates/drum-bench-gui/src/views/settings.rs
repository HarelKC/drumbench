//! Settings: kit profile, MIDI ports, mock mode, latency and UI scale.

use crate::app::{DrumBenchApp, Flash};
use crate::settings::{
    validate_click_pattern, GuiSettings, CLICK_BARS_MAX, CLICK_BEATS_MAX, GAP_BARS_MAX,
    LATENCY_LIMIT_MS, UI_SCALE_MAX, UI_SCALE_MIN,
};
use crate::theme;
use crate::views;
use eframe::egui::{self, Align, Layout, RichText, Ui};

/// Draw the Settings screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui) {
    views::page(ui, |ui| {
        views::header_row(
            ui,
            "Settings",
            "A short list of essentials: kit profile, MIDI ports, input mode and display scale.",
            |ui| {
                if app.settings_ui.saved != app.settings {
                    theme::badge(ui, "Unsaved edits", theme::AMBER);
                }
            },
        );
        ui.add_space(16.0);

        if let Some(warning) = app.store_warning.clone() {
            theme::flash(ui, false, &warning);
            ui.add_space(10.0);
        }
        if let Some(warning) = app.settings_ui.load_warning.clone() {
            theme::flash(ui, false, &warning);
            ui.add_space(10.0);
        }

        // Kit profile + mock mode.
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Kit & input mode",
                Some("Used for MIDI note mapping and for the optional demo drummer."),
            );
            ui.add_space(12.0);
            egui::Grid::new("settings_kit_grid")
                .num_columns(2)
                .spacing([24.0, 12.0])
                .show(ui, |ui| {
                    theme::field_label(ui, "Kit profile");
                    let profile = app.settings.profile.clone();
                    egui::ComboBox::from_id_salt("settings_profile_combo")
                        .selected_text(profile)
                        .width(240.0)
                        .show_ui(ui, |ui| {
                            let names: Vec<&'static str> = app.profile_names().to_vec();
                            for name in names {
                                ui.selectable_value(
                                    &mut app.settings.profile,
                                    name.to_string(),
                                    name,
                                );
                            }
                        });
                    ui.end_row();

                    theme::field_label(ui, "Demo drummer");
                    ui.vertical(|ui| {
                        ui.checkbox(
                            &mut app.settings.mock_mode,
                            RichText::new("Allow the built-in demo drummer when no MIDI kit is connected")
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT),
                        );
                        theme::caption(
                            ui,
                            "Starts only when you press Start demo drummer; a connected kit always takes priority.",
                        );
                    });
                    ui.end_row();
                });
            if let Some(error) = &app.settings_ui.flash {
                if !error.ok {
                    ui.add_space(10.0);
                    theme::flash(ui, false, &error.text);
                }
            }
            if !app.midi.error.as_ref().map_or(true, |e| e.is_empty()) {
                ui.add_space(6.0);
                if let Some(error) = &app.midi.error {
                    theme::flash(ui, false, error);
                }
            }
        });

        ui.add_space(16.0);

        // MIDI ports.
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(theme::section_text("MIDI ports"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::subtle_button(ui, "Refresh ports").clicked() {
                        app.refresh_midi_ports();
                    }
                });
            });
            ui.add_space(4.0);
            theme::secondary(
                ui,
                "Port lists come from the system MIDI backend. If a kit is plugged in at launch the app connects to it automatically.",
            );
            ui.add_space(12.0);
            let input_ports = app.midi.input_ports.clone();
            let output_ports = app.midi.output_ports.clone();
            egui::Grid::new("settings_midi_grid")
                .num_columns(2)
                .spacing([24.0, 12.0])
                .show(ui, |ui| {
                    theme::field_label(ui, "MIDI input");
                    let input_label = app
                        .settings
                        .midi_input
                        .clone()
                        .unwrap_or_else(|| "None".to_string());
                    egui::ComboBox::from_id_salt("settings_midi_input")
                        .selected_text(input_label)
                        .width(280.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut app.settings.midi_input, None, "None");
                            for port in &input_ports {
                                ui.selectable_value(
                                    &mut app.settings.midi_input,
                                    Some(port.clone()),
                                    port,
                                );
                            }
                        });
                    ui.end_row();

                    theme::field_label(ui, "MIDI output");
                    let output_label = app
                        .settings
                        .midi_output
                        .clone()
                        .unwrap_or_else(|| "None".to_string());
                    egui::ComboBox::from_id_salt("settings_midi_output")
                        .selected_text(output_label)
                        .width(280.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut app.settings.midi_output, None, "None");
                            for port in &output_ports {
                                ui.selectable_value(
                                    &mut app.settings.midi_output,
                                    Some(port.clone()),
                                    port,
                                );
                            }
                        });
                    ui.end_row();
                });
            if input_ports.is_empty() && output_ports.is_empty() {
                ui.add_space(6.0);
                theme::caption(
                    ui,
                    "No MIDI ports detected right now. Press Refresh after connecting a module.",
                );
            }
        });

        ui.add_space(16.0);

        // USB audio capture.
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(theme::section_text("USB audio capture"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::subtle_button(ui, "Refresh audio").clicked() {
                        app.refresh_audio_input_devices();
                    }
                });
            });
            ui.add_space(4.0);
            theme::secondary(
                ui,
                "Record the stereo drums + backing-song mix over your kit's USB Audio interface (e.g. Roland TD-25). Auto mode never falls back to a laptop mic.",
            );
            ui.add_space(12.0);
            let devices = app.audio_input_devices.clone();
            egui::Grid::new("settings_audio_grid")
                .num_columns(2)
                .spacing([24.0, 12.0])
                .show(ui, |ui| {
                    theme::field_label(ui, "Auto-record");
                    ui.vertical(|ui| {
                        ui.checkbox(
                            &mut app.settings.audio_capture_enabled,
                            RichText::new("Record USB audio automatically with live MIDI")
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT),
                        );
                        theme::caption(
                            ui,
                            &format!(
                                "Streams crash-safe PCM-16 WAV files into {}",
                                app.recordings_dir.display()
                            ),
                        );
                    });
                    ui.end_row();

                    theme::field_label(ui, "Audio input");
                    let audio_label = app
                        .settings
                        .audio_input_device
                        .clone()
                        .unwrap_or_else(|| "Auto (match drum kit)".to_string());
                    egui::ComboBox::from_id_salt("settings_audio_input_combo")
                        .selected_text(audio_label)
                        .width(240.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut app.settings.audio_input_device,
                                None,
                                "Auto (match drum kit)",
                            );
                            for dev in &devices {
                                ui.selectable_value(
                                    &mut app.settings.audio_input_device,
                                    Some(dev.clone()),
                                    dev,
                                );
                            }
                        });
                    ui.end_row();

                    theme::field_label(ui, "AcoustID key");
                    ui.vertical(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut app.settings.acoustid_api_key)
                                .password(true)
                                .desired_width(240.0)
                                .hint_text("Optional API key for Auto-identify"),
                        );
                        let fp_status = if drum_bench_audio::fpcalc_available() {
                            "fpcalc detected · used only when you click Auto-identify."
                        } else {
                            "Optional · requires chromaprint (fpcalc) on PATH for online lookup."
                        };
                        theme::caption(ui, fp_status);
                    });
                    ui.end_row();
                });
            if devices.is_empty() {
                ui.add_space(6.0);
                theme::caption(
                    ui,
                    "No audio input devices detected right now. Press Refresh audio after connecting your kit.",
                );
            }
        });

        ui.add_space(16.0);

        // Feel + display.
        theme::card(ui, |ui| {
            theme::section_title(ui, "Feel & display", None);
            ui.add_space(12.0);
            egui::Grid::new("settings_feel_grid")
                .num_columns(2)
                .spacing([24.0, 14.0])
                .show(ui, |ui| {
                    theme::field_label(ui, "Latency offset");
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut app.settings.latency_offset_ms)
                                    .range(-LATENCY_LIMIT_MS..=LATENCY_LIMIT_MS)
                                    .speed(1.0)
                                    .suffix(" ms"),
                            );
                            theme::caption(
                                ui,
                                &format!(
                                    "compensates input delay · limit ±{LATENCY_LIMIT_MS:.0} ms"
                                ),
                            );
                        });
                        if !app.settings.latency_offset_ms.is_finite()
                            || app.settings.latency_offset_ms.abs() > LATENCY_LIMIT_MS
                        {
                            ui.label(
                                RichText::new(format!(
                                    "Latency offset must be within ±{LATENCY_LIMIT_MS:.0} ms."
                                ))
                                .size(theme::FONT_CAPTION)
                                .color(theme::RED),
                            );
                        }
                    });
                    ui.end_row();

                    theme::field_label(ui, "UI scale");
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Slider::new(
                                    &mut app.settings.ui_scale,
                                    UI_SCALE_MIN..=UI_SCALE_MAX,
                                )
                                .fixed_decimals(2),
                            );
                            ui.label(
                                RichText::new(format!("{:.0}%", app.settings.ui_scale * 100.0))
                                    .size(theme::FONT_BODY)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                        theme::caption(ui, "Applies after Save · range 0.85 to 1.35.");
                    });
                    ui.end_row();

                    theme::field_label(ui, "Click cues");
                    ui.vertical(|ui| {
                        ui.checkbox(
                            &mut app.settings.click_cues,
                            RichText::new("Metronome click cues enabled")
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT),
                        );
                        theme::caption(
                            ui,
                            "Saved with your settings; cue playback shares the drill timing grid.",
                        );
                    });
                    ui.end_row();
                });
        });

        ui.add_space(16.0);

        // Click / gap trainer pattern.
        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Click & gap trainer",
                Some("Shape the metronome for drill count-in, call and response phases. Beats are pattern-local positions inside each bar."),
            );
            ui.add_space(12.0);
            theme::field_label(ui, "Click beats");
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                for beat in 0..CLICK_BEATS_MAX as i32 {
                    let mut active = app.settings.click_pattern.beats.contains(&beat);
                    if ui
                        .checkbox(&mut active, format!("Beat {}", beat + 1))
                        .changed()
                    {
                        if active {
                            app.settings.click_pattern.beats.push(beat);
                            app.settings.click_pattern.beats.sort_unstable();
                            app.settings.click_pattern.beats.dedup();
                        } else {
                            app.settings
                                .click_pattern
                                .beats
                                .retain(|existing| *existing != beat);
                        }
                    }
                }
            });
            ui.add_space(6.0);
            theme::caption(
                ui,
                "Beat positions count from the start of every bar. Beats beyond a chart's bar length are ignored (3/4 clicks Beat 1–3; 4/4 and 2/2 count four quarter-note beats).",
            );
            ui.add_space(12.0);
            egui::Grid::new("settings_click_grid")
                .num_columns(2)
                .spacing([24.0, 12.0])
                .show(ui, |ui| {
                    theme::field_label(ui, "Subdivisions / beat");
                    ui.vertical(|ui| {
                        ui.add(
                            egui::DragValue::new(
                                &mut app.settings.click_pattern.subdivisions_per_beat,
                            )
                            .range(1..=8)
                            .speed(1.0),
                        );
                        theme::caption(
                            ui,
                            "1 = one click per selected beat; 2–8 adds quieter evenly spaced sub-clicks.",
                        );
                    });
                    ui.end_row();

                    theme::field_label(ui, "Click bars");
                    ui.vertical(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut app.settings.click_pattern.click_bars)
                                .range(1..=CLICK_BARS_MAX)
                                .speed(1.0),
                        );
                        theme::caption(ui, "Number of consecutive bars with clicks before a gap.");
                    });
                    ui.end_row();

                    theme::field_label(ui, "Gap bars");
                    ui.vertical(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut app.settings.click_pattern.gap_bars)
                                .range(0..=GAP_BARS_MAX)
                                .speed(1.0),
                        );
                        theme::caption(
                            ui,
                            "Gap click: after the clicked bars, silence the metronome for this many bars while the drill keeps looping; 0 keeps clicks every bar.",
                        );
                    });
                    ui.end_row();
                });
            ui.add_space(8.0);
            if let Err(error) = validate_click_pattern(&app.settings.click_pattern) {
                ui.label(
                    RichText::new(error)
                        .size(theme::FONT_CAPTION)
                        .color(theme::RED),
                );
            }
        });

        ui.add_space(16.0);

        // Save row.
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                let ctx = ui.ctx().clone();
                if theme::primary_button(ui, "Save settings").clicked() {
                    let _ = app.save_settings(Some(&ctx));
                }
                if theme::subtle_button(ui, "Reset to defaults").clicked() {
                    app.settings = GuiSettings::default();
                    app.settings_ui.flash = Some(Flash::ok(
                        "Defaults restored in the form — press Save settings to keep them.",
                    ));
                }
                if let Some(Flash { ok, text }) = app.settings_ui.flash.clone() {
                    if ok {
                        theme::badge(ui, "Saved", theme::GREEN);
                        theme::caption(ui, &text);
                    }
                }
            });
            if let Some(Flash { ok: false, text }) = app.settings_ui.flash.clone() {
                ui.add_space(10.0);
                theme::flash(ui, false, &text);
            }
            ui.add_space(8.0);
            theme::caption(
                ui,
                &format!(
                    "Config file: {} · loaded automatically on launch",
                    app.config_path.display()
                ),
            );
        });

        ui.add_space(16.0);

        theme::card(ui, |ui| {
            theme::section_title(
                ui,
                "Storage",
                Some("Session history and chart library live in SQLite."),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                theme::field_label(ui, "Database");
                let color = if app.store_warning.is_some() {
                    theme::YELLOW
                } else {
                    theme::TEXT_SECONDARY
                };
                ui.label(
                    RichText::new(app.db_label.clone())
                        .size(theme::FONT_BODY)
                        .color(color)
                        .monospace(),
                );
            });
            if let Some(warning) = &app.store_warning {
                ui.add_space(8.0);
                theme::flash(ui, false, warning);
            }
        });
    });
}
