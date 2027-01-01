//! Library: browse, preview, import, edit and delete drum charts.

use crate::app::{ChartEditDraft, DrumBenchApp, ExportFormat, Flash};
use crate::format;
use crate::theme;
use crate::views::{self, patterns};
use drum_bench_core::charts::model::Chart;
use eframe::egui::{self, Align, Layout, RichText, TextStyle, Ui};

/// Draw the Library screen.
pub fn show(app: &mut DrumBenchApp, ui: &mut Ui) {
    app.poll_omr_download();
    if app.library.omr_download_rx.is_some() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }

    // Drag-and-drop import of chart files.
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
        let _ = app.import_chart_file_from_path(&path_text);
    }

    let charts = app.library.charts.clone();
    let selected_id = app.library.selected_id.clone();
    let selected_chart = app.selected_chart().cloned();

    views::page(ui, |ui| {
        views::header_row(
            ui,
            "Library",
            "Keep your grooves, fills and transcriptions in one place — then send one straight to Drill.",
            |ui| {
                theme::badge(
                    ui,
                    &format!("{} chart(s)", app.library.charts.len()),
                    theme::TEAL,
                );
            },
        );

        if let Some(Flash { ok, text }) = app.library.flash.clone() {
            ui.add_space(12.0);
            theme::flash(ui, ok, &text);
        }
        ui.add_space(16.0);

        ui.columns(2, |cols| {
            // ----------------------------------------------------------
            // Left: chart list + add/import
            // ----------------------------------------------------------
            let left = &mut cols[0];
            theme::card(left, |ui| {
                ui.horizontal(|ui| {
                    ui.label(theme::section_text("Charts"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let shown = app.filtered_library_charts().len();
                        theme::caption(
                            ui,
                            &format!("{} shown / {} total", shown, charts.len()),
                        );
                    });
                });
                ui.add_space(8.0);
                ui.add(
                    egui::TextEdit::singleline(&mut app.library.filter)
                        .hint_text("Filter by name, book or tag")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut app.library.favorites_only, "Favorites only");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let fav_count = app.settings.favorite_chart_ids.len();
                        theme::caption(ui, &format!("{fav_count} favorite(s) · ★ toggle"));
                    });
                });
                ui.add_space(8.0);
                let filtered = app.filtered_library_charts();
                if charts.is_empty() {
                    ui.add_space(4.0);
                    theme::secondary(
                        ui,
                        "No charts yet. Add the demo groove on the right, paste ASCII tab below, or import a file.",
                    );
                } else if filtered.is_empty() {
                    ui.add_space(4.0);
                    theme::secondary(ui, "No charts match this filter.");
                } else {
                    for chart in &filtered {
                        let is_selected = selected_id.as_deref() == Some(chart.id.as_str());
                        let favorite = app.settings.favorite_chart_ids.iter().any(|id| id == &chart.id);
                        ui.horizontal(|ui| {
                            let star = if favorite { "★" } else { "☆" };
                            let star_button = egui::Button::new(
                                RichText::new(star)
                                    .size(theme::FONT_EMPHASIS)
                                    .color(if favorite { theme::AMBER } else { theme::TEXT_MUTED }),
                            )
                            .frame(false);
                            if ui
                                .add(star_button)
                                .on_hover_text(if favorite {
                                    "Remove from favorites"
                                } else {
                                    "Add to favorites"
                                })
                                .clicked()
                            {
                                let _ = app.toggle_favorite(&chart.id);
                            }
                            if chart_row(
                                ui,
                                &format::chart_display_name(&chart.name, &chart.id),
                                &format!(
                                    "{} bars · {} notes{}",
                                    chart.bars,
                                    chart.events.len(),
                                    if chart.book.is_empty() {
                                        String::new()
                                    } else {
                                        format!(" · {}", chart.book)
                                    }
                                ),
                                is_selected,
                            )
                            .clicked()
                            {
                                app.select_chart(&chart.id);
                            }
                        });
                    }
                }
            });

            left.add_space(16.0);
            practice_queue_card(app, left);
            left.add_space(16.0);

            theme::card(left, |ui| {
                ui.horizontal(|ui| {
                    ui.label(theme::section_text("Add ASCII chart"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::subtle_button(ui, "Load demo ASCII").clicked() {
                            app.library.ascii_text = crate::app::DEMO_ASCII_CHART.to_string();
                            app.library.ascii_name = "Demo rock groove".to_string();
                            app.library.ascii_book = "Built-in".to_string();
                            app.library.ascii_page = "1".to_string();
                        }
                    });
                });
                ui.add_space(4.0);
                theme::secondary(
                    ui,
                    "Paste drum tab (HH / SD / BD lanes, X accent, g ghost) or load the demo.",
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add(
                        egui::TextEdit::singleline(&mut app.library.ascii_name)
                            .hint_text("Name (optional)")
                            .desired_width(180.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut app.library.ascii_book)
                            .hint_text("Book")
                            .desired_width(110.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut app.library.ascii_page)
                            .hint_text("Page")
                            .desired_width(52.0),
                    );
                });
                ui.add_space(8.0);
                ui.add(
                    egui::TextEdit::multiline(&mut app.library.ascii_text)
                        .font(TextStyle::Monospace)
                        .code_editor()
                        .desired_rows(8)
                        .desired_width(f32::INFINITY)
                        .hint_text("HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|\nSD|----o-------o---|----o-------o---|\nBD|o-------o-------|o-------o-------|"),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let save_clicked = theme::secondary_button(ui, "Save new chart").clicked();
                    if save_clicked {
                        let page = format::parse_optional_page(&app.library.ascii_page);
                        match page {
                            Ok(page) => {
                                let text = app.library.ascii_text.clone();
                                let name = app.library.ascii_name.clone();
                                let book = app.library.ascii_book.clone();
                                if app
                                    .import_ascii_chart(&text, &name, &book, page, "")
                                    .is_ok()
                                {
                                    app.library.ascii_text.clear();
                                    app.library.ascii_name.clear();
                                    app.library.ascii_book.clear();
                                    app.library.ascii_page.clear();
                                }
                            }
                            Err(error) => {
                                app.library.flash = Some(Flash::err(error));
                            }
                        }
                    }
                    theme::caption(ui, "Saves as a new chart; rename if the id already exists.");
                });

                ui.add_space(12.0);
                theme::divider(ui);
                ui.add_space(10.0);
                ui.label(
                    RichText::new("Import file")
                        .size(theme::FONT_EMPHASIS)
                        .strong()
                        .color(theme::TEXT),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut app.library.file_path)
                            .hint_text("/path/to/chart.musicxml or page.png/.pdf")
                            .desired_width(260.0),
                    );
                    if theme::secondary_button(ui, "Import file").clicked() {
                        let path = app.library.file_path.clone();
                        if app.import_chart_file_from_path(&path).is_ok() {
                            app.library.file_path.clear();
                        }
                    }
                });
                ui.add_space(4.0);
                theme::caption(
                    ui,
                    "Supports .musicxml, .xml, .mxl, .mid, .midi, .abc, .txt, .tab, plus drum-sheet images/PDFs (.png, .jpg, .pdf via OMR) — or drop a file here.",
                );

                ui.add_space(12.0);
                theme::divider(ui);
                ui.add_space(10.0);
                let (recommended, spec_note) = crate::app::detect_recommended_omr_model();
                let installed = app.installed_omr_model_label();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Sheet scanner model (OMR)")
                            .size(theme::FONT_EMPHASIS)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some(ref model_name) = installed {
                            theme::badge(ui, &format!("Ready: {model_name}"), theme::TEAL);
                        } else {
                            theme::badge(ui, "Not downloaded", theme::AMBER);
                        }
                    });
                });
                ui.add_space(4.0);
                theme::caption(ui, &spec_note);
                ui.add_space(6.0);
                if let Some(ref status) = app.library.omr_download_status {
                    theme::secondary(ui, status);
                } else {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let other = match recommended {
                            crate::app::OmrModelPreset::Accurate => crate::app::OmrModelPreset::Fast,
                            crate::app::OmrModelPreset::Fast => crate::app::OmrModelPreset::Accurate,
                        };
                        if !app.is_omr_preset_installed(recommended)
                            && theme::primary_button(
                                ui,
                                &format!("Download recommended · {}", recommended.label()),
                            )
                            .clicked()
                        {
                            app.start_omr_model_download(recommended);
                        }
                        if !app.is_omr_preset_installed(other)
                            && theme::secondary_button(
                                ui,
                                &format!("Download {}", other.label()),
                            )
                            .clicked()
                        {
                            app.start_omr_model_download(other);
                        }
                        if app.is_omr_preset_installed(recommended)
                            && app.is_omr_preset_installed(other)
                        {
                            theme::caption(ui, "Both Accurate & Fast models are installed.");
                        }
                    });
                }
            });

            // ----------------------------------------------------------
            // Right: selected chart detail
            // ----------------------------------------------------------
            let right = &mut cols[1];
            match &selected_chart {
                None => {
                    theme::card(right, |ui| {
                        ui.add_space(6.0);
                        ui.label(theme::section_text("No chart selected"));
                        ui.add_space(6.0);
                        theme::secondary(
                            ui,
                            "Start with the built-in demo groove, or add a chart with ASCII tab or a file on the left.",
                        );
                        ui.add_space(12.0);
                        if theme::primary_button(ui, "Add demo rock groove").clicked() {
                            let _ = app.quick_start_demo_chart();
                        }
                        ui.add_space(6.0);
                    });
                }
                Some(chart) => {
                    export_card(app, right, chart);
                    right.add_space(16.0);
                    detail_view(app, right, chart);
                }
            }
        });
    });
}

fn practice_queue_card(app: &mut DrumBenchApp, ui: &mut Ui) {
    theme::card(ui, |ui| {
        let queue_ids = app.settings.practice_queue_ids.clone();
        let total = queue_ids.len();
        ui.horizontal(|ui| {
            ui.label(theme::section_text("Practice queue / Setlist"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::caption(ui, &format!("{total} queued"));
            });
        });
        ui.add_space(4.0);
        let (position, queue_total) = app.practice_queue_progress();
        let fraction = if queue_total > 0 {
            position as f32 / queue_total as f32
        } else {
            0.0
        };
        theme::progress_bar(ui, fraction, theme::AMBER, 5.0);
        let progress_text = if queue_total == 0 {
            "Queue is empty — select a chart and add it to build a practice setlist.".to_string()
        } else if position > 0 {
            format!("Position {position} / {queue_total} in setlist")
        } else {
            format!("{queue_total} chart(s) ready · start the first for Drill")
        };
        theme::caption(ui, &progress_text);
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            let has_selection = app.library.selected_id.is_some();
            if ui
                .add_enabled(has_selection, egui::Button::new("Add selected"))
                .on_hover_text("Append the selected chart to the practice queue")
                .clicked()
            {
                let _ = app.add_selected_to_practice_queue();
            }
            if ui
                .add_enabled(total > 0, egui::Button::new("Start first · Drill"))
                .clicked()
            {
                let _ = app.start_first_queued_chart();
            }
            if ui
                .add_enabled(total > 0, egui::Button::new("Clear"))
                .clicked()
            {
                let _ = app.clear_practice_queue();
            }
        });
        if total > 0 {
            ui.add_space(6.0);
            theme::divider(ui);
            ui.add_space(4.0);
            for (index, id) in queue_ids.iter().enumerate() {
                let label = match app.library.charts.iter().find(|chart| &chart.id == id) {
                    Some(chart) => format::chart_display_name(&chart.name, &chart.id),
                    None => format!("{id} (missing)"),
                };
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{}.", index + 1))
                            .size(theme::FONT_CAPTION)
                            .color(theme::TEXT_MUTED)
                            .monospace(),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(label)
                                .size(theme::FONT_BODY)
                                .color(theme::TEXT),
                        )
                        .truncate(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .add_enabled(index + 1 < total, egui::Button::new("Down"))
                            .clicked()
                        {
                            let _ = app.move_practice_queue_down(index);
                        }
                        if ui.add_enabled(index > 0, egui::Button::new("Up")).clicked() {
                            let _ = app.move_practice_queue_up(index);
                        }
                        if ui.button("Remove").clicked() {
                            let _ = app.remove_practice_queue_at(index);
                        }
                    });
                });
            }
        }
    });
}

fn export_card(app: &mut DrumBenchApp, ui: &mut Ui, chart: &Chart) {
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::section_text("Export selected chart"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::caption(
                    ui,
                    format::chart_display_name(&chart.name, &chart.id).as_str(),
                );
            });
        });
        ui.add_space(4.0);
        theme::caption(
            ui,
            "Writes standard chart files into the destination folder (created if needed).",
        );
        ui.add_space(6.0);
        theme::field_label(ui, "Destination directory");
        ui.add(
            egui::TextEdit::singleline(&mut app.library.export_dir)
                .hint_text("~/.local/share/drum-bench/exports")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            for format in ExportFormat::ALL {
                let label = format!("{} {}", format.label(), format.extension());
                if theme::secondary_button(ui, label).clicked() {
                    let _ = app.export_selected_chart(format);
                }
            }
        });
        if let Some(Flash { ok, text }) = app.library.export_flash.clone() {
            ui.add_space(6.0);
            theme::flash(ui, ok, &text);
        }
    });
}

fn chart_row(ui: &mut Ui, title: &str, subtitle: &str, selected: bool) -> egui::Response {
    let width = ui.available_width();
    let (fill, stroke_color, title_color) = if selected {
        (theme::AMBER_SOFT, theme::AMBER, theme::AMBER)
    } else {
        (theme::SURFACE, theme::BORDER, theme::TEXT)
    };
    let frame = egui::Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0, stroke_color))
        .corner_radius(egui::CornerRadius::same(theme::RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(12, 8));
    let response = frame
        .show(ui, |ui| {
            ui.set_min_width(width - 28.0);
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(theme::FONT_BODY)
                        .strong()
                        .color(title_color),
                );
                ui.label(
                    RichText::new(subtitle)
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT_MUTED),
                );
            });
        })
        .response
        .interact(egui::Sense::click());
    if response.hovered() && !selected {
        ui.painter().rect_stroke(
            response.rect,
            egui::CornerRadius::same(theme::RADIUS_CONTROL),
            egui::Stroke::new(1.0, theme::BORDER_STRONG),
            egui::StrokeKind::Inside,
        );
    }
    ui.add_space(4.0);
    response
}

fn detail_view(app: &mut DrumBenchApp, ui: &mut Ui, chart: &Chart) {
    // Keep the edit draft in sync if the selection changed elsewhere.
    if app.library.edit_for.as_deref() != Some(chart.id.as_str()) {
        app.library.edit = ChartEditDraft::from_chart(chart);
        app.library.edit_for = Some(chart.id.clone());
    }

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(theme::heading_text(format::chart_display_name(
                    &chart.name,
                    &chart.id,
                )));
                ui.add_space(2.0);
                let source = if chart.source.is_empty() {
                    "custom".to_string()
                } else {
                    chart.source.clone()
                };
                theme::caption(ui, &format!("id: {} · source: {}", chart.id, source));
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let armed = app.library.delete_armed.as_deref() == Some(chart.id.as_str());
                let delete_label = if armed {
                    "Click again to delete"
                } else {
                    "Delete"
                };
                if theme::danger_button(ui, delete_label, armed).clicked() {
                    if armed {
                        let _ = app.delete_selected_chart();
                    } else {
                        app.library.delete_armed = Some(chart.id.clone());
                    }
                }
                if theme::primary_button(ui, "Set for Drill").clicked() {
                    app.set_chart_for_drill(&chart.id, &chart.name);
                }
            });
        });

        ui.add_space(10.0);
        let mut meta_parts = vec![
            format!("{} bars", chart.bars),
            format!("{}/{}", chart.time_sig_num, chart.time_sig_den),
            format!("{} notes", chart.events.len()),
            format!("{} sub/beat", chart.subdivisions_per_beat),
        ];
        if let Some(tempo) = chart.tempo_bpm {
            meta_parts.push(format!("{} BPM", format::fmt_bpm(tempo)));
        }
        if !chart.book.is_empty() {
            meta_parts.push(format!("Book: {}", chart.book));
        }
        if let Some(page) = chart.page {
            meta_parts.push(format!("Page {page}"));
        }
        ui.horizontal_wrapped(|ui| {
            for part in meta_parts {
                theme::pill(ui, &part, theme::TEXT_SECONDARY, theme::SURFACE);
            }
        });
        if let Some(path) = &chart.source_path {
            ui.add_space(4.0);
            theme::caption(ui, &format!("Source file: {path}"));
        }
        if !chart.description.is_empty() {
            ui.add_space(8.0);
            theme::secondary(ui, chart.description.clone());
        }
        if !chart.notes.is_empty() {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                theme::field_label(ui, "Notes");
                ui.label(
                    RichText::new(chart.notes.clone())
                        .size(theme::FONT_BODY)
                        .color(theme::TEXT_SECONDARY),
                );
            });
        }

        ui.add_space(14.0);
        theme::divider(ui);
        ui.add_space(10.0);

        theme::section_title(
            ui,
            "Percussion legend",
            Some("How each pad reads on the staff for this chart."),
        );
        ui.add_space(8.0);
        let legend = patterns::chart_legend(chart);
        if legend.is_empty() {
            theme::secondary(ui, "No notes yet, so there is no legend to show.");
        } else {
            let widths = [150.0, 82.0, 74.0, 150.0, 44.0];
            theme::table_header(
                ui,
                &widths,
                &["Pad", "Group", "Notehead", "Staff position", "MIDI"],
            );
            for row in &legend {
                let cells = [
                    theme::Cell::new(row.label.clone()),
                    theme::Cell::colored(row.group.clone(), theme::TEXT_SECONDARY),
                    theme::Cell::colored(
                        row.notehead.to_string(),
                        if row.notehead == "x" {
                            theme::TEAL
                        } else {
                            theme::TEXT_SECONDARY
                        },
                    ),
                    theme::Cell::colored(row.staff_position.to_string(), theme::TEXT_SECONDARY),
                    theme::Cell::right(row.midi_note.to_string()),
                ];
                theme::table_row(ui, &widths, &cells);
            }
        }

        ui.add_space(14.0);
        theme::divider(ui);
        ui.add_space(10.0);

        ui.horizontal(|ui| {
            ui.label(theme::section_text("Bar preview"));
            ui.add_space(8.0);
            theme::caption(ui, "X accent · g ghost · x cymbal · o drum");
        });
        ui.add_space(8.0);
        patterns::chart_preview(ui, chart);
    });

    ui.add_space(16.0);

    // Inline edit form.
    theme::card(ui, |ui| {
        ui.label(theme::section_text("Edit details"));
        ui.add_space(4.0);
        theme::secondary(ui, "Metadata changes save back to the library immediately.");
        ui.add_space(10.0);
        theme::field_label(ui, "Name");
        ui.add(egui::TextEdit::singleline(&mut app.library.edit.name).desired_width(f32::INFINITY));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.vertical(|ui| {
                theme::field_label(ui, "Book");
                ui.add(egui::TextEdit::singleline(&mut app.library.edit.book).desired_width(220.0));
            });
            ui.vertical(|ui| {
                theme::field_label(ui, "Page");
                ui.add(egui::TextEdit::singleline(&mut app.library.edit.page).desired_width(70.0));
            });
        });
        ui.add_space(8.0);
        theme::field_label(ui, "Description");
        ui.add(
            egui::TextEdit::singleline(&mut app.library.edit.description)
                .desired_width(f32::INFINITY),
        );
        ui.add_space(8.0);
        theme::field_label(ui, "Notes");
        ui.add(
            egui::TextEdit::multiline(&mut app.library.edit.notes)
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if theme::secondary_button(ui, "Save changes").clicked() {
                let draft = app.library.edit.clone();
                let _ = app.update_selected_chart(&draft);
            }
            theme::caption(
                ui,
                "Name is required; page must be a whole number or empty.",
            );
        });
    });
}
