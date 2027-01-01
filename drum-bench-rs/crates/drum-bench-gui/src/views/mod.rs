//! Screen views. Each view is a function over the shared app state.

pub mod drill;
pub mod library;
pub mod monitor;
pub mod patterns;
pub mod play_along;
pub mod progress;
pub mod routine;
pub mod settings;
pub mod stage;

use crate::theme;
use eframe::egui::{self, Ui};

/// Scrollable, centered content column with a max width and breathing room.
pub fn page<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> Option<R> {
    egui::ScrollArea::vertical()
        .id_salt("page_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut result = None;
            theme::centered_column(ui, 1280.0, |ui| {
                ui.add_space(20.0);
                result = Some(add_contents(ui));
                ui.add_space(28.0);
            });
            result
        })
        .inner
}

/// Standard page header with optional right-aligned controls.
///
/// The subtitle wraps inside its own column so action buttons stay visible on
/// narrower windows.
pub fn header_row(ui: &mut Ui, title: &str, subtitle: &str, actions: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        let available = ui.available_width();
        let action_room = 300.0_f32.min(available * 0.45);
        let left_width = (available - action_room).max(180.0);
        ui.allocate_ui_with_layout(
            egui::Vec2::new(left_width, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.label(theme::heading_text(title));
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(subtitle)
                            .size(theme::FONT_BODY)
                            .color(theme::TEXT_SECONDARY),
                    )
                    .wrap(),
                );
            },
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), actions);
    });
}
