//! Visual tokens and small reusable widgets for the drum-bench GUI.
//!
//! The palette is a calm, flat dark studio look: solid surfaces, subtle
//! borders, one warm amber primary action per screen, and teal used for data.

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Frame, Label, Layout, Margin, Response, RichText,
    Sense, Stroke, Ui, Vec2,
};

// Base palette.
pub const BG: Color32 = Color32::from_rgb(0x11, 0x16, 0x1E);
pub const SURFACE: Color32 = Color32::from_rgb(0x17, 0x1E, 0x28);
pub const RAISED: Color32 = Color32::from_rgb(0x1F, 0x28, 0x34);
pub const HOVER: Color32 = Color32::from_rgb(0x25, 0x31, 0x40);
pub const BORDER: Color32 = Color32::from_rgb(0x2A, 0x35, 0x43);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x3A, 0x49, 0x5B);

// Text.
pub const TEXT: Color32 = Color32::from_rgb(0xE6, 0xED, 0xF3);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xA6, 0xB4, 0xC4);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x6F, 0x80, 0x93);

// Accents and semantics.
pub const AMBER: Color32 = Color32::from_rgb(0xF0, 0xA5, 0x4A);
pub const AMBER_SOFT: Color32 = Color32::from_rgb(0x3A, 0x2E, 0x1E);
pub const TEAL: Color32 = Color32::from_rgb(0x4F, 0xB3, 0xBF);
pub const TEAL_SOFT: Color32 = Color32::from_rgb(0x1B, 0x30, 0x38);
pub const GREEN: Color32 = Color32::from_rgb(0x4F, 0xD0, 0x8A);
pub const YELLOW: Color32 = Color32::from_rgb(0xF5, 0xC4, 0x51);
pub const RED: Color32 = Color32::from_rgb(0xF2, 0x73, 0x73);

// Type scale.
pub const FONT_CAPTION: f32 = 12.0;
pub const FONT_BODY: f32 = 14.0;
pub const FONT_EMPHASIS: f32 = 16.0;
pub const FONT_SECTION: f32 = 20.0;
pub const FONT_HEADING: f32 = 24.0;
pub const FONT_HERO: f32 = 30.0;
pub const FONT_STAGE: f32 = 48.0;

// Corner radii.
pub const RADIUS_CARD: u8 = 12;
pub const RADIUS_CONTROL: u8 = 10;

/// Apply the drum-bench palette and spacing to the egui context once.
pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        let visuals = &mut style.visuals;
        visuals.dark_mode = true;
        visuals.override_text_color = Some(TEXT);
        visuals.panel_fill = BG;
        visuals.window_fill = SURFACE;
        visuals.extreme_bg_color = BG;
        visuals.text_edit_bg_color = Some(BG);
        visuals.faint_bg_color = RAISED;
        visuals.window_stroke = Stroke::new(1.0, BORDER);
        visuals.window_corner_radius = CornerRadius::same(RADIUS_CARD);
        visuals.menu_corner_radius = CornerRadius::same(RADIUS_CARD);
        visuals.hyperlink_color = TEAL;
        visuals.warn_fg_color = YELLOW;
        visuals.error_fg_color = RED;
        visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0xF0, 0xA5, 0x4A, 64);
        visuals.selection.stroke = Stroke::new(1.0, AMBER);

        let widgets = &mut visuals.widgets;
        for widget in [
            &mut widgets.noninteractive,
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
            &mut widgets.open,
        ] {
            widget.corner_radius = CornerRadius::same(RADIUS_CONTROL);
        }
        widgets.noninteractive.bg_fill = SURFACE;
        widgets.noninteractive.weak_bg_fill = SURFACE;
        widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
        widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);

        widgets.inactive.bg_fill = RAISED;
        widgets.inactive.weak_bg_fill = RAISED;
        widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
        widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);

        widgets.hovered.bg_fill = HOVER;
        widgets.hovered.weak_bg_fill = HOVER;
        widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_STRONG);
        widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);

        widgets.active.bg_fill = Color32::from_rgb(0x2D, 0x3A, 0x4B);
        widgets.active.weak_bg_fill = Color32::from_rgb(0x2D, 0x3A, 0x4B);
        widgets.active.bg_stroke = Stroke::new(1.0, AMBER);
        widgets.active.fg_stroke = Stroke::new(1.0, TEXT);

        widgets.open.bg_fill = RAISED;
        widgets.open.weak_bg_fill = RAISED;
        widgets.open.bg_stroke = Stroke::new(1.0, BORDER);
        widgets.open.fg_stroke = Stroke::new(1.0, TEXT);

        let spacing = &mut style.spacing;
        spacing.item_spacing = Vec2::new(8.0, 8.0);
        spacing.button_padding = Vec2::new(12.0, 7.0);
        spacing.window_margin = Margin::same(16);
        spacing.menu_margin = Margin::same(8);
        spacing.interact_size = Vec2::new(40.0, 32.0);
        spacing.combo_width = 160.0;
        spacing.text_edit_width = 200.0;
    });
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

pub fn text_size(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).size(size).color(color)
}

pub fn heading_text(text: impl Into<String>) -> RichText {
    RichText::new(text).size(FONT_HEADING).strong().color(TEXT)
}

pub fn section_text(text: impl Into<String>) -> RichText {
    RichText::new(text).size(FONT_SECTION).strong().color(TEXT)
}

/// Small muted label, used for captions and table headers.
pub fn caption(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).size(FONT_CAPTION).color(TEXT_MUTED));
}

/// Uppercase-ish small field label.
pub fn field_label(ui: &mut Ui, text: impl Into<String>) {
    ui.label(
        RichText::new(text.into().to_uppercase())
            .size(11.0)
            .color(TEXT_MUTED),
    );
}

pub fn body(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).size(FONT_BODY).color(TEXT));
}

pub fn secondary(ui: &mut Ui, text: impl Into<String>) {
    ui.label(
        RichText::new(text)
            .size(FONT_BODY)
            .color(TEXT_SECONDARY),
    );
}

pub fn section_title(ui: &mut Ui, title: &str, subtitle: Option<&str>) {
    ui.label(section_text(title));
    if let Some(subtitle) = subtitle {
        ui.add_space(2.0);
        secondary(ui, subtitle);
    }
}

/// Page heading with a short subtitle. Returns nothing; callers add actions.
pub fn page_header(ui: &mut Ui, title: &str, subtitle: &str) {
    ui.label(heading_text(title));
    ui.add_space(4.0);
    secondary(ui, subtitle);
}

// ---------------------------------------------------------------------------
// Surfaces and controls
// ---------------------------------------------------------------------------

pub fn card_frame() -> Frame {
    Frame::new()
        .fill(RAISED)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_CARD))
        .inner_margin(Margin::same(18))
}

pub fn flat_frame() -> Frame {
    Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_CARD))
        .inner_margin(Margin::same(16))
}

/// Card container. Use `ui.vertical` inside for stacked content.
pub fn card<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    card_frame()
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui)
        })
        .inner
}

/// Primary amber button: the one obvious action on a screen.
pub fn primary_button(ui: &mut Ui, text: impl Into<String>) -> Response {
    let button = egui::Button::new(
        RichText::new(text.into())
            .size(FONT_BODY)
            .strong()
            .color(BG),
    )
    .fill(AMBER)
    .stroke(Stroke::new(1.0, AMBER))
    .corner_radius(CornerRadius::same(RADIUS_CONTROL))
    .min_size(Vec2::new(0.0, 34.0));
    ui.add(button)
}

/// Secondary button on raised surfaces.
pub fn secondary_button(ui: &mut Ui, text: impl Into<String>) -> Response {
    let button = egui::Button::new(
        RichText::new(text.into())
            .size(FONT_BODY)
            .color(TEXT),
    )
    .fill(RAISED)
    .stroke(Stroke::new(1.0, BORDER_STRONG))
    .corner_radius(CornerRadius::same(RADIUS_CONTROL))
    .min_size(Vec2::new(0.0, 34.0));
    ui.add(button)
}

/// Subtle button for tertiary actions.
pub fn subtle_button(ui: &mut Ui, text: impl Into<String>) -> Response {
    let button = egui::Button::new(
        RichText::new(text.into())
            .size(FONT_BODY)
            .color(TEXT_SECONDARY),
    )
    .fill(Color32::TRANSPARENT)
    .stroke(Stroke::new(1.0, BORDER))
    .corner_radius(CornerRadius::same(RADIUS_CONTROL));
    ui.add(button)
}

/// Destructive action, muted red; turns solid when armed for the second click.
pub fn danger_button(ui: &mut Ui, text: impl Into<String>, armed: bool) -> Response {
    if armed {
        let button = egui::Button::new(
            RichText::new(text.into())
                .size(FONT_BODY)
                .strong()
                .color(BG),
        )
        .fill(RED)
        .stroke(Stroke::new(1.0, RED))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL));
        ui.add(button)
    } else {
        let button = egui::Button::new(RichText::new(text.into()).size(FONT_BODY).color(RED))
            .fill(RAISED)
            .stroke(Stroke::new(1.0, Color32::from_rgb(0x5A, 0x38, 0x3C)))
            .corner_radius(CornerRadius::same(RADIUS_CONTROL));
        ui.add(button)
    }
}

/// Selected row/button state: raised with amber edge and text.
pub fn selected_button(ui: &mut Ui, text: impl Into<String>, selected: bool) -> Response {
    let button = if selected {
        egui::Button::new(
            RichText::new(text.into())
                .size(FONT_BODY)
                .strong()
                .color(AMBER),
        )
        .fill(AMBER_SOFT)
        .stroke(Stroke::new(1.0, AMBER))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
    } else {
        egui::Button::new(
            RichText::new(text.into())
                .size(FONT_BODY)
                .color(TEXT_SECONDARY),
        )
        .fill(RAISED)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_CONTROL))
    };
    ui.add(button)
}

/// Compact status pill/badge with colored text and a subtle tinted fill.
pub fn badge(ui: &mut Ui, text: &str, color: Color32) -> Response {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 28);
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(
            color.r(),
            color.g(),
            color.b(),
            110,
        )))
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(FONT_CAPTION)
                    .strong()
                    .color(color),
            );
        })
        .response
}

/// Fixed-width, single-line label (optionally right aligned).
pub fn fixed_label(ui: &mut Ui, width: f32, text: RichText, right: bool) {
    let layout = if right {
        Layout::right_to_left(Align::Center)
    } else {
        Layout::left_to_right(Align::Center)
    };
    ui.allocate_ui_with_layout(Vec2::new(width, 22.0), layout, |ui| {
        ui.add(Label::new(text).truncate());
    });
}

/// Fixed-width mini bar for inline tables and feeds.
pub fn mini_bar(ui: &mut Ui, width: f32, fraction: f32, color: Color32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter();
    let radius = CornerRadius::same((height / 2.0).round().max(1.0) as u8);
    painter.rect_filled(rect, radius, BG);
    let clamped = fraction.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let mut filled = rect;
        filled.set_width((rect.width() * clamped).max(height.min(rect.width())));
        painter.rect_filled(filled, radius, color);
    }
}

/// A thin progress bar.
pub fn progress_bar(ui: &mut Ui, fraction: f32, color: Color32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter();
    let radius = CornerRadius::same((height / 2.0).round() as u8);
    painter.rect_filled(rect, radius, BG);
    let clamped = fraction.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let mut filled = rect;
        filled.set_width((rect.width() * clamped).max(height.min(rect.width())));
        painter.rect_filled(filled, radius, color);
    }
}

/// Small stat card with label, large value and optional detail line.
pub fn stat_card(ui: &mut Ui, label: &str, value: &str, detail: Option<&str>, accent: Color32) {
    card_frame()
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(92.0);
            ui.label(
                RichText::new(label.to_uppercase())
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new(value)
                    .size(FONT_HERO)
                    .strong()
                    .color(accent),
            );
            if let Some(detail) = detail {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(detail)
                        .size(FONT_CAPTION)
                        .color(TEXT_SECONDARY),
                );
            }
        });
}

/// One cell in a simple table row.
#[derive(Clone, Debug)]
pub struct Cell {
    pub text: String,
    pub color: Color32,
    pub right: bool,
    pub strong: bool,
}

impl Cell {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            color: TEXT,
            right: false,
            strong: false,
        }
    }

    pub fn colored(text: impl Into<String>, color: Color32) -> Self {
        Self {
            text: text.into(),
            color,
            right: false,
            strong: false,
        }
    }

    pub fn right(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            color: TEXT,
            right: true,
            strong: false,
        }
    }

    pub fn right_colored(text: impl Into<String>, color: Color32) -> Self {
        Self {
            text: text.into(),
            color,
            right: true,
            strong: false,
        }
    }

    pub fn strong(mut self) -> Self {
        self.strong = true;
        self
    }
}

/// Render a fixed-width table header using the given column widths.
pub fn table_header(ui: &mut Ui, widths: &[f32], headers: &[&str]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        for (width, header) in widths.iter().zip(headers.iter()) {
            let cell = Cell {
                text: (*header).to_string(),
                color: TEXT_MUTED,
                right: *width < 0.0,
                strong: false,
            };
            let w = width.abs();
            table_cell(ui, w, &cell, 11.0);
        }
    });
    ui.add_space(4.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, BORDER);
    ui.add_space(2.0);
}

/// Render one table row. Negative widths mean right-aligned numeric columns.
pub fn table_row(ui: &mut Ui, widths: &[f32], cells: &[Cell]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        for (width, cell) in widths.iter().zip(cells.iter()) {
            let w = width.abs();
            let align_right = cell.right || *width < 0.0;
            let mut cell = cell.clone();
            cell.right = align_right;
            table_cell(ui, w, &cell, FONT_BODY);
        }
    });
}

fn table_cell(ui: &mut Ui, width: f32, cell: &Cell, size: f32) {
    let height = 22.0;
    let mut text = RichText::new(cell.text.clone())
        .size(size)
        .color(cell.color);
    if cell.strong {
        text = text.strong();
    }
    let layout = if cell.right {
        Layout::right_to_left(Align::Center)
    } else {
        Layout::left_to_right(Align::Center)
    };
    ui.allocate_ui_with_layout(Vec2::new(width, height), layout, |ui| {
        ui.add(Label::new(text).truncate());
    });
}

/// Centered content column with a max width and comfortable side margins.
pub fn centered_column(ui: &mut Ui, max_width: f32, add_contents: impl FnOnce(&mut Ui)) {
    let available = ui.available_width();
    let side = ((available - max_width) / 2.0).max(24.0);
    let width = (available - side * 2.0).max(200.0).min(max_width);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(side);
        ui.vertical(|ui| {
            ui.set_width(width);
            add_contents(ui);
        });
    });
}

/// Draw a simple dot row for streaks. Filled dots use the accent color.
pub fn streak_dots(ui: &mut Ui, filled: usize, total: usize, color: Color32, radius: f32) {
    let total = total.max(1);
    let filled = filled.min(total);
    let spacing = radius * 2.0 + 6.0;
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(total as f32 * spacing, radius * 2.0 + 4.0), Sense::hover());
    let painter = ui.painter();
    for index in 0..total {
        let center = egui::pos2(rect.left() + radius + index as f32 * spacing, rect.center().y);
        if index < filled {
            painter.circle_filled(center, radius, color);
        } else {
            painter.circle_stroke(center, radius, Stroke::new(1.5, BORDER_STRONG));
        }
    }
}

/// Colored timing feedback helper.
pub fn timing_color(abs_delta_ms: f64) -> Color32 {
    if abs_delta_ms <= 15.0 {
        GREEN
    } else if abs_delta_ms <= 30.0 {
        YELLOW
    } else {
        RED
    }
}

/// Human label + arrow for a hit offset (negative = early, positive = late).
pub fn feedback_label(delta_ms: f64) -> String {
    let abs = delta_ms.abs();
    if abs < 0.5 {
        "Centered".to_string()
    } else if delta_ms < 0.0 {
        format!("{abs:.0} ms early")
    } else {
        format!("{abs:.0} ms late")
    }
}

/// Small rounded inline chip used for phase/status labels.
pub fn pill(ui: &mut Ui, text: &str, fg: Color32, fill: Color32) -> Response {
    Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(FONT_CAPTION).strong().color(fg));
        })
        .response
}

/// Thin horizontal divider.
pub fn divider(ui: &mut Ui) {
    ui.add_space(2.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, BORDER);
    ui.add_space(2.0);
}

/// Inline flash message (success or error). Returns true if it was error.
pub fn flash(ui: &mut Ui, ok: bool, text: &str) {
    let color = if ok { GREEN } else { RED };
    let prefix = if ok { "OK" } else { "!" };
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 22))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!("{prefix}  {text}"))
                    .size(13.0)
                    .color(color),
            );
        });
}

pub fn font_id_mono(size: f32) -> FontId {
    FontId::monospace(size)
}
