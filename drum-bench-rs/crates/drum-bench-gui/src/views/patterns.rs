//! Shared painters for drill pattern strips and library chart previews.

use crate::format;
use crate::theme;
use drum_bench_core::charts::model::{beats_per_bar, Chart};
use drum_bench_core::models::{DrillPattern, PatternStep};
use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Sense, Stroke, StrokeKind, Ui,
};
use std::f32::consts::TAU;

/// One row of the percussion legend.
#[derive(Debug, Clone, PartialEq)]
pub struct LegendRow {
    pub group: String,
    pub pad: String,
    pub label: String,
    pub notehead: &'static str,
    pub staff_position: &'static str,
    pub midi_note: i32,
}

fn lane_rank(group: &str, pad: &str) -> (u8, String, String) {
    let g = group.to_lowercase();
    let p = pad.to_lowercase();
    let rank = if g.contains("hihat") || p.contains("hihat") {
        0
    } else if g.contains("ride") || p.contains("ride") {
        1
    } else if g.contains("crash") || p.contains("crash") {
        2
    } else if g.contains("snare") || p.contains("snare") {
        3
    } else if g.contains("tom1") || p.contains("tom1") {
        4
    } else if g.contains("tom2") || p.contains("tom2") {
        5
    } else if g.contains("tom3") || p.contains("tom3") {
        6
    } else if g.contains("kick") || p.contains("kick") {
        9
    } else if g.contains("tom4") || p.contains("tom4") {
        7
    } else {
        8
    };
    (rank, g, p)
}

/// Distinct (group, pad) lanes used by a chart, ordered top-to-bottom.
pub fn chart_lanes(chart: &Chart) -> Vec<(String, String)> {
    let mut lanes: Vec<(String, String)> = Vec::new();
    for event in &chart.events {
        let key = (event.target_group.clone(), event.target_pad.clone());
        if !lanes.contains(&key) {
            lanes.push(key);
        }
    }
    lanes.sort_by_key(|(group, pad)| lane_rank(group, pad));
    lanes
}

/// Build the percussion legend for the pads that actually appear in a chart.
pub fn chart_legend(chart: &Chart) -> Vec<LegendRow> {
    let mut rows: Vec<LegendRow> = Vec::new();
    for event in &chart.events {
        if rows.iter().any(|row| {
            row.group == event.target_group
                && row.pad == event.target_pad
                && row.midi_note == event.midi_note
        }) {
            continue;
        }
        rows.push(LegendRow {
            group: event.target_group.clone(),
            pad: event.target_pad.clone(),
            label: format::pad_label(&event.target_group, &event.target_pad),
            notehead: format::notehead_for(&event.target_group, &event.target_pad),
            staff_position: format::staff_position_for(&event.target_group, &event.target_pad),
            midi_note: event.midi_note,
        });
    }
    rows.sort_by_key(|row| lane_rank(&row.group, &row.pad));
    rows
}

fn cell_fill(group: &str, accent: bool) -> Color32 {
    let color = format::group_color(group);
    let alpha = if accent { 78 } else { 42 };
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha).blend(theme::RAISED)
}

/// Per-bar visual lane grid preview of a chart.
pub fn chart_preview(ui: &mut Ui, chart: &Chart) {
    let lanes = chart_lanes(chart);
    if lanes.is_empty() {
        theme::secondary(ui, "No notes yet — import ASCII tab or a chart file, or edit the chart.");
        return;
    }
    let bars = chart.bars.max(1) as usize;
    let bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den);
    let subdivisions = chart.subdivisions_per_beat.max(1);
    let cols = ((bar_beats * subdivisions as f64).round() as usize).max(1);
    let max_bars_shown = 8usize;
    let shown = bars.min(max_bars_shown);
    let cell_w = 16.0_f32;
    let row_h = 17.0_f32;
    let label_w = 34.0_f32;
    let header_h = 18.0_f32;
    let pad = 6.0_f32;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(12.0, 12.0);
        for bar in 0..shown {
            let block_w = pad * 2.0 + label_w + cols as f32 * cell_w;
            let block_h = header_h + lanes.len() as f32 * row_h + pad * 2.0;
            let (rect, _) = ui.allocate_exact_size(vec2(block_w, block_h), Sense::hover());
            let painter = ui.painter();
            painter.rect_filled(rect, CornerRadius::same(8), theme::SURFACE);
            painter.rect_stroke(
                rect,
                CornerRadius::same(8),
                Stroke::new(1.0, theme::BORDER),
                StrokeKind::Inside,
            );
            let origin = pos2(rect.left() + pad, rect.top() + pad);
            painter.text(
                pos2(origin.x, origin.y),
                Align2::LEFT_TOP,
                format!("Bar {}", bar + 1),
                FontId::proportional(11.0),
                theme::TEXT_MUTED,
            );
            let grid_top = origin.y + header_h;
            let grid_left = origin.x + label_w;
            // Lane labels and grid cells.
            for (lane_index, (group, pad_name)) in lanes.iter().enumerate() {
                let y = grid_top + lane_index as f32 * row_h;
                painter.text(
                    pos2(origin.x + 2.0, y + row_h * 0.5),
                    Align2::LEFT_CENTER,
                    format::short_lane_label(group, pad_name),
                    FontId::proportional(11.0),
                    theme::TEXT_SECONDARY,
                );
                for col in 0..cols {
                    let cell = egui::Rect::from_min_size(
                        pos2(grid_left + col as f32 * cell_w, y),
                        vec2(cell_w - 2.0, row_h - 2.0),
                    );
                    painter.rect_filled(cell, CornerRadius::same(3), theme::RAISED);
                    if col % subdivisions as usize == 0 {
                        // Beat marker under the cell.
                        painter.line_segment(
                            [
                                pos2(cell.left() + 1.0, cell.bottom() + 1.5),
                                pos2(cell.right() - 1.0, cell.bottom() + 1.5),
                            ],
                            Stroke::new(1.0, theme::BORDER_STRONG),
                        );
                    }
                }
            }
            // Events.
            for event in chart.events.iter().filter(|event| event.bar as usize == bar) {
                let Some(lane_index) = lanes
                    .iter()
                    .position(|(g, p)| g == &event.target_group && p == &event.target_pad)
                else {
                    continue;
                };
                let col = ((event.beat_offset * subdivisions as f64).round() as i64)
                    .clamp(0, cols as i64 - 1) as usize;
                let x = grid_left + col as f32 * cell_w;
                let y = grid_top + lane_index as f32 * row_h;
                let cell = egui::Rect::from_min_size(pos2(x, y), vec2(cell_w - 2.0, row_h - 2.0));
                let accent = event.accent;
                painter.rect_filled(
                    cell,
                    CornerRadius::same(3),
                    cell_fill(&event.target_group, accent),
                );
                if accent {
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            pos2(cell.left() + 2.0, cell.bottom() - 2.5),
                            pos2(cell.right() - 2.0, cell.bottom() - 0.5),
                        ),
                        CornerRadius::same(1),
                        theme::AMBER,
                    );
                }
                let symbol = if event.ghost {
                    "g"
                } else if accent {
                    "X"
                } else if format::is_cymbal(&event.target_group, &event.target_pad) {
                    "x"
                } else {
                    "o"
                };
                let color = if event.ghost {
                    theme::TEXT_MUTED
                } else if accent {
                    theme::AMBER
                } else {
                    let group_color = format::group_color(&event.target_group);
                    if group_color == theme::TEXT_SECONDARY {
                        theme::TEXT
                    } else {
                        group_color
                    }
                };
                painter.text(
                    cell.center(),
                    Align2::CENTER_CENTER,
                    symbol,
                    FontId::proportional(12.0),
                    color,
                );
            }
        }
    });
    if bars > shown {
        ui.add_space(4.0);
        theme::caption(ui, format!("+ {} more bar(s) not shown", bars - shown));
    }
}

/// Whether a pattern step is a ghost note (quiet, unaccented stroke).
pub fn step_is_ghost(step: &PatternStep) -> bool {
    !step.accent && step.cue_velocity <= 40
}

/// Parse a step's sticking into a single prominent R/L/F letter.
pub fn normalize_sticking(step: &PatternStep) -> String {
    let g = step.target_group.to_lowercase();
    let p = step.target_pad.to_lowercase();
    let is_foot = g.contains("kick")
        || g == "bd"
        || p.contains("kick")
        || p.contains("hihat_pedal")
        || p.contains("hh_pedal")
        || p.contains("pedal");
    if let Some(ch) = step.sticking.trim().chars().next() {
        let upper = ch.to_ascii_uppercase();
        if matches!(upper, 'R' | 'L' | 'F') {
            return upper.to_string();
        }
    }
    if is_foot {
        "F".to_string()
    } else {
        "R".to_string()
    }
}

/// One stroke in the upcoming PadView queue.
#[derive(Debug, Clone, PartialEq)]
pub struct PadCue {
    /// Zero-based bar inside the pattern.
    pub bar_index: usize,
    /// Beats from the start of that bar (keeps subdivisions accurate).
    pub beat_in_bar: f64,
    /// Absolute position inside the pattern cycle, after wrapping.
    pub bar_offset_beats: f64,
    /// Beats ahead of the query position (>= 0, includes cycle wrap).
    pub lead_beats: f64,
    /// Prominent limb letter: `R`, `L` or `F`.
    pub sticking: String,
    pub group: String,
    pub pad: String,
    /// Short lane label such as `HH`, `SD`, `BD`.
    pub lane_label: String,
    /// Human-readable pad name such as `Snare (head)`.
    pub pad_label: String,
    pub color: Color32,
    pub accent: bool,
    pub ghost: bool,
    /// True when another selected stroke lands on the same beat.
    pub chord: bool,
    /// The first cue in the queue (current/next stroke).
    pub is_current: bool,
}

/// Convert a bar index and intra-bar fraction to absolute pattern beats.
pub fn pattern_position_beats(pattern: &DrillPattern, bar: usize, bar_fraction: f64) -> f64 {
    let bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    if !(bar_beats > 0.0) || !bar_beats.is_finite() {
        return 0.0;
    }
    let bars = pattern.bars.max(1) as usize;
    let bar = bar.min(bars - 1);
    let fraction = if bar_fraction.is_finite() {
        bar_fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    bar as f64 * bar_beats + fraction * bar_beats
}

fn effective_time(step: &PatternStep, position: f64, cycle_beats: f64) -> f64 {
    let mut t = step.bar_offset_beats;
    if t + 1e-9 < position {
        t += cycle_beats;
    }
    t
}

/// Select up to `count` upcoming strokes at or after `position_beats` in a
/// pattern, wrapping to the start of the pattern when the cycle ends.
///
/// Steps are ordered by actual occurrence time, then by drum-lane order for
/// chords. Exact duplicate steps are removed, and each step is shown at most
/// once per cycle (no repeated filler cards for very short patterns).
pub fn upcoming_cues(pattern: &DrillPattern, position_beats: f64, count: usize) -> Vec<PadCue> {
    if count == 0 || pattern.steps.is_empty() {
        return Vec::new();
    }
    let bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    let bars = pattern.bars.max(1) as usize;
    let cycle_beats = bar_beats * bars as f64;
    if !(bar_beats > 0.0)
        || !(cycle_beats > 0.0)
        || !bar_beats.is_finite()
        || !cycle_beats.is_finite()
    {
        return Vec::new();
    }
    let position = if position_beats.is_finite() {
        position_beats.rem_euclid(cycle_beats)
    } else {
        0.0
    };

    let mut steps: Vec<&PatternStep> = pattern
        .steps
        .iter()
        .filter(|step| {
            step.bar_offset_beats.is_finite()
                && step.bar_offset_beats >= 0.0
                && step.bar_offset_beats < cycle_beats
        })
        .collect();
    steps.sort_by(|left, right| {
        left.bar_offset_beats
            .partial_cmp(&right.bar_offset_beats)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                lane_rank(&left.target_group, &left.target_pad)
                    .0
                    .cmp(&lane_rank(&right.target_group, &right.target_pad).0)
            })
            .then_with(|| left.target_group.cmp(&right.target_group))
            .then_with(|| left.target_pad.cmp(&right.target_pad))
    });

    // Remove exact same-instant duplicates for the same pad.
    let mut unique: Vec<&PatternStep> = Vec::with_capacity(steps.len());
    let mut seen: Vec<(i64, String, String)> = Vec::new();
    for step in steps {
        let key = (
            (step.bar_offset_beats * 1_000_000.0).round() as i64,
            step.target_group.clone(),
            step.target_pad.clone(),
        );
        if seen.iter().any(|existing| existing == &key) {
            continue;
        }
        seen.push(key);
        unique.push(step);
    }

    let mut scheduled: Vec<(f64, usize)> = unique
        .iter()
        .enumerate()
        .map(|(index, step)| (effective_time(step, position, cycle_beats), index))
        .collect();
    scheduled.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let a = unique[left.1];
                let b = unique[right.1];
                lane_rank(&a.target_group, &a.target_pad)
                    .0
                    .cmp(&lane_rank(&b.target_group, &b.target_pad).0)
            })
            .then_with(|| left.1.cmp(&right.1))
    });

    scheduled
        .into_iter()
        .take(count)
        .enumerate()
        .map(|(out_index, (effective, unique_index))| {
            let step = unique[unique_index];
            let wrapped = if effective >= cycle_beats - 1e-9 {
                effective - cycle_beats
            } else {
                effective
            };
            let raw_bar = (wrapped / bar_beats).floor().max(0.0) as usize;
            let bar_index = raw_bar.min(bars - 1);
            let beat_in_bar = (wrapped - bar_index as f64 * bar_beats).clamp(0.0, bar_beats);
            let chord = unique
                .iter()
                .filter(|other| {
                    let t = effective_time(other, position, cycle_beats);
                    (t - effective).abs() <= 1e-6
                })
                .count()
                > 1;
            PadCue {
                bar_index,
                beat_in_bar,
                bar_offset_beats: wrapped,
                lead_beats: (effective - position).max(0.0),
                sticking: normalize_sticking(step),
                group: step.target_group.clone(),
                pad: step.target_pad.clone(),
                lane_label: format::short_lane_label(&step.target_group, &step.target_pad),
                pad_label: format::pad_label(&step.target_group, &step.target_pad),
                color: format::group_color(&step.target_group),
                accent: step.accent,
                ghost: step_is_ghost(step),
                chord,
                is_current: out_index == 0,
            }
        })
        .collect()
}

fn mix_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

fn fit_label(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn paint_pad_cue(ui: &Ui, rect: egui::Rect, cue: &PadCue, now_ns: i64) {
    let painter = ui.painter();
    let phase = (now_ns.rem_euclid(1_000_000_000) as f32 / 1_000_000_000.0) * TAU;
    let pulse = 0.5 + 0.5 * (phase * 0.75).sin();
    let base = if cue.ghost {
        theme::SURFACE
    } else {
        theme::RAISED
    };
    let fill = if cue.is_current {
        mix_color(
            base,
            cue.color,
            if cue.ghost { 0.05 } else { 0.10 + 0.05 * pulse },
        )
    } else {
        base
    };
    painter.rect_filled(rect, CornerRadius::same(10), fill);
    if cue.is_current {
        let glow = rect.expand(1.0 + 2.0 * pulse);
        painter.rect_stroke(
            glow,
            CornerRadius::same(12),
            Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(
                    cue.color.r(),
                    cue.color.g(),
                    cue.color.b(),
                    (40.0 + 70.0 * pulse) as u8,
                ),
            ),
            StrokeKind::Outside,
        );
        let border = if cue.accent {
            theme::AMBER
        } else {
            mix_color(cue.color, theme::TEXT, 0.15 + 0.25 * pulse)
        };
        painter.rect_stroke(
            rect,
            CornerRadius::same(10),
            Stroke::new(2.0, border),
            StrokeKind::Inside,
        );
    } else {
        let border = if cue.accent {
            mix_color(theme::BORDER, theme::AMBER, 0.45)
        } else {
            theme::BORDER
        };
        painter.rect_stroke(
            rect,
            CornerRadius::same(10),
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
    }

    let stripe_color = if cue.ghost {
        theme::TEXT_MUTED
    } else {
        cue.color
    };
    painter.rect_filled(
        egui::Rect::from_min_max(
            pos2(rect.left() + 10.0, rect.top() + 4.0),
            pos2(rect.right() - 10.0, rect.top() + 7.0),
        ),
        CornerRadius::same(2),
        stripe_color,
    );

    let top_y = rect.top() + 11.0;
    let label = if cue.is_current {
        if cue.lead_beats <= 0.001 {
            "NOW"
        } else {
            "NEXT"
        }
    } else {
        "UPCOMING"
    };
    painter.text(
        pos2(rect.left() + 10.0, top_y),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(9.0),
        if cue.is_current {
            theme::AMBER
        } else {
            theme::TEXT_MUTED
        },
    );
    painter.text(
        pos2(rect.right() - 10.0, top_y),
        Align2::RIGHT_TOP,
        format!("B{} {:.2}", cue.bar_index + 1, cue.beat_in_bar),
        FontId::monospace(9.0),
        theme::TEXT_MUTED,
    );

    let card_h = rect.height();
    let stick_color = if cue.ghost {
        theme::TEXT_MUTED
    } else if cue.color == theme::TEXT_SECONDARY {
        theme::TEXT
    } else {
        cue.color
    };
    let stick_size = (rect.width() * 0.36).clamp(28.0, 46.0);
    painter.text(
        pos2(rect.center().x, rect.top() + card_h * 0.36),
        Align2::CENTER_CENTER,
        &cue.sticking,
        FontId::proportional(stick_size),
        stick_color,
    );
    painter.text(
        pos2(rect.center().x, rect.top() + card_h * 0.58),
        Align2::CENTER_CENTER,
        &cue.lane_label,
        FontId::proportional(18.0),
        stripe_color,
    );
    painter.text(
        pos2(rect.center().x, rect.top() + card_h * 0.72),
        Align2::CENTER_CENTER,
        fit_label(&cue.pad_label, 16),
        FontId::proportional(10.0),
        theme::TEXT_SECONDARY,
    );

    let mut tags: Vec<(&str, Color32)> = Vec::new();
    if cue.accent {
        tags.push(("ACCENT", theme::AMBER));
    }
    if cue.ghost {
        tags.push(("GHOST", theme::TEXT_MUTED));
    }
    if cue.chord {
        tags.push(("CHORD", theme::TEAL));
    }
    if !tags.is_empty() {
        let text = tags
            .iter()
            .map(|(tag, _)| *tag)
            .collect::<Vec<_>>()
            .join(" · ");
        painter.text(
            pos2(rect.center().x, rect.bottom() - 13.0),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(8.5),
            tags[0].1,
        );
    }
}

/// Upcoming-stroke PadView: large limb/sticking cards for the next strokes.
///
/// `status` renders a small badge (count-in, paused, finished, etc.) and is
/// also shown alongside the empty-pattern message when there are no cues.
pub fn pad_view(
    ui: &mut Ui,
    pattern: &DrillPattern,
    position_beats: f64,
    count: usize,
    now_ns: i64,
    status: Option<(&str, Color32)>,
) {
    ui.horizontal(|ui| {
        theme::field_label(ui, "Pad view · upcoming strokes");
        if let Some((text, color)) = status {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::badge(ui, text, color);
            });
        }
    });
    ui.add_space(4.0);

    let cues = if pattern.steps.is_empty() {
        Vec::new()
    } else {
        upcoming_cues(pattern, position_beats, count)
    };
    if cues.is_empty() {
        let (rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width().max(200.0), 62.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(10), theme::SURFACE);
        painter.rect_stroke(
            rect,
            CornerRadius::same(10),
            Stroke::new(1.0, theme::BORDER),
            StrokeKind::Inside,
        );
        let message = if pattern.steps.is_empty() {
            "No steps in this pattern — choose a pattern or chart to see upcoming sticking cues."
        } else {
            "No upcoming strokes — the pattern is complete. Press Space to run it again."
        };
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            message,
            FontId::proportional(13.0),
            theme::TEXT_SECONDARY,
        );
        return;
    }

    let n = cues.len() as f32;
    let available = ui.available_width().max(200.0);
    let gap = 10.0_f32;
    let card_w = if n > 0.0 {
        ((available - gap * (n - 1.0)) / n).clamp(88.0, 148.0)
    } else {
        148.0
    };
    let card_h = if card_w >= 118.0 { 148.0 } else { 138.0 };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(gap, 8.0);
        for cue in &cues {
            let (rect, _) = ui.allocate_exact_size(vec2(card_w, card_h), Sense::hover());
            paint_pad_cue(ui, rect, cue, now_ns);
        }
    });
    ui.add_space(4.0);
    theme::caption(
        ui,
        "R / L / F sticking · amber = accent · dimmed = ghost · pulsing card = next stroke",
    );
}

/// Live drill pattern strip: lanes are rows, time flows left to right across
/// all bars. The current bar/column is highlighted while listening or playing.
pub fn pattern_strip(ui: &mut Ui, pattern: &DrillPattern, highlight: Option<(usize, usize)>) {
    if pattern.steps.is_empty() {
        theme::secondary(ui, "This pattern has no steps to display.");
        return;
    }
    let mut lanes: Vec<(String, String)> = Vec::new();
    for step in &pattern.steps {
        let key = (step.target_group.clone(), step.target_pad.clone());
        if !lanes.contains(&key) {
            lanes.push(key);
        }
    }
    lanes.sort_by_key(|(group, pad)| lane_rank(group, pad));

    let bars = pattern.bars.max(1) as usize;
    let bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den);
    let subdivisions = pattern.subdivisions_per_beat.max(1);
    let cols_per_bar = ((bar_beats * subdivisions as f64).round() as usize).max(1);
    let total_cols = cols_per_bar * bars;
    let label_w = 38.0_f32;
    let bar_gap = 10.0_f32;
    let header_h = 18.0_f32;
    let row_h = 26.0_f32;
    // Look up steps per (bar, lane, column).
    let mut grid: Vec<Vec<Vec<Option<&PatternStep>>>> =
        vec![vec![vec![None; cols_per_bar]; lanes.len()]; bars];
    for step in &pattern.steps {
        let bar = if bar_beats > 0.0 {
            (step.bar_offset_beats / bar_beats).floor().max(0.0) as usize
        } else {
            0
        };
        if bar >= bars {
            continue;
        }
        let local_beats = step.bar_offset_beats - bar as f64 * bar_beats;
        let col = ((local_beats * subdivisions as f64).round() as i64)
            .clamp(0, cols_per_bar as i64 - 1) as usize;
        let Some(lane_index) = lanes
            .iter()
            .position(|(g, p)| g == &step.target_group && p == &step.target_pad)
        else {
            continue;
        };
        if grid[bar][lane_index][col].is_none() {
            grid[bar][lane_index][col] = Some(step);
        }
    }

    let available = ui.available_width().max(200.0);
    let fixed = label_w + bar_gap * (bars.saturating_sub(1)) as f32 + 8.0;
    let cell_w = ((available - fixed) / total_cols as f32).clamp(9.0, 20.0);
    let total_w = fixed + total_cols as f32 * cell_w;
    let total_h = header_h + lanes.len() as f32 * row_h + 4.0;

    let paint = |ui: &mut Ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(total_w, total_h), Sense::hover());
        let painter = ui.painter();
        let origin = rect.min;
        // Lane labels.
        for (lane_index, (group, pad)) in lanes.iter().enumerate() {
            let y = origin.y + header_h + lane_index as f32 * row_h + row_h * 0.5;
            painter.text(
                pos2(origin.x, y),
                Align2::LEFT_CENTER,
                format::short_lane_label(group, pad),
                FontId::proportional(11.0),
                theme::TEXT_SECONDARY,
            );
            let dot_color = format::group_color(group);
            painter.circle_filled(
                pos2(origin.x + label_w - 10.0, y),
                3.0,
                dot_color,
            );
        }
        let bar_w = cols_per_bar as f32 * cell_w;
        for bar in 0..bars {
            let bar_x = origin.x + label_w + bar as f32 * (bar_w + bar_gap);
            let active_bar = highlight.map_or(false, |(h_bar, _)| h_bar == bar);
            painter.text(
                pos2(bar_x + bar_w * 0.5, origin.y + 8.0),
                Align2::CENTER_CENTER,
                format!("Bar {}", bar + 1),
                FontId::proportional(11.0),
                if active_bar { theme::AMBER } else { theme::TEXT_MUTED },
            );
            for col in 0..cols_per_bar {
                let x = bar_x + col as f32 * cell_w;
                if col % subdivisions as usize == 0 {
                    // Beat divider.
                    painter.line_segment(
                        [
                            pos2(x, origin.y + header_h - 3.0),
                            pos2(x, origin.y + total_h - 4.0),
                        ],
                        Stroke::new(1.0, theme::BORDER_STRONG),
                    );
                }
                for lane_index in 0..lanes.len() {
                    let y = origin.y + header_h + lane_index as f32 * row_h;
                    let cell = egui::Rect::from_min_size(
                        pos2(x + 1.0, y + 2.0),
                        vec2(cell_w - 2.0, row_h - 4.0),
                    );
                    painter.rect_filled(cell, CornerRadius::same(4), theme::RAISED);
                    if let Some(step) = grid[bar][lane_index][col] {
                        let ghost = !step.accent && step.cue_velocity <= 40;
                        painter.rect_filled(
                            cell,
                            CornerRadius::same(4),
                            cell_fill(&step.target_group, step.accent),
                        );
                        if step.accent {
                            painter.rect_filled(
                                egui::Rect::from_min_max(
                                    pos2(cell.left() + 2.0, cell.bottom() - 3.0),
                                    pos2(cell.right() - 2.0, cell.bottom() - 1.0),
                                ),
                                CornerRadius::same(1),
                                theme::AMBER,
                            );
                        }
                        let letter = if step.sticking.is_empty() {
                            format::short_lane_label(&step.target_group, &step.target_pad)
                        } else {
                            step.sticking.clone()
                        };
                        let color = if step.accent {
                            theme::AMBER
                        } else if ghost {
                            theme::TEXT_MUTED
                        } else {
                            theme::TEXT
                        };
                        painter.text(
                            cell.center(),
                            Align2::CENTER_CENTER,
                            letter,
                            FontId::proportional(if cell_w < 13.0 { 9.0 } else { 11.0 }),
                            color,
                        );
                    }
                }
            }
            if let Some((h_bar, h_col)) = highlight {
                if h_bar == bar && h_col < cols_per_bar {
                    let x = bar_x + h_col as f32 * cell_w;
                    let rect = egui::Rect::from_min_size(
                        pos2(x, origin.y + header_h - 2.0),
                        vec2(cell_w, total_h - header_h + 2.0 - 6.0),
                    );
                    painter.rect_filled(
                        rect,
                        CornerRadius::same(4),
                        Color32::from_rgba_unmultiplied(0x4F, 0xB3, 0xBF, 36),
                    );
                    painter.rect_stroke(
                        rect,
                        CornerRadius::same(4),
                        Stroke::new(1.5, theme::TEAL),
                        StrokeKind::Inside,
                    );
                }
            }
        }
    };

    if total_w > available + 0.5 {
        egui::ScrollArea::horizontal()
            .id_salt("pattern_strip_scroll")
            .show(ui, |ui| paint(ui));
    } else {
        paint(ui);
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn step(
        offset: f64,
        group: &str,
        pad: &str,
        sticking: &str,
        accent: bool,
        velocity: i32,
    ) -> PatternStep {
        PatternStep {
            bar_offset_beats: offset,
            subdivision_index: 0,
            target_group: group.to_string(),
            target_pad: pad.to_string(),
            sticking: sticking.to_string(),
            accent,
            midi_note: 38,
            cue_velocity: velocity,
        }
    }

    fn pattern(
        bars: i32,
        num: i32,
        den: i32,
        subdivisions: i32,
        steps: Vec<PatternStep>,
    ) -> DrillPattern {
        DrillPattern {
            name: "test".to_string(),
            description: "test pattern".to_string(),
            time_sig_num: num,
            time_sig_den: den,
            subdivisions_per_beat: subdivisions,
            bars,
            level: 1,
            steps,
        }
    }

    #[test]
    fn position_beats_respects_bars_and_fraction() {
        let p = pattern(2, 4, 4, 4, Vec::new());
        assert!((pattern_position_beats(&p, 0, 0.0) - 0.0).abs() < 1e-9);
        assert!((pattern_position_beats(&p, 0, 0.5) - 2.0).abs() < 1e-9);
        assert!((pattern_position_beats(&p, 1, 0.25) - 5.0).abs() < 1e-9);
        // Out-of-range bars/fractions clamp cleanly.
        assert!((pattern_position_beats(&p, 99, 0.5) - 6.0).abs() < 1e-9);
        assert!((pattern_position_beats(&p, 0, -2.0) - 0.0).abs() < 1e-9);
        // 3/4 bars are three beats long.
        let waltz = pattern(2, 3, 4, 4, Vec::new());
        assert!((pattern_position_beats(&waltz, 1, 0.5) - 4.5).abs() < 1e-9);
    }

    #[test]
    fn empty_pattern_and_zero_count_return_nothing() {
        let p = pattern(2, 4, 4, 4, Vec::new());
        assert!(upcoming_cues(&p, 0.0, 5).is_empty());
        let one = pattern(
            1,
            4,
            4,
            4,
            vec![step(0.0, "snare", "snare_head", "R", false, 76)],
        );
        assert!(upcoming_cues(&one, 0.0, 0).is_empty());
        // Short patterns do not repeat the same step as confusing filler.
        let cues = upcoming_cues(&one, 0.0, 6);
        assert_eq!(cues.len(), 1);
    }

    #[test]
    fn beginning_orders_steps_chords_accents_and_ghosts() {
        let p = pattern(
            2,
            4,
            4,
            4,
            vec![
                // Deliberately unsorted input to prove ordering.
                step(4.0, "ride", "ride_bow", "R", false, 76),
                step(1.0, "hihat", "hihat_closed", "R", false, 76),
                step(0.25, "snare", "snare_head", "L", false, 32),
                step(0.0, "kick", "kick", "F", false, 104),
                step(0.0, "snare", "snare_head", "R", true, 112),
                step(7.75, "crash", "crash1_bow", "R", true, 112),
            ],
        );
        let cues = upcoming_cues(&p, 0.0, 4);
        assert_eq!(cues.len(), 4);
        // Snare then kick chord on beat 0 (lane order puts snare first).
        assert_eq!(cues[0].lane_label, "SD");
        assert_eq!(cues[0].sticking, "R");
        assert!(cues[0].accent && !cues[0].ghost);
        assert!(cues[0].chord);
        assert!(cues[0].is_current);
        assert_eq!(cues[0].color, format::group_color("snare"));
        assert_eq!(cues[0].pad_label, "Snare (head)");
        assert_eq!(cues[1].lane_label, "BD");
        assert_eq!(cues[1].sticking, "F");
        assert!(cues[1].chord);
        assert!(!cues[1].is_current);
        assert_eq!(cues[1].lead_beats, 0.0);
        // Ghost 16th follows.
        assert_eq!(cues[2].sticking, "L");
        assert!(cues[2].ghost && !cues[2].accent);
        assert!(!cues[2].chord);
        assert!((cues[2].beat_in_bar - 0.25).abs() < 1e-9);
        assert!((cues[2].lead_beats - 0.25).abs() < 1e-9);
        // Then beat 2 hi-hat.
        assert_eq!(cues[3].lane_label, "HH");
        assert!((cues[3].beat_in_bar - 1.0).abs() < 1e-9);
        assert!((cues[3].lead_beats - 1.0).abs() < 1e-9);
    }

    #[test]
    fn mid_bar_selection_continues_into_next_bar() {
        let p = pattern(
            2,
            4,
            4,
            4,
            vec![
                step(0.0, "hihat", "hihat_closed", "R", false, 76),
                step(1.0, "snare", "snare_head", "L", false, 76),
                step(4.0, "ride", "ride_bow", "R", false, 76),
                step(7.75, "crash", "crash1_bow", "R", false, 76),
            ],
        );
        let position = pattern_position_beats(&p, 0, 0.5); // beat 2.0
        let cues = upcoming_cues(&p, position, 3);
        assert_eq!(cues.len(), 3);
        assert_eq!(cues[0].bar_index, 1);
        assert_eq!(cues[0].lane_label, "RD");
        assert!((cues[0].beat_in_bar - 0.0).abs() < 1e-9);
        assert!((cues[0].lead_beats - 2.0).abs() < 1e-9);
        assert_eq!(cues[1].bar_index, 1);
        assert_eq!(cues[1].lane_label, "CC");
        assert!((cues[1].beat_in_bar - 3.75).abs() < 1e-9);
        assert!((cues[1].lead_beats - 5.75).abs() < 1e-9);
    }

    #[test]
    fn near_end_selection_wraps_to_pattern_start() {
        let p = pattern(
            2,
            4,
            4,
            4,
            vec![
                step(0.0, "snare", "snare_head", "R", true, 112),
                step(0.0, "kick", "kick", "F", false, 104),
                step(0.25, "snare", "snare_head", "L", false, 32),
                step(7.75, "crash", "crash1_bow", "R", true, 112),
            ],
        );
        let cues = upcoming_cues(&p, 7.9, 3);
        assert_eq!(cues.len(), 3);
        // Crash at 7.75 is already past; next is wrapped bar 0 beat 0 chord.
        assert_eq!(cues[0].lane_label, "SD");
        assert_eq!(cues[0].bar_index, 0);
        assert!((cues[0].beat_in_bar - 0.0).abs() < 1e-9);
        assert!((cues[0].lead_beats - 0.1).abs() < 1e-9);
        assert!(cues[0].chord);
        assert_eq!(cues[1].lane_label, "BD");
        assert!(cues[1].chord);
        assert_eq!(cues[2].sticking, "L");
        assert!((cues[2].lead_beats - 0.35).abs() < 1e-9);
    }

    #[test]
    fn exact_onset_is_included_and_negative_position_wraps() {
        let p = pattern(
            1,
            4,
            4,
            4,
            vec![
                step(0.0, "snare", "snare_head", "R", false, 76),
                step(0.5, "snare", "snare_head", "L", false, 76),
                step(1.0, "kick", "kick", "F", false, 104),
            ],
        );
        let cues = upcoming_cues(&p, 0.5, 2);
        assert_eq!(cues[0].sticking, "L");
        assert_eq!(cues[0].lead_beats, 0.0);
        // "NOW" label is used by the painter when lead_beats <= 0.001.
        let wrapped = upcoming_cues(&p, -0.25, 1);
        assert_eq!(wrapped[0].sticking, "R");
        assert!((wrapped[0].lead_beats - 0.25).abs() < 1e-9);
    }

    #[test]
    fn time_signature_subdivisions_and_three_four_wrap() {
        let p = pattern(
            2,
            3,
            4,
            8,
            vec![
                step(0.0, "hihat", "hihat_closed", "R", false, 76),
                step(0.125, "snare", "snare_head", "L", false, 76),
                step(3.0, "kick", "kick", "F", false, 104),
            ],
        );
        let position = pattern_position_beats(&p, 0, 0.05 / 3.0);
        assert!((position - 0.05).abs() < 1e-9);
        let cues = upcoming_cues(&p, position, 3);
        assert_eq!(cues[0].sticking, "L");
        assert_eq!(cues[0].bar_index, 0);
        assert!((cues[0].beat_in_bar - 0.125).abs() < 1e-9);
        assert!((cues[0].lead_beats - 0.075).abs() < 1e-9);
        assert_eq!(cues[1].sticking, "F");
        assert_eq!(cues[1].bar_index, 1);
        assert!((cues[1].lead_beats - 2.95).abs() < 1e-9);
        // Wraps back to beat 0 of bar 0 after 6-beat cycle.
        assert_eq!(cues[2].sticking, "R");
        assert_eq!(cues[2].bar_index, 0);
        assert!((cues[2].lead_beats - 5.95).abs() < 1e-9);
    }

    #[test]
    fn duplicate_steps_are_removed_and_sticking_fallbacks_work() {
        let p = pattern(
            1,
            4,
            4,
            4,
            vec![
                step(0.0, "snare", "snare_head", "r", false, 76),
                step(0.0, "snare", "snare_head", "R", false, 76),
                step(1.0, "kick", "kick", "", false, 76),
                step(2.0, "hihat", "hihat_closed", "x", false, 76),
            ],
        );
        let cues = upcoming_cues(&p, 0.0, 10);
        assert_eq!(cues.len(), 3);
        assert_eq!(cues[0].sticking, "R");
        assert_eq!(cues[1].sticking, "F");
        // Unknown sticking on a hand pad falls back to R.
        assert_eq!(cues[2].sticking, "R");
        assert!(step_is_ghost(&step(
            0.0,
            "snare",
            "snare_head",
            "R",
            false,
            40
        )));
        assert!(!step_is_ghost(&step(
            0.0,
            "snare",
            "snare_head",
            "R",
            true,
            40
        )));
        assert!(!step_is_ghost(&step(
            0.0,
            "snare",
            "snare_head",
            "R",
            false,
            41
        )));
    }
}
