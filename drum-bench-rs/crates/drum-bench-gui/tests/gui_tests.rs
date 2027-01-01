//! Headless functional and rendering tests for the drum-bench GUI.

use drum_bench_core::charts::compile::{compile_chart, slice_pattern};
use drum_bench_core::charts::model::Chart;
use drum_bench_core::engine::DrillPhase;
use drum_bench_core::models::{
    ChokeEvent, ClickPattern, DrillBarResult, HitEvent, MidiEvent, PedalEvent, SessionSummary,
};
use drum_bench_gui::app::{
    DrillSource, DrumBenchApp, Screen, MONITOR_AUTOSAVE_INTERVAL_NS, MONITOR_IDLE_FLUSH_NS,
};
use drum_bench_gui::settings::{GuiSettings, PLAYALONG_LOOP_MAX_S, UI_SCALE_MAX};
use drum_bench_gui::views::progress::compute_chart_progress;
use drum_bench_midi::{MidiInputBackend, MidiListener, RawMidiCallback};
use drum_bench_storage::SessionRecord;
use eframe::egui::{self, Event, Key, Modifiers, Pos2, RawInput, Rect, Vec2};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

const WIDTH: f32 = 1280.0;
const HEIGHT: f32 = 900.0;

fn make_app() -> (tempfile::TempDir, DrumBenchApp) {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("config").join("gui_settings.json");
    let app = DrumBenchApp::with_paths(&db, &config);
    (dir, app)
}

fn raw_input(time: f64, events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(WIDTH, HEIGHT))),
        time: Some(time),
        events,
        ..Default::default()
    }
}

/// Render one full frame of the app with a headless egui context.
fn draw_frame(ctx: &egui::Context, app: &mut DrumBenchApp, time: f64) {
    let output = ctx.run_ui(raw_input(time, Vec::new()), |ui| {
        app.draw(ui);
    });
    output.drop_without_applying_deltas();
}

fn collect_shape_text(shape: &egui::Shape, texts: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(text) => texts.push(text.galley.text().to_string()),
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                collect_shape_text(shape, texts);
            }
        }
        _ => {}
    }
}

fn collect_output_texts(output: &egui::FullOutput) -> Vec<String> {
    let mut texts = Vec::new();
    for clipped in &output.shapes {
        collect_shape_text(&clipped.shape, &mut texts);
    }
    texts
}

fn render(app: &mut DrumBenchApp) {
    let ctx = egui::Context::default();
    draw_frame(&ctx, app, 0.0);
    draw_frame(&ctx, app, 0.1);
}

fn render_texts(app: &mut DrumBenchApp) -> Vec<String> {
    let ctx = egui::Context::default();
    draw_frame(&ctx, app, 0.0);
    let output = ctx.run_ui(raw_input(0.1, Vec::new()), |ui| {
        app.draw(ui);
    });
    let texts = collect_output_texts(&output);
    output.drop_without_applying_deltas();
    texts
}

fn write_pcm16_wav(path: &std::path::Path, channels: u16, sample_rate: u32, samples: &[f32]) {
    use std::io::Write;
    assert_eq!(samples.len() % channels as usize, 0);
    let data_len = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let int = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        bytes.extend_from_slice(&int.to_le_bytes());
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&bytes).unwrap();
}

fn key_event(key: Key) -> Event {
    Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }
}

fn press_key(app: &mut DrumBenchApp, key: Key) {
    let ctx = egui::Context::default();
    let output = ctx.run_ui(raw_input(0.0, vec![key_event(key)]), |ui| {
        app.draw(ui);
    });
    output.drop_without_applying_deltas();
}

const ONE_BAR_TAB: &str = "\
NAME: Test Beat
M: 4/4
BPM: 100
SUB: 4
HH|x-x-x-x-x-x-x-x-|
SD|----o-------o---|
BD|o-------o-------|
";

// ---------------------------------------------------------------------------
// Construction, navigation, stage
// ---------------------------------------------------------------------------

#[test]
fn constructs_with_temp_store_and_defaults() {
    let (_dir, app) = make_app();
    assert!(app.store_warning.is_none());
    assert_eq!(app.screen, Screen::Monitor);
    assert!(app.settings.mock_mode);
    assert_eq!(app.settings.profile, "roland_default");
    assert_eq!(app.profile.name, "roland_default");
    assert!(app.library.charts.is_empty());
    // The demo drummer is opt-in; nothing runs until started or a kit connects.
    assert!(!app.monitor.demo_running);
    assert!(!app.is_live());
    assert!(app.mock_active());
    assert!(app.db_label.ends_with("sessions.db"));
}

#[test]
fn screen_navigation_methods_and_keyboard() {
    let (_dir, mut app) = make_app();
    for screen in Screen::ALL {
        app.set_screen(screen);
        assert_eq!(app.screen, screen);
    }
    assert_eq!(Screen::ALL.len(), 7);
    assert_eq!(Screen::PlayAlong.index(), 7);
    assert_eq!(Screen::PlayAlong.title(), "Play-Along");
    app.set_screen(Screen::Progress);
    press_key(&mut app, Key::Num4);
    assert_eq!(app.screen, Screen::Library);
    press_key(&mut app, Key::Num2);
    assert_eq!(app.screen, Screen::Drill);
    press_key(&mut app, Key::Num3);
    assert_eq!(app.screen, Screen::Routine);
    press_key(&mut app, Key::Num1);
    assert_eq!(app.screen, Screen::Monitor);
    press_key(&mut app, Key::Num6);
    assert_eq!(app.screen, Screen::Settings);
    press_key(&mut app, Key::Num7);
    assert_eq!(app.screen, Screen::PlayAlong);
    press_key(&mut app, Key::Num5);
    assert_eq!(app.screen, Screen::Progress);
}

#[test]
fn stage_mode_toggles_by_method_and_shortcut() {
    let (_dir, mut app) = make_app();
    assert!(!app.stage_mode);
    app.toggle_stage();
    assert!(app.stage_mode);
    app.set_stage(false);
    assert!(!app.stage_mode);
    press_key(&mut app, Key::S);
    assert!(app.stage_mode);
    // Stage mode renders without nav/footer.
    render(&mut app);
    press_key(&mut app, Key::Escape);
    assert!(!app.stage_mode);
    press_key(&mut app, Key::S);
    assert!(app.stage_mode);
    press_key(&mut app, Key::S);
    assert!(!app.stage_mode);
    // Space on Monitor toggles the demo.
    let before = app.monitor.demo_running;
    press_key(&mut app, Key::Space);
    assert_eq!(app.monitor.demo_running, !before);
    press_key(&mut app, Key::Space);
    assert_eq!(app.monitor.demo_running, before);
}

#[test]
fn store_open_failure_falls_back_to_memory_with_warning() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("directory-not-db");
    std::fs::create_dir_all(&bad_db).unwrap();
    let config = dir.path().join("config.json");
    let mut app = DrumBenchApp::with_paths(&bad_db, &config);
    assert!(app.store_warning.is_some());
    assert!(app.db_label.contains("in-memory"));
    app.quick_start_demo_chart().unwrap();
    assert_eq!(app.library.charts.len(), 1);
    app.set_screen(Screen::Settings);
    render(&mut app);
    app.set_screen(Screen::Library);
    render(&mut app);
}

// ---------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------

#[test]
fn quick_start_demo_and_ascii_import_save_to_store() {
    let (_dir, mut app) = make_app();
    let id = app.quick_start_demo_chart().unwrap();
    assert_eq!(id, "demo-rock-groove");
    let stored = app.store.get_chart(&id).unwrap().unwrap();
    assert_eq!(stored.name, "Demo rock groove");
    assert_eq!(stored.bars, 4);
    assert!(stored.events.len() >= 24);
    assert_eq!(app.library.charts.len(), 1);
    assert_eq!(app.library.selected_id.as_deref(), Some("demo-rock-groove"));
    assert_eq!(
        app.progress.selected_chart.as_deref(),
        Some("demo-rock-groove")
    );

    // Calling quick start again is idempotent.
    let again = app.quick_start_demo_chart().unwrap();
    assert_eq!(again, id);
    assert_eq!(app.store.list_charts().unwrap().len(), 1);

    // Import custom ASCII with metadata.
    let custom = app
        .import_ascii_chart(
            ONE_BAR_TAB,
            "Test Beat",
            "Book A",
            Some(12),
            "practice slowly",
        )
        .unwrap();
    assert_eq!(custom, "test-beat");
    let chart = app.store.get_chart("test-beat").unwrap().unwrap();
    assert_eq!(chart.name, "Test Beat");
    assert_eq!(chart.book, "Book A");
    assert_eq!(chart.page, Some(12));
    assert_eq!(chart.notes, "practice slowly");
    assert_eq!(chart.bars, 1);
    assert!(!chart.events.is_empty());
    assert_eq!(app.selected_chart().unwrap().id, "test-beat");

    // Duplicate ids are rejected with inline feedback.
    let err = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "", None, "")
        .unwrap_err();
    assert!(err.to_lowercase().contains("already exists"), "{err}");
    assert!(app.library.flash.as_ref().map_or(false, |flash| !flash.ok));

    // Empty and malformed input are rejected.
    assert!(app
        .import_ascii_chart("   ", "Empty", "", None, "")
        .is_err());
    assert!(app
        .import_ascii_chart("not a drum tab at all", "Bad", "", None, "")
        .is_err());
    // A new name with valid tab succeeds.
    let bad_ok = app
        .import_ascii_chart(ONE_BAR_TAB, "Bad", "", None, "")
        .unwrap();
    assert_eq!(bad_ok, "bad");
}

#[test]
fn edit_and_delete_chart_in_store() {
    let (_dir, mut app) = make_app();
    app.quick_start_demo_chart().unwrap();
    let id = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(2), "old notes")
        .unwrap();
    assert_eq!(app.library.selected_id.as_deref(), Some(id.as_str()));
    app.select_chart("demo-rock-groove");
    assert_eq!(app.library.edit_for.as_deref(), Some("demo-rock-groove"));
    assert_eq!(app.library.edit.name, "Demo rock groove");
    app.select_chart("test-beat");

    // Valid edit.
    let mut draft = app.library.edit.clone();
    draft.name = "Renamed Beat".to_string();
    draft.description = "A steady one-bar groove".to_string();
    draft.book = "Book B".to_string();
    draft.page = "7".to_string();
    draft.notes = "new notes".to_string();
    app.update_selected_chart(&draft).unwrap();
    let stored = app.store.get_chart("test-beat").unwrap().unwrap();
    assert_eq!(stored.name, "Renamed Beat");
    assert_eq!(stored.description, "A steady one-bar groove");
    assert_eq!(stored.book, "Book B");
    assert_eq!(stored.page, Some(7));
    assert_eq!(stored.notes, "new notes");
    assert_eq!(app.selected_chart().unwrap().name, "Renamed Beat");

    // Invalid page / empty name are rejected and do not change storage.
    let mut bad = app.library.edit.clone();
    bad.page = "abc".to_string();
    assert!(app.update_selected_chart(&bad).is_err());
    bad = app.library.edit.clone();
    bad.page = "-3".to_string();
    assert!(app.update_selected_chart(&bad).is_err());
    bad = app.library.edit.clone();
    bad.name = "  ".to_string();
    assert!(app.update_selected_chart(&bad).is_err());
    assert_eq!(
        app.store.get_chart("test-beat").unwrap().unwrap().name,
        "Renamed Beat"
    );

    // Empty page clears the page.
    let mut clear = app.library.edit.clone();
    clear.page = String::new();
    app.update_selected_chart(&clear).unwrap();
    assert_eq!(
        app.store.get_chart("test-beat").unwrap().unwrap().page,
        None
    );

    // Delete with two-click arming simulated via state + call.
    app.library.delete_armed = Some("test-beat".to_string());
    let removed = app.delete_selected_chart().unwrap();
    assert_eq!(removed, "Renamed Beat");
    assert!(app.store.get_chart("test-beat").unwrap().is_none());
    assert!(app.library.delete_armed.is_none());
    assert_eq!(app.library.charts.len(), 1);
    assert_eq!(app.library.selected_id.as_deref(), Some("demo-rock-groove"));
    assert_eq!(app.library.edit_for.as_deref(), Some("demo-rock-groove"));
}

#[test]
fn import_chart_file_and_errors() {
    let (dir, mut app) = make_app();
    let file_path = dir.path().join("my-groove.txt");
    std::fs::write(&file_path, ONE_BAR_TAB).unwrap();
    let path_text = file_path.to_string_lossy().to_string();
    let id = app.import_chart_file_from_path(&path_text).unwrap();
    assert_eq!(id, "my-groove");
    let stored = app.store.get_chart("my-groove").unwrap().unwrap();
    assert_eq!(stored.bars, 1);
    assert!(stored.events.len() >= 12);
    assert!(app
        .library
        .flash
        .as_ref()
        .map_or(false, |flash| flash.ok && flash.text.contains("ascii")));

    // Missing file and empty path produce inline errors, not panics.
    assert!(app
        .import_chart_file_from_path(&dir.path().join("missing.txt").to_string_lossy())
        .is_err());
    assert!(app.import_chart_file_from_path("   ").is_err());

    // Unsupported suffix is reported by the core importer.
    let bad_path = dir.path().join("notes.xyz");
    std::fs::write(&bad_path, "hello").unwrap();
    let err = app
        .import_chart_file_from_path(&bad_path.to_string_lossy())
        .unwrap_err();
    assert!(
        err.contains("unsupported") || err.contains("Import failed"),
        "{err}"
    );

    // Duplicate file import is rejected.
    assert!(app.import_chart_file_from_path(&path_text).is_err());
}

#[test]
fn set_chart_for_drill_routes_to_drill_screen() {
    let (_dir, mut app) = make_app();
    let id = app.quick_start_demo_chart().unwrap();
    app.set_screen(Screen::Library);
    app.set_chart_for_drill(&id, "Demo rock groove");
    assert_eq!(app.screen, Screen::Drill);
    assert!(matches!(
        &app.drill.source,
        DrillSource::Chart { id: current, .. } if current == &id
    ));
    let preview = app.drill_preview_pattern().unwrap();
    assert_eq!(preview.bars, 4);
    assert!(!preview.steps.is_empty());
}

// ---------------------------------------------------------------------------
// Monitor
// ---------------------------------------------------------------------------

#[test]
fn monitor_demo_advances_and_saves_summary() {
    let (_dir, mut app) = make_app();
    let t0 = 1_000_000_000i64;
    app.start_monitor_demo(t0).unwrap();
    assert!(app.monitor.demo_running);
    assert!(
        !app.monitor.hits.is_empty(),
        "demo should feel alive immediately"
    );
    let initial = app.monitor.hits.len();
    app.advance_monitor(t0 + 6_000_000_000);
    let hits: Vec<HitEvent> = app.monitor.hits.iter().cloned().collect();
    assert!(hits.len() > initial + 20);
    let groups: BTreeSet<String> = hits.iter().map(|hit| hit.group.clone()).collect();
    assert!(groups.contains("kick"));
    assert!(groups.contains("snare"));
    assert!(groups.contains("hihat"));
    // Deterministic: running the same schedule produces the same hit list.
    let snapshot_hits = hits.clone();
    app.reset_monitor(t0);
    app.advance_monitor(t0 + 6_000_000_000);
    let replay: Vec<HitEvent> = app.monitor.hits.iter().cloned().collect();
    assert_eq!(snapshot_hits, replay);

    let bpm = drum_bench_core::analysis::timing::estimate_bpm(&replay, 60.0, 200.0)
        .unwrap()
        .expect("demo should yield enough hits for a tempo estimate");
    assert!((bpm - 96.0).abs() < 8.0, "estimated bpm was {bpm}");

    let session_id = app.save_monitor_summary().unwrap();
    let session = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(session.summary.mode, "monitor");
    assert_eq!(session.summary.total_hits, replay.len());
    assert!(session.summary.bpm_peak.is_some());
    assert!(session.summary.ghost_ratio.is_some());
    assert!(!session.pad_stats.is_empty());
    assert!(session.drill_bars.is_empty());
    // Free play stores every raw stroke for future training.
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), replay.len());
    assert!(app
        .monitor
        .flash
        .as_ref()
        .map_or(false, |flash| flash.ok && flash.text.contains("Saved")));

    // Stopping the demo freezes the feed.
    app.stop_monitor_demo();
    let before = app.monitor.hits.len();
    app.advance_monitor(t0 + 10_000_000_000);
    assert_eq!(app.monitor.hits.len(), before);

    // Resuming restarts the demo cleanly; reset clears hits.
    app.start_monitor_demo(t0 + 11_000_000_000).unwrap();
    assert!(!app.monitor.hits.is_empty());
    app.reset_monitor(t0 + 12_000_000_000);
    assert!(!app.monitor.hits.is_empty());
}

#[test]
fn monitor_empty_save_reports_inline_error() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    assert!(app.monitor.hits.is_empty());
    assert!(app.save_monitor_summary().is_err());
    assert!(app.monitor.flash.as_ref().map_or(false, |flash| !flash.ok));
}

#[test]
fn midi_connect_without_port_fails_gracefully() {
    let (_dir, mut app) = make_app();
    let result = app.connect_midi(Some("definitely-not-a-real-port"));
    assert!(result.is_err());
    assert!(!app.is_live());
    assert!(app.midi.error.is_some());
    // Mock mode still works after the failure.
    assert!(app.mock_active());
    assert!(app.start_drill(0).is_ok());
}

// ---------------------------------------------------------------------------
// Drill
// ---------------------------------------------------------------------------

fn single_bar_drill(app: &mut DrumBenchApp) {
    app.set_screen(Screen::Drill);
    app.drill.source = DrillSource::Pattern("single_stroke".to_string());
    app.drill.bars = 1;
    app.drill.bpm = 100.0;
    app.drill.level = 1;
    app.drill.adaptive = false;
    app.drill.play_along = false;
}

#[test]
fn mock_drill_advances_scores_and_persists_session() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    let t0 = 1_000_000_000i64;
    app.start_drill(t0).unwrap();
    {
        let run = app.drill.run.as_ref().unwrap();
        assert!(run.is_mock);
        assert_eq!(run.engine.phase, DrillPhase::CountIn);
        assert!(
            !run.scheduled.is_empty(),
            "mock hits should be pre-generated"
        );
        assert!(run.scheduled.len() >= 15 && run.scheduled.len() <= 16);
    }
    // count-in bar = 2.4s at 100 BPM.
    app.advance_drill(t0 + 2_500_000_000);
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::Call
    );
    app.advance_drill(t0 + 5_000_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.phase, DrillPhase::Response);
        assert!(run.next_scheduled > 0, "mock hits injected during play");
        assert!(run
            .last_feedback
            .as_ref()
            .and_then(|f| f.delta_ms)
            .is_some());
    }
    // response ends at 7.2s; evaluation waits for the 100ms grace.
    app.advance_drill(t0 + 7_250_000_000);
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::Evaluate
    );
    assert_eq!(app.drill.run.as_ref().unwrap().completed_cycles, 0);
    app.advance_drill(t0 + 7_500_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.completed_cycles, 1);
        assert_eq!(run.engine.bar_results.len(), 1);
        let bar = &run.engine.bar_results[0];
        assert_eq!(bar.expected_count, 16);
        assert!(bar.matched_count >= 12, "matched {}", bar.matched_count);
        assert!((0.0..=100.0).contains(&bar.accuracy_pct));
        assert!(bar.accuracy_pct >= 60.0, "accuracy {}", bar.accuracy_pct);
        assert!(run.next_cycle_at_ns.is_some());
        assert!(run.engine.drill_hits.len() >= 12);
    }
    render(&mut app);

    // After the evaluate hold the next cycle auto-starts.
    app.advance_drill(t0 + 8_800_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.cycle_index, 2);
        assert_eq!(run.engine.phase, DrillPhase::CountIn);
        assert_eq!(run.completed_cycles, 1);
        assert!(!run.scheduled.is_empty());
        assert_eq!(run.engine.bar_results.len(), 1);
    }

    // Pause freezes time; resume shifts the schedule forward by the pause gap.
    let pause_at = t0 + 8_800_000_000;
    app.toggle_drill_pause(pause_at);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert!(run.engine.paused);
        assert_eq!(run.engine.phase, DrillPhase::Paused);
    }
    app.advance_drill(t0 + 20_000_000_000);
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::Paused
    );
    assert_eq!(app.drill.run.as_ref().unwrap().completed_cycles, 1);
    render(&mut app);

    let resume_at = t0 + 20_000_000_000;
    let pause_gap = resume_at - pause_at;
    let call_start_before = app
        .drill
        .run
        .as_ref()
        .unwrap()
        .engine
        .call_start_ns
        .unwrap();
    app.toggle_drill_pause(resume_at);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert!(!run.engine.paused);
        assert_eq!(run.engine.phase, DrillPhase::CountIn);
        assert_eq!(
            run.engine.call_start_ns.unwrap(),
            call_start_before + pause_gap
        );
    }
    // Cycle 2 response now ends 7.2s after resume_at.
    app.advance_drill(resume_at + 7_200_000_000 + 250_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.phase, DrillPhase::Evaluate);
        assert_eq!(run.completed_cycles, 2);
        assert_eq!(run.engine.bar_results.len(), 2);
    }

    // Finish & save.
    let recap = app.stop_drill().expect("recap");
    assert!(app.drill.run.is_none());
    assert!(recap.saved, "save error: {:?}", recap.save_error);
    assert!(recap.save_error.is_none());
    assert_eq!(recap.expected_count, 32);
    assert!(recap.matched_count >= 24);
    assert!(recap.bars.len() == 2);
    // Live/mock drill sessions persist raw events and per-stroke ground truth.
    let raw = app
        .store
        .load_raw_events(&recap.session_id, Some(&app.profile))
        .unwrap();
    assert!(!raw.is_empty());
    let drill_hits = app.store.load_drill_hits(&recap.session_id).unwrap();
    assert!(!drill_hits.is_empty());
    assert!(!recap.next_step.is_empty());
    assert!(recap.best_bar.is_some());
    assert!(recap.worst_bar.is_some());
    assert_eq!(recap.completed_cycles, 2);
    let record = app
        .store
        .get_session(&recap.session_id)
        .unwrap()
        .expect("session persisted");
    assert_eq!(record.summary.mode, "drill");
    assert_eq!(record.summary.chart_id, None);
    assert_eq!(record.drill_bars.len(), 2);
    assert!(!record.summary.next_step.is_empty());
    assert!(record.summary.bpm_peak.is_some());
    assert_eq!(record.summary.total_hits, recap.total_hits);

    // Recap renders, Start Again begins a fresh run, and an early stop still saves.
    render(&mut app);
    assert!(app.start_drill(resume_at + 30_000_000_000).is_ok());
    assert!(app.drill.recap.is_none());
    assert_eq!(app.drill.run.as_ref().unwrap().engine.cycle_index, 1);
    let early = app.stop_drill().unwrap();
    assert!(early.saved);
    assert!(early.bars.is_empty());
    assert!(early.next_step.to_lowercase().contains("next"));
    assert!(app.drill.recap.is_some());

    app.clear_drill_recap();
    assert!(app.drill.recap.is_none());
}

#[test]
fn drill_play_along_skips_listen_and_chart_source_sets_chart_id() {
    let (_dir, mut app) = make_app();
    let id = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(3), "")
        .unwrap();
    app.set_chart_for_drill(&id, "Test Beat");
    app.drill.bpm = 120.0;
    app.drill.play_along = true;
    app.drill.adaptive = false;
    let t0 = 5_000_000_000i64;
    // One bar at 120 BPM = 2.0s.
    app.start_drill(t0).unwrap();
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::CountIn
    );
    app.advance_drill(t0 + 2_100_000_000);
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::Response
    );
    app.advance_drill(t0 + 4_000_000_000 + 250_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.phase, DrillPhase::Evaluate);
        assert_eq!(run.completed_cycles, 1);
        let bar = &run.engine.bar_results[0];
        assert_eq!(bar.pattern_name, "Test Beat");
        assert!(bar.expected_count > 0);
    }
    let recap = app.stop_drill().unwrap();
    assert!(recap.saved);
    let record = app.store.get_session(&recap.session_id).unwrap().unwrap();
    assert_eq!(record.summary.chart_id.as_deref(), Some(id.as_str()));
    // Chart progress now has one session.
    let summaries = app.store.list_sessions_for_chart(&id).unwrap();
    assert_eq!(summaries.len(), 1);
    let records: Vec<SessionRecord> = summaries
        .iter()
        .filter_map(|s| app.store.get_session(&s.session_id).unwrap())
        .collect();
    let chart = app.store.get_chart(&id).unwrap().unwrap();
    let progress = compute_chart_progress(Some(&chart), &records);
    assert_eq!(progress.sessions, 1);
    assert!(progress.best_accuracy.is_some());
    assert!(!progress.next_suggestion.is_empty());
    assert!(progress.last_practiced.is_some());
    let _ = app.start_drill(t0 + 100_000_000_000);
    // Pressing start while a drill is running is rejected.
    assert!(app.start_drill(t0 + 200_000_000_000).is_err());
    assert!(app.drill.error.is_some());
}

#[test]
fn mock_mode_off_without_midi_blocks_drill_start() {
    let (_dir, mut app) = make_app();
    app.settings.mock_mode = false;
    single_bar_drill(&mut app);
    let err = app.start_drill(0).unwrap_err();
    assert!(
        err.to_lowercase().contains("demo drummer") || err.to_lowercase().contains("midi"),
        "{err}"
    );
    assert!(app.drill.run.is_none());
    assert!(app.drill.error.is_some());
    // And monitor demo does not advance when mock mode is off.
    app.monitor.reset(0);
    app.monitor.demo_running = true;
    app.advance_monitor(5_000_000_000);
    assert!(app.monitor.hits.is_empty());
}

#[test]
fn stage_drill_shows_upcoming_padview_cues_in_mock_drill() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    let t0 = 10_000_000_000i64;
    app.start_drill(t0).unwrap();
    app.set_screen(Screen::Drill);
    app.set_stage(true);
    // Count-in is one bar (2.4s at 100 BPM); advance into LISTEN.
    app.advance_drill(t0 + 2_500_000_000);
    assert_eq!(
        app.drill.run.as_ref().unwrap().engine.phase,
        DrillPhase::Call
    );
    // Put the GUI clock just after the call start so the PadView queue is mid-cycle.
    app.clock_base_ns = t0 + 2_400_000_000;

    let ctx = egui::Context::default();
    let output = ctx.run_ui(raw_input(1.0, Vec::new()), |ui| app.draw(ui));
    let texts = collect_output_texts(&output);
    output.drop_without_applying_deltas();

    assert!(
        texts
            .iter()
            .any(|text| text == "PAD VIEW · UPCOMING STROKES"),
        "stage should render the padview heading: {texts:?}"
    );
    assert!(
        texts.iter().any(|text| text == "NEXT" || text == "NOW"),
        "stage should mark the current/next stroke card: {texts:?}"
    );
    assert!(
        texts.iter().filter(|text| text.as_str() == "SD").count() >= 4,
        "single-stroke snare cues should fill the padview cards: {texts:?}"
    );
    assert!(
        texts.iter().any(|text| text == "Snare (head)"),
        "padview cards should show human-readable pad names: {texts:?}"
    );
    assert!(
        texts.iter().any(|text| text == "L") && texts.iter().any(|text| text == "R"),
        "padview cards should show R/L sticking letters: {texts:?}"
    );
    assert!(
        texts.iter().any(|text| text.contains("LISTEN")),
        "stage status should identify the LISTEN phase: {texts:?}"
    );

    // Paused stage keeps frozen cues visible plus a helpful paused badge.
    app.toggle_drill_pause(t0 + 2_600_000_000);
    let output = ctx.run_ui(raw_input(1.1, Vec::new()), |ui| app.draw(ui));
    let texts = collect_output_texts(&output);
    output.drop_without_applying_deltas();
    assert!(
        texts.iter().any(|text| text.contains("PAUSED")),
        "paused stage should show a paused status: {texts:?}"
    );
    assert!(
        texts.iter().filter(|text| text.as_str() == "SD").count() >= 4,
        "paused stage should keep the frozen upcoming cues: {texts:?}"
    );

    // Empty pattern renders a helpful status instead of blank cards.
    app.toggle_drill_pause(t0 + 2_700_000_000);
    app.drill.run.as_mut().unwrap().engine.pattern.steps.clear();
    let output = ctx.run_ui(raw_input(1.2, Vec::new()), |ui| app.draw(ui));
    let texts = collect_output_texts(&output);
    output.drop_without_applying_deltas();
    assert!(
        texts
            .iter()
            .any(|text| text.contains("No steps in this pattern")),
        "empty pattern should show a helpful padview message: {texts:?}"
    );
}

#[test]
fn drill_pause_shortcut_with_space() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    app.start_drill(0).unwrap();
    app.set_screen(Screen::Drill);
    // Drive start/pause through draw with a Space key event.
    let ctx = egui::Context::default();
    let output = ctx.run_ui(raw_input(0.0, Vec::new()), |ui| app.draw(ui));
    output.drop_without_applying_deltas();
    let output = ctx.run_ui(raw_input(0.1, vec![key_event(Key::Space)]), |ui| {
        app.draw(ui)
    });
    output.drop_without_applying_deltas();
    assert!(app.drill.run.as_ref().unwrap().engine.paused);
    // Space again resumes.
    let output = ctx.run_ui(raw_input(0.2, vec![key_event(Key::Space)]), |ui| {
        app.draw(ui)
    });
    output.drop_without_applying_deltas();
    assert!(!app.drill.run.as_ref().unwrap().engine.paused);
}

#[test]
fn adaptive_drill_emits_progression_toast_and_raises_bpm() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    app.drill.adaptive = true;
    let t0 = 1_000_000_000i64;
    app.start_drill(t0).unwrap();
    {
        let run = app.drill.run.as_mut().unwrap();
        run.engine.config.promote_bars = 1;
        run.engine.config.promote_accuracy_pct = 0.0;
        run.engine.config.promote_max_abs_offset_ms = 500.0;
        run.engine.config.promote_max_jitter_ms = 500.0;
        run.engine.config.bpm_step = 5.0;
    }
    app.advance_drill(t0 + 7_500_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.completed_cycles, 1);
        let toast = run.toast.as_ref().expect("progression toast");
        assert!(
            toast.message.contains("Tempo up") || toast.message.contains("Level"),
            "{}",
            toast.message
        );
        assert_eq!(run.engine.bpm, 105.0);
    }
    app.set_screen(Screen::Drill);
    render(&mut app);
    // The next cycle starts from the promoted tempo.
    app.advance_drill(t0 + 8_800_000_000);
    let run = app.drill.run.as_ref().unwrap();
    assert_eq!(run.engine.cycle_index, 2);
    assert_eq!(run.engine.bpm, 105.0);
    let started_at = t0 + 8_800_000_000;
    let bar_ns_105 = ((60_000_000_000.0_f64 / 105.0) * 4.0).round() as i64;
    assert_eq!(run.engine.cycle_start_ns, Some(started_at));
    assert_eq!(run.engine.call_start_ns, Some(started_at + bar_ns_105));
}

#[test]
fn drill_source_switches_between_patterns_and_charts() {
    let (_dir, mut app) = make_app();
    app.quick_start_demo_chart().unwrap();
    let patterns = drum_bench_core::engine::list_patterns();
    for name in &patterns {
        app.set_pattern_for_drill(name);
        app.drill.bars = 1;
        app.drill.adaptive = false;
        let now = 10_000_000_000i64;
        app.start_drill(now)
            .unwrap_or_else(|err| panic!("pattern {name} failed to start: {err}"));
        let run = app.drill.run.as_ref().unwrap();
        assert!(
            !run.scheduled.is_empty(),
            "pattern {name} produced no mock hits"
        );
        let recap = app.stop_drill().unwrap();
        assert!(recap.saved);
    }
    // syncopated groove preview is deterministic.
    let preview = app.drill_preview_pattern().unwrap();
    assert_eq!(preview.name, patterns[patterns.len() - 1]);
}

#[test]
fn click_pattern_propagates_into_drill_config_and_validation_surfaces() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    let pattern = ClickPattern {
        beats: vec![0, 2],
        subdivisions_per_beat: 2,
        click_bars: 2,
        gap_bars: 1,
        ..ClickPattern::default()
    };
    app.settings.click_pattern = pattern.clone();
    app.start_drill(1_000_000_000).unwrap();
    let run = app.drill.run.as_ref().unwrap();
    assert_eq!(run.engine.config.click, pattern);
    assert_eq!(run.engine.config.click.gap_bars, 1);
    app.stop_drill();

    // Invalid patterns are rejected by start_drill with an inline error.
    app.settings.click_pattern.beats.clear();
    let err = app.start_drill(2_000_000_000).unwrap_err();
    assert!(err.contains("Click pattern"), "{err}");
    assert!(err.to_lowercase().contains("beat"), "{err}");
    assert!(app.drill.error.as_ref().unwrap().contains("Click pattern"));
    assert!(app.drill.run.is_none());

    app.settings.click_pattern = ClickPattern {
        subdivisions_per_beat: 0,
        ..ClickPattern::default()
    };
    let err = app.start_drill(3_000_000_000).unwrap_err();
    assert!(err.contains("subdivisions_per_beat"), "{err}");
    assert!(app.drill.run.is_none());
}

#[test]
fn click_pattern_beats_are_generic_across_time_signatures() {
    let pattern = ClickPattern::default();
    let response_start = 4_000_000_000i64;
    let cues_34 = drum_bench_midi::build_cycle_cues(
        0,
        500_000_000.0,
        1,
        3.0,
        &[],
        response_start,
        0,
        37,
        Some(&pattern),
    )
    .unwrap();
    // 3/4 bar: Beat 4 is outside a 3-beat bar and ignored.
    assert_eq!(cues_34.len(), 3);
    // 2/2 has 4 quarter-note beats, matching 4/4 for beat positions.
    let cues_22 = drum_bench_midi::build_cycle_cues(
        0,
        500_000_000.0,
        1,
        4.0,
        &[],
        response_start,
        0,
        37,
        Some(&pattern),
    )
    .unwrap();
    assert_eq!(cues_22.len(), 4);
    let cues_44 = drum_bench_midi::build_cycle_cues(
        0,
        500_000_000.0,
        1,
        4.0,
        &[],
        response_start,
        0,
        37,
        Some(&pattern),
    )
    .unwrap();
    assert_eq!(cues_22, cues_44);
}

#[test]
fn tap_tempo_button_helper_updates_bpm_and_ignores_outliers() {
    let (_dir, mut app) = make_app();
    app.set_screen(Screen::Drill);
    app.drill.bpm = 90.0;
    let t0 = 10_000_000_000i64;
    assert_eq!(app.tap_tempo(t0), None);
    let bpm = app.tap_tempo(t0 + 500_000_000).unwrap();
    assert!((bpm - 120.0).abs() < 1e-6, "bpm {bpm}");
    assert!((app.drill.bpm - 120.0).abs() < 1e-6);

    // Too-fast double tap does not move the anchor or tempo.
    app.tap_tempo(t0 + 535_000_000);
    assert!((app.drill.bpm - 120.0).abs() < 1e-6);
    app.tap_tempo(t0 + 1_000_000_000);
    assert!((app.drill.bpm - 120.0).abs() < 1e-6);

    // Inactivity resets the tap sequence; the BPM stays until a new interval.
    assert_eq!(app.tap_tempo(t0 + 4_000_000_000), None);
    assert_eq!(app.drill.tap_tempo.tap_count(), 1);
    assert!((app.drill.bpm - 120.0).abs() < 1e-6);

    let bpm = app.tap_tempo(t0 + 4_600_000_000).unwrap();
    assert!((bpm - 100.0).abs() < 1e-6, "bpm {bpm}");
    assert!((app.drill.bpm - 100.0).abs() < 1e-6);
    render(&mut app);
}

#[test]
fn chart_section_loop_clamps_and_slices_pattern_bars_and_steps() {
    let (_dir, mut app) = make_app();
    let id = app.quick_start_demo_chart().unwrap();
    let chart = app.store.get_chart(&id).unwrap().unwrap();
    assert_eq!(chart.bars, 4);
    let compiled = compile_chart(&chart, 1, None).unwrap();
    let expected = slice_pattern(&compiled, 2, Some(3), None).unwrap();
    assert_eq!(expected.bars, 2);

    app.set_chart_for_drill(&id, "Demo rock groove");
    app.drill.bpm = 100.0;
    app.drill.play_along = true;
    app.drill.adaptive = false;
    app.drill.loop_section = true;
    app.drill.section_start_bar = 2;
    app.drill.section_end_bar = 3;
    render(&mut app);
    let preview = app.drill_preview_pattern().unwrap();
    assert_eq!(preview.bars, 2);
    assert_eq!(preview.steps, expected.steps);

    let t0 = 1_000_000_000i64;
    app.start_drill(t0).unwrap();
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.config.section_start_bar, Some(2));
        assert_eq!(run.engine.config.section_end_bar, Some(3));
        assert_eq!(run.engine.pattern.bars, 2);
        assert_eq!(run.engine.pattern.steps, expected.steps);
        let slots = run.engine.response_slots();
        assert_eq!(slots.len(), expected.steps.len());
        assert!(slots.iter().all(|slot| slot.bar_index < 2));
        assert!(slots.iter().all(|slot| slot.step.bar_offset_beats < 8.0));
    }
    app.stop_drill();

    // Out-of-range and reversed section bounds are clamped to the chart.
    app.drill.section_start_bar = 99;
    app.drill.section_end_bar = 0;
    app.start_drill(t0 + 10_000_000_000).unwrap();
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(app.drill.section_start_bar, 4);
        assert_eq!(app.drill.section_end_bar, 4);
        assert_eq!(run.engine.config.section_start_bar, Some(4));
        assert_eq!(run.engine.config.section_end_bar, Some(4));
        assert_eq!(run.engine.pattern.bars, 1);
    }
    app.stop_drill();

    app.drill.section_start_bar = 3;
    app.drill.section_end_bar = 2;
    app.start_drill(t0 + 20_000_000_000).unwrap();
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.config.section_start_bar, Some(3));
        assert_eq!(run.engine.config.section_end_bar, Some(3));
        assert_eq!(run.engine.pattern.bars, 1);
    }
    app.stop_drill();

    // Disabling the loop drills the whole chart again.
    app.drill.loop_section = false;
    app.start_drill(t0 + 30_000_000_000).unwrap();
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.engine.config.section_start_bar, None);
        assert_eq!(run.engine.config.section_end_bar, None);
        assert_eq!(run.engine.pattern.bars, 4);
    }
}

#[test]
fn tempo_trainer_controls_propagate_and_cap_adaptation() {
    let (_dir, mut app) = make_app();
    single_bar_drill(&mut app);
    app.drill.adaptive = true;
    app.drill.bpm = 100.0;
    app.drill.bpm_step = 3.0;
    app.drill.promote_bars = 1;
    app.drill.max_bpm = 102.0;
    let t0 = 1_000_000_000i64;
    app.start_drill(t0).unwrap();
    {
        let run = app.drill.run.as_mut().unwrap();
        let config = &mut run.engine.config;
        assert_eq!(config.bpm_step, 3.0);
        assert_eq!(config.promote_bars, 1);
        assert_eq!(config.max_bpm, 102.0);
        config.promote_accuracy_pct = 0.0;
        config.promote_max_abs_offset_ms = 500.0;
        config.promote_max_jitter_ms = 500.0;
    }
    app.advance_drill(t0 + 7_500_000_000);
    {
        let run = app.drill.run.as_ref().unwrap();
        assert_eq!(run.completed_cycles, 1);
        assert_eq!(run.engine.bpm, 102.0);
        assert_eq!(run.engine.bpm_peak, 102.0);
        assert!(run.toast.is_some());
    }
    render(&mut app);
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

#[test]
fn settings_roundtrip_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("nested").join("gui_settings.json");
    let mut app = DrumBenchApp::with_paths(&db, &config);
    assert!(app.settings.mock_mode);
    assert_eq!(app.settings.ui_scale, 1.0);

    app.settings.profile = "yamaha_dtx".to_string();
    app.settings.midi_input = Some("TD-27 Input".to_string());
    app.settings.midi_output = Some("TD-27 Output".to_string());
    app.settings.mock_mode = false;
    app.settings.latency_offset_ms = 12.5;
    app.settings.ui_scale = 1.15;
    app.settings.click_cues = false;
    app.save_settings(None).unwrap();
    assert!(config.exists());
    assert_eq!(app.profile.name, "yamaha_dtx");
    assert!(!app.monitor.demo_running || app.is_live());

    let loaded = GuiSettings::load(&config).0;
    assert_eq!(loaded, app.settings);
    let json = std::fs::read_to_string(&config).unwrap();
    assert!(json.contains("yamaha_dtx"));

    // Fresh app reads the same file back.
    drop(app);
    let db2_path = db.clone();
    let mut app2 = DrumBenchApp::with_paths(&db2_path, &config);
    assert_eq!(app2.settings, loaded);
    assert_eq!(app2.profile.name, "yamaha_dtx");
    assert!(!app2.settings.mock_mode);
    assert!(!app2.monitor.demo_running);

    // Invalid UI scale / latency / profile are rejected without overwriting.
    app2.settings.ui_scale = UI_SCALE_MAX + 0.5;
    assert!(app2.save_settings(None).is_err());
    app2.settings.ui_scale = 1.15;
    app2.settings.latency_offset_ms = 9_999.0;
    assert!(app2.save_settings(None).is_err());
    app2.settings.latency_offset_ms = 12.5;
    app2.settings.profile = "no_such_kit".to_string();
    assert!(app2.save_settings(None).is_err());
    app2.settings.profile = "yamaha_dtx".to_string();
    let on_disk = GuiSettings::load(&config).0;
    assert_eq!(on_disk, loaded);

    // Out-of-range values in a hand-edited file are repaired on load.
    let broken = GuiSettings {
        ui_scale: 9.0,
        latency_offset_ms: 4000.0,
        ..GuiSettings::default()
    };
    std::fs::write(&config, serde_json::to_string(&broken).unwrap()).unwrap();
    let (repaired, warning) = GuiSettings::load(&config);
    assert!(warning.is_some());
    assert_eq!(repaired.ui_scale, 1.0);
    assert_eq!(repaired.latency_offset_ms, 0.0);
    assert!(repaired.validate().is_ok());

    // Malformed JSON falls back to defaults with a warning.
    std::fs::write(&config, "{ not json").unwrap();
    let (fallback, warning) = GuiSettings::load(&config);
    assert_eq!(fallback, GuiSettings::default());
    assert!(warning.is_some());

    // Save applies zoom when a context is provided.
    let ctx = egui::Context::default();
    let mut app3 = DrumBenchApp::with_paths(&db, &dir.path().join("other.json"));
    app3.settings.ui_scale = 1.2;
    app3.save_settings(Some(&ctx)).unwrap();
    // Zoom changes become active at the end of the next pass.
    let output = ctx.run_ui(raw_input(0.0, Vec::new()), |_ui| {});
    output.drop_without_applying_deltas();
    assert!((ctx.zoom_factor() - 1.2).abs() < 0.01);
}

#[test]
fn click_pattern_settings_persist_validate_and_repair() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("click_settings.json");
    let mut app = DrumBenchApp::with_paths(&db, &config);
    let pattern = ClickPattern {
        beats: vec![0, 2, 3],
        subdivisions_per_beat: 2,
        click_bars: 2,
        gap_bars: 1,
        ..ClickPattern::default()
    };
    app.settings.click_pattern = pattern.clone();
    app.save_settings(None).unwrap();
    let loaded = GuiSettings::load(&config).0;
    assert_eq!(loaded.click_pattern, pattern);

    // Older settings files without click_pattern load defaults cleanly.
    std::fs::write(
        &config,
        r#"{"profile":"roland_default","mock_mode":true,"click_cues":true}"#,
    )
    .unwrap();
    let (legacy, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "{warning:?}");
    assert_eq!(legacy.click_pattern, ClickPattern::default());

    // Invalid click patterns are rejected without overwriting the file.
    app.settings.click_pattern = ClickPattern {
        beats: vec![],
        ..ClickPattern::default()
    };
    let err = app.save_settings(None).unwrap_err();
    assert!(err.to_lowercase().contains("at least one beat"), "{err}");
    assert!(app
        .settings_ui
        .flash
        .as_ref()
        .is_some_and(|flash| !flash.ok));
    app.settings.click_pattern = ClickPattern {
        gap_bars: 9,
        ..ClickPattern::default()
    };
    assert!(app.save_settings(None).unwrap_err().contains("Gap bars"));
    app.settings.click_pattern = ClickPattern {
        click_bars: 9,
        ..ClickPattern::default()
    };
    assert!(app.save_settings(None).unwrap_err().contains("Click bars"));
    app.settings.click_pattern = ClickPattern {
        beats: vec![8],
        ..ClickPattern::default()
    };
    assert!(app.save_settings(None).unwrap_err().contains("Beat 1"));

    // Hand-edited invalid click settings are repaired to defaults on load.
    let broken = GuiSettings {
        click_pattern: ClickPattern {
            beats: vec![],
            subdivisions_per_beat: 0,
            ..ClickPattern::default()
        },
        ..GuiSettings::default()
    };
    std::fs::write(&config, serde_json::to_string(&broken).unwrap()).unwrap();
    let (repaired, warning) = GuiSettings::load(&config);
    assert!(warning.is_some());
    assert_eq!(repaired.click_pattern, ClickPattern::default());
    assert!(repaired.validate().is_ok());
}

#[test]
fn routine_settings_persist_validate_and_repair_old_files() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("routine_settings.json");
    let mut app = DrumBenchApp::with_paths(&db, &config);
    assert_eq!(
        app.settings.routine_plan_id,
        drum_bench_core::engine::DEFAULT_ROUTINE_PLAN_ID
    );

    app.select_routine_plan("full-50").unwrap();
    assert_eq!(app.routine.session.plan_id(), "full-50");
    assert_eq!(app.settings.routine_plan_id, "full-50");
    // Selection persists immediately when the settings file can be saved.
    let loaded = GuiSettings::load(&config).0;
    assert_eq!(loaded.routine_plan_id, "full-50");

    // Backward compatibility: older files without routine_plan_id get the
    // default plan with no warning.
    std::fs::write(
        &config,
        r#"{"profile":"roland_default","mock_mode":true,"click_cues":true}"#,
    )
    .unwrap();
    let (legacy, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "{warning:?}");
    assert_eq!(
        legacy.routine_plan_id,
        drum_bench_core::engine::DEFAULT_ROUTINE_PLAN_ID
    );

    // A fresh app restores the selection from settings.
    app.select_routine_plan("focused-30").unwrap();
    let mut restored = DrumBenchApp::with_paths(&db, &config);
    assert_eq!(restored.settings.routine_plan_id, "focused-30");
    assert_eq!(restored.routine.session.plan_id(), "focused-30");

    // Unknown ids are rejected by validation/save and repaired on load.
    restored.settings.routine_plan_id = "does-not-exist".to_string();
    assert!(restored.save_settings(None).is_err());
    std::fs::write(&config, r#"{"routine_plan_id":"does-not-exist"}"#).unwrap();
    let (repaired, warning) = GuiSettings::load(&config);
    assert!(warning.is_some());
    assert_eq!(
        repaired.routine_plan_id,
        drum_bench_core::engine::DEFAULT_ROUTINE_PLAN_ID
    );
    assert!(repaired.validate().is_ok());
    assert!(app.select_routine_plan("no-such-plan").is_err());
    assert_eq!(app.routine.session.plan_id(), "focused-30");
}

#[test]
fn routine_screen_headless_flow_and_rendering() {
    let (_dir, mut app) = make_app();
    app.set_screen(Screen::Routine);
    render(&mut app);

    // Selecting a plan updates session + settings, and renders cards/timeline.
    app.select_routine_plan("focused-30").unwrap();
    assert_eq!(app.routine.session.plan().total_duration_secs(), 1800);
    assert_eq!(app.routine.session.plan().block_count(), 7);
    render(&mut app);

    let t0 = 1_000_000_000i64;
    app.routine_start(t0).unwrap();
    assert!(app.routine.session.is_running());
    app.tick(t0 + 10_000_000_000);
    assert_eq!(app.routine.session.elapsed_total_ns(), 10_000_000_000);

    // Pausing freezes time even while ticks continue.
    app.routine_pause(t0 + 10_000_000_000).unwrap();
    assert!(app.routine.session.is_paused());
    app.tick(t0 + 40_000_000_000);
    assert_eq!(app.routine.session.elapsed_total_ns(), 10_000_000_000);
    render(&mut app);

    // Resume continues from the pause point.
    app.routine_resume(t0 + 40_000_000_000).unwrap();
    app.tick(t0 + 45_000_000_000);
    assert_eq!(app.routine.session.elapsed_total_ns(), 15_000_000_000);

    // Next skips the current block and moves to block 1.
    app.routine_next(t0 + 45_000_000_000);
    assert_eq!(app.routine.session.current_index(), Some(1));
    assert!(app.routine.session.is_block_skipped(0));
    render(&mut app);

    // Mark done completes the current block and moves to block 2.
    app.routine_mark_complete(t0 + 46_000_000_000);
    assert_eq!(app.routine.session.current_index(), Some(2));
    assert!(app.routine.session.is_block_completed(1));

    // Previous goes back and reopens a resolved block; goto jumps directly.
    app.routine_previous(t0 + 47_000_000_000);
    assert_eq!(app.routine.session.current_index(), Some(1));
    assert_eq!(
        app.routine.session.block_status(1),
        Some(drum_bench_core::engine::RoutineBlockStatus::Pending)
    );
    app.routine_goto(4, t0 + 48_000_000_000);
    assert_eq!(app.routine.session.current_index(), Some(4));
    render(&mut app);

    // Restart resets progress and starts running at block 0.
    app.routine_restart(t0 + 50_000_000_000);
    assert!(app.routine.session.is_running());
    assert_eq!(app.routine.session.current_index(), Some(0));
    assert_eq!(app.routine.session.completed_blocks(), 0);
    assert_eq!(app.routine.session.skipped_blocks(), 0);
    assert_eq!(app.routine.session.elapsed_total_ns(), 0);

    // Finish by advancing past the entire plan.
    app.tick(t0 + 50_000_000_000 + app.routine.session.total_duration_ns() + 1_000_000_000);
    assert!(app.routine.session.is_finished());
    assert_eq!(app.routine.session.remaining_total_ns(), 0);
    render(&mut app);

    // Space toggles start/pause/resume/restart on the Routine screen.
    press_key(&mut app, Key::Space);
    assert!(app.routine.session.is_running());
    press_key(&mut app, Key::Space);
    assert!(app.routine.session.is_paused());
    press_key(&mut app, Key::Space);
    assert!(app.routine.session.is_running());
}

#[test]
fn routine_action_hints_use_existing_navigation_and_handle_missing_chart() {
    use drum_bench_core::engine::RoutineAction;
    let (_dir, mut app) = make_app();
    app.set_screen(Screen::Routine);

    app.apply_routine_action(&RoutineAction::OpenDrill {
        pattern: Some("single_stroke".to_string()),
    });
    assert_eq!(app.screen, Screen::Drill);
    assert_eq!(app.drill.source.label(), "single_stroke");

    app.set_screen(Screen::Routine);
    app.apply_routine_action(&RoutineAction::OpenProgress);
    assert_eq!(app.screen, Screen::Progress);
    app.set_screen(Screen::Routine);
    app.apply_routine_action(&RoutineAction::OpenSettings);
    assert_eq!(app.screen, Screen::Settings);

    // Chart-drill action with an empty library falls back to Library with flash.
    app.set_screen(Screen::Routine);
    app.apply_routine_action(&RoutineAction::OpenDrill { pattern: None });
    assert_eq!(app.screen, Screen::Library);
    assert!(app.routine.flash.as_ref().is_some_and(|flash| !flash.ok));

    // With a chart available it routes to Drill using the existing chart API.
    let id = app.quick_start_demo_chart().unwrap();
    app.set_screen(Screen::Routine);
    app.apply_routine_action(&RoutineAction::OpenDrill { pattern: None });
    assert_eq!(app.screen, Screen::Drill);
    assert!(matches!(
        &app.drill.source,
        DrillSource::Chart { id: current, .. } if current == &id
    ));

    // Unknown pattern hint is rejected inline without navigating.
    app.set_screen(Screen::Routine);
    app.apply_routine_action(&RoutineAction::OpenDrill {
        pattern: Some("bogus_pattern".to_string()),
    });
    assert_eq!(app.screen, Screen::Routine);
    assert!(app.routine.flash.as_ref().is_some_and(|flash| !flash.ok));
}

// ---------------------------------------------------------------------------
// Progress computation
// ---------------------------------------------------------------------------

fn bar(index: i32, bpm: f64, accuracy: f64, expected: usize) -> DrillBarResult {
    DrillBarResult {
        bar_index: index,
        pattern_name: "Test Beat".to_string(),
        bpm,
        level: 1,
        expected_count: expected,
        matched_count: expected,
        tight_count: expected,
        good_count: 0,
        miss_count: 0,
        extra_count: 0,
        accuracy_pct: accuracy,
        mean_offset_ms: 1.5,
        jitter_ms: 4.0,
        rmse_ms: 4.0,
        hand_balance_ratio: None,
        left_offset_ms: None,
        right_offset_ms: None,
    }
}

fn record(id: &str, started_at: &str, bars: Vec<DrillBarResult>) -> SessionRecord {
    SessionRecord {
        summary: SessionSummary {
            session_id: id.to_string(),
            mode: "drill".to_string(),
            profile: "roland_default".to_string(),
            started_at: started_at.to_string(),
            ended_at: started_at.to_string(),
            duration_s: 20.0,
            total_hits: 32,
            bpm_start: Some(90.0),
            bpm_peak: Some(100.0),
            mean_jitter_ms: Some(4.0),
            ghost_ratio: Some(0.0),
            hand_balance: None,
            fatigue_onset_s: None,
            notes: String::new(),
            chart_id: Some("test-beat".to_string()),
            next_step: String::new(),
            audio_path: None,
        },
        pad_stats: Vec::new(),
        drill_bars: bars,
        raw_event_count: 0,
    }
}

#[test]
fn chart_progress_summarizes_bars_sessions_and_weak_spots() {
    let chart = Chart::from_value(&serde_json::json!({
        "name": "Test Beat",
        "bars": 2,
        "time_sig_num": 4,
        "time_sig_den": 4,
        "subdivisions_per_beat": 4
    }))
    .unwrap();

    // Newest first, like the store returns them.
    let sessions = vec![
        record(
            "s2",
            "2026-02-02T10:00:00+00:00",
            vec![bar(4, 105.0, 95.0, 16), bar(5, 105.0, 72.0, 16)],
        ),
        record(
            "s1",
            "2026-02-01T10:00:00+00:00",
            vec![
                bar(0, 95.0, 90.0, 16),
                bar(1, 95.0, 91.0, 16),
                bar(2, 100.0, 92.0, 16),
                bar(3, 100.0, 60.0, 16),
            ],
        ),
    ];
    let progress = compute_chart_progress(Some(&chart), &sessions);
    assert_eq!(progress.sessions, 2);
    // Best session mean accuracy: max(83.25, 83.5) = 83.5.
    assert!((progress.best_accuracy.unwrap() - 83.5).abs() < 0.01);
    // Chronological clean run: s1 bars 0,1,2 are clean (3 in a row).
    assert_eq!(progress.clean_streak, 3);
    // Clean bars at 100 (s1 bar 2) and 105 (s2 bar 4).
    assert_eq!(progress.best_clean_bpm, Some(105.0));
    // Local bar 1 (indices 1, 3, 5) averages (91 + 60 + 72) / 3 = 74.33.
    assert_eq!(progress.weak_bars.len(), 1);
    assert_eq!(progress.weak_bars[0].0, 1);
    assert!((progress.weak_bars[0].1 - 74.333).abs() < 0.01);
    assert!(
        progress.next_suggestion.contains("Bar 2"),
        "{}",
        progress.next_suggestion
    );
    assert_eq!(
        progress.last_practiced.as_deref(),
        Some("2026-02-02T10:00:00+00:00")
    );

    let empty = compute_chart_progress(Some(&chart), &[]);
    assert_eq!(empty.sessions, 0);
    assert!(empty
        .next_suggestion
        .to_lowercase()
        .contains("start a drill"));
}

// ---------------------------------------------------------------------------
// Headless rendering of every screen and state
// ---------------------------------------------------------------------------

#[test]
fn renders_every_screen_and_state_without_panicking() {
    let (_dir, mut app) = make_app();

    // Empty states.
    for screen in Screen::ALL {
        app.set_screen(screen);
        render(&mut app);
    }

    // Monitor with live-feeling demo data.
    let t0 = 1_000_000_000i64;
    app.set_screen(Screen::Monitor);
    app.start_monitor_demo(t0).unwrap();
    app.advance_monitor(t0 + 5_000_000_000);
    render(&mut app);
    app.set_stage(true);
    render(&mut app);
    app.set_stage(false);

    // Library with a chart selected and edit state.
    let id = app.quick_start_demo_chart().unwrap();
    app.set_screen(Screen::Library);
    render(&mut app);
    app.library.delete_armed = Some(id.clone());
    render(&mut app);
    app.library.delete_armed = None;
    app.import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(4), "notes")
        .unwrap();
    render(&mut app);
    app.library.filter = "demo".to_string();
    render(&mut app);
    app.library.filter.clear();
    app.select_chart(&id);
    app.set_chart_for_drill(&id, "Demo rock groove");
    render(&mut app);

    // Drill setup with chart source, then active mock drill.
    app.drill.bars = 1;
    app.drill.bpm = 100.0;
    app.drill.adaptive = false;
    app.drill.play_along = false;
    app.set_pattern_for_drill("single_stroke");
    render(&mut app);
    let start = 10_000_000_000i64;
    app.start_drill(start).unwrap();
    render(&mut app);
    app.set_stage(true);
    render(&mut app);
    app.set_stage(false);
    app.advance_drill(start + 3_000_000_000); // LISTEN
    render(&mut app);
    app.advance_drill(start + 5_500_000_000); // PLAY
    render(&mut app);
    app.toggle_drill_pause(start + 5_500_000_000);
    render(&mut app);
    app.toggle_drill_pause(start + 6_000_000_000);
    app.advance_drill(start + 8_000_000_000);
    // Ensure we land in EVALUATE / next cycle; stop and render recap.
    app.stop_drill();
    render(&mut app);
    app.set_stage(true);
    render(&mut app);
    app.set_stage(false);
    app.clear_drill_recap();

    // Progress with sessions from monitor + drill.
    app.set_screen(Screen::Progress);
    render(&mut app);
    app.progress.selected_chart = Some(id);
    render(&mut app);
    app.progress.selected_chart = None;
    render(&mut app);

    // Settings.
    app.set_screen(Screen::Settings);
    render(&mut app);
    app.settings.ui_scale = 1.1;
    app.settings.mock_mode = false;
    let ctx = egui::Context::default();
    if let Ok(()) = app.save_settings(Some(&ctx)) {
        // ignore errors if config path is fine (it is temp)
    }
    render(&mut app);

    // Stage while on Drill screen (idle) and with recap.
    app.set_screen(Screen::Drill);
    app.set_stage(true);
    render(&mut app);
    app.set_stage(false);

    // Narrow window rendering should not panic either.
    let ctx = egui::Context::default();
    let narrow = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(820.0, 620.0))),
        time: Some(1.0),
        ..Default::default()
    };
    for screen in Screen::ALL {
        app.set_screen(screen);
        let output = ctx.run_ui(narrow.clone(), |ui| app.draw(ui));
        output.drop_without_applying_deltas();
    }
}

#[test]
fn progress_view_with_saved_sessions_renders() {
    let (_dir, mut app) = make_app();
    let id = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(4), "")
        .unwrap();
    app.set_chart_for_drill(&id, "Test Beat");
    app.drill.bpm = 120.0;
    app.drill.play_along = true;
    app.drill.adaptive = false;
    let start = 1_000_000_000i64;
    app.start_drill(start).unwrap();
    app.advance_drill(start + 4_300_000_000);
    let recap = app.stop_drill().unwrap();
    assert!(recap.saved);
    app.set_screen(Screen::Progress);
    app.progress.selected_chart = Some(id);
    render(&mut app);
    let aggregate = app.store.aggregate_stats(None, None).unwrap();
    assert_eq!(aggregate.session_count, 1);
    assert_eq!(aggregate.total_hits, recap.total_hits);
}

#[test]
fn progress_insights_render_multi_day_history_and_chart_scope() {
    let (_dir, mut app) = make_app();
    let id = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(4), "")
        .unwrap();
    for (index, (date, accuracy)) in [
        ("2026-03-04", 94.0),
        ("2026-03-06", 90.0),
        ("2026-03-10", 78.0),
    ]
    .into_iter()
    .enumerate()
    {
        let bars = vec![
            bar(0, 100.0, accuracy, 16),
            bar(1, 100.0, 92.0, 16),
            bar(2, 100.0, 91.0, 16),
            bar(3, 100.0, 88.0, 16),
        ];
        let mut rec = record(
            &format!("insights-{index}"),
            &format!("{date}T10:00:00+00:00"),
            bars,
        );
        rec.summary.chart_id = Some(id.clone());
        app.store
            .save_session(&rec.summary, &[], &rec.drill_bars, &[], &[])
            .unwrap();
    }
    app.set_screen(Screen::Progress);
    app.progress.selected_chart = None;
    render(&mut app);
    app.progress.selected_chart = Some(id);
    render(&mut app);
    assert_eq!(
        app.store.list_sessions(None, None, None, 20).unwrap().len(),
        3
    );
}

#[test]
fn live_first_startup_does_not_force_demo_and_auto_connect_is_safe_without_ports() {
    let (_dir, mut app) = make_app();
    // Fresh app starts quiet and live-first: no demo playing, no live port.
    assert!(!app.settings.mock_mode || !app.monitor.demo_running);
    assert!(!app.is_live());
    // On a headless host without MIDI ports this is a clean no-op.
    assert!(!app.auto_connect_midi());
    assert!(app.midi.input_ports.is_empty() || app.is_live());
    // Starting the demo explicitly still works and marks it running.
    app.start_monitor_demo(1_000_000_000).unwrap();
    assert!(app.monitor.demo_running);
}

fn synth_monitor_tempo_hits(base_ns: i64, start_s: f64, bpm: f64, count: usize) -> Vec<HitEvent> {
    let interval_s = 60.0 / bpm;
    let groups = ["kick", "snare", "hihat"];
    (0..count)
        .map(|index| {
            let time_s = start_s + index as f64 * interval_s;
            let group = groups[index % 3];
            HitEvent {
                timestamp_ns: base_ns + (time_s * 1_000_000_000.0).round() as i64,
                session_time_s: time_s,
                note: match group {
                    "kick" => 36,
                    "hihat" => 42,
                    _ => 38,
                },
                velocity: 100,
                pad: format!("{group}_head"),
                group: group.to_string(),
                zone: "head".to_string(),
                hihat_cc4: None,
                position_cc: None,
            }
        })
        .collect()
}

fn push_monitor_hits(app: &mut DrumBenchApp, hits: Vec<HitEvent>) {
    for hit in hits {
        app.monitor.push_hit(hit);
    }
}

#[test]
fn monitor_save_excludes_break_gap_from_duration_but_keeps_raw_events() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    let base = app.now_ns();
    app.monitor.session_start_ns = Some(base);

    // Two 40s takes at 120 BPM separated by a 12s idle gap.
    let mut hits = synth_monitor_tempo_hits(base, 0.0, 120.0, 81);
    hits.extend(synth_monitor_tempo_hits(base, 52.0, 120.0, 81));
    let total_raw = hits.len();
    push_monitor_hits(&mut app, hits);

    let session_id = app.save_monitor_summary().unwrap();
    let session = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(session.summary.total_hits, total_raw);
    // Active practice span is 80s; the 12s break is excluded even though the
    // wall span between first and last hit is 92s.
    assert!(
        (session.summary.duration_s - 80.0).abs() < 1.5,
        "duration was {}",
        session.summary.duration_s
    );
    assert!(session.summary.duration_s < 85.0);
    let peak = session.summary.bpm_peak.expect("peak bpm");
    assert!((peak - 120.0).abs() < 8.0, "peak was {peak}");
    assert!(session.summary.notes.contains("2 takes"));
    assert!(session.summary.notes.to_lowercase().contains("break"));
    assert!(app
        .monitor
        .flash
        .as_ref()
        .map_or(false, |flash| flash.ok && flash.text.contains("2 takes")));

    // Every raw hit is still stored for training data.
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), total_raw);
}

#[test]
fn monitor_save_tempo_switch_uses_latest_take_not_whole_average() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    let base = app.now_ns();
    app.monitor.session_start_ns = Some(base);

    // Continuous 150 BPM -> 120 BPM switch without a gap: the latest take is
    // 120 BPM while the peak take is 150 BPM, so a whole-session average
    // (~135 BPM) would contaminate next_step.
    let mut hits = synth_monitor_tempo_hits(base, 0.0, 150.0, 101);
    hits.extend(synth_monitor_tempo_hits(base, 40.5, 120.0, 101));
    let total_raw = hits.len();
    push_monitor_hits(&mut app, hits);

    let session_id = app.save_monitor_summary().unwrap();
    let session = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(session.summary.total_hits, total_raw);

    let peak = session.summary.bpm_peak.expect("peak bpm");
    assert!((peak - 150.0).abs() < 8.0, "peak was {peak}");
    assert!(
        (session.summary.duration_s - 90.0).abs() < 2.0,
        "active duration was {}",
        session.summary.duration_s
    );
    assert!(session
        .summary
        .notes
        .to_lowercase()
        .contains("tempo switch"));
    assert!(
        session.summary.next_step.contains("120"),
        "next_step was {}",
        session.summary.next_step
    );
    assert!(!session.summary.next_step.contains("135"));

    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), total_raw);
}

#[test]
fn monitor_recording_keeps_more_than_2048_hits() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    let total = 2500usize;
    let start_ns = 1_000_000_000i64;
    app.monitor.session_start_ns = Some(start_ns);
    for index in 0..total {
        let ts = start_ns + (index as i64) * 20_000_000;
        app.monitor.push_hit(HitEvent {
            timestamp_ns: ts,
            session_time_s: (index as f64) * 0.02,
            note: 38,
            velocity: if index % 2 == 0 { 95 } else { 30 },
            pad: "snare_head".to_string(),
            group: "snare".to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        });
    }
    assert_eq!(app.monitor.hits.len(), total);
    let session_id = app.save_monitor_summary().unwrap();
    let session = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(session.summary.total_hits, total);
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), total);
}

// ---------------------------------------------------------------------------
// Monitor auto-save, lifecycle and event preservation
// ---------------------------------------------------------------------------

fn live_hit(timestamp_ns: i64, velocity: i32) -> HitEvent {
    HitEvent {
        timestamp_ns,
        session_time_s: 0.0,
        note: 38,
        velocity,
        pad: "snare_head".to_string(),
        group: "snare".to_string(),
        zone: "head".to_string(),
        hihat_cc4: None,
        position_cc: None,
    }
}

fn record_live_hit(app: &mut DrumBenchApp, timestamp_ns: i64, now_ns: i64, velocity: i32) {
    app.record_live_event(
        MidiEvent::Hit(live_hit(timestamp_ns, velocity)),
        now_ns,
    );
}

#[derive(Default)]
struct FakeMidiState {
    ports: Vec<String>,
    callback: Option<RawMidiCallback>,
    closed: bool,
}

#[derive(Clone, Default)]
struct FakeMidiBackend {
    state: Arc<Mutex<FakeMidiState>>,
}

impl FakeMidiBackend {
    fn new(ports: &[&str]) -> Self {
        let backend = Self::default();
        backend.state.lock().unwrap().ports =
            ports.iter().map(|port| (*port).to_string()).collect();
        backend
    }

    fn emit(&self, bytes: &[u8], captured_ns: i64) {
        let callback = self.state.lock().unwrap().callback.clone();
        if let Some(callback) = callback {
            callback(bytes, captured_ns);
        }
    }

    fn closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }
}

impl MidiInputBackend for FakeMidiBackend {
    fn list_ports(&self) -> Vec<String> {
        self.state.lock().unwrap().ports.clone()
    }

    fn open(&mut self, _port: &str, callback: RawMidiCallback) -> Result<(), String> {
        let mut state = self.state.lock().unwrap();
        state.callback = Some(callback);
        state.closed = false;
        Ok(())
    }

    fn close(&mut self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.callback = None;
    }
}

#[test]
fn monitor_periodic_autosave_upserts_one_session_and_appends_events() {
    let (_dir, mut app) = make_app();
    let t0 = app.now_ns();
    record_live_hit(&mut app, t0, t0, 100);
    app.tick(t0);
    assert!(app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap()
        .is_empty());

    // Keep recent activity so the 15s periodic boundary (not idle) flushes.
    record_live_hit(&mut app, t0 + 14_000_000_000, t0 + 14_000_000_000, 101);
    app.tick(t0 + MONITOR_AUTOSAVE_INTERVAL_NS);

    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    let session_id = sessions[0].session_id.clone();
    assert_eq!(sessions[0].total_hits, 2);
    assert_eq!(app.monitor.saved_sessions, 1);
    assert_eq!(app.monitor_persisted_events, 2);
    assert_eq!(app.monitor_persisted_hits, 2);
    assert_eq!(app.monitor_active_session_id.as_deref(), Some(session_id.as_str()));
    assert_eq!(
        app.monitor_last_saved_ns,
        Some(t0 + MONITOR_AUTOSAVE_INTERVAL_NS)
    );

    record_live_hit(&mut app, t0 + 29_000_000_000, t0 + 29_000_000_000, 102);
    app.tick(t0 + 2 * MONITOR_AUTOSAVE_INTERVAL_NS);

    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, session_id);
    assert_eq!(sessions[0].total_hits, 3);
    assert_eq!(app.monitor.saved_sessions, 1);
    assert_eq!(app.monitor_persisted_events, 3);
    assert_eq!(app.monitor_persisted_hits, 3);
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    let velocities: Vec<i32> = raw
        .iter()
        .map(|event| match event {
            MidiEvent::Hit(hit) => hit.velocity,
            other => panic!("expected hit, got {other:?}"),
        })
        .collect();
    assert_eq!(velocities, vec![100, 101, 102]);
}

#[test]
fn monitor_idle_flush_after_five_seconds_without_new_hits() {
    let (_dir, mut app) = make_app();
    let t0 = app.now_ns();
    record_live_hit(&mut app, t0, t0, 100);
    app.tick(t0);
    app.tick(t0 + MONITOR_IDLE_FLUSH_NS - 1);
    assert!(app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap()
        .is_empty());

    let flush_at = t0 + MONITOR_IDLE_FLUSH_NS;
    app.tick(flush_at);
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].total_hits, 1);
    assert_eq!(app.monitor.saved_sessions, 1);
    assert_eq!(app.monitor_persisted_events, 1);
    assert_eq!(app.monitor_last_saved_ns, Some(flush_at));
}

#[test]
fn monitor_reset_flushes_and_starts_new_session() {
    let (_dir, mut app) = make_app();
    let t0 = app.now_ns();
    record_live_hit(&mut app, t0, t0, 100);
    app.reset_monitor(t0 + 1_000_000_000);
    assert!(app.monitor.hits.is_empty());
    assert!(app.monitor.events.is_empty());
    assert!(app.monitor_active_session_id.is_none());
    assert_eq!(app.monitor_persisted_events, 0);
    assert_eq!(app.monitor_persisted_hits, 0);
    assert_eq!(app.monitor.saved_sessions, 1);
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    let first_id = sessions[0].session_id.clone();
    assert_eq!(sessions[0].total_hits, 1);

    record_live_hit(&mut app, t0 + 2_000_000_000, t0 + 2_000_000_000, 101);
    app.reset_monitor(t0 + 3_000_000_000);
    assert!(app.monitor.hits.is_empty());
    assert!(app.monitor.events.is_empty());
    assert!(app.monitor_active_session_id.is_none());
    assert_eq!(app.monitor.saved_sessions, 2);
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 2);
    assert!(sessions.iter().all(|session| session.total_hits == 1));
    assert!(sessions.iter().any(|session| session.session_id != first_id));
}

#[test]
fn monitor_explicit_save_is_idempotent_and_continues_session() {
    let (_dir, mut app) = make_app();
    let t0 = app.now_ns();
    record_live_hit(&mut app, t0, t0, 100);
    record_live_hit(&mut app, t0 + 500_000_000, t0 + 500_000_000, 101);

    let id1 = app.save_monitor_summary().unwrap();
    let id2 = app.save_monitor_summary().unwrap();
    assert_eq!(id1, id2);
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].total_hits, 2);
    let raw = app
        .store
        .load_raw_events(&id1, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), 2);
    assert_eq!(app.monitor.saved_sessions, 1);
    assert_eq!(app.monitor_active_session_id.as_deref(), Some(id1.as_str()));

    record_live_hit(&mut app, t0 + 1_000_000_000, t0 + 1_000_000_000, 102);
    let id3 = app.save_monitor_summary().unwrap();
    assert_eq!(id3, id1);
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].total_hits, 3);
    let raw = app
        .store
        .load_raw_events(&id1, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), 3);
    assert_eq!(app.monitor.saved_sessions, 1);
}

#[test]
fn monitor_drop_auto_saves_pending_live_hits_once() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("config").join("gui_settings.json");
    {
        let mut app = DrumBenchApp::with_paths(&db, &config);
        app.stop_monitor_demo();
        let t0 = app.now_ns();
        record_live_hit(&mut app, t0, t0, 100);
        app.tick(t0 + MONITOR_IDLE_FLUSH_NS);
        assert_eq!(app.monitor.saved_sessions, 1);
        record_live_hit(&mut app, t0 + 6_000_000_000, t0 + 6_000_000_000, 101);
        // Dropping with one pending live hit must append it once.
    }
    let live_session_id = {
        let store = drum_bench_storage::SessionStore::open(&db).unwrap();
        let sessions = store
            .list_sessions(None, None, Some("monitor"), 100)
            .unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].total_hits, 2);
        let raw = store.load_raw_events(&sessions[0].session_id, None).unwrap();
        assert_eq!(raw.len(), 2);
        sessions[0].session_id.clone()
    };

    // Demo sessions are explicitly saved, never silently auto-saved on drop.
    {
        let mut demo_app = DrumBenchApp::with_paths(&db, &config);
        let t0 = demo_app.now_ns();
        demo_app.start_monitor_demo(t0).unwrap();
        assert!(!demo_app.monitor.hits.is_empty());
    }
    let store = drum_bench_storage::SessionStore::open(&db).unwrap();
    let sessions = store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, live_session_id);
    assert_eq!(sessions[0].total_hits, 2);
    assert_eq!(
        store.load_raw_events(&live_session_id, None).unwrap().len(),
        2
    );
}

#[test]
fn monitor_started_at_uses_wall_span_not_active_duration() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    let base = app.now_ns();
    app.monitor.session_start_ns = Some(base);
    // Two takes separated by a 332s break: 1765s wall span, 1433s active.
    // Dense steady hits keep each take continuous for segmentation.
    let mut hit_times = vec![0.0_f64, 1.0];
    let mut t = 333.0_f64;
    while t <= 1765.0 + 1e-9 {
        hit_times.push(t);
        t += 0.5;
    }
    for time_s in hit_times {
        app.monitor.push_hit(HitEvent {
            timestamp_ns: base + (time_s * 1_000_000_000.0).round() as i64,
            session_time_s: time_s,
            note: 38,
            velocity: 100,
            pad: "snare_head".to_string(),
            group: "snare".to_string(),
            zone: "head".to_string(),
            hihat_cc4: None,
            position_cc: None,
        });
    }
    let session_id = app.save_monitor_summary().unwrap();
    let session = app.store.get_session(&session_id).unwrap().unwrap();
    assert!(
        (session.summary.duration_s - 1433.0).abs() < 1.0,
        "duration was {}",
        session.summary.duration_s
    );
    assert!(session.summary.notes.contains("2 takes"));
    let started = chrono::DateTime::parse_from_rfc3339(&session.summary.started_at)
        .unwrap()
        .with_timezone(&chrono::Utc);
    let ended = chrono::DateTime::parse_from_rfc3339(&session.summary.ended_at)
        .unwrap()
        .with_timezone(&chrono::Utc);
    let wall_span_s = (ended - started).num_milliseconds() as f64 / 1000.0;
    assert!(
        (wall_span_s - 1765.0).abs() < 2.0,
        "started_at/ended_at span was {wall_span_s}s"
    );
}

#[test]
fn monitor_persists_pedal_and_choke_events_incrementally() {
    let (_dir, mut app) = make_app();
    let t0 = app.now_ns();
    let raw_rows = |app: &DrumBenchApp| -> Vec<(i64, String)> {
        let mut stmt = app
            .store
            .connection()
            .prepare("SELECT id, event_type FROM raw_events ORDER BY id")
            .unwrap();
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(|row| row.unwrap())
            .collect()
    };

    app.record_live_event(MidiEvent::Hit(live_hit(t0, 100)), t0);
    app.record_live_event(
        MidiEvent::Pedal(PedalEvent {
            timestamp_ns: t0 + 100_000_000,
            session_time_s: 0.0,
            control: 4,
            value: 80,
        }),
        t0 + 100_000_000,
    );
    app.record_live_event(
        MidiEvent::Choke(ChokeEvent {
            timestamp_ns: t0 + 200_000_000,
            session_time_s: 0.0,
            note: 49,
            pad: "crash1_bow".to_string(),
            pressure: 60,
        }),
        t0 + 200_000_000,
    );
    app.tick(t0 + 200_000_000 + MONITOR_IDLE_FLUSH_NS);

    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    let session_id = sessions[0].session_id.clone();
    assert_eq!(sessions[0].total_hits, 1);
    let rows_before = raw_rows(&app);
    assert_eq!(
        rows_before
            .iter()
            .map(|(_, kind)| kind.as_str())
            .collect::<Vec<_>>(),
        vec!["hit", "pedal", "choke"]
    );
    assert_eq!(app.monitor_persisted_events, 3);
    assert_eq!(app.monitor_persisted_hits, 1);

    let t1 = t0 + 6_000_000_000;
    app.record_live_event(
        MidiEvent::Pedal(PedalEvent {
            timestamp_ns: t1,
            session_time_s: 0.0,
            control: 4,
            value: 100,
        }),
        t1,
    );
    app.record_live_event(
        MidiEvent::Choke(ChokeEvent {
            timestamp_ns: t1 + 100_000_000,
            session_time_s: 0.0,
            note: 49,
            pad: "crash1_bow".to_string(),
            pressure: 70,
        }),
        t1 + 100_000_000,
    );
    app.record_live_event(MidiEvent::Hit(live_hit(t1 + 200_000_000, 90)), t1 + 200_000_000);
    app.tick(t1 + 200_000_000 + MONITOR_IDLE_FLUSH_NS);

    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, session_id);
    assert_eq!(sessions[0].total_hits, 2);
    let loaded = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    let kinds: Vec<&str> = loaded
        .iter()
        .map(|event| match event {
            MidiEvent::Hit(_) => "hit",
            MidiEvent::Pedal(_) => "pedal",
            MidiEvent::Choke(_) => "choke",
        })
        .collect();
    assert_eq!(kinds, vec!["hit", "pedal", "choke", "pedal", "choke", "hit"]);
    match &loaded[1] {
        MidiEvent::Pedal(pedal) => assert_eq!((pedal.control, pedal.value), (4, 80)),
        other => panic!("expected pedal, got {other:?}"),
    }
    match &loaded[2] {
        MidiEvent::Choke(choke) => assert_eq!(
            (choke.note, choke.pad.as_str(), choke.pressure),
            (49, "crash1_bow", 60)
        ),
        other => panic!("expected choke, got {other:?}"),
    }
    let rows_after = raw_rows(&app);
    assert_eq!(rows_after.len(), 6);
    assert_eq!(&rows_after[..3], rows_before.as_slice());
    assert!(rows_after[3].0 > rows_before[2].0);
    assert_eq!(app.monitor_persisted_events, 6);
    assert_eq!(app.monitor_persisted_hits, 2);
    assert_eq!(app.monitor.saved_sessions, 1);
}

#[test]
fn monitor_disconnect_flushes_queued_events_before_stop() {
    let (_dir, mut app) = make_app();
    let backend = FakeMidiBackend::new(&["Fake Kit"]);
    let mut listener =
        MidiListener::with_backend(app.profile.clone(), Box::new(backend.clone()))
            .with_port(Some("Fake Kit"));
    listener.start().unwrap();
    app.midi.selected_input = Some("Fake Kit".to_string());
    app.midi.listener = Some(listener);
    assert!(app.is_live());

    let t0 = app.now_ns();
    backend.emit(&[0x99, 38, 100], t0);
    backend.emit(&[0xB9, 4, 80], t0 + 10_000_000);
    app.disconnect_midi();

    assert!(!app.is_live());
    assert!(app.midi.listener.is_none());
    assert!(backend.closed());
    assert!(app
        .midi
        .flash
        .as_ref()
        .is_some_and(|flash| flash.ok && flash.text.contains("Disconnected")));
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    let session_id = sessions[0].session_id.clone();
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), 2);
    assert!(matches!(raw[0], MidiEvent::Hit(_)));
    assert!(matches!(raw[1], MidiEvent::Pedal(_)));
    assert_eq!(app.monitor.hits.len(), 1);
    assert_eq!(app.monitor_persisted_events, 2);
    assert_eq!(app.monitor_persisted_hits, 1);
    assert!(app.monitor_active_session_id.is_some());
    assert!(app.monitor_last_save_error.is_none());
}

#[test]
fn monitor_reset_aborts_on_flush_failure_preserving_hits() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    let t0 = app.now_ns();
    record_live_hit(&mut app, t0, t0, 100);
    let session_id = app.save_monitor_summary().unwrap();

    app.store
        .connection()
        .execute_batch(
            "CREATE TRIGGER fail_raw_insert BEFORE INSERT ON raw_events \
             BEGIN SELECT RAISE(ABORT, 'forced raw failure'); END;",
        )
        .unwrap();
    record_live_hit(&mut app, t0 + 1_000_000_000, t0 + 1_000_000_000, 101);
    app.reset_monitor(t0 + 2_000_000_000);

    assert_eq!(app.monitor.hits.len(), 2);
    assert_eq!(app.monitor.events.len(), 2);
    assert_eq!(app.monitor_persisted_events, 1);
    assert_eq!(app.monitor_persisted_hits, 1);
    assert_eq!(
        app.monitor_active_session_id.as_deref(),
        Some(session_id.as_str())
    );
    assert!(app
        .monitor
        .flash
        .as_ref()
        .is_some_and(|flash| !flash.ok && flash.text.contains("Could not save session")));
    assert!(app
        .monitor_last_save_error
        .as_ref()
        .is_some_and(|error| error.contains("forced raw failure")));
    let record = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(record.summary.total_hits, 1);
    assert_eq!(record.raw_event_count, 1);

    app.store
        .connection()
        .execute_batch("DROP TRIGGER fail_raw_insert;")
        .unwrap();
    app.reset_monitor(t0 + 3_000_000_000);
    assert!(app.monitor.hits.is_empty());
    assert!(app.monitor.events.is_empty());
    assert!(app.monitor_active_session_id.is_none());
    assert!(app.monitor_last_save_error.is_none());
    let record = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(record.summary.total_hits, 2);
    assert_eq!(record.raw_event_count, 2);
    assert_eq!(
        app.store
            .list_sessions(None, None, Some("monitor"), 100)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn monitor_persists_pedal_and_choke_only_epoch() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("config").join("gui_settings.json");
    let explicit_id;
    let reset_id;
    {
        let mut app = DrumBenchApp::with_paths(&db, &config);
        app.stop_monitor_demo();
        let t0 = app.now_ns();

        // Explicit save of a pedal/choke-only epoch (no hits yet).
        app.record_live_event(
            MidiEvent::Pedal(PedalEvent {
                timestamp_ns: t0,
                session_time_s: 0.0,
                control: 4,
                value: 20,
            }),
            t0,
        );
        app.record_live_event(
            MidiEvent::Choke(ChokeEvent {
                timestamp_ns: t0 + 100_000_000,
                session_time_s: 0.0,
                note: 49,
                pad: "crash1_bow".to_string(),
                pressure: 40,
            }),
            t0 + 100_000_000,
        );
        explicit_id = app.save_monitor_summary().unwrap();
        assert_eq!(app.monitor.saved_sessions, 1);
        let record = app.store.get_session(&explicit_id).unwrap().unwrap();
        assert_eq!(record.summary.mode, "monitor");
        assert_eq!(record.summary.total_hits, 0);
        assert_eq!(record.raw_event_count, 2);
        let raw = app
            .store
            .load_raw_events(&explicit_id, Some(&app.profile))
            .unwrap();
        assert!(matches!(raw[0], MidiEvent::Pedal(_)));
        assert!(matches!(raw[1], MidiEvent::Choke(_)));

        // Reset flushes another pedal/choke-only epoch and finalizes it.
        app.reset_monitor(t0 + 1_000_000_000);
        let t1 = t0 + 2_000_000_000;
        app.record_live_event(
            MidiEvent::Pedal(PedalEvent {
                timestamp_ns: t1,
                session_time_s: 0.0,
                control: 4,
                value: 25,
            }),
            t1,
        );
        app.record_live_event(
            MidiEvent::Choke(ChokeEvent {
                timestamp_ns: t1 + 100_000_000,
                session_time_s: 0.0,
                note: 49,
                pad: "crash1_bow".to_string(),
                pressure: 45,
            }),
            t1 + 100_000_000,
        );
        app.reset_monitor(t1 + 1_000_000_000);
        assert_eq!(app.monitor.saved_sessions, 2);
        assert!(app.monitor.hits.is_empty());
        assert!(app.monitor.events.is_empty());
        let sessions = app
            .store
            .list_sessions(None, None, Some("monitor"), 100)
            .unwrap();
        assert_eq!(sessions.len(), 2);
        reset_id = sessions
            .iter()
            .find(|session| session.session_id != explicit_id)
            .unwrap()
            .session_id
            .clone();
        let record = app.store.get_session(&reset_id).unwrap().unwrap();
        assert_eq!(record.summary.total_hits, 0);
        assert_eq!(record.raw_event_count, 2);

        // Drop flushes a final pending pedal/choke-only epoch.
        let t2 = t1 + 2_000_000_000;
        app.record_live_event(
            MidiEvent::Pedal(PedalEvent {
                timestamp_ns: t2,
                session_time_s: 0.0,
                control: 4,
                value: 30,
            }),
            t2,
        );
        app.record_live_event(
            MidiEvent::Choke(ChokeEvent {
                timestamp_ns: t2 + 100_000_000,
                session_time_s: 0.0,
                note: 49,
                pad: "crash1_bow".to_string(),
                pressure: 50,
            }),
            t2 + 100_000_000,
        );
    }

    let store = drum_bench_storage::SessionStore::open(&db).unwrap();
    let sessions = store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 3);
    assert!(sessions.iter().all(|session| session.total_hits == 0));
    let ids: BTreeSet<String> = sessions
        .iter()
        .map(|session| session.session_id.clone())
        .collect();
    assert_eq!(ids.len(), 3);
    assert!(ids.contains(&explicit_id));
    assert!(ids.contains(&reset_id));
    for session in &sessions {
        let raw = store.load_raw_events(&session.session_id, None).unwrap();
        assert_eq!(raw.len(), 2);
        assert!(matches!(raw[0], MidiEvent::Pedal(_)));
        assert!(matches!(raw[1], MidiEvent::Choke(_)));
    }
}

#[test]
fn monitor_live_reconnect_preserves_session_id_and_started_at() {
    let (_dir, mut app) = make_app();
    let backend = FakeMidiBackend::new(&["Fake Kit"]);
    let mut listener =
        MidiListener::with_backend(app.profile.clone(), Box::new(backend.clone()))
            .with_port(Some("Fake Kit"));
    listener.start().unwrap();
    app.midi.selected_input = Some("Fake Kit".to_string());
    app.midi.listener = Some(listener);
    let base = app.now_ns();
    backend.emit(&[0x99, 38, 100], base);
    backend.emit(&[0x99, 36, 100], base + 500_000_000);
    app.disconnect_midi();

    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    let session_id = sessions[0].session_id.clone();
    let started_at = sessions[0].started_at.clone();
    assert_eq!(
        app.monitor_active_session_id.as_deref(),
        Some(session_id.as_str())
    );
    assert_eq!(app.monitor_persisted_events, 2);

    // Reconnect with a fresh listener; the same session must continue.
    let backend2 = FakeMidiBackend::new(&["Fake Kit"]);
    let mut listener2 =
        MidiListener::with_backend(app.profile.clone(), Box::new(backend2.clone()))
            .with_port(Some("Fake Kit"));
    listener2.start().unwrap();
    app.midi.listener = Some(listener2);
    assert!(app.is_live());
    backend2.emit(&[0x99, 38, 90], base + 10_000_000_000);
    backend2.emit(&[0x99, 36, 90], base + 10_500_000_000);
    app.disconnect_midi();

    assert_eq!(
        app.monitor_active_session_id.as_deref(),
        Some(session_id.as_str())
    );
    let sessions = app
        .store
        .list_sessions(None, None, Some("monitor"), 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, session_id);
    assert_eq!(sessions[0].started_at, started_at);
    assert_eq!(sessions[0].total_hits, 4);
    assert!(sessions[0].notes.contains("2 takes"));
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    assert_eq!(raw.len(), 4);
    let times: Vec<f64> = raw
        .iter()
        .map(|event| match event {
            MidiEvent::Hit(hit) => hit.session_time_s,
            other => panic!("expected hit, got {other:?}"),
        })
        .collect();
    for (actual, expected) in times.iter().zip([0.0, 0.5, 10.0, 10.5]) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "session times were {times:?}"
        );
    }
}

#[test]
fn monitor_demo_start_does_not_collapse_initial_hits_to_zero() {
    let (_dir, mut app) = make_app();
    let t0 = 1_000_000_000i64;
    app.start_monitor_demo(t0).unwrap();
    let hits: Vec<HitEvent> = app.monitor.hits.iter().cloned().collect();
    assert!(hits.len() >= 6, "expected initial demo hits, got {}", hits.len());
    assert!(hits[0].session_time_s >= 0.0);
    for pair in hits.windows(2) {
        assert!(
            pair[1].session_time_s > pair[0].session_time_s,
            "initial demo session times must be strictly increasing: {:?}",
            hits.iter()
                .map(|hit| hit.session_time_s)
                .collect::<Vec<_>>()
        );
    }
    assert!(hits
        .iter()
        .skip(1)
        .all(|hit| hit.session_time_s > 0.0));

    // Persisted demo events must preserve the same distinct timestamps.
    let session_id = app.save_monitor_summary().unwrap();
    let raw = app
        .store
        .load_raw_events(&session_id, Some(&app.profile))
        .unwrap();
    let raw_times: Vec<f64> = raw
        .iter()
        .map(|event| match event {
            MidiEvent::Hit(hit) => hit.session_time_s,
            other => panic!("expected hit, got {other:?}"),
        })
        .collect();
    assert_eq!(raw_times.len(), hits.len());
    for pair in raw_times.windows(2) {
        assert!(pair[1] > pair[0], "raw demo times: {raw_times:?}");
    }
    assert!(raw_times.last().copied().unwrap_or(0.0) > 0.0);
}

// ---------------------------------------------------------------------------
// Library favorites, practice queue and chart exports
// ---------------------------------------------------------------------------

#[test]
fn library_settings_defaults_backward_compatible_and_normalized() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("library_settings.json");
    let defaults = GuiSettings::default();
    assert!(defaults.favorite_chart_ids.is_empty());
    assert!(defaults.practice_queue_ids.is_empty());

    // Old settings files without the new fields still load with no warning.
    std::fs::write(
        &config,
        r#"{"profile":"roland_default","mock_mode":true,"click_cues":true}"#,
    )
    .unwrap();
    let (legacy, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "{warning:?}");
    assert!(legacy.favorite_chart_ids.is_empty());
    assert!(legacy.practice_queue_ids.is_empty());

    // Hand-edited lists are trimmed, deduped, emptied and capped on load.
    let mut favorites: Vec<String> = vec![
        "  chart-a  ".into(),
        "".into(),
        "chart-a".into(),
        "chart-b".into(),
    ];
    for index in 0..600 {
        favorites.push(format!("extra-{index}"));
    }
    let queue: Vec<String> = vec![" q1 ".into(), "q1".into(), " ".into(), "q2".into()];
    std::fs::write(
        &config,
        serde_json::json!({
            "favorite_chart_ids": favorites,
            "practice_queue_ids": queue,
        })
        .to_string(),
    )
    .unwrap();
    let (mut repaired, warning) = GuiSettings::load(&config);
    assert!(warning.is_some());
    assert_eq!(repaired.favorite_chart_ids[0], "chart-a");
    assert_eq!(repaired.favorite_chart_ids[1], "chart-b");
    assert_eq!(
        repaired.favorite_chart_ids.len(),
        drum_bench_gui::settings::MAX_FAVORITE_CHARTS
    );
    assert_eq!(repaired.practice_queue_ids, vec!["q1", "q2"]);
    assert!(repaired.validate().is_ok());

    // Raw malformed lists are rejected by save/validate until normalized.
    let bad = GuiSettings {
        favorite_chart_ids: vec!["dup".into(), "dup".into()],
        ..GuiSettings::default()
    };
    assert!(bad.validate().is_err());
    assert!(bad.save(&config).is_err());
    assert!(repaired.normalize_library_ids() == false);
}

#[test]
fn library_favorites_and_queue_persist_dedupe_move_and_prune() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sessions.db");
    let config = dir.path().join("config").join("gui_settings.json");
    let mut app = DrumBenchApp::with_paths(&db, &config);
    let demo = app.quick_start_demo_chart().unwrap();
    let other = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(4), "")
        .unwrap();

    app.select_chart(&demo);
    assert_eq!(app.toggle_selected_favorite().unwrap(), true);
    assert!(app.is_favorite(&demo));
    app.select_chart(&other);
    assert_eq!(app.toggle_selected_favorite().unwrap(), true);
    assert_eq!(app.toggle_selected_favorite().unwrap(), false);
    assert!(!app.is_favorite(&other));

    app.add_to_practice_queue(&demo).unwrap();
    app.add_to_practice_queue(&demo).unwrap(); // duplicate ignored
    app.add_to_practice_queue(&other).unwrap();
    assert_eq!(
        app.settings.practice_queue_ids,
        vec![demo.clone(), other.clone()]
    );
    app.add_selected_to_practice_queue().unwrap(); // selected is `other`, already queued
    assert_eq!(app.settings.practice_queue_ids.len(), 2);

    app.move_practice_queue_up(1).unwrap();
    assert_eq!(
        app.settings.practice_queue_ids,
        vec![other.clone(), demo.clone()]
    );
    app.move_practice_queue_down(0).unwrap();
    assert_eq!(
        app.settings.practice_queue_ids,
        vec![demo.clone(), other.clone()]
    );
    app.move_practice_queue_up(0).unwrap(); // no-op at boundary
    app.move_practice_queue_down(1).unwrap();

    let loaded = GuiSettings::load(&config).0;
    assert_eq!(loaded.favorite_chart_ids, vec![demo.clone()]);
    assert_eq!(loaded.practice_queue_ids, vec![demo.clone(), other.clone()]);

    // Queue actions route the first queued chart to Drill.
    app.start_first_queued_chart().unwrap();
    assert_eq!(app.screen, Screen::Drill);
    match &app.drill.source {
        DrillSource::Chart { id, .. } => assert_eq!(id, &demo),
        other => panic!("unexpected drill source: {other:?}"),
    }
    assert_eq!(app.practice_queue_progress(), (1, 2));

    // Fresh app restores favorites + queue.
    let mut restored = DrumBenchApp::with_paths(&db, &config);
    assert_eq!(restored.settings.favorite_chart_ids, vec![demo.clone()]);
    assert_eq!(
        restored.settings.practice_queue_ids,
        vec![demo.clone(), other.clone()]
    );

    // Favorites filter combines with text filtering.
    restored.set_screen(Screen::Library);
    restored.library.favorites_only = true;
    let visible = restored.filtered_library_charts();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].id, demo);
    restored.library.filter = "no-such-text".to_string();
    assert!(restored.filtered_library_charts().is_empty());
    restored.library.filter.clear();
    restored.library.favorites_only = false;
    assert_eq!(restored.filtered_library_charts().len(), 2);

    // Deleting the selected chart prunes stale favorite/queue ids and persists.
    restored.select_chart(&other);
    restored.delete_selected_chart().unwrap();
    assert_eq!(restored.settings.favorite_chart_ids, vec![demo.clone()]);
    assert_eq!(restored.settings.practice_queue_ids, vec![demo.clone()]);
    let post_delete = GuiSettings::load(&config).0;
    assert_eq!(post_delete.practice_queue_ids, vec![demo.clone()]);

    // Remove and clear work and persist.
    restored.add_to_practice_queue(&demo).unwrap();
    let first_demo = restored.settings.favorite_chart_ids[0].clone();
    assert_eq!(first_demo, demo);
    restored.remove_practice_queue_at(0).unwrap();
    assert!(restored.settings.practice_queue_ids.is_empty());
    assert!(restored.start_first_queued_chart().is_err());
    assert!(restored.settings.practice_queue_ids.is_empty());

    // Persistence failure rolls back the in-memory mutation.
    let blocker_dir = dir.path().join("blocked_config");
    std::fs::write(&blocker_dir, "not a directory").unwrap();
    let mut failing = DrumBenchApp::with_paths(&db, &config);
    failing.config_path = blocker_dir.join("gui_settings.json"); // parent is a file -> save fails
    let before = failing.settings.favorite_chart_ids.clone();
    assert!(failing.toggle_favorite(&demo).is_err());
    assert_eq!(failing.settings.favorite_chart_ids, before);
    assert!(failing
        .library
        .flash
        .as_ref()
        .is_some_and(|flash| !flash.ok));
    failing.settings.favorite_chart_ids.clear();
    failing.settings.practice_queue_ids.clear();
}

#[test]
fn library_export_writes_all_formats_roundtrip_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let (_app_dir, mut app) = make_app();
    let export_dir = dir.path().join("nested").join("exports");
    app.library.export_dir = export_dir.to_string_lossy().into_owned();

    // No selection is an error, not a panic.
    assert!(app
        .export_selected_chart(drum_bench_gui::app::ExportFormat::AsciiTab)
        .is_err());
    assert!(app
        .library
        .export_flash
        .as_ref()
        .is_some_and(|flash| !flash.ok));

    let id = app
        .import_ascii_chart(ONE_BAR_TAB, "My / Weird: Beat?!", "Book A", Some(4), "")
        .unwrap();
    app.select_chart(&id);
    let mut paths = Vec::new();
    let expected = [
        (drum_bench_gui::app::ExportFormat::AsciiTab, ".tab"),
        (drum_bench_gui::app::ExportFormat::MusicXml, ".musicxml"),
        (drum_bench_gui::app::ExportFormat::Midi, ".mid"),
        (drum_bench_gui::app::ExportFormat::Abc, ".abc"),
    ];
    for (format, extension) in expected {
        let path = app.export_selected_chart(format).unwrap();
        assert_eq!(
            path.extension().and_then(|ext| ext.to_str()),
            Some(&extension[1..])
        );
        assert_eq!(path.parent(), Some(export_dir.as_path()));
        assert!(path.is_file());
        let bytes = std::fs::read(&path).unwrap();
        assert!(!bytes.is_empty());
        let file_name = path.file_name().unwrap().to_string_lossy();
        assert!(
            !file_name.contains(['/', ':', '?', '!', ' ']),
            "{file_name}"
        );
        let flash = app.library.export_flash.as_ref().unwrap();
        assert!(flash.ok, "{}", flash.text);
        assert!(flash.text.contains(&path.display().to_string()));
        assert!(flash.text.contains("byte"));

        // Every emitted file re-imports into a non-empty chart.
        let imported = drum_bench_core::charts::importers::import_chart_file(
            &path,
            &app.profile,
            &drum_bench_core::charts::importers::ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("re-import {:?} failed: {error}", path));
        assert!(!imported.chart.events.is_empty(), "{:?}", path);
        assert!(imported.chart.bars >= 1);
        match extension {
            ".tab" => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.contains("NAME:"));
                assert!(text.contains("HH|"));
            }
            ".musicxml" => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.contains("<score-partwise"));
                assert!(text.contains("</score-partwise>"));
            }
            ".mid" => {
                assert!(bytes.starts_with(b"MThd"));
            }
            ".abc" => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.contains("X:1"));
                assert!(text.contains("M:4/4"));
            }
            _ => unreachable!(),
        }
        paths.push(path);
    }
    // Same chart exported twice gets a unique sibling rather than overwriting.
    let again = app
        .export_selected_chart(drum_bench_gui::app::ExportFormat::AsciiTab)
        .unwrap();
    assert_ne!(again, paths[0]);
    assert!(again.is_file());

    // Invalid destinations are clear errors and keep previous files intact.
    let blocker = dir.path().join("not_a_dir");
    std::fs::write(&blocker, "file").unwrap();
    app.library.export_dir = blocker.to_string_lossy().into_owned();
    let err = app
        .export_selected_chart(drum_bench_gui::app::ExportFormat::Midi)
        .unwrap_err();
    assert!(err.contains("not a directory"), "{err}");
    assert!(app
        .library
        .export_flash
        .as_ref()
        .is_some_and(|flash| !flash.ok));

    app.library.export_dir = "   ".to_string();
    let err = app
        .export_selected_chart(drum_bench_gui::app::ExportFormat::Abc)
        .unwrap_err();
    assert!(err.contains("directory"), "{err}");
}

#[test]
fn library_queue_and_favorites_render_headlessly() {
    let (_dir, mut app) = make_app();
    let demo = app.quick_start_demo_chart().unwrap();
    let other = app
        .import_ascii_chart(ONE_BAR_TAB, "Test Beat", "Book A", Some(4), "")
        .unwrap();
    app.toggle_favorite(&demo).unwrap();
    app.add_to_practice_queue(&other).unwrap();
    app.add_to_practice_queue(&demo).unwrap();
    app.library.favorites_only = true;
    app.set_screen(Screen::Library);
    render(&mut app);
    app.library.favorites_only = false;
    app.start_first_queued_chart().unwrap();
    app.set_screen(Screen::Library);
    render(&mut app);
    app.select_chart(&demo);
    app.export_selected_chart(drum_bench_gui::app::ExportFormat::AsciiTab)
        .unwrap();
    render(&mut app);
}

// ---------------------------------------------------------------------------
// Play-Along backing track
// ---------------------------------------------------------------------------

fn write_sine_wav(path: &std::path::Path, channels: u16, rate: u32, seconds: f32) {
    let frames = (rate as f32 * seconds).round() as usize;
    let mut samples = Vec::with_capacity(frames * channels as usize);
    for frame in 0..frames {
        let t = frame as f32 / rate as f32;
        for channel in 0..channels {
            let freq = if channel == 0 { 440.0 } else { 660.0 };
            samples.push((std::f32::consts::TAU * freq * t).sin() * 0.4);
        }
    }
    write_pcm16_wav(path, channels, rate, &samples);
}

#[test]
fn play_along_screen_renders_missing_file_error_inline() {
    let (dir, mut app) = make_app();
    app.set_screen(Screen::PlayAlong);
    let missing = dir.path().join("missing-song.wav");
    app.play_along.path_input = missing.to_string_lossy().to_string();

    let error = app
        .load_play_along_from_input()
        .expect_err("missing file should fail cleanly");
    assert!(error.contains("Could not open"), "{error}");
    assert!(app.play_along.track.is_none());
    assert!(app
        .play_along
        .flash
        .as_ref()
        .is_some_and(|flash| !flash.ok && flash.text.contains("Could not open")));
    assert!(!app.play_along_snapshot().has_audio);
    assert!(!app.play_along.output.has_device());

    // Rendering the screen shows the inline error text and remains headless.
    let texts = render_texts(&mut app);
    assert!(texts.iter().any(|text| text.contains("Play-Along")));
    assert!(texts
        .iter()
        .any(|text| text.contains("Could not open") || text.contains("missing-song")));

    // Empty path also reports an inline error instead of panicking.
    let error = app.load_play_along_file("   ").unwrap_err();
    assert!(error.to_lowercase().contains("audio file path"), "{error}");
    assert!(app.play_along.flash.as_ref().is_some_and(|flash| !flash.ok));

    // Empty-state play reports that a track must be loaded first.
    let error = app.play_along_play().unwrap_err();
    assert!(
        error.to_lowercase().contains("load an audio file"),
        "{error}"
    );

    // Unsupported/corrupt file also fails cleanly.
    let bad = dir.path().join("not-audio.xyz");
    std::fs::write(&bad, b"definitely not audio").unwrap();
    let _ = app.load_play_along_file(&bad.to_string_lossy());
    assert!(app.play_along.flash.as_ref().is_some_and(|flash| !flash.ok));
    let _ = render_texts(&mut app);
}

#[test]
fn play_along_loads_temp_wav_updates_metadata_and_settings_headlessly() {
    let (dir, mut app) = make_app();
    app.set_screen(Screen::PlayAlong);
    let wav = dir.path().join("practice-loop.wav");
    write_sine_wav(&wav, 2, 8_000, 1.0);

    app.load_play_along_file(&wav.to_string_lossy()).unwrap();
    let track = app.play_along.track.clone().expect("track metadata");
    assert_eq!(track.channels, 2);
    assert_eq!(track.sample_rate, 8_000);
    assert_eq!(track.frames, 8_000);
    assert!((track.duration_s - 1.0).abs() < 0.001);
    assert_eq!(
        app.play_along.loaded_name.as_deref(),
        Some("practice-loop.wav")
    );
    let snapshot = app.play_along_snapshot();
    assert!(snapshot.has_audio);
    assert!(!snapshot.playing);
    assert_eq!(snapshot.speed, 1.0);
    assert!((snapshot.duration_s - 1.0).abs() < 0.001);
    assert!((snapshot.position_s - 0.0).abs() < 1.0e-6);
    assert_eq!(app.play_along.loop_start_s, 0.0);
    assert!((app.play_along.loop_end_s - 1.0).abs() < 0.001);
    assert!(app.play_along.flash.as_ref().is_some_and(|flash| flash.ok));
    assert!(app.status_line().contains("Play-Along"));
    assert_eq!(app.settings.playalong_audio_path, wav.to_string_lossy());
    assert_eq!(app.settings.playalong_speed, 1.0);
    assert!((app.settings.playalong_loop_end_s - 1.0).abs() < 0.001);
    assert!(app.config_path.exists(), "load persists last path/settings");

    let texts = render_texts(&mut app);
    assert!(texts.iter().any(|text| text.contains("practice-loop.wav")));
    assert!(texts.iter().any(|text| text.contains("stereo")));
    assert!(texts
        .iter()
        .any(|text| text.contains("Pitch preserved") || text.contains("WSOLA")));

    // Settings survive a fresh app/config round-trip.
    let db = dir.path().join("sessions.db");
    let loaded = GuiSettings::load(&app.config_path).0;
    assert_eq!(loaded.playalong_audio_path, wav.to_string_lossy());
    assert!((loaded.playalong_loop_end_s - 1.0).abs() < 0.001);
    let restored = DrumBenchApp::with_paths(&db, &app.config_path);
    assert_eq!(restored.play_along.path_input, wav.to_string_lossy());
    assert!(restored.play_along.track.is_none());
    assert!(!restored.play_along_snapshot().has_audio);
}

#[test]
fn play_along_speed_loop_volume_setters_clamp_and_render() {
    let (dir, mut app) = make_app();
    app.set_screen(Screen::PlayAlong);
    let wav = dir.path().join("two-seconds.wav");
    write_sine_wav(&wav, 1, 8_000, 2.0);
    app.load_play_along_file(&wav.to_string_lossy()).unwrap();

    // Speed clamps to 0.5x..1.5x and re-stretches while preserving duration.
    app.set_play_along_speed(99.0).unwrap();
    assert_eq!(app.play_along.speed, 1.5);
    assert_eq!(app.play_along_snapshot().speed, 1.5);
    assert!((app.play_along_snapshot().stretched_duration_s - 2.0 / 1.5).abs() < 0.01);
    app.set_play_along_speed(0.1).unwrap();
    assert_eq!(app.play_along.speed, 0.5);
    assert!((app.play_along_snapshot().stretched_duration_s - 4.0).abs() < 0.02);
    app.set_play_along_speed(f64::NAN).unwrap();
    assert_eq!(app.play_along.speed, 1.0);
    app.set_play_along_speed(0.75).unwrap();
    assert_eq!(app.play_along.speed, 0.75);
    assert_eq!(app.play_along_snapshot().speed, 0.75);
    assert_eq!(app.settings.playalong_speed, 0.75);

    // Volume clamps.
    app.set_play_along_volume(5.0);
    assert_eq!(app.play_along.volume, 1.0);
    assert_eq!(app.play_along_snapshot().volume, 1.0);
    app.set_play_along_volume(-3.0);
    assert_eq!(app.play_along.volume, 0.0);
    app.set_play_along_volume(f32::NAN);
    assert_eq!(app.play_along.volume, 0.0);
    app.set_play_along_volume(0.4);
    assert!((app.play_along_snapshot().volume - 0.4).abs() < 1.0e-6);

    // Loop points are original-time seconds, clamped and ordered.
    app.set_play_along_loop_range(-5.0, 99.0);
    assert_eq!(app.play_along.loop_start_s, 0.0);
    assert!((app.play_along.loop_end_s - 2.0).abs() < 0.001);
    app.set_play_along_loop_range(1.8, 0.4);
    assert!((app.play_along.loop_start_s - 0.4).abs() < 0.001);
    assert!((app.play_along.loop_end_s - 1.8).abs() < 0.001);
    app.set_play_along_loop_enabled(true);
    assert!(app.play_along.loop_enabled);
    assert!(app.play_along_snapshot().loop_active);
    let snapshot = app.play_along_snapshot();
    assert!((snapshot.loop_start_s - 0.4).abs() < 0.001);
    assert!((snapshot.loop_end_s - 1.8).abs() < 0.001);

    // Set A/B at current original position.
    app.play_along_seek(0.6);
    app.set_play_along_loop_start_to_position();
    assert!((app.play_along.loop_start_s - 0.6).abs() < 0.01);
    app.play_along_seek(1.4);
    app.set_play_along_loop_end_to_position();
    assert!((app.play_along.loop_end_s - 1.4).abs() < 0.01);
    assert!(app.play_along_snapshot().loop_active);

    // Out-of-bounds end/start clamps.
    app.set_play_along_loop_end(100.0);
    assert!((app.play_along.loop_end_s - 2.0).abs() < 0.001);
    app.set_play_along_loop_start(-3.0);
    assert_eq!(app.play_along.loop_start_s, 0.0);
    app.set_play_along_loop_start(50.0);
    assert!((app.play_along.loop_start_s - 2.0).abs() < 0.001);
    assert!(!app.play_along_snapshot().loop_active);

    // Reset valid loop and render headlessly.
    app.set_play_along_loop_range(0.5, 1.5);
    app.set_play_along_loop_enabled(true);
    app.save_play_along_settings().unwrap();
    let loaded = GuiSettings::load(&app.config_path).0;
    assert_eq!(loaded.playalong_speed, 0.75);
    assert!((loaded.playalong_volume - 0.4).abs() < 1.0e-6);
    assert!(loaded.playalong_loop_enabled);
    assert!((loaded.playalong_loop_start_s - 0.5).abs() < 0.001);
    assert!((loaded.playalong_loop_end_s - 1.5).abs() < 0.001);

    // Playback either opens a device or reports a clear error inline; never
    // panics in a headless environment.
    match app.play_along_play() {
        Ok(()) => {
            assert!(app.play_along_snapshot().playing);
            app.play_along_pause();
            assert!(!app.play_along_snapshot().playing);
        }
        Err(error) => {
            assert!(!error.is_empty());
            assert!(app.play_along.flash.as_ref().is_some_and(|flash| !flash.ok));
            assert!(app.play_along_output_status().contains("Output"));
            assert!(!app.play_along_snapshot().playing);
        }
    }
    app.play_along_stop();
    assert!(!app.play_along_snapshot().playing);
    assert!((app.play_along_snapshot().position_s - 0.0).abs() < 1.0e-6);
    let texts = render_texts(&mut app);
    assert!(texts.iter().any(|text| text.contains("two-seconds.wav")));
    assert!(texts.iter().any(|text| text.contains("0.75x")));
}

#[test]
fn play_along_settings_roundtrip_backward_compatible_and_repaired() {
    // Legacy file missing all Play-Along fields loads defaults with no warning.
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("playalong_settings.json");
    std::fs::write(&config, r#"{"profile":"roland_default","mock_mode":true}"#).unwrap();
    let (legacy, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "{warning:?}");
    assert_eq!(legacy.playalong_audio_path, "");
    assert_eq!(legacy.playalong_speed, 1.0);
    assert!((legacy.playalong_volume - 0.8).abs() < 1.0e-6);
    assert!(!legacy.playalong_loop_enabled);
    assert_eq!(legacy.playalong_loop_start_s, 0.0);
    assert_eq!(legacy.playalong_loop_end_s, 0.0);

    // Valid roundtrip through save/load.
    let mut settings = GuiSettings::default();
    settings.playalong_audio_path = "/tmp/song.mp3".to_string();
    settings.playalong_speed = 0.65;
    settings.playalong_volume = 0.55;
    settings.playalong_loop_enabled = true;
    settings.playalong_loop_start_s = 4.25;
    settings.playalong_loop_end_s = 12.5;
    settings.save(&config).unwrap();
    let (loaded, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "{warning:?}");
    assert_eq!(loaded, settings);
    assert_eq!(loaded.playalong_audio_path, "/tmp/song.mp3");
    assert_eq!(loaded.playalong_speed, 0.65);
    assert_eq!(loaded.playalong_loop_enabled, true);

    // Validation rejects invalid Play-Along values.
    let mut invalid = settings.clone();
    invalid.playalong_speed = 2.0;
    assert!(invalid.validate().unwrap_err().contains("speed"));
    invalid = settings.clone();
    invalid.playalong_speed = f64::NAN;
    assert!(invalid.validate().is_err());
    invalid = settings.clone();
    invalid.playalong_volume = -0.1;
    assert!(invalid.validate().unwrap_err().contains("volume"));
    invalid = settings.clone();
    invalid.playalong_volume = f32::INFINITY;
    assert!(invalid.validate().is_err());
    invalid = settings.clone();
    invalid.playalong_loop_end_s = 1.0;
    assert!(invalid.validate().unwrap_err().contains("loop end"));
    invalid = settings.clone();
    invalid.playalong_loop_start_s = PLAYALONG_LOOP_MAX_S + 1.0;
    assert!(invalid.validate().unwrap_err().contains("loop start"));

    // Hand-edited invalid values are repaired on load with a warning.
    let mut broken = settings.clone();
    broken.playalong_speed = 9.0;
    broken.playalong_volume = -4.0;
    broken.playalong_loop_enabled = true;
    broken.playalong_loop_start_s = 20.0;
    broken.playalong_loop_end_s = 5.0;
    std::fs::write(&config, serde_json::to_string(&broken).unwrap()).unwrap();
    let (repaired, warning) = GuiSettings::load(&config);
    assert!(warning.is_some());
    assert_eq!(repaired.playalong_speed, 1.0);
    assert!((repaired.playalong_volume - 0.8).abs() < 1.0e-6);
    assert!(!repaired.playalong_loop_enabled);
    assert_eq!(repaired.playalong_loop_start_s, 0.0);
    assert_eq!(repaired.playalong_loop_end_s, 0.0);
    assert_eq!(repaired.playalong_audio_path, "/tmp/song.mp3");
    assert!(repaired.validate().is_ok());
}

// ---------------------------------------------------------------------------
// USB audio capture settings, linking and Play-Along handoff
// ---------------------------------------------------------------------------

#[test]
fn audio_capture_settings_backward_compatible() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("legacy_audio_settings.json");
    std::fs::write(
        &config,
        r#"{
            "profile": "roland_default",
            "mock_mode": false
        }"#,
    )
    .unwrap();
    let (loaded, warning) = GuiSettings::load(&config);
    assert!(warning.is_none(), "unexpected warning: {warning:?}");
    assert!(loaded.audio_capture_enabled);
    assert_eq!(loaded.audio_input_device, None);
    assert!(loaded.validate().is_ok());

    let mut custom = loaded.clone();
    custom.audio_capture_enabled = false;
    custom.audio_input_device = Some("TD-25".to_string());
    custom.save(&config).unwrap();
    let (reloaded, warning2) = GuiSettings::load(&config);
    assert!(warning2.is_none());
    assert!(!reloaded.audio_capture_enabled);
    assert_eq!(reloaded.audio_input_device.as_deref(), Some("TD-25"));
}

#[test]
fn monitor_audio_path_persisted_on_checkpoint_and_reset_clears_it() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    let wav = app.recordings_dir.join("session-a.wav");
    app.audio_capture_path = Some(wav.clone());

    let base = app.now_ns();
    push_monitor_hits(&mut app, synth_monitor_tempo_hits(base, 0.0, 120.0, 16));
    let session_id = app.save_monitor_summary().unwrap();
    let saved = app.store.get_session(&session_id).unwrap().unwrap();
    assert_eq!(
        saved.summary.audio_path.as_deref(),
        Some(wav.to_string_lossy().as_ref())
    );

    app.reset_monitor(base + 20_000_000_000);
    assert!(app.audio_capture_path.is_none());
}

#[test]
fn open_session_audio_in_play_along_switches_screen_and_loads_wav() {
    let (_dir, mut app) = make_app();
    let wav_path = app.recordings_dir.join("class_take.wav");
    let mut writer =
        drum_bench_audio::WavStreamWriter::create(&wav_path, "TD-25", 44_100, 2).unwrap();
    writer.write_interleaved_f32(&vec![0.25f32; 4_410 * 2]).unwrap();
    writer.finalize().unwrap();

    assert_eq!(app.screen, Screen::Monitor);
    app.open_session_audio_in_play_along(&wav_path.to_string_lossy())
        .unwrap();
    assert_eq!(app.screen, Screen::PlayAlong);
    assert_eq!(
        app.play_along.loaded_path.as_deref(),
        Some(wav_path.to_string_lossy().as_ref())
    );
    assert!(app.play_along.track.is_some());
    assert!(app.progress.audio_error.is_none());

    // Missing file surfaces error on Progress instead of failing silently.
    let err = app
        .open_session_audio_in_play_along("/tmp/definitely_missing_drum_take_9999.wav")
        .unwrap_err();
    assert!(!err.is_empty());
    assert_eq!(app.progress.audio_error.as_deref(), Some(err.as_str()));
}

#[test]
fn preallocated_session_id_counts_saved_sessions_once() {
    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);
    // Simulate start_audio_capture pre-allocating an active session id before
    // the first MIDI hit is checkpointed.
    app.monitor_active_session_id = Some("prealloc-session-1".to_string());
    let base = app.now_ns();
    push_monitor_hits(&mut app, synth_monitor_tempo_hits(base, 0.0, 120.0, 8));

    let id1 = app.save_monitor_summary().unwrap();
    assert_eq!(id1, "prealloc-session-1");
    assert_eq!(app.monitor.saved_sessions, 1);

    push_monitor_hits(&mut app, synth_monitor_tempo_hits(base, 5.0, 120.0, 8));
    let id2 = app.save_monitor_summary().unwrap();
    assert_eq!(id2, "prealloc-session-1");
    assert_eq!(app.monitor.saved_sessions, 1);
}

#[test]
fn song_library_auto_matches_second_take_and_builds_report() {
    use std::f32::consts::PI;

    fn make_melodic_wav(path: &std::path::Path, duration_s: f64) {
        let sr = 44_100u32;
        let frames = (sr as f64 * duration_s) as usize;
        let chords: &[(f32, f32, f32)] = &[
            (261.63, 329.63, 392.00),
            (220.00, 261.63, 329.63),
            (349.23, 440.00, 523.25),
            (293.66, 369.99, 440.00),
        ];
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let (f1, f2, f3) = chords[((t / 0.8) as usize) % chords.len()];
            let s = 0.2 * (2.0 * PI * f1 * t).sin()
                + 0.2 * (2.0 * PI * f2 * t).sin()
                + 0.18 * (2.0 * PI * f3 * t).sin();
            samples.push(s);
            samples.push(s * 0.85);
        }
        let mut w = drum_bench_audio::WavStreamWriter::create(path, "TD-25", sr, 2).unwrap();
        w.write_interleaved_f32(&samples).unwrap();
        w.finalize().unwrap();
    }

    let (_dir, mut app) = make_app();
    app.stop_monitor_demo();
    app.reset_monitor(0);

    // Session 1: play 10s of a song, tag take #0 as "Class Groove".
    let wav1 = app.recordings_dir.join("class1.wav");
    make_melodic_wav(&wav1, 10.0);
    app.audio_capture_path = Some(wav1);
    let base = app.now_ns();
    push_monitor_hits(&mut app, synth_monitor_tempo_hits(base, 0.0, 120.0, 18));
    let s1 = app.save_monitor_summary().unwrap();

    let scan1 = app.analyze_and_match_session_takes(&s1).unwrap();
    assert_eq!(scan1.total_takes, 1);
    assert_eq!(scan1.matched_takes, 0);
    let song_id = app
        .tag_take_as_song(&s1, 0, "Class Groove", "Teacher")
        .unwrap();
    assert_eq!(song_id, "class-groove");

    // Session 2: record the same song again; auto-match must recognize it.
    app.reset_monitor(base + 30_000_000_000);
    let wav2 = app.recordings_dir.join("class2.wav");
    make_melodic_wav(&wav2, 10.0);
    app.audio_capture_path = Some(wav2);
    push_monitor_hits(
        &mut app,
        synth_monitor_tempo_hits(base + 30_000_000_000, 0.0, 124.0, 18),
    );
    let s2 = app.save_monitor_summary().unwrap();
    let scan2 = app.analyze_and_match_session_takes(&s2).unwrap();
    assert_eq!(scan2.matched_takes, 1);
    assert_eq!(scan2.unmatched_takes, 0);

    let report = app.build_song_performance_report(&song_id).unwrap();
    assert_eq!(report.title, "Class Groove");
    assert_eq!(report.artist, "Teacher");
    assert_eq!(report.take_count, 2);
    assert_eq!(report.session_count, 2);
    assert!(report.total_hits >= 36);
}
