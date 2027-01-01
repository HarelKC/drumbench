# drum-bench-rs

Rust rewrite of `drum-bench` with a native desktop GUI, reusing the same
deterministic analysis, profile and chart semantics as the Python
implementation.

> Status: the core, storage, MIDI and GUI crates live in this workspace. The
> Rust workspace is not yet wired into the parent CLI.
>
> See [PRACTICE_COVERAGE.md](PRACTICE_COVERAGE.md) for the practice-feature
> coverage audit, popular-tool comparison and remaining roadmap.

## Crates

- `crates/drum-bench-core` — framework-independent core library:
  - `models` — shared data models and constants
  - `profiles` — embedded kit profiles and YAML profile parsing
  - `charts` — canonical chart model, chart compiler and bar slicing
    - `ascii_tab` — ASCII drum tab import/export
    - `musicxml` — MusicXML / compressed MXL import/export
    - `midi_chart` — MIDI import/export
    - `abc` — ABC percussion import/export
    - `importers` — suffix-dispatched `import_chart_file` with metadata
      overrides and 1-based inclusive bar slicing
  - `analysis` — timing alignment/scoring, dynamics, per-session drill report,
    personal-best/streak records, tap-tempo estimation (`tap_tempo`),
    deterministic free-play take segmentation (`take_segments`) and
    research-driven practice insights (`insights`)
  - `engine` — drill generation (including a 40-rudiment catalog with
    roll/diddle/flam/drag categories in `rudiments`), ladder progression,
    drill session engine and deterministic practice-routine planner/timer
    (`routine`)
- `crates/drum-bench-storage` — SQLite storage layer (schema, migrations and
  store) for sessions, drill results, personal bests and settings
- `crates/drum-bench-midi` — MIDI I/O: device listener, clock and input event
  handling
- `crates/drum-bench-audio` — backing-track audio engine:
  - Symphonia decoding for WAV/PCM, FLAC, MP3 and OGG/Vorbis into interleaved
    `f32` samples (`DecodedAudio`, `decode_audio_file`)
  - Deterministic pure-Rust WSOLA time stretching for pitch-preserving
    0.5x–1.5x speed changes (`time_stretch`)
  - Pure, deterministic playback state/controller (`PlaybackController`) with
    play/pause/stop, seek, speed, volume, original-time loop points mapped to
    the stretched timeline, and block buffer rendering
  - Optional CPAL default-output backend (`AudioOutput`) opened lazily on play,
    with graceful device-unavailable status instead of panics
- `crates/drum-bench-gui` — native desktop GUI built with eframe 0.38 / egui on
  top of the core, storage and MIDI crates:
  - **Monitor** — live free-play input, hit log, pad/dynamics stats and session
    summary saving, with long-pause and sustained tempo-switch take segmentation
  - **Drill** — pattern and chart drills with tempo, level, bar count, adaptive
    tempo/ramp controls, play-along and live scoring; click/gap-click pattern
    customization, tap tempo, and chart section looping
  - **Routine** — timed practice plans with deterministic block timer, inline
    feedback and keyboard/nav shortcuts
  - **Library** — chart list, favorites and favorites-only filter, ordered
    practice queue/setlist, ASCII chart editing, file import/drag-drop, bar
    preview, metadata editing, export to ASCII tab (`.tab`), MusicXML
    (`.musicxml`), MIDI (`.mid`) and ABC (`.abc`), and "Set for Drill"
  - **Progress** — session history, aggregate stats, per-chart progress, weak
    bars, next-practice suggestions and a Practice Insights card
  - **Play-Along** — import a song/backing track, view metadata, play/pause/stop
    and seek, slow down or speed up 0.5x–1.5x while preserving pitch, loop an
    editable A/B section (original seconds), adjust volume and see output
    device status; supports drag-and-drop and remembers last path, speed,
    volume and loop points
  - **Settings** — kit profile, mock mode, MIDI input/output ports, latency
    offset, UI scale, click/gap-click cues and persisted practice tool defaults
  - **Stage** — distraction-free full-window performance mode (toggle with `S`)
    with PadView upcoming-stroke cues

The core library has no UI or MIDI I/O dependencies, so the GUI links it
directly. The storage and MIDI crates build on top of it.

### Research-driven practice features

All of these are implemented in Rust in the core and native GUI crates,
grounded in motor-learning/practice research themes (variable and spaced
practice, chunking, feedback and gap-click/beat-removal training):

- **Click/gap trainer** — customizable click and gap-click patterns, persisted
  in GUI settings.
- **Tap tempo** — deterministic tap-tempo estimator with bounces/stale gaps
  ignored, wired into Drill tempo controls.
- **Chart section looping** — loop a selected bar range during chart drills.
- **Tempo trainer** — adaptive tempo and ramp controls in Drill.
- **Practice Routine** — research-inspired plans with timed blocks, a
  deterministic timer, inline feedback and shortcuts.
- **Practice Insights** — core analysis of practice history, bias, jitter
  trends and confidence, summarized in the Progress card.
- **Stage PadView** — upcoming-stroke cues in Stage drill mode using shared
  pattern helpers.
- **Free-play take segmentation** — recordings often switch songs or tempos
  mid-session. Gaps longer than 5 seconds and sustained tempo changes (two
  consecutive tempo windows) are segmented into separate takes; break time and
  transition-guard hits/IOIs are excluded from active duration, timing,
  fatigue and error analysis, and saved summaries use the peak/latest take
  tempos instead of one contaminated whole-session average.

### Rudiments and Library tools

- **40-rudiment catalog** — recognized roll, diddle, flam and drag rudiments
  with titles, descriptions and deterministic pattern builders, exposed via
  `engine::rudiments` and as `rudiment_*` names in the pattern generator.
- **Library favorites, practice queue and export** — favorite charts with a
  favorites-only filter, build and reorder a persistent practice queue/setlist
  and launch it in Drill, and export the selected chart to `.tab`,
  `.musicxml`, `.mid` or `.abc`.
- **Play-Along backing tracks** — practice with songs and backing tracks:
  decode WAV/FLAC/MP3/OGG locally, slow down/speed up between 0.5x and 1.5x
  with pitch preserved (deterministic WSOLA overlap-add), loop a chosen
  original-time section, seek, adjust volume and play through the system
  default output via CPAL. WSOLA is pure Rust with Hann windows and a
  deterministic similarity search; speed changes recompute the stretched
  buffer synchronously (outside the audio-callback lock) and remap the current
  song position. Loop points are stored in original song seconds and mapped to
  the stretched timeline.
  - **Limitations:** output is not resampled to the device rate; the CPAL
    stream requests the track's native sample rate (mapping mono/stereo to the
    device channel count) and reports a clear error if the output device cannot
    run at that rate. WSOLA can introduce slight transient smearing at the
    extremes of the 0.5x–1.5x range, and very long tracks take a brief moment to
    re-stretch on a speed change. There is no waveform display, key/pitch shift,
    stem separation, recording or tempo detection. Audio output requires a
    working system output device; if none is available, loading/decoding and
    headless GUI rendering still work and Play reports a clear inline error.

### GUI

```sh
source $HOME/.cargo/env && cargo run --release -p drum-bench-gui
```

- **Mock mode is enabled by default**, so a built-in deterministic mock drummer
  drives Monitor and Drill even without MIDI hardware or a display-connected
  kit. Disable it in Settings to require live MIDI input.
- **SQLite persistence** is provided by `drum-bench-storage`: charts, monitor
  and drill sessions, drill results, personal bests and settings are stored in
  `sessions.db` (default `~/.local/share/drum-bench/sessions.db`, configurable
  with `DRUM_BENCH_DATA_DIR`). If the database cannot be opened the app falls
  back to an in-memory store and reports the warning in the status bar.
  GUI settings are persisted as JSON in `gui_settings.json` (default
  `~/.config/drum-bench/gui_settings.json`, configurable with
  `DRUM_BENCH_CONFIG_DIR`).
- GUI tests are **headless**: `crates/drum-bench-gui/tests/gui_tests.rs` drives
  full app frames through an in-process egui context with no window, display,
  or MIDI device required. Unit tests cover the deterministic mock drummer in
  `src/demo.rs`. `crates/drum-bench-audio/tests/audio_tests.rs` generates PCM16
  WAV fixtures in temp directories and covers decoding, WSOLA duration/amplitude
  and frequency preservation, deterministic loop/seek/speed/volume playback and
  graceful CPAL device failures without any audio hardware.

## What is ported

The full core port is implemented:

- shared models and constants
- kit profile loading and YAML parsing
- canonical chart model, chart compilation and bar slicing
- all four chart importers/exporters (ASCII tab, MusicXML/MXL, MIDI, ABC),
  including MusicXML and MXL files that carry `DOCTYPE`/DTD declarations
- the unified suffix-dispatched file importer with metadata overrides and bar
  slicing
- the analysis modules: timing, dynamics, per-session drill report, personal
  bests and streaks, tap tempo and practice insights
- the drill engine: generators (including the 40-rudiment catalog), ladder
  progression, drill sessions and the practice routine planner/timer
- SQLite storage with schema and store API
- MIDI input: device listener and transport clock
- backing-track audio: Symphonia decoding, deterministic WSOLA time stretch,
  pure playback controller and CPAL output
- native GUI with Monitor, Drill, Routine, Library, Progress, Settings,
  Play-Along and Stage views

Unit tests, end-to-end integration tests and headless GUI tests cover the port.

## Tests

```sh
source $HOME/.cargo/env && cargo test --workspace
```

To check all targets including examples and integration tests:

```sh
source $HOME/.cargo/env && cargo check --workspace --all-targets
```

## Example benchmark

```sh
source $HOME/.cargo/env && cargo run --release -p drum-bench-core --example bench
```

## Reference implementation

The clean Python reference checkout used for this port lives at:

`/home/agent/projects/drumscli-ref/DrumsCLIFramework`
