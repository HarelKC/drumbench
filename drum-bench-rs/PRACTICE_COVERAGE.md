# Practice Coverage Audit

Scope: the Rust workspace in this repository (`drum-bench-core`, `drum-bench-storage`,
`drum-bench-midi`, `drum-bench-audio`, `drum-bench-gui`) after merging the 40-rudiment
and Play-Along audio branches. This is a feature/coverage audit, not a clinical
efficacy study or a live competitive product review.

## Research sources and design themes

- **Percussive Arts Society (PAS) 40 International Drum Rudiments** — the
  authoritative 40-rudiment list (rolls, diddles, flams, drags) used as the
  catalog basis in `engine::rudiments`.
- **Motor-learning and practice research themes** already cited in the project
  README: variable and spaced practice, chunking, reduced/withheld feedback
  (gap-click/beat removal), slow practice, and self-monitoring. These are design
  heuristics, not validated outcome claims; the app does not measure transfer or
  long-term skill retention.
- **Public product capability categories** for popular practice tools, compared
  at a category level only. No proprietary curricula, audio content, stems,
  algorithms or branding were copied or integrated.

## Key drummer struggles → coverage

| Struggle | Local response | Honest limit |
| --- | --- | --- |
| Timing: rushing / dragging | Timing alignment/scoring (`analysis::timing`), mean-offset bias classification and Progress insights | MIDI input only; no acoustic/mic onset detection |
| Pocket / jitter consistency | Per-bar timing jitter, session/drill reports, jitter-trend insights | Depends on MIDI timing and configured latency offset |
| Fatigue / late-session drift | Ordered bar analysis and late-session drift/fatigue insight thresholds | Passive analysis; no automatic break prompt/timer |
| Lack of routine / focus | Built-in timed Routine plans, deterministic block timer, inline feedback and quick actions | Three fixed plans; no custom plan editor and timer state is not persisted across restarts |
| Fills / transitions | Import charts (ASCII/MusicXML/MXL/MIDI/ABC), bar preview, section looping and drill scoring | No automatic fill generator/transcriber or audio transcription |
| Ghost notes / dynamics | Velocity-band calibration, ghost/accent counts, dynamic and sticking/hand-balance analysis | No audio velocity/acoustic input; mock mode is synthetic |
| Limb independence / sticking | Sticking strings in patterns, rudiment catalog, sticking hand-balance analysis, PadView upcoming-stroke cues | PadView is a visual guide, not a hardware pad-lighting protocol |
| Slow practice | Play-Along 0.5x–1.5x pitch-preserving stretch; adaptive drill tempo | WSOLA artefacts at extremes; no independent key/pitch shift |
| Internal clock / gap click | Configurable click/gap bars, beats, subdivisions, velocities and click note | Cue output is routed to a MIDI output port; no built-in audio click track or randomized/variable gap schedule |
| Self-monitoring / recording | Live Monitor stats/hit log, persistent sessions/history, Progress insights, JSON/JSONL session export | No microphone/audio performance recording or multitrack capture |

## Implemented Rust feature matrix

| Feature | Module / UI location | Status and limits |
| --- | --- | --- |
| Chart model, compiler, bar slicing | `drum-bench-core::charts` (`model`, `compile`) | Canonical chart representation and 1-based bar slicing; used by imports, Library and Drill |
| Chart import/export | `charts::{ascii_tab,musicxml,midi_chart,abc,importers}`; Library screen | Import `.tab`/`.txt`, `.musicxml`/`.xml`/`.mxl`, `.mid`/`.midi`, `.abc` with metadata overrides and bar slicing; export `.tab`, `.musicxml`, `.mid`, `.abc`. No notation engraving or audio transcription |
| Kit profiles / MIDI input | `drum-bench-core::profiles`, `drum-bench-midi::listener`; Monitor/Drill/Settings | Note/CC mapping, hi-hat pedal/position CC, choke, debounce, latency offset, port selection; hardware-dependent, mock drummer covers headless use |
| Timing and dynamics analysis | `analysis::{timing,dynamics,report,records}`; Monitor, Drill recap, Progress | Grid alignment/scoring, jitter/mean offset, velocity bands/ghosts, drill reports, personal bests/streaks; MIDI-derived data only |
| Click / gap-click trainer | `models::ClickPattern`, `midi::clock::build_cycle_cues`; Settings/Drill | Up to 8 click bars, 8 gap bars, selected beats, 1–8 subdivisions, custom velocities/note; phase restarts reset the gap cycle. Sends MIDI cues; requires a configured MIDI output port |
| Tap tempo | `analysis::tap_tempo::TapTempo`; Drill tempo controls | Manual taps only; 40–240 BPM, median of up to 8 intervals, <80 ms double-taps ignored, >2 s idle resets; no audio onset tap |
| Chart section looping | `app::DrillState::normalized_section`, Drill setup/scoring | 1-based inclusive whole-bar range compiled, scored and looped; no sub-bar/beat loop markers or waveform |
| Tempo trainer | `engine::drill` adaptive config; Drill controls/recap | Promotes/demotes in configured BPM steps after clean/rough bars, capped 40–240 BPM; fixed-step adaptive logic, not a continuous auto-ramp |
| Practice Routine | `engine::routine`; Routine screen | Built-in 15/30/50-minute plans, deterministic pause/resume/skip/prev/next timer, inline guidance and shortcuts; no custom routines, persistence, or notifications |
| Practice Insights | `analysis::insights`; Progress card | Bias, jitter trend, late-session drift, 7-day consistency, weak bars and recommendations with evidence/confidence; deterministic and history-dependent, degrades when data is insufficient |
| PadView / Stage | `views::patterns::pad_view`, `views::stage`; Stage mode (`S`) | Upcoming-stroke limb/sticking cards and distraction-free performance view; visual only, no external pad lighting |
| 40 PAS rudiments | `engine::rudiments`, `engine::generator` | 40 recognized roll/diddle/flam/drag entries with metadata and deterministic pattern builders as `rudiment_*` generators; no hybrid rudiments or video demonstrations |
| Library favorites / queue / export | `settings::GuiSettings`, `app.rs` methods, Library screen | Persistent favorites filter, ordered reorderable practice queue/setlist, chart editing/metadata, imports and four export formats; capped 500 favorites / 200 queue items; no setlist completion history |
| Play-Along audio | `drum-bench-audio` (`decode`, `stretch`, `playback`, `output`); Play-Along screen | Local Symphonia decode of WAV/PCM, FLAC, MP3, OGG/Vorbis; deterministic WSOLA 0.5x–1.5x pitch-preserving stretch; original-time A/B loop mapped to stretched timeline, play/pause/stop/seek/volume; lazy CPAL default output with graceful unavailable status. Limits: no waveform/beat detection/key shift/stem separation, native-rate CPAL output with no resampling fallback, synchronous re-stretch on speed change, slight transient smearing at stretch extremes, audio device required only for actual playback |
| Persistence and session export | `drum-bench-storage`; Settings/Progress | SQLite charts, sessions, drill hits, personal bests and settings with additive migrations; GUI settings JSON; session JSON/JSONL export. No cloud sync, audio files, or multi-user data |

## Popular-tool capability comparison

Category-level comparison from public product descriptions; exact third-party
feature sets change and were not independently tested here.

| Tool | Public capability focus | Local coverage | Not implemented locally / why |
| --- | --- | --- | --- |
| Drumeo | Subscription video courses, songs/backing tracks, tabs, community | Chart import/export, Routine/Drill, local Play-Along | Licensed video/song catalog, courses and cloud/social features — proprietary content and rights |
| Soundbrenner | Metronome apps, wearable haptic pulse, practice tracking | Click/gap patterns, tap tempo, Routine, history/insights | Wearable hardware/firmware/haptic sync and cloud/social services — hardware/vendor ecosystem |
| Melodics | Interactive lessons, gamified MIDI feedback, curriculum | MIDI scoring, adaptive drill progression, 40 rudiments, Play-Along | Proprietary lesson curriculum/music assets and cloud accounts — licensed content/service |
| Groove Scribe | Web groove notation/playback, looping, tempo tools | Chart model/imports/exports, bar preview, section looping, adaptive tempo, rudiment/preset generators | Hosted web sharing/collaboration and full notation-engraving UI — server/product scope, not core practice logic |
| Drumr | Drumless backing tracks, play-along and practice organization | Local audio decode/playback, speed/AB loop, favorites/queue | Licensed/streamed drumless track catalog and account sync — content licensing/cloud |
| EarDrum | Ear-training and rhythm perception exercises | Tap tempo, click/gap, chart/pattern drills | Proprietary ear-training curriculum and adaptive lesson content — content/service |
| Drum Journal | Practice logging, streaks, history and statistics | SQLite sessions, Monitor/Drill summaries, records/streaks, Progress insights | Mobile/cloud sync, social sharing and push reminders — backend/service scope |
| DrumPulse | Metronome/practice-tracking feature mix | Click/gap, tap tempo, Routine timer, session insights | Cloud/social/mobile ecosystem and proprietary content — third-party service scope |
| Gap Click | Gap-click/beat-removal metronome training | Configurable click/gap bars, beats, subdivisions and velocities | Standalone audio click output and randomized/variable gap schedules; current cues are MIDI-output routed and cycle-deterministic |
| StickTime / Rudimentalist | Rudiment/technique practice, sticking and tempo progression | 40 PAS rudiments, sticking patterns, hand-balance stats, adaptive tempo | Hybrid rudiment library, video demos and curated courses — catalog content/scope |
| BandFlow | Band rehearsal/play-along and set organization (category-level) | Practice queue/setlist, local Play-Along, chart imports | Real-time collaboration, cloud sync and licensed backing content — backend/rights |
| Moises / Amazing Slow Downer | Slow-down, pitch/key control, loops, stem separation/EQ | Local decode, pitch-preserving 0.5x–1.5x WSOLA, A/B loop, seek/volume | Stem-separation ML models, independent key/pitch shift, wider stretch range, waveform/beat detection, EQ/chord tools and streaming content — ML/model size, audio DSP scope and rights |

## Remaining feasible local roadmap

1. **Waveform and beat-synced loop markers** — add a decoded-waveform overview
   with draggable A/B markers and optional beat-grid snapping. Requires a
   renderer and peak cache; beat positions would initially need manual or
   imported tempo/grid input.
2. **Bar-synced loop to chart** — map chart bars/tempo onto Play-Along original
   seconds so a selected chart bar range becomes the audio loop range. Feasible
   for fixed-tempo charts; rubato recordings would still need manual adjustment.
3. **Asynchronous stretching and output resampling** — run WSOLA on a worker
   thread with progress/cancellation and resample output when the device cannot
   run the track's native sample rate. Removes the synchronous speed-change
   pause and native-rate device limitation.
4. **Break reminders / fatigue prompts** — schedule local UI reminders or
   session-break suggestions driven by elapsed practice time and existing
   late-session drift/jitter signals. No network or account needed.
5. **Latency calibration** — replace manual latency-offset tuning with a guided
   local calibration (e.g. metronome/tap or loopback-assisted measurement) while
   retaining manual override; accuracy will vary by device/OS path.
6. **Hybrid rudiments** — extend the rudiment catalog/validator with hybrid
   entries and sticking patterns beyond the 40 PAS rudiments, reusing the
   deterministic `rudiment_*` generator path.
7. **Setlist completion history** — record queue/setlist runs and completed
   chart entries in SQLite and show completion history/coverage in Progress;
   current queue position is in-memory/derived rather than a persisted run log.

## Verification snapshot

`cargo check --workspace --all-targets` and `cargo test --workspace` pass on
this branch with 439 tests: audio 12, core 304, GUI 53, MIDI 51, storage 19.
