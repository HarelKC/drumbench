# drum-bench end-to-end research & plan

Date: 2026-12-15
Scope: online research into how drummers get their own material (books, PDFs,
sheet music, MIDI) into practice tools, what the best current practice apps do
end to end, and which QOL improvements fit `drum-bench`'s terminal-first,
local-first architecture.

Research method: web search + direct review of product pages, app listings,
open-source repositories and format specifications. Sources are linked at the
bottom.

---

## 1. What the current product landscape looks like

### 1.1 Bringing your own material is now table stakes

- **DrumShed** (2026) accepts a photographed page of printed drum notation
  (up to 16 photos in playing order) or a MusicXML file from MuseScore / Dorico
  / Sibelius. It turns the chart into a pattern, puts the user through a review
  step ("check what it read against the page, fix a note"), then lets them
  practise it with tempo ramps, loops, sticking, counts, and a tempo ladder.
  <https://drumshed.studio/practice-drum-sheet-music>
- **Super Simple Drum** describes its flow explicitly as four steps: **upload
  (PDF / photo / MusicXML) → check (bar-by-bar review against the page) → line
  up → practice**. Users can download MusicXML/MIDI or scan a printed chart,
  then work on short parts that unlock one by one.
  <https://supersimpledrum.com>
- **GrooveDojo** imports MusicXML (`.musicxml`/`.mxl`), MIDI, Groove Scribe
  links, and a photographed/PDF line of drum notation. It reports what could
  not be kept, shows the original beside the editable grid bar by bar, and
  offers an import-then-review workflow.
  <https://groovedojo.app/drum-groove-editor/>
- **DrumThings** (iPad) treats books as first-class: import PDF books, reopen
  on the last page, mark pages up non-destructively, clip an exercise by
  tapping a line or drawing a box, file clips in folders/setlists, attach audio
  with A–B loop / slowdown / timestamp bookmarks.
  <https://drumthings.app/> (listing: <https://appagg.com/ios/music/drumthings-45308198.html?hl=en>)
- **Soundslice** supports PDFs/photos as interactive scores, imports MusicXML /
  Guitar Pro, offers focus mode (hide all but selected bars), clips, lists,
  notebook, recordings, sync points and custom percussion maps. It supports
  drum notation and percussion legends directly, and lets you fix misread notes
  side-by-side against the scan before exporting or syncing to backing tracks
  such as the Trinity MP3 backing tracks.
  <https://www.soundslice.com/practice-drums/>

### Addendum: Soundslice-style review + backing-track sync

Added requirement after research:

- **Percussion legend** on charts: map each drum/cymbal group and notehead
  style to its staff position/name so `chart show`/review output makes the
  notation readable (and HTML review pages show the same legend).
- **Side-by-side scan correction**: `chart scan`/`chart review` show the parsed
  per-bar grid next to the original scan/page reference, and can generate a
  local HTML review page with the source image/PDF page alongside each bar
  (plus `--open`/source-path fallback in the terminal). Editing/overrides for
  misread notes happen before saving a final chart.
- **Chart-attached audio / MP3 backing tracks**: charts carry an optional audio
  path/source (`audio_path`, `audio_offset_s`, optional title/attribution).
  Provide an external audio playback/loop helper (system `afplay`/`ffplay` or
  optional audio extra) so `drill --chart`/`play` can run against Trinity MP3
  backing tracks with offset/speed/loop control, while keeping the core
  install free of heavy audio dependencies.
- **Drum Coach** (open-source web app) imports standard MIDI files and Clone
  Hero `.mid`/`.chart`/`.sng` charts; it has a daily plan, 65 lessons, custom
  exercise editor, notation + note highway, "wait for me" mode, YouTube
  play-along with sync calibration, per-note heatmaps, backup JSON.
  <https://github.com/goncalojcsantos/drum-coach>
- **MI Drums** (open-source desktop app) imports Standard MIDI Files, has a
  guided setup wizard, drum mapping with multiple MIDI inputs per logical drum,
  shared open/closed hi-hat pedal mode, timeline + generated sheet music,
  backing tracks, early/late/wrong/missed/extra feedback, progress tracking.
  <https://github.com/hermesx101/MIDrums>
- **iQuantize** explicitly cannot read books and ships its own scored rudiment
  / groove charts; its guide recommends picking one line from a method book,
  finding a tempo, and tracking that line over a week. The book ingestion gap
  is a real differentiation opportunity.
  <https://iqtz.app/guides/method-books>

### 1.2 The practice loop (not just a metronome)

Best-in-class apps combine:

1. **Structured sessions / daily plans** — warm-up, new material, review,
   music; timer + metronome + next exercise. Examples: Drumbitious practice
   plans with target BPM/duration and auto diary
   (<https://drumbitious.com>); DrumShed session builder with hands-free voice
   cues and tempo progression
   (<https://drumshed.studio/drum-practice-sessions>); GrooveCoach's 15/30/60
   minute routines (<https://groovecoach.app/guides/daily-drum-practice-routine>);
   Drum Coach daily plan auto-sized to daily goal.
2. **Loops, sections, A–B, tempo trainers** — pick bars/sections, loop them,
   slow down, and progressively speed up. Seen in Soundslice, DrumShed,
   DrumThings, Drum Coach, SightKick, PractLoop, Ohms Rehearse.
3. **Actionable feedback, not just scores** — "which hand is dragging?",
   "hands and feet out of line?", one thing to fix next, replay bars, bar
   heatmaps. DrummerUp's report
   (<https://drummerup.com/intro-en.html>); Drum Coach per-note heatmap and
   tips; iQuantize "the one thing to do next" and bar map; Drum Trainer's
   running score and rush/drag average
   (<https://cantlosesoftware.com/blog/drum-trainer-a-click-that-keeps-score>).
4. **Progress over time per exercise / chart** — BPM trends, best clean tempo,
   records per exercise, practice calendar, streaks, history. Drumbitious
   tracks BPM trends/records per exercise and plan; DrumShed has streaks,
   achievements, practice calendar, personal records; DrumLock shows best
   clean tempo progression per item.
5. **A tiny handoff note** — Practis's guide argues a practice log should be a
   handoff to tomorrow's self: *what changed, what caused/blocked it, where to
   restart*, and that logs should be short and low-friction.
   <https://pract.is/blog/practice-log-apps-templates-2026-guide>

### 1.3 Sharing, portability and trust

- Teachers/students share exercises via **files or self-contained links** with
  no account (GrooveDojo shares plans/folders as links or files; DrummerUp
  shares a groove/group link; DrummerUp's kit settings sync via account).
- Users strongly value **local/offline data, backup/restore, export** (Drum
  Coach backup JSON, Soundslice notebook/clips, DrumThings iCloud sync and
  backups, Practis data export, Melunote JSON backup, Instrumentive CSV/PDF).
- Cloud/accounts are a common friction and privacy concern; DrumShed/Drum
  Coach/GrooveDojo all advertise "no account needed" or "only on device".
  `drum-bench` being terminal-first, local SQLite, offline is an advantage —
  sharing should be explicit file-based packs, not a service.

### 1.4 Other QOL seen repeatedly

- **Tap tempo** and click customization (DrumThings/Drum Coach/GrooveCoach).
- **Gap click** (already added in drum-bench), **count-in**, **click on 2 & 4**,
  **click displacement**, **internal-clock scoring without click**.
- **Subdivision/beat count overlays** ("1 e & a"), stickings above notes,
  ghost notes in lowercase/parentheses, accents, open/closed hi-hat marks.
- **Wait mode** ("wait for me"): progression pauses until the right pad is
  hit (Drum Coach, MI Drums-like practice apps).
- **Sight-reading / speed challenges**: random snare reading in 2-bar chunks,
  60-second snare/double-bass challenges (DrummerUp).
- **Kit setup QOL**: guided setup, MIDI Learn per pad, multiple notes per
  logical drum (head+rim), shared hi-hat open/closed note handling, latency
  calibration (DrummerUp, MI Drums, Beat Studio guide, DrumShed "Map Your Kit").
- **Audio** (drumless backing tracks / stem separation / sync to recording):
  powerful but requires audio stack; Drum Coach uses YouTube embeds + chart
  sync; DrumShed/Drumshell use stem separation; DrumScript (open source) uses
  Demucs + physics rules, currently Python `<3.14`.
  <https://github.com/DrumScript/DrumScript>

---

## 2. Technical findings for "notes from the book → app → compared"

### 2.1 Input formats, ranked by feasibility and fidelity

| Format | What it gives us | Feasibility in current venv (Python 3.14) |
| --- | --- | --- |
| **MusicXML `.musicxml` / `.xml` / compressed `.mxl`** | Exact notes, voices, durations, tuplets, repeats, time signatures, staves, instrument names, MIDI mapping via `<midi-unpitched>` (1-based: 39 = snare 38, 37 = kick 36 in the W3C example) and `<score-instrument>`/`<midi-instrument>` | **Native**: `zipfile` + `xml.etree.ElementTree` (no new runtime dependency). Optional `music21` 10.5.2 supports Python 3.14 if deeper semantics are needed later. |
| **MIDI `.mid` / `.midi`** | Any DAW / MuseScore / Guitar Pro / Clone Hero export; tempo, time signature, note numbers, velocities, channel | **Already half-built**: `mido` is a dependency and `analysis/compare.py::load_reference_midi` already reads note-ons via the kit profile. Needs tempo/time-sig/quantization/pattern conversion. |
| **ABC notation** | Text-based, used by GrooveScribe and many online drum notations; supports `K:none clef=perc`, `%%MIDI drummap` and per-instrument voices | Native parser is feasible for a percussion subset; good as a compact text import/export format. |
| **ASCII drum tab** | Human-editable text grid (`HH|`, `SD|`, `BD|`, `CC|`, `OH|`, `RD|`, `HT/MT/FT`, `HF`, `CS`), accents/ghosts (`X`/`x`/`g`) | Very easy native parser; ideal zero-friction path for typing a line from a book or the web. |
| **Guitar Pro `.gp3/.gp4/.gp5`** | Common source of user-created drum charts and teacher exercises | `pyguitarpro` 0.11 lists Python 3.14 support; optional extra rather than core dependency. `.gp7/.gp8` support is less certain — check before promising. |
| **Clone Hero `.chart` / YARG** | Huge free community library; `.chart` is plain text; `.mid` pro-drum note numbers | Native `.chart` parser is feasible; MIDI variant reuses MIDI importer. |
| **Photo / PDF of printed notation** | The actual "book page" workflow | **Not reliable enough to do purely in Python 3.14 in-process today**: Audiveris (Java, AGPL, 5.3+) supports drum notation via book parameters/CLI switches `-constant org.audiveris.omr.sheet.ProcessingSwitches.drumNotation=true` and `oneLineStaves=true` + `-batch -export`; oemer is Python DL-based (large deps) and Audiveris issue #33 shows drum-specific head shapes are still finicky. Best plan: optional **external Audiveris adapter** (detect Java/Audiveris, run batch with drum switches, import exported `.mxl`, show warnings + review), plus documented MuseScore route. Cloud vision OCR is another option but conflicts with local-first/offline; keep it opt-in later. |

Useful MusicXML details from the W3C percussion tutorial:

- Unpitched notes use `<unpitched><display-step>…</display-step><display-octave>…</display-octave></unpitched>`, not `<pitch>`.
- Drum parts contain multiple `<score-instrument>` entries in one `<score-part>`; each note references one via `<instrument id="…"/>`.
- `<midi-instrument>` → `<midi-unpitched>` is a **1-based** MIDI percussion key (39 means MIDI note 38, the acoustic snare). MuseScore's importer subtracts 1.
- `<notehead>` distinguishes cymbals (`x`, `diamond`, `circle-x`) and drums (`normal`).
- `<measure-repeat>`, `<barline repeat>`, multi-measure rests, `<time-modification>` tuplets, voices/staves and staff lines all affect conversion.

Audiveris CLI for drum PDFs/photos:
`Audiveris -batch -export -constant org.audiveris.omr.sheet.ProcessingSwitches.drumNotation=true -constant org.audiveris.omr.sheet.ProcessingSwitches.oneLineStaves=true -output outdir input.pdf`
It supports overriding `<drum-set.xml>` for non-standard book layouts.

### 2.2 What the existing drum-bench can and cannot do for comparisons today

Already present (851 tests passing):

- Adaptive call/response **drill**, headless/live/mock, per-bar scoring, `drill_hits` + `drill_bars` persistence.
- **`drum-bench report`** per-bar/per-pad error tables and recurring-error rules (late/early pad, missed pad, weak bar, hand bias, weak hand).
- **`drum-bench bests`** personal records and clean-bar/practice-day streaks.
- **`drum-bench compare`** only compares a recorded raw session against a **reference MIDI** via `load_reference_midi`.
- **`drum-bench ladder`** finds max clean BPM for built-in patterns only.
- **`drum-bench dynamics`**, `sticking`, `doctor`, `prescribe`, `stats`, `export`, `profile learn`, `calibrate`.
- Click patterns + gap click, stage mode, hands-free gestures, latency settings.
- Patterns are built-ins only (`list_patterns()`); `generate_pattern` hardcodes 4/4 (`BEATS_PER_BAR`) and `DrillPattern`/`PatternStep` assume a uniform subdivision grid, no rests/mixed subdivisions/imported metadata. `PatternStep.subdivision_index` is an integer derived from `bar_offset_beats * subdivisions_per_beat`.
- No schema migration runner: `schema.sql` is idempotent `CREATE TABLE IF NOT EXISTS` with `schema_version = 1`; no `charts`, `chart_progress`, `tags`, `practice_plans` or `journal` tables.
- CLI drill/ladder validate `--pattern` against built-in list only; no chart/pattern file option.
- Session `notes` column exists but CLI never sets a note; no tags or journal command.

So the missing bridge is concrete: **import/normalize a chart → store it in the library → compile it to the drill grid → practise it → persist chart-linked progress → report/compare against that chart**.

### 2.3 What the book workflow should feel like

Two realistic user paths:

1. **Zero-friction manual path (works offline, no Java, no OCR):**
   - Type a line from a book in ASCII/compact text (or edit an imported chart in a text editor).
   - `drum-bench chart new "Stick Control p5 no.1" --book "Stick Control" --page 5`
   - then `drum-bench drill --chart "Stick Control p5 no.1" --bpm 70 --bars 1` and `drum-bench report`.
   - This is how most sticking/rudiment books are used: one line, one tempo, one week.
2. **Digital path:**
   - User downloads/creates MusicXML (MuseScore) or MIDI, or scans a book page and runs Audiveris.
   - `drum-bench chart import file.musicxml --book ... --page ...` prints a summary + warnings (skipped voices, unmapped notes, quantized durations, repeats expanded).
   - `drum-bench chart show` displays the note grid and bar/beat counts; user can fix via `chart edit` (open source text / re-import) or export MusicXML/MIDI/ABC.
   - Then drill/ladder/report as above.
   - PDF/book page can be referenced (`book`, `page`, `source_path`) and opened externally, and the import keeps the original file alongside the parsed chart for later quick review.

The key product principle from competitors: **never silently trust OCR/import**. Always show what was read, per bar, with a way to fix it and a way to compare against the original. Also **do not ship copyrighted book content**; the user supplies their own scans/notes and can delete them; store source metadata, not extracted book libraries.

---

## 3. Recommended product plan

### Guiding principles

1. **Local-first / terminal-first / no account**: preserve SQLite + XDG dirs, offline `--mock` tests, explicit file exports.
2. **Bring-your-own-material**: charts are first-class library objects; imports from real formats; always reviewable.
3. **Practice loop over dashboards**: every analyse command should lead to a one-command next practice step.
4. **Deterministic, testable core**: pure parsers/compilers, golden fixtures from public-domain/self-authored examples, no hardware needed for CI.
5. **Gradual dependency surface**: core features use only existing deps; OMR/audio/GP formats via optional external tools/extras.

### Milestone 0 — Foundations (before large features)

- Add a small schema migration runner (`PRAGMA user_version` / `schema_migrations`) while preserving existing DBs.
- Add `Chart`/`ChartEvent` pure models and a text-source parser (`drum_bench/charts/` package).
- Generalize `DrillPattern`/`PatternStep` (or add a `compile_chart(pattern)` adapter) to represent:
  - arbitrary time signatures and mixed subdivisions (store rational tick positions or `bar`, `beat_offset`, duration; derive a grid resolution like 48 ticks/quarter);
  - multiple simultaneous groups (kick + hi-hat + snare), rests, accented/ghost velocity cues, optional sticking, per-bar repeats;
  - chart identity (`chart_id`, `source`, `book`, `page`) without breaking existing built-ins.
- Keep all existing built-in patterns byte-for-byte identical; add regression tests.

### Milestone 1 — P0: "Book → Chart → Drill → Report" (the core ask)

Deliverables:

1. **Chart format + storage**
   - Canonical JSON representation: `{name, description, time_sig, bars, subdivisions_per_beat, events: [{bar, beat, group, pad, sticking, accent, velocity, duration_beats}], source, book, page, tags}`.
   - New tables: `charts` (id/slug/name/source/json metadata), later `chart_sessions` link or chart_id on sessions/drill_bars via migration. Existing `drill_hits`/`drill_bars` keep working; add `chart_id` nullable column to sessions/drill runs for per-chart history.
2. **Importers (pure + tested)**
   - `drum_bench/charts/ascii_tab.py`: parse/emit common drum tab (`HH/OH/RD/CC/SD/CS/HT/MT/FT/BD/HF`, `x/X/o/O/g/-`, `|` barlines); accept `M:4/4`, repeat markers `|: :|`, per-line labels.
   - `drum_bench/charts/text_grid.py` or a single compact DSL for hand-entered lines (`HH: x-x-...`, sticking line `RLRL...`, header `M:4/4`, `T: tempo`), editable via `$EDITOR`.
   - `drum_bench/charts/musicxml.py`: parse `.musicxml/.xml/.mxl` with stdlib XML + zipfile. Resolve instruments from `<midi-unpitched>` (subtract 1), fallback to `<instrument-name>` synonyms and profile note map; parse divisions, durations, backup/forward voices, tuplets (time-modification), repeats/measure-repeat expansion, tempo (`sound tempo`), time signatures; map GM notes through `KitProfile` to `group`/`pad`; collect warnings (unmapped notes, quantization, odd tuplets, skipped non-drum parts). Tests with small self-authored/PD `.musicxml` and `.mxl` fixtures.
   - `drum_bench/charts/midi.py`: reuse `load_reference_midi` logic but parse tempo/time-signature meta events, quantize to grid, handle multi-track / channel 10 selection, trim leading silence, choose bars range; handles `.mid` from MuseScore/DAW.
   - Optional `drum_bench/charts/abc.py`: percussion ABC subset.
   - Later optional extra: `pyguitarpro` for `.gp3-5`; Clone Hero `.chart`.
3. **CLI chart commands**
   - `drum-bench chart import PATH [--name] [--book] [--page] [--start-bar/--end-bar] [--part] [--dry-run] [--force] [--tags]`
   - `drum-bench chart new NAME [--from-file] [--book] [--page]` (opens `$EDITOR` or stdin with template, validates, previews).
   - `drum-bench chart list`, `chart show NAME [--grid/--compact]` (bars with counts, warnings, book/page), `chart edit NAME`, `chart export NAME --format json|abc|midi|musicxml`, `chart delete NAME`.
   - Rendering: Rich per-bar grid/pattern strip extended for arbitrary time signatures; include a "read review" summary table (bar, expected hits, groups) and warnings.
4. **Practice integration**
   - `drum-bench drill --chart NAME [--bars A-B] [--bpm] [--start-bpm] ...` or `--pattern-file`. `DrillConfig.chart_id`, pattern from compiled chart. Preserve all existing `--pattern` behavior.
   - `drum-bench ladder --chart NAME` and `compare --chart NAME` (compare session take or chart-linked session against chart), or chart progress command.
   - Optional `--no-click` internal-clock flag (score without audible click) and `--loop`/section selection when drilling via TUI.
5. **Acceptance criteria**
   - Import a multi-bar MusicXML drum exercise with kick/snare/hi-hat/ride/crash and a tuplet; drill it in mock mode; `report` shows per-bar accuracy and per-pad bias; chart history records best clean BPM.
   - Import a MIDI drum pattern exported from MuseScore; same result.
   - `chart new` from pasted ASCII tab works end-to-end.
   - Full test suite stays green; new golden tests for each parser + CLI flow; no new core dependency.

### Milestone 2 — P0/P1: Book scanning, review & "my notes"

- `drum-bench chart scan IMAGE_OR_PDF --name ... --book ... --page ...`:
  - Detect local `audiveris` binary (or `--omr-cmd`); invoke with drum switches and `-batch -export`; import resulting `.mxl`; if unavailable, print the exact command / MuseScore workflow and exit cleanly with guidance.
  - Persist original file path/page and link to chart; `chart show --source` prints/open source path (no terminal image rendering; optional system opener).
  - Never require Java for core app; all scan logic isolated behind an external adapter with mock tests using a fake OMR binary.
- `chart edit` + review loop: after import, show warnings + per-bar event grid; `drum-bench chart show NAME --bar N` prints expected hits/beat positions for fixing; support patch/override events (`chart set ...` or editing the text source and recompiling) so a misread note can be corrected without external notation software.
- Book/notes metadata: `book`, `page`, `source_url`, `tags`, `notes`; `chart add-note`/session note; `journal` command searches notes across charts/sessions.
- Public-domain/self-authored sample pack + docs (`docs/importing-books.md`) explaining Audiveris → MusicXML → `chart import`, copyright note: only import material you own/are licensed to use; the app stores user-supplied files locally.

### Milestone 3 — P1: Practice loop, plans, spaced repetition and retention

- **Per-chart progress:** `drum-bench progress [--chart NAME] [--last 30d]` — best clean BPM, clean-bar streak, last practised, accuracy/jitter trends, weak bars across sessions (reuse `report`/`records` logic), next suggested tempo (e.g. +5 BPM after N clean runs).
- **Spaced repetition / due queue:** SM-2-style scheduling per chart/section based on clean performance or self-rating (`chart review NAME --rating 0-5` or auto-rating from a drill run); `drum-bench due` lists due charts/sections. Store ease/interval/due in `chart_progress`.
- **Daily plan / session builder:**
  - `drum-bench plan` / `today`: combines warm-up built-ins, due charts, weak bars from `prescribe`/`report`, and a music/play-along block, sized to `--minutes 15|30|60`.
  - `drum-bench session run plan.yaml` (or `--from-today`): runs a sequence of blocks (chart/pattern, tempo range, duration, rest), hands-free, with count-in and optional voice/beep cues (MIDI clicks now; optional TTS via platform command). Can begin as headless/mock + TUI.
  - Persist plan definition and completion history; `stats` includes plan adherence.
- **One next thing / coaching sentence:** generate deterministic "next step" text from report/progress (e.g. "bar 7 snare late by 18 ms; drill bars 5-8 at 84 BPM"). Show in drill end recap and `today`.
- **Journal handoff:** add `--note/--next` to drill/monitor/session save; `drum-bench journal` prints recent handoffs; add tags to sessions/charts and search/filter.
- **Weekly goals/calendar:** settings for weekly practice minutes/days, `calendar`/heatmap view (terminal calendar of practice days, already bests has day streaks); optional desktop reminder later.

### Milestone 4 — P1: Portability, sharing, backup and reporting

- `drum-bench backup PATH` / `restore PATH`: full SQLite + settings + user profiles + chart source files as a zip/JSON bundle with schema version; validate on restore.
- `drum-bench pack export FILE [--charts ...] [--plans ...]` / `pack import FILE`: self-contained JSON/YAML pack for teacher↔student or bandmates; includes charts/plans but no history by default; imported copy independent; optional include-result summaries. No server/accounts.
- `report --format markdown|html|csv [--out]`, `stats --format csv/json`, `bests --format json`; printable HTML/Markdown progress card; `--json` output for scripting (`report`, `stats`, `progress`, `bests`, `dynamics`, `doctor`, `prescribe`). Keep Rich as default.
- Calendar export `.ics` for planned practice days/sessions.
- Typer shell completion (already supported by Typer; verify/install command); config command (`drum-bench config get/set`, list settings including latency offset).
- CSV/JSONL export of sessions/drill bars/hits (existing JSON/JSONL per session; add whole-library CSV).

### Milestone 5 — P1/P2: Kit & practice QOL

- **Interactive pad mapping / MIDI Learn:** `drum-bench profile learn --interactive` (or `drum-bench map-kit`): prompts "hit snare", listens via MidiListener, maps notes to pads, supports multiple notes per logical pad (head+rim), merges shared open/closed hi-hat notes, shows captured note numbers/velocities, writes profile YAML/JSON; useful beyond TD-25.
- **Standalone metronome / tap tempo:** `drum-bench click --bpm ... [--tap] [--gap-click] [--click-beats] [--subdivisions] [--accent] [--ramp target step every] [--meter N/D]` using HybridClock; `--tap` measures taps from keyboard/MIDI pad hits. Could also be a TUI view.
- **Drill modes from competitors:**
  - internal clock (`--no-click` while scoring) — likely trivial with cue muting but scoring continues;
  - wait mode (MIDI input advances only after expected group hit) — requires careful phase model, but valuable for practice pad/reading; scope to TUI/headless;
  - section loop / bar selection (`--bars 5-8`) and loop mode in drill;
  - swing/shuffle percentage and click displacement (later; needs timing-grid generalization from M0).
- **Report/analysis QOL:**
  - per-bar/per-slot heatmap in drill report (grid colored by accuracy) and note-level hit/miss list from `drill_hits`;
  - hand/foot coordination analysis: detect simultaneous kick/snare/hi-hat/ride pairs and report L/R offset + hand-foot alignment (from `drill_hits` target groups + sticking);
  - per-hand velocity consistency curves in `dynamics` (accent/tap split already exists) and "suggested tempo" line.
- **Exercise generators (no copyrighted content):** procedural sticking/accent permutations (Stick Control-style lines), accent-shift ladders, subdivision pyramids, 40 PAS rudiments as chart definitions; `drum-bench chart generate` / built-in library. This addresses "method book" style practice without shipping copyrighted pages, and gives `chart generate --save` to keep user practice items.

### Milestone 6 — P2: Audio/song integration (optional dependencies)

- Play-along with local audio / drumless tracks: integrate optional external tools (Demucs audio-separator, DrumScript) instead of adding heavy deps to core; chart-to-audio sync via tap/downbeat markers similar to Drum Coach; A–B loop via external player or optional audio extra (`sounddevice`/`librosa` in a separate 3.12/3.13 environment if needed).
- Audio → MIDI/chart transcription via DrumScript/ADTOF/Demucs as external optional workflow; keep core install lightweight and Python 3.14 compatible.
- Web/mobile companion or cloud sync: out of scope for terminal-first local app; file-based packs/backup cover sharing.

---

## 4. Suggested build order (next implementation batches)

1. **Batch A (highest value, fully native):** M0 foundations + chart model/store + ASCII/text `chart new`/`edit`/`show` + compile-to-drill + drill `--chart` + chart-linked sessions + report/progress.
2. **Batch B:** MusicXML/MXL importer + MIDI importer (with tempo/time-signature/tuplets/repeats and warnings) + fixtures/CLI import; `ladder --chart`.
3. **Batch C:** `chart scan` Audiveris adapter + review workflow + book/page metadata + docs; optional `pyguitarpro` extra / ABC import.
4. **Batch D:** `progress` + spaced repetition due queue + `today` plan + progress/chart history in `bests`/`stats`.
5. **Batch E:** session builder/plans + journal notes/tags + deterministic next-action coaching.
6. **Batch F:** backup/restore + pack import/export + JSON/CSV/Markdown/HTML reports + ICS.
7. **Batch G:** interactive pad mapping + standalone click/tap tempo + drill section loops/internal-clock/wait mode + heatmap/hand-foot analysis.
8. **Batch H (only if still wanted):** optional audio/OMR extras.

Each batch should follow current conventions: pure logic modules + thin CLI + Rich renderers, tests with `--mock`/fixtures, full suite green, no regressions to 851 existing tests.

## 5. Risks / constraints

- **Copyright**: books/method exercises are copyrighted; import tooling must be user-driven/local, not bundle content. Ship only public-domain/self-authored sample fixtures and document that users import their own scans/notes; add delete/export so user-owned data stays theirs.
- **OMR accuracy**: printed drum notation (cross noteheads, multiple voices, repeats, tuplets) still produces errors; Audiveris drum support is off by default and needs its drum switches/drum-set.xml; build the review/edit loop and warnings; do not promise photo import as perfect.
- **Pattern model generality**: arbitrary time signatures/mixed subdivisions/repeats require care; preserve built-in patterns and test golden output. Use rational tick math to avoid float drift.
- **Python 3.14 / deps**: core importers should stay stdlib + existing `mido`/PyYAML; music21 10.5.2 lists 3.14 support if needed, pyguitarpro 0.11 lists 3.14, but heavy audio/OMR stacks (Demucs/torch/librosa) and DrumScript (`<3.14`) should be external/optional.
- **Over-tracking / friction**: practice logging must stay low-friction (handoff note, one command); avoid mandatory fields; preserve speed and terminal UX.
- **Data safety**: schema migration + backup/restore must preserve existing sessions; never break existing `drill_hits`/`drill_bars` consumers (`sticking`, `report`, `bests`).

## 6. Sources reviewed

- DrumShed features & sheet-music import: <https://drumshed.studio/features> · <https://drumshed.studio/practice-drum-sheet-music> · <https://drumshed.studio/drum-practice-sessions> · <https://drumshed.studio/drum-practice-tracker>
- GrooveDojo editor/import/share: <https://groovedojo.app/drum-groove-editor/> · <https://groovedojo.app/for-drum-teachers> · <https://groovedojo.app/online-drum-practice>
- Super Simple Drum: <https://supersimpledrum.com> · App Store listing
- Soundslice drums & PDF scanning: <https://www.soundslice.com/practice-drums/> · <https://soundslice.com/features>
- Drumbitious: <https://drumbitious.com> · App Store reviews
- DrummerUp: <https://drummerup.com/intro-en.html>
- iQuantize method-books guide: <https://iqtz.app/guides/method-books> · <https://iqtz.app/compatibility/>
- DrumThings listing (book PDFs, clips, markups, A-B loop): <https://appagg.com/ios/music/drumthings-45308198.html?hl=en> · <https://drumthings.app/>
- Drum Coach (open source): <https://github.com/goncalojcsantos/drum-coach>
- MI Drums (open source): <https://github.com/hermesx101/MIDrums>
- Drum Tabs/ASCII & notation: <https://chordsequence.com/tools/drum-tab/>
- MusicXML percussion spec/tutorial: <https://w3c-cg.github.io/musicxml/tutorial/percussion/>
- Audiveris drums guide & CLI: <https://audiveris.github.io/audiveris/_pages/guides/specific/drums> · <https://audiveris.github.io/audiveris/_pages/guides/advanced/cli>
- Audiveris drum notation issue history: <https://github.com/Audiveris/audiveris/issues/33>
- DrumShed/PlayScore/ScanScore / OMR comparisons: <https://scoringnotes.com/reviews/a-review-of-optical-music-recognition-software> · <https://pract.is/blog/transpose-scanned-score-pdf-to-musicxml> · <https://sheetmusicapps.com/guides/pdf-to-musicxml.md>
- DrumScript (open-source transcription/stem separation): <https://github.com/DrumScript/DrumScript>
- Drum Trainer (timing/grading blog): <https://cantlosesoftware.com/blog/drum-trainer-a-click-that-keeps-score>
- Practice log guide: <https://pract.is/blog/practice-log-apps-templates-2026-guide>
- GrooveCoach daily routine: <https://groovecoach.app/guides/daily-drum-practice-routine>
- forScore/PDF/audio features: <https://forscore.co/>
- Drum Heroes/SightKick: <https://github.com/tonygoldcrest/sightkick> · <https://github.com/backmeupplz/drumtutor>
- PyPI metadata checked: music21 10.5.2 (Python 3.11–3.14), partitura 1.9.1 (3.10–3.12), pyguitarpro 0.11 (3.10–3.14), oemer/homr, DrumScript `<3.14`
