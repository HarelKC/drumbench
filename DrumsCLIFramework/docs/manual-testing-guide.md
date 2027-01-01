# Manual Testing Guide — Mock Mode (No Drums Needed)

A step-by-step walkthrough for every feature you can exercise without a
MIDI kit. The Rust GUI and the Python CLI read the same SQLite database, so
you can create a chart in one and see it in the other.

---

## 0. Before you start

Pick a clean demo data directory so test sessions never mix with real
practice history. Run this in **every terminal** you use (GUI + CLI):

```bash
export DRUM_BENCH_DATA_DIR="$HOME/drum-bench-test/data"
export DRUM_BENCH_CONFIG_DIR="$HOME/drum-bench-test/config"
mkdir -p "$HOME/drum-bench-test"
```

If you skip this, the apps use the normal defaults
(`~/.local/share/drum-bench/sessions.db` and
`~/.config/drum-bench/gui_settings.json`), which are also shared.

The full Rust GUI release binary is already built locally at
`~/Developer/agent-playground/drum-bench-rs/target/release/drum-bench-gui`,
so the launch command below starts immediately (Cargo rebuilds only if the
source changed).

---

## A. Rust GUI tour (~15 minutes)

### A1. Launch — Monitor screen (tab 1)

```bash
cd ~/Developer/agent-playground/drum-bench-rs
cargo run --release -p drum-bench-gui
```

Expected on launch:

- Dark cool-gray window, amber accent, top tabs **Monitor / Drill / Library /
  Progress / Settings**, a **No MIDI** (or **Live**) chip, your profile chip,
  and a slim status bar with the database path.
- Nothing runs automatically: a connected kit is auto-attached live; without
  a kit Monitor is empty until you click **Start demo**. The demo drummer is
  opt-in and **Demo drummer** can be toggled in Settings (on by default,
  allowing the demo button). Once started, hits tick up, the four KPI cards
  change (Hits, Est. BPM, Active pads, Ghost ratio), pad heatmap cards fill
  with velocity bars, the Dynamics card updates, and the recent-hits feed
  shows colored timing deltas.

Try:
1. **Start demo** → demo runs. **Stop demo** → hits freeze. **Reset** →
   counters zero. **Save summary** → a monitor session is saved (summary, pad
   stats and raw strokes) and a flash appears.
2. Under **Input**, click **Refresh**, then **Connect** (no kit attached):
   it should fail gracefully with an error flash and leave the demo usable.
3. Switch tabs with keys `1`–`5` and confirm the active tab highlights.

### A2. Drill screen (tab 2)

1. Leave source on a built-in pattern (e.g. `paradiddle`), tempo **90 BPM**,
   bars **2**, keep **Adaptive tempo** checked.
2. Click **Start Drill** (or press `Space`) — with no kit connected the demo
   drummer plays the drill automatically: listen/call phase, then play phase,
   progress bar advancing, highlighted pattern strip, timing feedback
   (early/late), and bar history rows filling in.
3. Let one full cycle finish: a **recap card** appears with accuracy,
   matched/expected, timing, best/worst bar, a next-step sentence, and a
   "saved" state (it writes the session to SQLite). With adaptive tempo on,
   clean bars nudge the BPM by +5.
4. Click **Start Again** → runs another cycle. Test **Pause/Resume** mid-run
   and **Finish & Save** mid-run.
5. Test **Start Drill** with **Play-along** checked (skips the listen phase)
   and with **Mock mode off** in Settings (should show a clear error telling
   you to enable Mock mode or connect a kit — see A5).
6. After A3 (Library), switch the source dropdown to a saved chart: the
   **Bars** field locks with "from chart". Start it and confirm the live strip
   shows the chart's notes.

### A3. Library screen (tab 3)

1. Fresh library shows the empty state. Click **Add demo rock groove** (or
   **Load demo ASCII** → **Save new chart**).
   - The chart appears in the list with bars/notes metadata.
   - Selecting it shows the detail pane: metadata pills, percussion legend,
     and a per-bar lane preview.
2. Type in the filter box (name/tag/book) → list narrows; clear it.
3. In the detail pane click **Edit**, change name/description/book/page/notes/
   tags, then **Save changes** → updated everywhere in the UI.
4. From the Python side (new terminal, env vars exported):
   ```bash
   cd ~/Developer/agent-playground/DrumsCLIFramework
   source .venv/bin/activate
   drum-bench chart export "Demo rock groove" --format musicxml \
     --out "$HOME/drum-bench-test/sample.musicxml"
   drum-bench chart export "Demo rock groove" --format midi \
     --out "$HOME/drum-bench-test/sample.mid"
   ```
   Paste `$HOME/drum-bench-test/sample.musicxml` into the **Import file**
   path field and click **Import file** → chart appears (duplicate names get
   a new id). Also drag-and-drop the `.mid` file anywhere on the window.
5. Try a broken import: create `bad.txt` with garbage and import it → expect
   a red error flash, not a crash.
6. Select a chart and click **Set for Drill** → jumps to Drill with that
   chart selected.
7. Click **Delete** twice (first click arms it, second confirms). Confirm the
   chart disappears; the detail pane falls back to "No chart selected".

### A4. Progress screen (tab 4)

- After A2 saved a drill, this shows six KPI cards, records strip, per-chart
  selector (sessions, best accuracy, best clean BPM, clean streak, weak bars,
  last practiced, next suggestion) and the recent sessions table.
- Click **Drill this chart** → jumps to Drill with that chart selected.
- With an empty database you should see the empty state with **Go to Drill**
  and **Import a chart** buttons.

### A5. Settings screen (tab 5)

1. Change **UI scale** to ~1.15 and click **Save settings** → the whole window
   zooms and a "Saved settings to …" flash shows the config path. Confirm
   `$DRUM_BENCH_CONFIG_DIR/gui_settings.json` exists and contains the value.
2. Toggle **Mock mode** off, **Save settings**:
   - Monitor stops the demo and offers **Turn on Mock mode**.
   - Drill refuses to start with a "No MIDI input connected…" message.
   - Toggle Mock back on, Save.
3. Switch **Kit profile** (e.g. `yamaha_dtx`), Save → header profile chip
   changes. Switch back to `roland_default`.
4. **Refresh ports**, pick MIDI in/out from the dropdowns (empty without a
   kit — fine), **Refresh** again, Save. **Latency offset** accepts
   −500…+500 ms; anything outside is clamped/validated.
5. **Click cue** checkbox saves as a preference; live drills route clicks and
   call cues to the selected **MIDI output** port when enabled.
6. **Reset to defaults** restores everything (scale 1.0, mock on, latency 0).
7. Hand-edit the JSON to an out-of-range value, restart the app → expect a
   recovery warning and safe defaults rather than a crash.

### A6. Stage mode

- Press `S` (or click **Stage** in the header) from Monitor or Drill.
- Nav tabs and footer disappear; Monitor shows giant elapsed/hits/BPM/active
  pads, Drill shows giant BPM/phase/accuracy/streak/progress/last hit/recap.
- `Esc` or `S` exits. `Space` toggles start/pause (or the Monitor demo).

### A7. Persistence & shortcuts

- Quit (`Cmd+Q`) and relaunch with the same env vars: settings, charts,
  sessions, and the Progress screen survive.
- Confirm `1`–`5` switch tabs, `Space` starts/pauses the drill or toggles the
  demo, `S` toggles stage mode, `Esc` leaves it.

---

## B. Python CLI tour (~20 minutes)

Use a terminal with the same env vars, then:

```bash
cd ~/Developer/agent-playground/DrumsCLIFramework
source .venv/bin/activate
drum-bench version              # 0.1.0
drum-bench profiles             # alesis_nitro, roland_default (default), yamaha_dtx
drum-bench devices              # lists MIDI ports; no kit needed
drum-bench probe --mock --count 8   # streams simulated MIDI events
```

### B1. Charts workflow

```bash
cat > "$HOME/drum-bench-test/beat.txt" <<'EOF'
NAME: Rock beat
M: 4/4
BPM: 100
SUB: 4
HH: x-x-x-x-x-x-x-x-
SD: ----o-------o---
BD: o-------o-------
EOF

drum-bench chart new "Test Beat" --from-file "$HOME/drum-bench-test/beat.txt"
drum-bench chart list
drum-bench chart show "Test Beat"              # rich grid + percussion legend
drum-bench chart show "Test Beat" --format ascii
drum-bench chart show "Test Beat" --format json --bar 1
drum-bench chart annotate "Test Beat" --book "Stick Control" --page 12 \
  --tags "rock,beginner" --tempo 104
drum-bench chart export "Test Beat" --format musicxml --out "$HOME/drum-bench-test/test.musicxml"
drum-bench chart export "Test Beat" --format midi     --out "$HOME/drum-bench-test/test.mid"
drum-bench chart export "Test Beat" --format abc
drum-bench chart import "$HOME/drum-bench-test/test.mid" --name "Imported MIDI" --dry-run
drum-bench chart import "$HOME/drum-bench-test/test.musicxml" --name "Imported XML"
drum-bench chart review "Test Beat" -o "$HOME/drum-bench-test/review.html"
open "$HOME/drum-bench-test/review.html"        # side-by-side review + legend
drum-bench chart review "Test Beat" --rating 4  # updates spaced-repetition schedule
drum-bench chart edit "Test Beat"               # canonical JSON in $EDITOR
drum-bench chart delete "Imported MIDI" --yes
```

Audio metadata + playback-command preview (no sound needed):

```bash
# Use any real .wav/.mp3 you have; a fake path is rejected on purpose.
drum-bench chart audio "Test Beat" --file /path/to/real.mp3 --offset 0 --title "Demo"
drum-bench play "Test Beat" --from-bar 1 --to-bar 1 --dry-run
drum-bench play "Test Beat" --from-bar 1 --to-bar 1 --dry-run --player mpv
drum-bench play "Test Beat" --dry-run   # with --offset 0 and afplay this prints an afplay command
```

Notes:
- `--offset 0` works with macOS `afplay`; a nonzero offset or bar range
  requires `mpv`/`ffplay` (the error message says so).
- `chart scan` needs Audiveris installed (`--omr-cmd` or
  `$DRUM_BENCH_AUDIVERIS`); without it you should get a clear error — skip
  unless you install it.

### B2. Record sessions in mock mode

Always add `--record-raw` if you want dynamics/sticking/profile-learning to
work (they need the raw hits):

```bash
drum-bench monitor --mock --no-tui --duration 5 --record-raw
drum-bench drill --mock --no-tui --cycles 1 --pattern paradiddle \
  --bpm 90 --bars 2 --record-raw
drum-bench drill --mock --no-tui --cycles 1 --chart "Test Beat" --record-raw
drum-bench drill --mock --no-tui --cycles 1 --pattern single_stroke \
  --gap-click --click-beats 1,3 --click-subdivisions 2 --no-adaptive
drum-bench ladder --mock --pattern single_stroke --start-bpm 60 --step 20 \
  --max-bpm 120 --bars 1 --max-rungs 5
drum-bench calibrate --mock --mock-latency-ms 25 --clicks 8 --save
drum-bench profile learn --session latest --name learned_test \
  --out "$HOME/drum-bench-test/learned.yaml"
```

### B3. Analysis read-back

```bash
drum-bench report --session latest
drum-bench dynamics --session latest
drum-bench sticking --session latest
drum-bench sticking --session latest --left-handed --no-fit
drum-bench doctor --session latest
drum-bench prescribe --session latest
drum-bench stats --last all
drum-bench bests --last all
drum-bench progress --last all
drum-bench progress --chart "Test Beat"
drum-bench due --all
drum-bench today --minutes 15
drum-bench export <session-id> --format json
drum-bench export <session-id> --format jsonl --out "$HOME/drum-bench-test/session.jsonl"
```

Get `<session-id>` from the recap line of a drill/`stats` output.

### B4. Compare against a reference MIDI

```bash
# Use a real take and reference MIDI; the exported chart MIDI works for a quick
# smoke test (it will mostly be misses/extra hits, that's expected):
drum-bench compare --reference "$HOME/drum-bench-test/test.mid" \
  --session latest --tolerance-ms 120
```

### B5. Interactive TUI (optional, terminal only)

```bash
drum-bench monitor --mock --stage      # TUI, press s to leave stage, q/Ctrl+C to quit
drum-bench drill --mock --stage --play-along
```

---

## C. Automated checks (optional)

```bash
# Python — expected: 1102 passed
cd ~/Developer/agent-playground/DrumsCLIFramework
.venv/bin/python -m pytest -q

# Rust — expected: 352 passed (258 core, 51 midi, 19 storage, 24 gui)
cd ~/Developer/agent-playground/drum-bench-rs
cargo test --workspace
```

---

## Known limitations while testing

- **No kit attached:** live MIDI `Connect` / detection can only be verified
  as graceful failure; Mock mode covers the full logic.
- **MIDI output / `click_cues`** need a real output port to hear cue notes;
  without a kit the demo drill is visual only.
- **Audiveris OMR** (`chart scan`, GUI scan later) requires Audiveris 5.3+;
  it is not bundled.
- **`play`** needs a real audio file; on macOS `afplay` cannot start from a
  nonzero offset or play a bar slice — use `mpv`/`ffplay` for that.
- **GUI** has no export button yet; use the CLI for exports.
