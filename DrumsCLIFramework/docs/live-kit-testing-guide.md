# Live Kit Testing Guide (Real Drums, No Mock)

For playing the actual kit through the app. Both the Python CLI and the Rust
GUI play audible click/cue notes through the drum module and store every live
stroke locally as training data for future models.

Run in a terminal with `cd ~/Developer/agent-playground/DrumsCLIFramework &&
source .venv/bin/activate`.

---

## 1. Connect the kit

1. On the drum module (TD-25 / V-Drums): **Menu → Setup → USB → USB Driver =
   GENERIC** (not VENDOR), then power-cycle the module.
2. Connect the USB-B cable to the Mac.
3. Close any DAW / GarageBand / notation app that might grab the MIDI port.

Check:

```bash
drum-bench devices
```

Expected: the port named `TD-25` (use the exact name shown here) and it is
highlighted as the detected kit. You can omit `--midi-out` / `--port` in the
commands below and let the app auto-detect it; when specified, the name must
match the port exactly or as a case-insensitive substring. The default `roland_default` profile matches
TD-25 / TD-17 / TD-27 / TD-50 / TD-07 / TD-11 / TD-15.

## 2. Verify every pad with `probe`

```bash
drum-bench probe
```

Hit each pad and confirm the line names match what you hit:

- Snare head (note 38) / rim (40) / cross-stick (37)
- Kick (36)
- Tom 1 head/rim (48/50), Tom 2 (45/47), Tom 3 (43/58)
- Hi-hat closed bow/edge (42/22), open bow/edge (46/26), pedal (44)
- Crash 1/2 bow+edge (49/55, 57/52), Ride bow/bell/edge (51/53/59)

Then check the continuous controllers while watching `probe`:

- Move the hi-hat pedal: CC#4 values should sweep roughly 0–90. If reversed,
  your profile needs `hihat_invert: true`.
- Hit the snare in different areas: positional CC#16 values.
- Choke a cymbal: aftertouch event should appear.

Stop with `Ctrl+C`. Wrong pad names = wrong profile; pass `--profile` with the
matching kit profile (`profiles` lists them).

## 3. Calibrate input latency

```bash
drum-bench calibrate --bpm 100 --pad snare --clicks 8 \
  --midi-out "TD-25"
```

Play snare strokes exactly with the 8 metronome clicks. It prints per-click
offsets and a recommended latency offset. Re-run adding `--save` to store it
as the default for `monitor`/`drill`/`ladder`:

```bash
drum-bench calibrate --bpm 100 --pad snare --clicks 8 \
  --midi-out "TD-25" --save
```

The GUI has its own settings file, so also type the recommended value into
**Settings → Latency offset → Save settings** in the GUI.

If clicks are not audible, confirm the module's master/phone volume and that
`--midi-out` is the same port as the input.

## 4. Play: Python CLI live sessions

All TUI commands: `s` stage mode, `Space` pause, `+`/`-` tempo (drill),
`m` mute (drill), `q` quit (saves/finalizes the session).

### 4a. Free play

```bash
drum-bench monitor --stage --record-raw
```

Play a groove for 30–60 s with normal strokes, accents, ghost notes, hats and
cymbals. Watch BPM, pad heatmap, dynamics and fatigue, then press `q`.

Headless alternative:

```bash
drum-bench monitor --no-tui --duration 30 --record-raw
```

Read it back:

```bash
drum-bench dynamics --session latest
drum-bench doctor --session latest
drum-bench stats --last all
drum-bench bests --last all
```

### 4b. Play-along drill (audible click)

```bash
drum-bench drill --pattern single_stroke --bpm 80 --bars 2 --level 1 \
  --play-along --midi-out "TD-25" --record-raw --stage
```

Play the pattern along with the module click. Each bar is scored when it
finishes; `q` finalizes and saves. Then:

```bash
drum-bench report --session latest
drum-bench dynamics --session latest
drum-bench sticking --session latest
drum-bench doctor --session latest
drum-bench prescribe --session latest
```

Also try `--pattern paradiddle`, `--gap-click`, `--click-beats 1,3`,
`--click-subdivisions 2`, and `--no-adaptive`.

### 4c. Call/response (no `--play-along`)

```bash
drum-bench drill --pattern paradiddle --bpm 80 --bars 2 \
  --midi-out "TD-25" --record-raw --stage
```

The module plays the call phrase as cue notes, then you play it back.

### 4d. Drill a saved chart

```bash
drum-bench drill --chart "Test Beat" --play-along --midi-out "TD-25" \
  --record-raw --stage
```

### 4e. Tempo ladder

```bash
drum-bench ladder --pattern single_stroke --start-bpm 60 --step 5 \
  --max-bpm 160 --bars 2 --midi-out "TD-25"
```

Stops at the first rung below `--clean-accuracy` (default 90%).

### 4f. Learn your kit profile from raw hits

```bash
drum-bench profile learn --session latest --name my_td25 \
  --out "$HOME/drum-bench-test/my_td25.yaml"
```

(Needs a session recorded with `--record-raw`.)

### 4g. Compare against a reference MIDI (optional)

If you have a reference drum MIDI (song stem, Guitar Pro export, etc.):

```bash
drum-bench compare --reference /path/to/song.mid --session latest \
  --tolerance-ms 120
```

## 5. Play: Rust GUI live

```bash
cd ~/Developer/agent-playground/drum-bench-rs
cargo run --release -p drum-bench-gui
```

The GUI auto-detects and connects to your kit on launch (header shows
**● Live**). If not, click **Refresh** under Monitor or Settings, pick the
port (e.g. `TD-25`) under **MIDI input** and **MIDI output**, set **Latency
offset** to the calibrated value, and **Save settings**.
2. **Monitor**: play freely. KPI cards, pad heatmap, dynamics and recent-hits
   feed update from your kit.
   - Free play is stored locally as training data: **Save summary** writes the
     summary, pad stats and every raw stroke now; closing the app auto-saves
     any unsaved live hits on exit.
   - **Reset** starts a fresh take; **Disconnect** stops live input.
3. **Drill**: choose a pattern (e.g. `paradiddle`) or chart, set BPM/bars,
   then **Start Drill**.
   - Live drills send count-in/call/response click cues to the GUI's **MIDI
     output** port (selected in Settings; auto-picks the kit). Keep the
     module's volume up. If no output port is found, Drill shows a warning.
   - Follow the highlighted pattern strip; timing feedback, bar history and
     the recap card work live. The session stores raw events plus per-stroke
     `drill_hits` (expected sticking vs. played pad/velocity) in SQLite for
     training.
4. **Stage mode**: press `S` in Monitor or Drill for the large distraction-free
   view; `Esc` exits. `1`–`5` switch tabs; `Space` starts/pauses the drill.
5. **Progress**: your live drill/monitor sessions appear here with chart
   stats, records and recent sessions.
6. **Where the data lives**: `~/.local/share/drum-bench/sessions.db`
   (override with `DRUM_BENCH_DATA_DIR`). All training data stays local
   unless you copy the database; nothing is uploaded.

## 6. Quick troubleshooting

- **No ports at all**: module must be in `GENERIC` USB mode and power-cycled;
  close DAWs; try another USB cable/port.
- **Wrong pad names**: wrong kit profile — pick the matching one.
- **Hi-hat reads backwards**: profile needs `hihat_invert: true`.
- **Consistently early/late scores**: run `calibrate` again and set the
  latency offset (Python `--save`, GUI Settings).
- **Clicks not audible**: check module volume/phones; make sure `--midi-out`
  (CLI) or **MIDI output** in GUI Settings uses the module's port name
  (`TD-25`). In the GUI, open **Settings → Refresh ports** and pick `TD-25`
  under both MIDI input and MIDI output, then Save settings and restart the
  drill.
- **Training data**: GUI free play auto-saves raw strokes on exit; Python
  `monitor`/`drill` need `--record-raw` for raw events (drill `drill_hits`
  ground truth is always written by the Rust GUI drill).
