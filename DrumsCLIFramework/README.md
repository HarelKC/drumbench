# drum-bench

**Terminal-first drumming telemetry and adaptive practice suite.**

`drum-bench` listens to an electronic drum kit over USB-MIDI, turns stick hits
into timing/dynamics/fatigue metrics, and keeps a searchable practice history in
SQLite. It is tuned for the **Roland TD-25 / V-Drums**, but works with any
GM-style kit through a small YAML/JSON profile.

- Live free-play dashboard (`monitor`)
- Guided timing drills with grid scoring (`drill`)
- Velocity, ghost-note, hand-balance and fatigue analysis
- Rich terminal reports, JSON/JSONL exports and a local session database
- Hardware-free `--mock` mode for demos, CI and UI work

---

## Architecture

One ingestion path feeds both practice modes; analytics and persistence sit
behind a single set of pure dataclasses.

```
┌────────────────────┐
│ TD-25 / V-Drums    │
│ (or --mock source) │
└─────────┬──────────┘
          │ USB-MIDI: notes, CC#4, aftertouch
          ▼
┌────────────────────┐
│ Ingestion          │  raw frames → semantic events
│ listener + parser  │  HitEvent · PedalEvent · ChokeEvent
└─────────┬──────────┘
          │
   ┌──────┴────────┐
   ▼               ▼
┌──────────┐   ┌──────────────┐
│ Monitor  │   │ Drill        │
│ live TUI │   │ timing grid  │
└────┬─────┘   └──────┬───────┘
     └───────┬────────┘
             ▼
┌──────────────────────────────┐
│ Analytics                    │
│ timing · dynamics · fatigue  │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐        ┌──────────────────────────┐
│ SQLite                       │───────▶│ stats · export · reports │
│ ~/.local/share/drum-bench/   │        │ Rich tables / JSON / txt │
│ sessions.db                  │        └──────────────────────────┘
└──────────────────────────────┘
```

In short: **Ingestion → Monitor / Drill → Analytics + SQLite**, with the CLI
reading the same database back for historical reports.

---

## Roland TD-25 / V-Drums setup

The TD-25 works as a **class-compliant USB-MIDI device** on macOS and Linux —
but only when the module is not in vendor-driver mode.

1. Connect the TD-25 to the computer with a USB A→B cable (the square USB-B
   port on the module, not the MIDI DIN ports).
2. On the TD-25, open **Menu → Setup → USB** (firmware labels vary slightly).
3. Set **USB Driver = GENERIC** (not `VENDOR`).
4. Power-cycle the TD-25 so the setting takes effect.
5. Confirm the port is visible:

   ```bash
   drum-bench devices
   ```

You should see a port containing `TD-25` (for example `TD-25`). No
Roland driver download is required in `GENERIC` mode; CoreMIDI on macOS and
ALSA on Linux bind the class-compliant interface directly.

> **Why GENERIC?** In `VENDOR` mode the module waits for Roland's proprietary
> driver and is invisible to class-compliant MIDI stacks. `GENERIC` is the
> zero-driver path for macOS, Linux and most DAWs.

Other useful checks:

- Close other apps that may hold the MIDI port (DAWs, notation software).
- On Linux, install ALSA headers before `python-rtmidi` if the build fails:
  `sudo apt install libasound2-dev`.
- If the hi-hat pedal reads backwards, set `hihat_invert: true` in your kit
  profile.
- Cymbal chokes require a profile with `choke_aftertouch: true` (the built-in
  Roland profile enables it).

---

## Installation

Requires **Python 3.11+**.

```bash
git clone <this-repo> DrumsCLIFramework
cd DrumsCLIFramework

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Install the test/development extras:

```bash
pip install -e ".[dev]"
```

Verify the entry point:

```bash
drum-bench version
```

---

## Quickstart

```bash
# 1. Find the kit
drum-bench devices

# 2. Watch raw events to confirm pads, velocities and CC#4
drum-bench probe

# 3. Free-play dashboard (saves a session on quit)
drum-bench monitor

# 4. A guided timing drill
drum-bench drill --pattern single_stroke --bpm 90 --level 1 --bars 4

# 5. Review the last week
drum-bench stats --last 7d
```

No hardware yet? Every interactive command supports `--mock`:

```bash
drum-bench monitor --mock --bpm 110
drum-bench drill --pattern paradiddle --mock --bpm 84 --level 2 --seed 42
```

---

## CLI reference

| Command | Purpose |
| --- | --- |
| `drum-bench devices` | List MIDI input/output ports and highlight the detected TD-25 |
| `drum-bench probe` | Print a live one-line event log (hits, pedal, chokes) |
| `drum-bench monitor` | Free-play Textual dashboard |
| `drum-bench drill` | Guided timing drill against a click/grid (`--pattern ...`) |
| `drum-bench ladder` | Find the fastest tempo where a pattern stays clean |
| `drum-bench stats` | Rich historical KPI/trend report |
| `drum-bench export SESSION_ID` | Export one session to JSON or JSONL |
| `drum-bench doctor` | Diagnose retriggers, bleed pads and pedal travel |
| `drum-bench prescribe` | Turn a session into a concrete practice plan |
| `drum-bench compare` | Score a take against a reference drum MIDI part |
| `drum-bench sticking` | Infer which hand played each stroke (per-pad usage) |
| `drum-bench profiles` | List available built-in and user kit profiles |

### `devices`

```bash
drum-bench devices
drum-bench devices --profile roland_default
```

Shows every input and output port, marks the auto-detected device (matched from
the profile's `device_match` fingerprints), and is the first thing to run when
the kit is not responding.

### `probe`

```bash
drum-bench probe
drum-bench probe --port "TD-25"   # or omit --port to auto-detect
drum-bench probe --profile my_kit
```

A low-friction diagnostic: one colorized line per event, including pad/group,
velocity bar, hi-hat CC#4 and positional CC#16. Use it to verify note numbers
and pedal direction before building a custom profile.

Controller events are printed in arrival order (`PEDAL` for the hi-hat, `CTRL`
for other controllers), so you can see whether the module sends strike position
before or after the note-on it belongs to. On a TD-25, hit the snare centre ten
times and then near the rim: if the zone value does not move, check that the
snare is on a stereo (TRS) cable and that the module's `Snare CC` setting
matches the profile.

### `monitor`

```bash
drum-bench monitor
drum-bench monitor --mock --bpm 100
drum-bench monitor --mock --no-tui --duration 10
```

Live free-play dashboard: pad heatmap, velocity distribution, timing drift,
ghost-note ratio, stroke symmetry and fatigue alerts. Quitting saves the session.

Free play has no click, so the tempo readout is shown as `~84?` until the pulse
train actually locks; only a stable estimate is written to the database. Hand
balance is drill-only (see below) — a single pad cannot reveal which hand played
a stroke.

Pass `--record-raw` to keep every MIDI event with the session. `doctor`,
`prescribe` and `compare` all need raw events; recordings drop sub-threshold CC
moves with `--raw-cc-deadband` (default `2`) so a continuously streaming pedal
does not drown the table.

### `drill`

```bash
drum-bench drill --pattern single_stroke --bpm 90 --level 1 --bars 4
drum-bench drill --pattern paradiddle --bpm 84 --level 2 --bars 8
drum-bench drill --pattern syncopated_groove --bpm 96 --level 3 --seed 7
drum-bench drill --pattern paradiddle --bpm 80 --click-beats "1,3" --click-subdivisions 2
drum-bench drill --pattern paradiddle --bpm 80 --gap-click
```

Built-in patterns:

`single_stroke`, `double_stroke`, `paradiddle`, `paradiddle_diddle`,
`polyrhythm_3_2`, `polyrhythm_5_4`, `syncopated_groove`.

Each hit is matched to a timing-grid slot. The run reports accuracy, tight/good/
miss/extra counts, mean offset, jitter, RMSE and per-hand balance, with a per-bar
breakdown at the end. `--click-beats` selects beats (`all`, `1,3`, `1-3`) and
`--click-subdivisions` adds sub-clicks; `--gap-click` clicks one bar and stays
silent for the next.

### `ladder`

```bash
drum-bench ladder --pattern paradiddle --start-bpm 60 --step 5 --max-bpm 240
drum-bench ladder --mock --start-bpm 80 --step 20 --max-bpm 160 --bars 1
```

Plays the pattern at increasing tempos and stops at the first rung that is not
clean (accuracy, mean offset and jitter are checked against the same drill
thresholds). The report shows every rung and the highest clean BPM. Ladder runs
are not persisted. `--play-along/--no-play-along` controls whether the call
phase is skipped (play-along defaults to on).

### `doctor`

```bash
drum-bench doctor                  # newest session
drum-bench doctor --session 23b341f8d0a647e7880a99c0d0c5db89
```

Reads the session's raw events and reports kit faults that quietly poison every
other metric:

* **retriggers** — a second, quieter hit on the same pad within 45 ms. Mesh
  heads and hot rim sensors do this; the false hits become fake ghost notes.
  Advises Sensitivity / Threshold / Retrig Cancel changes.
* **phantom pads** — pads whose hits are almost all at noise level (bleed or an
  unmapped zone).
* **pedal travel** — hi-hat CC#4 range. A pedal that never reads past ~90 makes
  every open hi-hat impossible.
* **snare strike position** — whether the position controller varies, and
  whether it arrives before or after the hit (one-stroke-lagged position is
  still evidence, just labelled as such).

Sessions recorded without `--record-raw` fall back to the stored per-pad
statistics, so phantom pads can still be detected.

### `prescribe`

```bash
drum-bench prescribe
drum-bench prescribe --session latest
```

Turns the newest session into an ordered plan: hardware fixes first, then drill
commands at a corrected tempo (`drum-bench drill --pattern ... --bpm ...`). The
plan is deterministic — every suggestion cites the statistic that produced it.

### `compare`

```bash
drum-bench compare --reference song_drums.mid
drum-bench compare --reference song_drums.mid --tolerance-ms 60
drum-bench compare --reference song_drums.mid --offset-ms -1200
```

Scores the newest `--record-raw` take against a reference drum part. Both sides
are aligned with banded dynamic time warping using pad-aware substitution costs,
so tempo drift and skipped bars are tolerated instead of reported as misses.

The report shows matched/missed/extra strokes, wrong-drum hits, mean/median/P95
offset and a per-instrument verdict. A constant lateness is reported as the
estimated start offset rather than as playing late — the two are
indistinguishable, so the tool says which one it assumed.

Audio references are a two-step path: transcribe the drums to MIDI first, for
example with [ADTOF](https://github.com/xavriley/ADTOF-pytorch) (drums-only,
CPU-friendly, F1 ≈ 88 on MDBDrums++), then pass the resulting `.mid` to
`compare`. No model is trained or downloaded by drum-bench itself.

### `sticking`

```bash
drum-bench sticking
drum-bench sticking --left-handed
```

MIDI says *what* was hit, never *which hand*. `sticking` decodes an ``L``/``R``
label per stroke with a two-state Viterbi pass over four constraints: kit
layout priors (hats and ride under the right hand, toms leaning left), hand
travel time (one hand cannot hit two pads 30 ms apart), velocity (accents lean
dominant-hand) and the requirement that fast single-pad work alternates.

Read the output as inference, not observation. Repeated strokes on a single pad
(RRLL) are **not identifiable** from MIDI alone — the report marks those strokes
`ambiguous` instead of guessing, and prints the confidence it had. Foot strokes
(kick, hi-hat pedal) are labelled `F` and never consume a hand.

Every drill run stores one row per scored stroke in `drill_hits`, including the
hand the pattern asked for. `sticking` fits per-player priors from those rows by
default (`--no-fit` to disable): a pad you have hit thousands of times overrides
the built-in anatomical guess, and the report says how many labelled strokes it
used. Run drills, and the inference starts reflecting *your* hands.

### `stats`

```bash
drum-bench stats                  # default 7-day window
drum-bench stats --last 30d
drum-bench stats --last 24h --mode drill
drum-bench stats --last all
```

Renders KPI cards (sessions, hits, practice time, peak BPM, jitter, ghost ratio,
hand balance), jitter/peak-BPM sparkline trends, top pads and recent sessions.
Hand balance only has a value for drill sessions: a free-play session reports
`drill only` because stroke order cannot reveal which hand played.
Duration windows accept `m`, `h`, `d` and `w` units (`90m`, `24h`, `7d`, `2w`),
or `all` for full history.

### `export`

```bash
drum-bench export SESSION_ID
drum-bench export SESSION_ID --format json --out ./session.json
drum-bench export SESSION_ID --format jsonl --out ./events.jsonl
drum-bench export SESSION_ID --no-raw
```

JSON exports include the summary, pad stats, drill bars and raw events. JSONL
writes one raw event per line (falling back to drill bars when raw events were
not recorded). `--no-raw` keeps JSON exports small.

### `profiles`

```bash
drum-bench profiles
```

Lists all built-in profiles plus any custom `.yaml`/`.yml`/`.json` files found
in `~/.config/drum-bench/profiles/`.

---

## Hardware-free demo (`--mock`)

`--mock` swaps the live listener for a deterministic simulated drummer. It emits
rock, funk and rudiment bars, hi-hat CC#4 sweeps, crash hits and chokes — no
MIDI hardware, permissions or timing pressure required.

```bash
# Dashboard demo
drum-bench monitor --mock --bpm 110

# Reproducible drill run (same seed => same performance)
drum-bench drill --pattern single_stroke --mock --bpm 90 --level 2 --seed 42

# Populate history, then render a report
drum-bench monitor --mock --no-tui --duration 3
drum-bench drill --pattern paradiddle --mock --no-tui --cycles 2 --bpm 84 --seed 1
drum-bench stats --last 7d
```

Mock sessions are saved exactly like real ones, so `stats` and `export` can be
exercised end-to-end offline.

---

## Custom kit profiles

Profiles map MIDI note numbers to semantic pads. Built-ins ship in
`drum_bench/profiles/` (`roland_default`, `alesis_nitro`, `yamaha_dtx`); user
profiles are loaded from:

```
~/.config/drum-bench/profiles/
```

Override the location with `DRUM_BENCH_CONFIG_DIR`. Both `.yaml`/`.yml` and
`.json` are supported. Example `~/.config/drum-bench/profiles/my_td25.yaml`:

```yaml
name: my_td25
description: TD-25 with a custom V kit
device_match: ["TD-25", "Roland"]
hihat_cc: 4
hihat_invert: false
positional_cc: 16
choke_aftertouch: true

notes:
  36: {pad: kick,         group: kick,   zone: head}
  38: {pad: snare_head,   group: snare,  zone: head}
  40: {pad: snare_rim,    group: snare,  zone: rim}
  42: {pad: hihat_closed, group: hihat,  zone: closed}
  46: {pad: hihat_open,   group: hihat,  zone: open}
  49: {pad: crash1_bow,   group: crash1, zone: bow}
  51: {pad: ride_bow,     group: ride,   zone: bow}
  48: {pad: tom1_head,    group: tom1,   zone: head}
  45: {pad: tom2_head,    group: tom2,   zone: head}
```

Key fields:

| Field | Meaning |
| --- | --- |
| `name` | Profile name (required) |
| `description` | Free-form profile summary |
| `device_match` | Substrings used to auto-detect the MIDI port |
| `hihat_cc` | Hi-hat pedal controller (Roland/GM default: `4`) |
| `hihat_cc_max` | Highest CC value the pedal sends (`90` on a TD-25, `127` on GM) |
| `hihat_invert` | Flip `0=open/127=closed` if the pedal reads backwards |
| `positional_cc` | Optional snare/ride positional controller (`16` on TD-25) |
| `choke_aftertouch` | Treat poly aftertouch as a cymbal choke |
| `notes` | MIDI note → `{pad, group, zone, min_velocity}` mapping |

Select it by name or path:

```bash
drum-bench devices --profile my_td25
drum-bench monitor --profile my_td25
drum-bench drill --pattern single_stroke --profile ./my_td25.yaml
```

Each note entry accepts an optional `min_velocity` (0–127). Hits below it are
dropped at parse time, which is how you silence a bleeding zone without
unmapping it:

```yaml
notes:
  53: {pad: ride_bell, group: ride, zone: bell, min_velocity: 25}
```

Shorthand entries are allowed too: `notes: {38: snare_head}` maps note 38 to a
pad named `snare_head` with group `snare_head` and zone `head`.

---

## Running in `tmux`

The Textual dashboards are happiest in a dedicated terminal pane.

```bash
tmux new -s drums
drum-bench monitor
# detach with Ctrl-b then d
tmux attach -t drums
```

A typical split: `monitor` in the left pane, `probe` in a small right pane while
you dial in a new profile.

### Keyboard shortcuts (Textual TUI)

| Key | Action |
| --- | --- |
| `Space` | Pause / resume the session |
| `+` / `-` | Raise / lower BPM (drill tempo, click) |
| `m` | Mute / unmute the click |
| `q` | Quit and save the session |

Use a real terminal (or tmux) rather than an IDE run window if key bindings or
colors misbehave.

---

## Where data lives

| Path | Contents |
| --- | --- |
| `~/.local/share/drum-bench/sessions.db` | SQLite session history |
| `~/.config/drum-bench/profiles/` | User kit profiles |
| `DRUM_BENCH_DATA_DIR` | Override the data directory |
| `DRUM_BENCH_CONFIG_DIR` | Override the config directory |

The database stores one row per completed session plus child rows for pad
stats, drill bars and raw events. Deleting a session cascades to its children.

---

## Development

```bash
source .venv/bin/activate
pytest                         # full suite
pytest tests/test_render.py    # Rich renderer tests only
```

The renderers in `drum_bench/ui/render.py` are pure functions returning Rich
objects (`Table`, `Panel`, `Text`, `Group`), so they can be snapshot-tested with
`Console(record=True)` without a terminal or a MIDI device.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `devices` shows no input | Set TD-25 **USB Driver = GENERIC**, power-cycle, close other MIDI apps |
| Wrong pad names | Add/adjust a profile in `~/.config/drum-bench/profiles/` |
| Closed hi-hat looks open | Set `hihat_invert: true` |
| Chokes not detected | Ensure `choke_aftertouch: true`; squeeze the cymbal edge |
| Linux build error for `python-rtmidi` | `sudo apt install libasound2-dev` |
| No click / muted unexpectedly | Press `m` in the TUI to toggle the click |
| Tempo drifts during a drill | Use `+`/`-` to change it deliberately, or restart with `--bpm` |

---

## License

See the repository for license details.
