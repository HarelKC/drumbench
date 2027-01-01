# Drum OMR training (YOLO11)

First-pass training scaffold for a printed **drum-notation** symbol detector.
It lives here separately from the app/CLI; nothing is wired into the GUI yet.

## Files

- `colab_drum_omr.ipynb` — **self-contained Colab notebook**. Upload this one
  file to Colab (`File → Upload notebook`), choose a T4/etc GPU runtime, and
  run cells top to bottom. It writes its helper scripts, builds the dataset,
  trains YOLO11, validates and exports ONNX.
- `colab_drum_omr_t4.ipynb` — **T4 16 GB plug-and-play** version using YOLO11s
  (`batch=8`, `imgsz=1024`, `workers=2`) with the exact same Drive layout,
  21-class contract, embedded manifest and data sources as the L4 notebook.
- `colab_drum_omr_l4.ipynb` — **L4 24 GB** version using YOLO11m (`batch=16`,
  `imgsz=1024`, `workers=4`).
- `colab_drum_omr_large_l4.ipynb` — **L4 24 GB larger-model** version using
  YOLO11l (~25.3M params, `batch=8`, `epochs=100`), full RhythmForm 150k cache
  option and capped teacher pseudo-labelling; same Drive layout/21 classes.
- `colab_drum_omr_a100_final.ipynb` — **FINAL A100 40 GB plug-and-play**
  notebook using YOLO11l (~25.3M params, `batch=16` on A100 / auto `batch=8` on
  L4, `epochs=100`, `AUTO_RESUME=True`), credit-safe RhythmForm 8k default
  (`RHYTHMFORM_CACHE_FULL=False`), popup-free `Run all`
  (`UPLOAD_PREVIEW=False`), automatic L4-safe GPU fallback, same Drive layout,
  embedded 141-entry manifest and exact 21-class order.
- `drum_omr_synth.py` — synthetic drum-notation strip generator (geometric
  drawing with exact YOLO boxes; no music font needed).
- `drum_omr_prepare.py` — DeepScoresV2 dense subset (CC BY 4.0, hosted on
  Hugging Face) → YOLO conversion, mapped onto the same class list.

## What the notebook does

1. Makes a mixed dataset under `MyDrive/drum_omr/dataset`:
   - synthetic drum strips (noteheads `x` / `circle-x` / `diamond` /
     `triangle` / normal open+filled, stems, beams, flags, rests, percussion
     clef, time signatures, barlines, repeats, tuplets, accents, dynamics,
     text),
   - a subset of DeepScoresV2 dense pages filtered to drum-relevant classes
     for real engraving texture / stems / beams / rests.
2. Trains `yolo11s.pt` (Ultralytics YOLO11, AGPL-3.0) with notation-safe
   augmentations (`fliplr=0`, `mosaic=0`).
3. Validates (`mAP50`, `mAP50-95`, per-class) and exports `best.onnx` next to
   `best.pt` on Drive.
4. Has a resume cell for Colab disconnects and an optional upload-a-page
   prediction cell to sanity-check the model on real pages.

Defaults use `FAST_RUN = True` (small: 300 synthetic + 60 DeepScores pages,
25 epochs, 960 px). Flip `FAST_RUN = False` in cell 2 for the larger run
(1,200 synthetic + 250 DeepScores pages, 70 epochs, 1024 px).

## Local smoke test

```bash
python3 -m venv .venv && .venv/bin/pip install pillow numpy opencv-python-headless
.venv/bin/python drum_omr_synth.py --out /tmp/drum_omr_test --train 10 --val 2
```

## Scanning a page (assembler)

The first-pass end-to-end scanner lives under `omr/`:

- `infer.py` — ONNX Runtime CPU detector (`omr/models/best.onnx`), Ultralytics
  letterbox preprocessing (RGB, 0–1, grey 114 pad), raw `(1, 25, N)` decode +
  class-aware NMS, mapping back to original image pixels. Verifies model
  metadata class order against `drum_omr_synth.CLASSES`.
- `layout.py` — renders a PDF page with PyMuPDF or loads an image.
  - **Local skew/bowed-page path:** scans overlapping horizontal bands ×
    vertical cells, estimates local projection skew per cell, rotates each
    cell, detects 5-line (or 4-line on faint scans) staves, maps line segments
    back to page coordinates and fits per-line slope/curvature (quadratic when
    a bent book-page scan warrants it). Barlines are detected using local
    staff-normal coverage with stem/beam extension rejection (probes just
    outside the staff catch note stems ending at beams) so curved systems
    are handled independently. A wide prefix before the first barline is
    treated as a pickup/intro bar and starts at the staff origin; a narrow
    clef/time-signature prefix still starts at the first real barline.
  - **Straight/global fallback:** if local cells do not find more systems (or
    wider coverage) than a single global deskew pass, the fast global path is
    used; this keeps synthetic/low-skew strips fast and exact.
  - Groups staves into systems, tiles systems into ≤1000 px crops with
    overlap/vertical context, rectifies each tile with its local staff angle
    at detection time, maps detections back to original page pixel
    coordinates and merges same-class duplicates across tiles.
- `assemble.py` — maps notehead class + vertical staff half-space position to
  `roland_default` pad/group voices using anchors calibrated on real printed
  drum notation (Rosanna reference): top line = 0, middle line = 4, bottom
  line = 8.
  - `notehead_x` around `-1` (space above top line) → closed hi-hat (`-2.5` →
    crash, `0.0` → ride, `5.0` → cross-stick); `notehead_circle_x` at `-1` →
    open hi-hat; `notehead_diamond` at `-1` → ride bell.
  - Normal filled/open noteheads around `3` (middle staff) → snare head;
    around `7` (bottom space) → kick; upper positions `2/1/0` → tom3/tom2/
    tom1. Triangle uses `snare_rim` as a configurable placeholder.
  - Mapping is overrideable via a JSON file with
    `{"class": [{"position": 3.0, "group": "snare", "pad": "snare_head",
    "midi": 38, "sticking": "R"}]}` (partial classes fall back to defaults;
    wrapper `{"voice_map": {...}}` accepted) through
    `load_voice_map_file` / `assemble_page(voice_map=...)` or CLI
    `--voice-map PATH`.
  - Assigns bars from barlines, calibrates a per-bar affine beat grid from
    detected onset columns (absorbs engraving left inset and ~5% horizontal
    scale error; falls back to linear barline mapping for sparse bars with
    fewer than four onset columns), snaps chord columns together to the
    quarter-note grid (default 1/12 beat, capable of triplets), deduplicates
    simultaneous duplicate events and emits `Chart`/`ChartEvent` plus a rich
    `Score`.
  - Filters spurious noteheads: out-of-staff positions, tiny multi-rest dots
    / glyph fragments relative to staff space and system notehead size,
    huge merged boxes, low-confidence tiny fragments, and overlapping
    cross-class duplicate detections of the same printed glyph.
  - Infers rhythm instead of a fixed duration: each event lasts from its onset
    to the next onset in the bar (clamped to the bar end, min one grid unit).
    All kit hits are emitted in one drum voice, simultaneous hits as chords,
    and non-overlapping durations. Runs of three onsets spaced 1/3 beat are
    marked as triplet groups with 1/3-beat durations and tuplet
    start/middle/stop metadata; isolated triplet-grid durations (1/3 or 2/3
    beat) get balanced partial-tuplet brackets, and compound gaps (e.g. 5/12
    beat) shorten the attack to the longest grid-aligned standard value with
    typed rests filling the remainder, so every emitted note/rest has a
    standard `<type>`. Reliable cleaned beam spans above noteheads can also
    snap mixed bars with consecutive beamed triplet groups to exact 1/3-beat
    offsets (Rosanna printed bar 16 -> final measure 22) when affine grid
    calibration fails. `repeat_barline` detections are classified
    geometrically from the printed dot side (thin/thick barline pair + two
    dots left/right/both; staff lines removed via the fitted line equations)
    into forward/backward/double repeats and attached to the correct bar
    start/end; printed bar boundaries are also scanned for missed forward or
    backward signs. Uncertain direction near a bar edge falls back to the old
    left-25% heuristic with a warning, while intra-bar detections without
    repeat geometry are ignored with a warning. Explicit markers can still be
    injected via `assemble_page(repeat_markers=...)`.
  - Accent matching is conservative: accent detections overlapping another
    non-accent detection (stem/beam/notehead/repeat box) are rejected, so a
    lowered `--accent-conf` cannot create false accents from fragments of
    noteheads/digits/dynamics. Default threshold remains `--conf`; override
    with `--accent-conf` only when needed.
  - `cleanup.py` runs a conservative non-note cleanup pass on detections
    (duplicate same-class beam/stem overlap suppression, implausible tiny/low
    confidence fragments, and beams/stems too far from every detected
    notehead) before writing outputs/assembly.
  - `notehead_recovery.py` runs before confidence filtering/repeat
    classification in three conservative pixel-verified passes using the
    same rectified-staff/stem-removal geometry (fitted staff-line removal,
    morphological tall-stem stripping, isolated component size/aspect/fill,
    enclosed ring/cross holes, valid above-staff hi-hat position): (1) the
    scanner decodes down to a low seed threshold (`0.04`) so low-confidence
    `repeat_barline` boxes can be tested against their enclosed pixels;
    verified seeds become `notehead_circle_x` detections marked
    `source=geometric_open_hat_recovery`; (2) surviving `notehead_x`
    detections whose pixels show a clear ring/cross are reclassified in
    place keeping their original box/confidence with
    `source=geometric_open_hat_reclass`; (3) each staff's above-staff band
    is scanned for residual verified circle-x components not covered by any
    existing notehead/recovery box, away from barlines/clefs/repeat boxes,
    emitting `source=geometric_open_hat_seedless`.  Components with 2+ holes
    use the original thresholds; a tight one-hole fallback (needed when scan
    blur merges a ring hole on Rosanna) additionally requires narrow
    size/aspect/fill, a nearly full-width cross bar and ink in all four ring
    quadrants, rejecting plain closed x's, beams, text and ring-only shapes.
    All recovered/reclassified detections participate normally in voice
    mapping/chords/rhythm/MusicXML/corrections, are exempt from generic
    huge-fragment suppression, and duplicates are suppressed.  Details are
    recorded in `detections.json` under `notehead_recovery` (per-source
    counts, scan stats and rejected-reason counts).
  - `notation.py` — standalone rich notation model (`Score`, `ScoreEvent`,
    `ScoreRest`, `RepeatMark`, `TupletInfo`) and MusicXML 4.0 `score-partwise`
    emitter/validator. It writes part/instrument definitions, divisions, time
    signature, percussion clef, typed gap rests (including triplet-rest
    subdivisions) and full-bar rests for empty measures, note types/dots,
    triplet/partial-tuplet `<time-modification>` + `<tuplet start/stop>`,
    tied decomposition of any compound note duration into standard values
    (`<tie>`/`<notations><tied>`), repeat barlines, `x` noteheads for
    cymbals/hats, ghost parentheses, accents and sticking lyrics, and
    supports chords/multiple voices. Output validates structurally with
    per-measure/voice duration sums, required `<type>` values, type/dot/
    time-modification/duration consistency and tie balance, and round-trips
    through the existing DrumsCLIFramework MusicXML parser (rests skipped,
    chords and durations preserved).
- `text_ocr.py` — lightweight deterministic printed-digit OCR (no network or
  extra deps). Loads a compact committed precomputed template bank
  (`ocr_templates.npz`, ~220 KB) plus a runtime template bank with PIL from
  locally installed fonts, normalizes ink crops (threshold, connected component
  isolation, optional small-angle deskew, aspect-preserving resize to 24×32),
  and matches blurred glyph features by top-2 cosine similarity per digit.
  Reports confidence/margin/similarity and returns `digit=None` with
  `uncertain=True` below threshold. Helpers segment/read horizontal numbers
  (`recognize_number`, e.g. `12`) and vertically stacked fractions
  (`recognize_stacked_fraction`, e.g. `2/2`, `4/4`, `6/8`, `12/8`), trying
  several split heights and selecting by both halves' confidence/margins plus
  a low-ink cut-row preference.
  - **Baked cross-platform templates (`ocr_templates.npz`):** compressed int8
    quantized feature arrays for 0–9 derived from open-source Linux bold fonts
    (DejaVu, Liberation, URW base35; license-safe numeric glyph features, no
    font binaries). They are loaded unconditionally (before/alongside runtime
    system fonts in stable source name/order) so Linux, macOS and Windows all
    share the same core DejaVu/Liberation/URW templates even when those fonts
    are absent. Runtime Linux fonts already represented in the baked bank are
    skipped to avoid duplicate templates, keeping Linux scores stable; macOS
    (Arial/Georgia/Times/Courier/Helvetica) and Windows fonts are appended.
  - **Cross-platform font discovery:** tries curated Linux paths (DejaVu,
    Liberation, URW base35), macOS paths (`/System/Library/Fonts/Supplemental/`
    Arial/Georgia/Times New Roman/Courier New, `/System/Library/Fonts/
    Helvetica.ttc`, `/Library/Fonts/Arial...`) and Windows paths
    (`C:/Windows/Fonts/arialbd.ttf`, `timesbd.ttf`, `georgiab.ttf`, ...), then
    safe per-OS globs (`/System/Library/Fonts/Supplemental/*.ttf`,
    `/System/Library/Fonts/*.ttf`, `/Library/Fonts/*.ttf`,
    `C:/Windows/Fonts/*.ttf`, etc.). `.ttc`/`.otc` collections are loaded
    through PIL with several face indices attempted; corrupt/unreadable fonts
    are skipped without aborting discovery.
  - **No-font fallback:** if the baked bank is missing/corrupt and no external
    TrueType/OpenType font is usable (or a digit fails to render), the bank
    falls back to PIL's built-in default font and a minimal built-in 5×7 bitmap
    digit set. With zero system fonts the baked bank alone still recognizes
    digits (`2/2` on Rosanna works with runtime discovery disabled). A complete
    0–9 template bank and `recognize_digit`/`recognize_number` always remain
    usable; weak matches still return `uncertain=True`/`digit=None`.
- `auto_symbols.py` — page-level classical symbol analysis:
  - **Auto time signature**: works on left-of-first-bar crops, removes
    staff-line residuals (wide horizontal opening), clusters stacked glyphs,
    trims column-density line residue, and OCRs the stacked fraction. The
    opening system is authoritative: if it yields a plausible valid signature,
    later systems are not scanned and cannot override it with bar-number/clef
    clusters. Only when the first system has no plausible candidate does it
    fall back to later systems, where over-wide/wrong-aspect clusters
    (`aspect > 0.62` or width `> 2.6 × space`) are rejected as likely bar
    numbers. Returns confidence/uncertainty; callers fall back to `4/4` with a
    warning when uncertain. Explicit `--time-sig NUM/DEN` always overrides.
  - **Multi-measure rests**: for printed bars with no notehead events, reads
    the count digit above the staff and verifies multi-rest slash/dot geometry
    in the staff band (non-staff ink fraction + diagonal components). Bars
    with verified symbol + confident digit are flagged for expansion; an
    uncertain digit or unconfirmed symbol is never silently guessed — a
    warning is recorded and `--multi-rest-counts BAR=COUNT,...` (or JSON)
    can override printed bars.
  - **Pickup**: classifies the first bar as a pickup when it is much narrower
    than the median bar width (width ratio and minimum-width guard), estimates
    its duration from `width_ratio * beats_per_bar` snapped to common pickup
    lengths (0.5, 1, 1.5, 2, 3 beats, ...; explicit `pickup_beats` overrides),
    and assembly maps any onset count: evenly spaced columns divide the pickup
    duration evenly (e.g. three notes in a 1-beat pickup become 1/3-beat
    triplet eighths; two notes become eighths at 0 and 1/2), non-uniform
    columns snap proportionally on the grid, and an implicit MusicXML pickup
    measure of that duration is emitted.
- `scan_page.py` — CLI wrapper writing MusicXML (via the rich emitter),
  `chart.json`, `score.json` (rich score + rhythm summary + XML validation),
  `detections.json`, `debug.png` and `<slug>-review.html`. Prints time signature
  (auto/explicit + confidence/fallback), printed bars → expanded measures, local
  skew range, voice distribution, duration distribution, triplet group/event
  counts, events per bar, pickup and multi-rest expansion, full-bar-rest
  measures, repeat markers and XML validation status.
  - **Cross-platform confidence dead-band:** after model decoding, detections
    whose confidence lies within `+/- conf_deadband` (default `0.005`, CLI
    `--conf-deadband`) of their active threshold (`--conf` or
    `--accent-conf`) are rejected instead of relying on a fragile `score >=
    threshold` boundary, so tiny Mac/Linux ONNX/rendering/OpenCV numerical
    differences cannot silently flip an event. Kept detections stay strictly
    above `threshold + deadband` in their original deterministic order;
    rejected-borderline counts by class, dropped-item details and the
    dead-band value are recorded in `detections.json` under
    `confidence_stabilization`/`conf_deadband` (also returned by `run_scan`),
    with an assembly warning and CLI summary line when anything is
    stabilized. Set `--conf-deadband 0` to restore legacy inclusive-threshold
    behavior.
  - **Multi-page / batch scanning:** `--page N` keeps the historical
    single-page, flat output directory behavior. `--pages all`, `--pages 1-4`,
    `--pages 1,3,5` (or mixed `1-2,5`) selects multiple pages; multiple input
    files may be passed as positional arguments
    (`python -m omr.scan_page a.pdf b.png ...`). Multi-output runs write each
    page to `<out>/<slug>-p<N>/` (avoiding collisions) and a top-level
    `batch_summary.json` with planned/succeeded/failed counts, per-input page
    counts, per-page timing, output paths and errors. Page count and elapsed
    time are reported; errors (missing input, out-of-range page, detector
    failure) are isolated per page so remaining pages still complete. Raster
    images are supported as single-page inputs (`--pages all` yields page 1).
- `review.py` — builds the self-contained HTML review report
  (`<slug>-review.html` next to the outputs, written by default; disable with
  `--no-html`). It embeds the rendered original page (JPEG) and the detection
  debug overlay (downscaled PNG) as base64 data URIs, with inline CSS and a
  tiny inline script to switch Original / Overlay / Side-by-side views — no
  external assets, links or network requests. Sections show summary cards,
  detected time signature/mode/confidence/candidates, printed bars vs expanded
  measures, multi-rest expansions and detection details, pickup metadata,
  OCR/assembly warnings, a per-measure event/voice/rest/triplet table, an
  expandable per-event table, rhythm distributions and output-file links/paths.

The model weights and sample scans are intentionally untracked/ignored.

```bash
# env: onnxruntime numpy opencv-python-headless pillow pymupdf pytest pyyaml
python -m omr.scan_page omr/samples/rosanna.pdf \
  --model omr/models/best.onnx --page 1 --time-sig auto \
  --name "Rosanna Drum Intro" --book Rosanna --out /tmp/omr_rosanna
# explicit override / multi-rest fallback examples:
#   --time-sig 2/2
#   --multi-rest-counts 7=2,10=2,11=2,12=2,13=2,14=2   # printed bar indices

# Batch examples: all pages, a page range, specific pages, multiple inputs
python -m omr.scan_page omr/samples/rosanna.pdf \
  --model omr/models/best.onnx --pages all --time-sig auto \
  --name "Rosanna Drum Intro" --out /tmp/omr_rosanna_all
python -m omr.scan_page scan.pdf --model omr/models/best.onnx \
  --pages 1-4 --out /tmp/omr_pages_1_4
python -m omr.scan_page scan.pdf --model omr/models/best.onnx \
  --pages 1,3,5 --out /tmp/omr_pages_subset
python -m omr.scan_page page1.png page2.pdf --model omr/models/best.onnx \
  --pages all --out /tmp/omr_batch
# single-page output with review HTML: /tmp/omr_rosanna/rosanna-drum-intro-review.html
# skip the HTML report with --no-html

python -m pytest omr/tests -q
```

- `corrections.py` — structured human correction/override workflow on top of
  an assembled page. Every scan writes an editable `<slug>-corrections.json`
  template by default containing the current `events`, `repeat_markers` and
  `pickup_beats` (suppress with `--no-corrections-template`; explicitly enable
  with `--write-corrections-template`). Re-run with `--corrections PATH` to
  apply edits without mutating the source detections or an existing output
  directory. Schema (`schema_version` 1, unknown keys rejected):
  - `events`: full event replacement list; each event has `bar`,
    `beat_offset`, `group`, `pad`, optional `midi_note`, `duration_beats`,
    `sticking` (`R`/`L`/`F`), `accent`, `ghost`, `voice`, `notehead`.
  - `operations`: granular `update`/`add`/`remove` edits applied after the
    optional full replacement. `update`/`remove` match by `bar` +
    `beat_offset` + `pad` and/or `group` (+ optional `voice` and `tolerance`,
    default `1e-4`); `update` has a `set` object, `add` has an `event` object.
  - `repeat_markers` (alias `repeats`): full replacement list of
    `{"bar", "direction": "forward"|"backward", "times"}`; `[]` clears them.
  - `pickup_beats`: optional pickup-measure length override (`0` disables
    pickup).
  - Saved `events` use explicit durations; omitted `duration_beats` on added /
    replacement events is inferred from the next onset in the same voice/bar
    and normalized with the assembler's typed-duration/tuplet helpers. Explicit
    durations must be representable standard/triplet values, are clamped at the
    next onset (warning recorded), and leftover gaps become typed rests; empty
    bars get whole-measure rests. Voice `group`/`pad`/`midi_note` must agree
    with the selected kit `--profile` (known voices infer MIDI when omitted).
    Applying corrections rebuilds `Chart`, rich `Score`, event records JSON,
    rhythm summary and MusicXML validation; the review HTML gets a
    `Manual corrections` section and output links include the template.
    Corrections are post-assembly and page-level (the same `--corrections`
    file is applied to each page in a batch run); multi-rest expansion and time
    signature are still controlled by the scan/CLI options. Example:
    ```bash
    python -m omr.scan_page omr/samples/rosanna.pdf \
      --model omr/models/best.onnx --pages all --out /tmp/omr_rosanna
    # edit /tmp/omr_rosanna/...-corrections.json then apply into a new dir:
    python -m omr.scan_page omr/samples/rosanna.pdf \
      --model omr/models/best.onnx --out /tmp/omr_rosanna_fixed \
      --corrections /tmp/omr_rosanna/rosanna-drum-intro-corrections.json
    # JSON snippet: move one hi-hat hit to ride and add a crash on bar 8:
    {"schema_version": 1, "operations": [
      {"op": "update",
       "match": {"bar": 0, "beat_offset": 0.0, "pad": "hihat_closed_bow",
                 "tolerance": 0.001},
       "set": {"group": "ride", "pad": "ride_bow", "midi_note": 51}},
      {"op": "add", "event": {"bar": 8, "beat_offset": 0.0,
                              "duration_beats": 1.0, "group": "crash1",
                              "pad": "crash1_bow", "midi_note": 49}}],
     "repeat_markers": [{"bar": 5, "direction": "forward"},
                        {"bar": 7, "direction": "backward", "times": 2}],
     "pickup_beats": 1.0}
    ```

CLI options include `--page N` (single-page mode, default 1), `--pages
all|1-4|1,3,5` (multi-page/batch mode), `--time-sig auto|NUM/DEN` (default
`auto`: OCR the printed time signature and fall back to `4/4` with a warning if
uncertain; explicit `4/4`, `2/2`, `12/8`, ... always wins), `--multi-rest-counts`
(printed bar index -> rest count override; `bar=count`
pairs or JSON; useful when a rest digit OCR is uncertain), `--conf` (default
`0.25`), `--accent-conf` (optional accent-only confidence override; default
uses `--conf`), `--conf-deadband` (default `0.005`; rejects detections within
`+/-` this band of their threshold for deterministic cross-platform output),
`--grid` (default 12), `--dpi`, `--tile-width`, `--overlap`,
`--voice-map PATH`, `--corrections PATH`, `--html`/`--no-html` (review HTML on
by default), `--no-corrections-template`/`--write-corrections-template`
(template written by default). Single outputs are `<slug>.musicxml`,
`chart.json`, `score.json`, `detections.json` (layout + local skew angles +
detections + time-signature/expansion metadata + enriched event records +
corrections summary), `debug.png` (detections with class labels, staff lines,
systems and bar lines), `<slug>-corrections.json` editable template and
`<slug>-review.html`. Multi-page/multi-input
runs write those files per page under `<out>/<slug>-p<N>/` plus
`<out>/batch_summary.json`; failed pages are listed there and in stdout without
aborting successful pages (the CLI exits non-zero only if no page succeeds).

On the bundled Rosanna page the local-skew layout recovers all 6 systems /
17 printed bars (including the pickup bar and two multi-rest systems) and
yields 649 cleaned detections / 141 events (250 notehead boxes including 5
geometrically recovered `notehead_circle_x` open hats: 2 from repeat seeds and
3 from the seedless residual scan; 141 events after dead-band/spurious/
duplicate filtering). With
`--time-sig auto` OCR reads the printed `2/2` (confidence ~0.60; only the
opening system prints it). The first
bar is classified as a 1-beat triplet pickup (width ratio ~0.31 of median bar
width): its 3 onset columns now map to beats 0, 1/3, 2/3 with 1/3-beat tuplet
durations and MusicXML measure `0` (`implicit="yes"`), rather than sprawling
over the full bar. The six printed multi-measure-rest bars at printed indices
7, 10, 11, 12, 13, 14 each show a verified multi-rest glyph with digit `2`
(OCR confidence ~0.55–0.75); each expands into two full-bar-rest measures.
Result: 17 printed bars → 23 MusicXML measure elements = 1 implicit pickup
measure (number 0) + 22 numbered measures (numbers 1–22); event indices and
repeat barlines are remapped for both `Chart` and `Score` (e.g. printed bar 9
→ final measure 10, bar 16 → 22). Full-bar rests (`<rest measure="yes"/>`)
appear in all 12 rest measures (the 6 expanded pairs), 141 events are
preserved, tempo/markers unchanged, and MusicXML 4.0 validates with 23
measures. Untyped durations are eliminated: `note_type_distribution` is
`16th x2, eighth (tuplet) x126, quarter x5, quarter (tuplet) x8` (no
`unknown`; previously 31 untyped notes from 5/12, 2/3 and isolated 1/3 gaps),
all 141 notes/rests have `<type>` (only the 12 full-measure rests
intentionally omit it), and the duration distribution is `0.25 x2, 0.333333
x126, 0.666667 x8, 1 x5`. Partial-tuplet grouping raises reported tuplets to
39 groups / 134 tuplet events (including the three recovered seedless
open-hat onsets). Beam-triplet snapping fixes printed bar
16 (final measure 22) onsets from the affine-fit `0.25, 0.667, 1.083, 1.5,
1.917, 2.333, 2.833, 3.5` to `0, 1/3, 2/3, 1, 4/3, 5/3, 2, 3`, making the two
triplet groups and final quarter chords exact without changing any other bar.
Previously the same scan produced 17 measures, 26 triplet groups/98 events, 6
empty bars, pickup onsets at ~0.25/1.42/2.75 beats and 31 untyped durations.
The intro's x noteheads map mostly to closed hi-hat, middle normal noteheads
to snare and bottom-space normals to kick rather than to toms/crash. Running the
full 4-page sample with `--pages all` produces one output directory per page
plus `batch_summary.json`; pages 2–4 are different printed pages and scan
gracefully (their auto time-signature OCR is uncertain and safely falls back to
`4/4` with warnings).

Repeat classification and open-hat recovery on Rosanna: at the default
confidence threshold the detector emits 5 `repeat_barline` boxes; decoding
down to the 0.04 recovery seed threshold exposes 27 candidates, including the
two bar-16 boxes (confidences 0.345 and 0.047) whose stems/boxes enclose the
printed circle-x open hi-hat glyphs above the final snare chords. Pixel
verification reclassifies exactly those two boxes to `notehead_circle_x`,
emitting open-hat events (`hihat_open_bow`, MIDI 46) at final measure 22 beats
2.0 and 3.0 as chords with the snare hits (bar 16 goes from 9 to 11 events,
baseline total 137 -> 139; open hats 0 -> 2). The seedless residual scan also
finds three genuine printed open hats the detector emitted no notehead box for
at all: system 0 (final measure 1, beat 0), system 2 (final measure 5, beat
0), and system 3 (final measure 9, beat 1/12), each as a chord with kick;
two of them use the tight one-hole fallback. Two already-recovered bar-16
glyphs are suppressed as duplicates during the seedless pass, so the final
page has 5 open hats / 141 events after confidence dead-band stabilization
with bar 22 unchanged (2 open hats, 5 snare, 3 closed hats, 1 kick). No other
seedless component on Rosanna passes the ring/cross verifier; the 56
surviving `notehead_x` closed hats are all rejected by reclassification
(0 reclassified). Of the remaining 4 `repeat_barline`
boxes, printed bar 7 end classifies as backward with high confidence (dot
pair left of the thin/thick barline pair), bar 2 and the bar-16 stem/beam box
are intra-bar false positives ignored with warnings, and the final double
barline without repeat dots near printed bar 16's end falls back to the old
backward heuristic with a warning. Thus the bar-16 open-hat repeat warning is
removed while the unrelated false-positive warning remains. The boundary
geometry scan recovers the two forward signs at printed bars 5 and 8
(systems 3 and 4 starts; final measures 5 and 9), giving final markers
`bar 5 forward, bar 7 backward, bar 9 forward, bar 22 backward` (previously
three wrong backward markers at bars 2, 7, 22).

Accent handling on Rosanna: the default scan reports `0 matched / 1
detection`. Lowering `--accent-conf` exposes more raw accent candidates, but
the candidates that previously matched snare events are actually fragments of
X/open hi-hat noteheads overlapping stem/repeat boxes; conservative overlap
rejection still yields `0 matched` with no false accent marks. If future pages have real isolated accents above notes,
matching still works (covered by synthetic tests).

Beam/stem cleanup on Rosanna: `beam 372 -> 302` and `stem 93 -> 88`
(75 noisy non-note boxes removed by cleanup after the confidence dead-band
drops 5 borderline beams and 2 stems; cleaned detections total 649).
Noteheads are 250 boxes (245 model detections + 5 recovered circle-x open
hats: 2 repeat-seed and 3 seedless) before notehead filtering and the event
count is 141. The dead-band specifically drops the ambiguous `notehead_x`
hi-hat at 0.25202 confidence in printed bar 9 (bar 9 goes from 16 to 15
events, total 142 -> 141) and also ignores the just-below 0.2476 closed-hat
candidate in printed bar 21; per-bar event counts are 0:4, 1:14, 2:13, 3:12,
4:14, 5:16, 6:14, 9:15, 10:13, 21:15, 22:11 with all 12 rest measures
empty. A stable `detections.json` fingerprint on this page is 649 detections
with class counts accent 1, barline 1, beam 302, notehead_circle_x 5,
notehead_normal_filled 184, notehead_normal_open 5, notehead_x 56,
repeat_barline 4, stem 88, time_sig_digit 3.

Current limitations:

- Local skew is piecewise per band/cell with quadratic staff-line fits per
  system; strongly warped pages can still truncate a staff end or slightly
  misplace a perpendicular barline. Four-line staves are accepted when one
  printed/scanned line is faint/missing.
- Barline detection on curved pages uses per-column staff-normal coverage;
  multi-measure-rest symbols with full-height vertical strokes may produce
  extra boundaries (printed-bar counting is approximate), and barline/stem
  separation is heuristic. Multi-rest expansion is deliberately conservative:
  it requires an event-free printed bar, a count digit above the staff with
  confident OCR, and diagonal slash/dot geometry in the staff band. Uncertain
  digits or failed geometry are warned about and left as a single full-bar
  rest; use `--multi-rest-counts` to force counts for arbitrary printed bars.
  Printed bar indices in `--multi-rest-counts` are the pre-expansion layout
  indices reported in `rhythm_summary.printed_empty_bars` and
  `multi_rest_bars`.
- Digit OCR is a small deterministic template matcher over a committed baked
  bank (DejaVu/Liberation/URW feature arrays from open-source fonts) plus
  locally installed system fonts; it handles the Rosanna multi-rest digits and
  `2/2` reliably on Linux and with runtime fonts restricted (baked-only
  Mac-like simulation), and scores ~100% on rendered test digits/noise at
  24–48 px, but unusual display fonts, very small blurry digits or heavily
  touching stacked digits can still be reported as uncertain. Font discovery
  covers Linux/macOS/Windows curated paths and globs, and if the baked file is
  missing and no external font is usable it falls back to PIL's default font
  plus built-in bitmap digits — so OCR templates are always created and never
  hard-fail, though the weak bitmap fallback will mostly return uncertain
  results. Auto time-signature OCR works on the Rosanna first system and is
  restricted to it when plausible; the synthetic strip's rasterized sans
  digits are rejected as uncertain and safely fall back to `4/4` with a
  warning; pass `--time-sig NUM/DEN` when scanning synthetic/unknown-font
  strips. Per-glyph deskew is implemented but off by default because layout
  already deskews pages and projection-based per-glyph rotation can bias curved
  digits.
- Batch scanning treats every selected page independently: out-of-range pages
  are per-page errors (not clamped), non-Rosanna pages of the sample PDF may
  have different notation/time signatures and are handled with the normal
  confidence/fallback warnings (e.g. automatic time-signature uncertainty falls
  back to 4/4). Raster images are single-page inputs. Multi-page subdirectories
  use the `--name` slug (or input stem for several inputs) plus `-p<N>`;
  duplicate slugs across multiple inputs get a numeric suffix.
- The HTML review report is for human inspection, not a new data source: it
  embeds downscaled/optimized base64 images (so very large scans are slightly
  reduced in the browser), relies on a tiny inline script for view switching
  (all content is still present without it), and does not attempt browser
  rendering tests. Output links are relative to the report's directory.
- Rhythm reconstruction is approximate: durations still start from gaps to
  the next quantized onset in a single kit voice (chords for simultaneous
  hits), clamped to the bar; compound gaps are shortened to the longest
  grid-aligned standard value and the remaining gap is filled with typed
  rests (notes written as single standard values, not sustained percussion
  ties; tied decomposition is emitted automatically if a compound duration
  reaches the emitter directly). Printed engraving spacing is not perfectly
  linear when short triplets are mixed with longer notes; affine calibration
  handles most bars, beam-span triplet snapping handles consecutive beamed
  groups (Rosanna bar 16), and other unusual mixed layouts can still land on
  non-triplet offsets. Pickup detection estimates duration from width ratio
  and maps any onset count (evenly spaced figures divide the pickup evenly),
  but a narrow first bar that is actually a full short measure can still be
  mistaken for a pickup when its width falls under the ratio threshold.
  Triplet detection recognises runs of three onsets spaced 1/3 beat on the
  grid (default 12 grid units/beat) and isolated triplet-valued gaps; other
  tuplets, printed ties, flags and dots are not reconstructed from the page.
  Open hi-hat (circle-x) recovery is deterministic and conservative: it only
  rescues/reclassifies above-staff glyphs after ring/cross pixel verification
  (from a `repeat_barline` seed, a surviving `notehead_x` box, or a seedless
  staff-band component inside a printed bar away from barlines/repeat boxes),
  so open hats drawn below the top line, severely broken/occluded glyphs or
  ambiguous shapes can still be omitted or left rejected with the normal
  repeat warnings.  The one-hole fallback is tightly bounded for scan-blurred
  rings and is covered by synthetic negative tests for plain x, ring-only,
  text, barline and beam shapes.
  Repeat direction is classified geometrically when the
  printed dot pair/barline pair is clear; uncertain detections near a bar edge
  fall back to the heuristic with a warning, intra-bar false positives are
  ignored with a warning, and a plain final double barline with no repeat dots
  can therefore still be warned about as a heuristic backward (as on Rosanna
  printed bar 16). Explicit corrections use `repeat_markers` injection.
- Voice mapping is calibrated against standard drum-kit placement and the
  Rosanna reference; unusual chart-specific placement needs a `--voice-map`
  JSON override. Single-line percussion staves fall back to shape-only
  mapping.
- The detector can over-detect beams/accents/noteheads on real scans;
  beams/stems are ignored by chart assembly and now pass through the
  conservative cleanup pass above (duplicates/fragments/unanchored boxes
  removed) before appearing in `detections.json`/debug output. Default accents
  may miss faint printed accents; lowering `--accent-conf` (e.g. `0.08`)
  surfaces more accent boxes, but candidates overlapping other detections
  (e.g. notehead fragments/digits) are rejected so they cannot create false
  accent marks. On Rosanna the lowered threshold still yields zero matched
  accents (the two earlier matches were X/open hi-hat notehead fragments, not
  printed accents).
- Real-page tests assert all 6 Rosanna systems, rich score/rhythm fields and
  valid XML/counts but do not yet assert note-level transcription accuracy.

## L4 notebook (`colab_drum_omr_l4.ipynb`)

Plug-and-play 24 GB L4 variant of `colab_drum_omr.ipynb`. Uses the exact same
Drive layout (`BASE=/content/drive/MyDrive/drum_omr`, `DATA_DIR=BASE/dataset`,
`RUN_ROOT=BASE/runs`, `/content/drum_omr_synth.py`,
`/content/drum_omr_prepare.py`, `DATA_DIR/data.yaml`) and the exact 21-class
`CLASSES` order, with run name `drum_yolo11m_l4`. It adds/refreshes data in the
existing `BASE/dataset` non-destructively; old dataset files and old run
directories are never wiped (corrupt/empty pairs move to `BASE/dataset/_quarantine`).

Defaults: `yolo11m.pt`, `imgsz=1024`, `batch=16`, `epochs=80`, `patience=20`,
`workers=4`, `amp=True`, `cache=False`, `seed=42`; `FAST_RUN=True` is a quick
smoke toggle. OOM fallback: set `OOM_FALLBACK=True` (`imgsz=960`, `batch=8`).

Data sources:

- Synthetic strips: 6000 train / 800 val.
- DeepScoresV2 dense: 1400 train / 314 val (~all 1714 pages), failures skipped.
- RhythmForm CC BY 4.0 subset: 2000 PNG + paired SMT/MusicXML from EIDF S3
  (`BASE/rhythmform`), sample + contact sheet under `BASE/rhythmform_sample`.
- Public drum pages manifest (404/offline safe) -> `BASE/public_drum_pages/{raw,pages}`
  + contact sheet + `downloaded_manifest.json`, and manual corrections from
  `BASE/real_labels`.
- Teacher detector auto-discovered from `BASE/models/best.pt`/`best.onnx`,
  `BASE/runs/**/weights/best.pt|best.onnx`, or `TEACHER_PATH`. Teacher predictions
  (`conf=0.65`) become train-only pseudo-labels (`rf_*`, `pub_*`); they are not
  ground truth. Manual corrections merge as `real_*` (train, or val if path
  contains `val`).

Validation/export: per-class mAP + ONNX export (`imgsz=1024`, opset 17) next to
`best.pt` under `RUN_ROOT/NAME/weights/best.onnx`, plus resume-from-`last.pt`
and uploaded-page preview cells.

Dry-run validation (stdlib only, compiles every embedded Python cell/script):

```bash
python3 omr/check_l4_notebook.py                  # validates all notebooks
python3 omr/check_l4_notebook.py --notebook l4    # or t4 / large / a100
# pytest equivalent (when pytest is available in the repo env):
python3 -m pytest omr/tests/test_l4_notebook.py omr/tests/test_t4_notebook.py -q
```

## Large-model L4 notebook (`colab_drum_omr_large_l4.ipynb`)

New larger-model variant for improving on the current YOLO11s detector. YOLO11s
weights cannot be resized into YOLO11l, so this starts a **new larger model**
from COCO `yolo11l.pt` (~25.3M params; current 21-class YOLO11s is ~9.5M) while
auto-discovering the existing detector as **teacher** for pseudo-label
adaptation. Exact same Drive layout, helper paths, embedded 141-page public
manifest and 21-class order as the other notebooks; old data/runs preserved.

Defaults (L4 24 GB): `MODEL="yolo11l.pt"`, `imgsz=1024`, `batch=8`,
`epochs=100`, `patience=25`, `workers=4`, `amp=True`, `cache=False`,
`seed=42`, run name `drum_yolo11l_l4_full`; OOM fallback `imgsz=960`,
`batch=4` or switch to `yolo11m.pt` at batch 16. Expanded data defaults:
synthetic 8000/800, DeepScoresV2 1400/314, `RHYTHMFORM_CACHE_FULL=True`
downloads/caches up to 150,001 paired PNG+SMT+MusicXML pages to
`BASE/rhythmform` (fits your 5 TB Drive; can take hours first run), while
`RHYTHMFORM_PSEUDO_N=8000` caps teacher-pseudo-labelled pages used in this YOLO
run; the cached remainder can train a future end-to-end RhythmForm/SMT model.
`FAST_RUN=True` skips the full cache for a smoke test. Expect several hours
(roughly 8–15+ h) for full YOLO11l training; checkpoints every 5 epochs and
resume cell handle Colab disconnects.

Validation command checks all notebooks (L4, T4, large, A100):

```bash
python3 omr/check_l4_notebook.py
python3 omr/check_l4_notebook.py --notebook large
python3 -m pytest omr/tests/test_large_notebook.py -q
```

## Final A100 40 GB notebook (`colab_drum_omr_a100_final.ipynb`)

Directly importable final notebook for **A100 40 GB** and ~400 Colab credits.
A100 40 GB costs roughly ~5.4 compute units/hour (~74 GPU-hours at 400
credits) and finishes YOLO11l training faster than L4. If Colab assigns **L4
24 GB** instead of A100, **no edits are needed**: the settings cell auto-detects
the GPU, switches to L4-safe `BATCH=8`, `PSEUDO_BATCH=4`,
`OOM_FALLBACK_BATCH=4`, and prints `GPU_PROFILE = L4` (training takes roughly
5-10+ h on L4 vs 2-4 h on A100 40 GB). YOLO11s weights cannot be resized into YOLO11l, so
this starts a new larger **YOLO11l** model (~25.3M params vs ~9.5M) and
auto-discovers the current detector as **teacher** for RhythmForm/public-page
pseudo-labels. Same Drive layout, helper paths, embedded 141-entry manifest
(default `PUBLIC_MAX_ITEMS=100` public pages) and exact 21-class order as the
other notebooks; old files/runs are preserved.

Defaults:

```python
MODEL = "yolo11l.pt"
NAME = "drum_yolo11l_a100_final"
IMGSZ = 1024
BATCH = 16                      # auto-switches to 8 when GPU_PROFILE == "L4"
PSEUDO_BATCH = 8                # auto-switches to 4 when GPU_PROFILE == "L4"
EPOCHS = 100
PATIENCE = 25
WORKERS = 4
AMP = True
CACHE = False
SEED = 42
AUTO_RESUME = True
RHYTHMFORM_CACHE_FULL = False   # 8,000-page subset, not the 35 GB full cache
RHYTHMFORM_N = 8000
RHYTHMFORM_PSEUDO_N = 8000
N_SYNTH_TRAIN, N_SYNTH_VAL = 8000, 800
N_DS2_TRAIN, N_DS2_VAL = 1400, 314
OOM_FALLBACK_IMGSZ, OOM_FALLBACK_BATCH = 960, 8   # auto batch=4 on L4
UPLOAD_PREVIEW = False          # keeps Run all free of file-picker pop-ups
FAST_RUN = False                # True = quick 8-epoch smoke (small subset)
```

Minimal steps:

1. Upload `omr/colab_drum_omr_a100_final.ipynb` to Colab.
2. Choose **Runtime → Change runtime type → A100 GPU (40 GB)** if available,
   then **Runtime → Run all**. If Colab only gives you L4, still just Run all:
   the notebook auto-detects L4 and selects safe batch sizes automatically.
3. Authorize Google Drive when prompted (one-time). The notebook prints the GPU,
   verifies packages, mounts Drive, prints whether a teacher was found, prepares
   the data, trains YOLO11l, validates per-class mAP and exports ONNX.
4. One-time teacher prerequisite: if there is no previous run under
   `BASE/runs/**/weights/best.pt|best.onnx`, upload your current
   `omr/models/best.onnx` (or `best.pt`) to
   `/content/drive/MyDrive/drum_omr/models/best.onnx` on Drive before running.
   Without a teacher, training still runs on synthetic + DeepScoresV2 data and
   the notebook warns/skips RhythmForm and public-page pseudo-labels.
5. Outputs on Drive:
   - run/weights: `BASE/runs/drum_yolo11l_a100_final/weights/{best.pt,last.pt,best.onnx}`
   - validation: `BASE/runs/drum_yolo11l_a100_final_val/`
   - exported ONNX is `imgsz=1024` and keeps the exact 21-class order for
     `omr/scan_page.py`.
6. Optional: set `UPLOAD_PREVIEW = True` in the settings cell and run the last
   cell to try the new model on your own page/PDF.

Notes:

- **Automatic L4 fallback:** on an L4 24 GB runtime the settings cell reads the
  GPU name before building data/training and sets `BATCH=8`, `PSEUDO_BATCH=4`,
  `OOM_FALLBACK_BATCH=4`; `GPU_PROFILE=L4` is printed. Nothing else changes,
  and A100 runs keep `BATCH=16` / `PSEUDO_BATCH=8` / OOM batch `8`.
- **No A100 credit waste on full cache:** `RHYTHMFORM_CACHE_FULL = False`
  downloads/pseudo-labels an 8,000-page paired subset (~17k training images
  including synthetic + DeepScoresV2) instead of the 35.84 GB / 150k bucket.
  For a future end-to-end RhythmForm/SMT run, pre-cache on a **CPU runtime**:
  set `RHYTHMFORM_CACHE_FULL=True`, `PSEUDO_LABEL_ENABLED=False` and run the
  setup/settings, helper-write/helper-load and RhythmForm cells; then switch
  back to A100 with `RHYTHMFORM_CACHE_FULL=False`, `PSEUDO_LABEL_ENABLED=True`
  so this run reuses 8,000 cached pages. Cached files persist under
  `BASE/rhythmform` (5 TB Drive).
- **Auto-resume:** checkpoints save every 5 epochs (`save_period=5`). If
  training stops, the training cell auto-resumes from `weights/last.pt`
  (`AUTO_RESUME=True`) or use the separate Resume cell after re-running the
  setup + settings cells with the same `NAME`/`FAST_RUN`/`OOM_FALLBACK`. For a
  fresh retry after changing batch/imgsz, set `AUTO_RESUME=False` and use a new
  `NAME` (or remove old `last.pt`).
- **OOM fallback:** on CUDA OOM set `OOM_FALLBACK=True` (`imgsz=960`; auto
  batch `8` on A100 / `4` on L4) or switch `MODEL="yolo11m.pt"` / lower
  `BATCH`.

Validation:

```bash
python3 omr/check_l4_notebook.py                  # all four notebooks
python3 omr/check_l4_notebook.py --notebook a100
python3 -m pytest omr/tests/test_a100_notebook.py -q
```

## T4 notebook (`colab_drum_omr_t4.ipynb`)

T4 16 GB variant of the L4 notebook. Same exact Drive layout
(`BASE=/content/drive/MyDrive/drum_omr`, `DATA_DIR=BASE/dataset`,
`RUN_ROOT=BASE/runs`), same helper script paths, same embedded 141-page public
manifest, same 21-class order and same data sources; it preserves old dataset
files/run directories non-destructively.

Defaults: `yolo11s.pt`, `imgsz=1024`, `batch=8`, `epochs=80`, `patience=20`,
`workers=2`, `amp=True`, `cache=False`, `seed=42`, run name
`drum_yolo11s_t4`; `FAST_RUN=True` smoke toggle; T4 OOM fallback sets
`OOM_FALLBACK=True` (`imgsz=960`, `batch=4`). For YOLO11m on a T4 use
`BATCH=8`, `IMGSZ=960`; L4 24 GB remains optional for faster iteration or
YOLO11m at `batch=16`.

**Is L4/150k needed?** No for the current plan: the notebook prepares ~10.5k
images (6k synthetic + 1.4k DeepScores + 2k RhythmForm pseudo-labelled + 141
public pages), which fits T4 16 GB. Full RhythmForm audit: **700,303 objects /
35.84 GB** (33.38 GiB) total; `images/` **177,183 objects / 15.77 GB**
(14.69 GiB); 150,001 apparent score IDs across images/SMT/XML/PDF. It is too
large for typical free Drive and provides SMT sequence labels rather than
detection boxes. Use the full bucket only if later training an end-to-end
RhythmForm transformer or a much larger detector on an L4/local disk; adjust
`RHYTHMFORM_N` and storage accordingly. See
`omr/rhythmform_dataset_audit.md`.

Validation validates all notebooks (L4, T4, large, A100) by default:

```bash
python3 omr/check_l4_notebook.py                  # all four notebooks
python3 omr/check_l4_notebook.py --notebook t4    # or l4 / large / a100
python3 -m pytest omr/tests/test_l4_notebook.py omr/tests/test_t4_notebook.py -q
```

## Attribution / licences

- DeepScoresV2: CC BY 4.0 — Tuggener et al. (2021), original release
  <https://zenodo.org/records/4012193>; Hugging Face mirror
  `zzsi/deep-scores-v2-dense`.
- RhythmForm synthetic data v1.0.0: CC BY 4.0 — EIDF eidf262,
  <https://catalogue.eidf.ac.uk/dataset/eidf262-rhythmform_synthetic_data_v100>.
- Public drum pages: per-page licences/attribution recorded in the manifest and
  `BASE/public_drum_pages/downloaded_manifest.json`.
- Ultralytics YOLO11: AGPL-3.0.
- Synthetic data generated here is original.
