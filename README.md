# drum-bench

Terminal-first drumming telemetry, adaptive practice suite, native Rust GUI rewrite, and drum-notation OMR training pipeline.

## Structure

- [`DrumsCLIFramework/`](./DrumsCLIFramework/) — Python CLI suite (`drum-bench`) for live USB-MIDI telemetry, drills, velocity/ghost-note/fatigue analysis, and SQLite practice history.
- [`drum-bench-rs/`](./drum-bench-rs/) — Native Rust rewrite & desktop GUI sharing the same core analysis, profile, and chart semantics.
- [`omr/`](./omr/) — YOLO11 drum-notation optical music recognition (OMR) training scaffold and notebooks.

## License

Code in this repository is licensed under the [MIT License](./LICENSE).

### Third-party dataset attribution

Thumbnail contact sheets in `omr/public_drum_pages/contact_sheets/` include:
- **117 Public Domain** historical drum/percussion manual pages (pre-1929 US publications / USMC)
- **24 CC BY 4.0** synthetic samples from the [RhythmForm Synthetic Dataset v1.0.0 (EIDF)](https://catalogue.eidf.ac.uk/dataset/eidf262-rhythmform_synthetic_data_v100)

Full per-item license evidence is listed in [`omr/public_drum_pages/manifest.json`](./omr/public_drum_pages/manifest.json) and [`omr/public_drum_pages/README.md`](./omr/public_drum_pages/README.md).
