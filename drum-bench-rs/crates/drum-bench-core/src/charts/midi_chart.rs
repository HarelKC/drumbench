//! MIDI drum-chart import and export.
//!
//! `parse_midi_chart` keeps note-on events on MIDI channel 10 (zero-based
//! channel `9`), falling back to all channels with a warning when channel 10
//! contains no notes mapped by the kit profile. Leading whole bars before the
//! first mapped hit are trimmed, hits are quantized to a 1/48-beat grid, and
//! velocities map to accent (>= 100) / ghost (<= 40) flags while being
//! preserved on the event. Timing is computed in beats (`set_tempo` is only
//! captured as chart metadata, never used for beat math).
//!
//! `emit_midi_chart` writes a single-track type-0-friendly MIDI file on
//! channel 10 with note duration and velocity derived from each event.

use crate::charts::compile::infer_subdivisions;
use crate::charts::model::{beats_per_bar, derive_event_velocity, Chart, ChartEvent};
use crate::models::KitProfile;
use midly::num::{u15, u24, u28, u4, u7};
use midly::{
    Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DRUM_CHANNEL: u8 = 9; // zero-based channel 9 == MIDI channel 10
const QUANTUM: f64 = 1.0 / 48.0;

fn is_foot(group: &str, pad: &str) -> bool {
    group == "kick" || pad.to_lowercase().contains("pedal")
}

fn round_digits(value: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (value * scale).round_ties_even() / scale
}

fn expand_tilde(path: &Path) -> PathBuf {
    if let Ok(rest) = path.strip_prefix("~") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    path.to_path_buf()
}

fn quote_name(name: &str) -> String {
    format!("'{name}'")
}

fn resolve_name(
    explicit: Option<&str>,
    embedded: &str,
    default_name: Option<&str>,
    fallback: &str,
) -> String {
    let explicit = explicit.unwrap_or("").trim();
    if !explicit.is_empty() {
        return explicit.to_string();
    }
    let embedded = embedded.trim();
    if !embedded.is_empty() {
        return embedded.to_string();
    }
    let default = default_name.unwrap_or("").trim();
    if !default.is_empty() {
        return default.to_string();
    }
    fallback.to_string()
}

/// Parse a MIDI file at *path* into a drum chart and a list of non-fatal warnings.
pub fn parse_midi_chart(
    path: impl AsRef<Path>,
    profile: &KitProfile,
    name: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    parse_midi_chart_with_options(path, profile, name, None, None)
}

/// Full-featured MIDI path importer mirroring the Python keyword options.
pub fn parse_midi_chart_with_options(
    path: impl AsRef<Path>,
    profile: &KitProfile,
    name: Option<&str>,
    default_name: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    let raw_path = path.as_ref();
    let path_obj = expand_tilde(raw_path);
    if !path_obj.exists() {
        return Err(format!("MIDI file not found: {}", path_obj.display()));
    }
    let context = match source_path {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => path_obj.to_string_lossy().to_string(),
    };
    let data = std::fs::read(&path_obj).map_err(|error| {
        format!(
            "invalid MIDI file {}: {error}",
            path_obj.to_string_lossy()
        )
    })?;
    let effective_source = source_path
        .map(|value| value.to_string())
        .or_else(|| Some(path_obj.to_string_lossy().to_string()));

    parse_midi_data(
        &data,
        profile,
        name,
        default_name,
        &context,
        effective_source,
    )
}

/// Parse raw MIDI bytes into a drum chart and a list of non-fatal warnings.
pub fn parse_midi_bytes(
    bytes: &[u8],
    profile: &KitProfile,
    name: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    parse_midi_bytes_with_options(bytes, profile, name, None, None)
}

/// Full-featured MIDI bytes importer mirroring the Python keyword options.
pub fn parse_midi_bytes_with_options(
    bytes: &[u8],
    profile: &KitProfile,
    name: Option<&str>,
    default_name: Option<&str>,
    source_path: Option<&str>,
) -> Result<(Chart, Vec<String>), String> {
    let context = match source_path {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => "<bytes>".to_string(),
    };
    parse_midi_data(
        bytes,
        profile,
        name,
        default_name,
        &context,
        source_path.map(|value| value.to_string()),
    )
}

fn parse_midi_data(
    data: &[u8],
    profile: &KitProfile,
    name: Option<&str>,
    default_name: Option<&str>,
    context: &str,
    source_path: Option<String>,
) -> Result<(Chart, Vec<String>), String> {
    let midi = Smf::parse(data)
        .map_err(|error| format!("invalid MIDI file {context}: {error}"))?;

    let ticks_per_beat: i64 = match midi.header.timing {
        Timing::Metrical(ppq) => {
            let value = ppq.as_int() as i64;
            if value <= 0 {
                return Err(format!(
                    "invalid MIDI ticks_per_beat: {value} (must be > 0)"
                ));
            }
            value
        }
        Timing::Timecode(_, _) => {
            return Err(
                "invalid MIDI ticks_per_beat: timecode timing is not supported (must be > 0)"
                    .to_string(),
            )
        }
    };

    let mut all_hits: Vec<(i64, i32, i32, i32)> = Vec::new();
    let mut first_time_sig: Option<(i32, i32)> = None;
    let mut time_sig_changes: i32 = 0;
    let mut tempo_bpm: Option<f64> = None;
    let mut track_name = String::new();

    for track in &midi.tracks {
        let mut abs_tick: i64 = 0;
        for event in track {
            abs_tick += event.delta.as_int() as i64;
            match event.kind {
                TrackEventKind::Meta(MetaMessage::TimeSignature(
                    numerator,
                    denom_pow,
                    _clocks,
                    _thirty_seconds,
                )) => {
                    let numerator = numerator as i32;
                    let denominator = if denom_pow < 31 {
                        1_i32 << denom_pow
                    } else {
                        0
                    };
                    if numerator < 1 || denominator < 1 {
                        continue;
                    }
                    let signature = (numerator, denominator);
                    match first_time_sig {
                        None => first_time_sig = Some(signature),
                        Some(first) if first != signature => time_sig_changes += 1,
                        Some(_) => {}
                    }
                }
                TrackEventKind::Meta(MetaMessage::TrackName(bytes)) => {
                    let candidate = String::from_utf8_lossy(bytes).trim().to_string();
                    if track_name.is_empty() && !candidate.is_empty() {
                        track_name = candidate;
                    }
                }
                TrackEventKind::Meta(MetaMessage::Tempo(tempo)) => {
                    if tempo_bpm.is_none() {
                        let tempo_value = tempo.as_int();
                        if tempo_value > 0 {
                            let bpm = 60_000_000.0 / tempo_value as f64;
                            if bpm.is_finite() && bpm > 0.0 {
                                tempo_bpm = Some(round_digits(bpm, 3));
                            }
                        }
                    }
                }
                TrackEventKind::Midi {
                    channel, message, ..
                } => {
                    if let MidiMessage::NoteOn { key, vel } = message {
                        let velocity = vel.as_int() as i32;
                        if velocity > 0 {
                            all_hits.push((
                                abs_tick,
                                key.as_int() as i32,
                                velocity,
                                channel.as_int() as i32,
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let is_mapped = |hit: &(i64, i32, i32, i32)| -> bool {
        profile.lookup_note(hit.1).group != "unmapped"
    };

    let mut warnings: Vec<String> = Vec::new();
    let drum_hits: Vec<(i64, i32, i32, i32)> = all_hits
        .iter()
        .copied()
        .filter(|hit| hit.3 == DRUM_CHANNEL as i32)
        .collect();

    let selected: Vec<(i64, i32, i32, i32)>;
    let candidates: Vec<(i64, i32, i32, i32)>;

    if !drum_hits.is_empty() {
        let mapped_drum: Vec<_> = drum_hits.iter().copied().filter(is_mapped).collect();
        if !mapped_drum.is_empty() {
            selected = mapped_drum;
            candidates = drum_hits;
        } else {
            let mapped_all: Vec<_> = all_hits.iter().copied().filter(is_mapped).collect();
            if mapped_all.is_empty() {
                return Err(format!(
                    "no drum notes recognised in MIDI file {context} with profile {}",
                    quote_name(&profile.name)
                ));
            }
            warnings.push(
                "no mapped drum notes on MIDI channel 10; using mapped notes from other channels"
                    .to_string(),
            );
            selected = mapped_all;
            candidates = all_hits.clone();
        }
    } else {
        let mapped_all: Vec<_> = all_hits.iter().copied().filter(is_mapped).collect();
        if mapped_all.is_empty() {
            return Err(format!(
                "no drum notes recognised in MIDI file {context} with profile {}",
                quote_name(&profile.name)
            ));
        }
        warnings.push(
            "no notes on MIDI channel 10; using mapped notes from all channels".to_string(),
        );
        selected = mapped_all;
        candidates = all_hits.clone();
    }

    let mut unmapped: BTreeMap<i32, usize> = BTreeMap::new();
    for hit in &candidates {
        if profile.lookup_note(hit.1).group == "unmapped" {
            *unmapped.entry(hit.1).or_insert(0) += 1;
        }
    }
    if !unmapped.is_empty() {
        let total: usize = unmapped.values().sum();
        let breakdown = unmapped
            .iter()
            .map(|(note, count)| format!("{note} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!("skipped {total} unmapped note(s): {breakdown}"));
    }

    let (time_sig_num, time_sig_den) = first_time_sig.unwrap_or((4, 4));
    if time_sig_changes != 0 {
        warnings.push(format!(
            "time signature changes ignored (keeping {time_sig_num}/{time_sig_den})"
        ));
    }

    let bar_beats = beats_per_bar(time_sig_num, time_sig_den);

    let first_tick = selected
        .iter()
        .map(|hit| hit.0)
        .min()
        .ok_or_else(|| {
            format!(
                "no drum notes recognised in MIDI file {context} with profile {}",
                quote_name(&profile.name)
            )
        })?;
    let first_beat = first_tick as f64 / ticks_per_beat as f64;
    let origin_bars = ((first_beat + 1e-9) / bar_beats).floor() as i64;
    let origin_beats = origin_bars as f64 * bar_beats;

    let mut events: Vec<ChartEvent> = Vec::with_capacity(selected.len());
    for (tick, note, velocity, _channel) in &selected {
        let spec = profile.lookup_note(*note);
        let beat = *tick as f64 / ticks_per_beat as f64;
        let relative = beat - origin_beats;
        let mut quantized = (relative / QUANTUM).round_ties_even() * QUANTUM;
        if quantized < 0.0 {
            quantized = 0.0;
        }
        let mut bar = ((quantized + 1e-9) / bar_beats).floor() as i32;
        let mut offset = quantized - (bar as f64 * bar_beats);
        if offset >= bar_beats - 1e-9 {
            bar += 1;
            offset = 0.0;
        }
        if offset < 0.0 {
            offset = 0.0;
        }
        offset = round_digits(offset, 9);
        if offset >= bar_beats {
            bar += 1;
            offset = 0.0;
        }
        let clamped_velocity = (*velocity).clamp(1, 127);
        let sticking = if is_foot(&spec.group, &spec.pad) {
            "F"
        } else {
            "R"
        };
        events.push(ChartEvent {
            bar,
            beat_offset: offset,
            target_group: spec.group,
            target_pad: spec.pad,
            sticking: sticking.to_string(),
            accent: clamped_velocity >= 100,
            ghost: clamped_velocity <= 40,
            midi_note: *note,
            velocity: Some(clamped_velocity),
            duration_beats: 0.25,
        });
    }

    if events.is_empty() {
        return Err(format!(
            "no drum notes recognised in MIDI file {context} with profile {}",
            quote_name(&profile.name)
        ));
    }

    events.sort_by(|left, right| {
        left.bar
            .cmp(&right.bar)
            .then_with(|| {
                left.beat_offset
                    .partial_cmp(&right.beat_offset)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| left.midi_note.cmp(&right.midi_note))
            .then_with(|| left.target_group.cmp(&right.target_group))
    });
    let bars = events
        .iter()
        .map(|event| event.bar)
        .max()
        .unwrap_or(0)
        .max(0)
        + 1;
    let bars = bars.max(1);
    let offset_values: Vec<f64> = events.iter().map(|event| event.beat_offset).collect();
    let subdivisions = infer_subdivisions(&offset_values, 4, 48)?;

    let resolved_name = resolve_name(name, &track_name, default_name, "midi chart");

    let chart = Chart {
        name: resolved_name,
        description: String::new(),
        time_sig_num,
        time_sig_den,
        bars,
        subdivisions_per_beat: subdivisions,
        events,
        tempo_bpm,
        book: String::new(),
        page: None,
        source: "midi".to_string(),
        source_path,
        tags: Vec::new(),
        notes: String::new(),
        id: String::new(),
    };
    chart.validate()?;
    Ok((chart, warnings))
}

/// Serialize *chart* to a standard MIDI file on MIDI channel 10.
pub fn emit_midi_chart(chart: &Chart) -> Result<Vec<u8>, String> {
    emit_midi_chart_with_ticks_per_beat(chart, 480)
}

/// Serialize *chart* using an explicit ticks-per-beat resolution.
pub fn emit_midi_chart_with_ticks_per_beat(
    chart: &Chart,
    ticks_per_beat: i32,
) -> Result<Vec<u8>, String> {
    chart.validate()?;
    if ticks_per_beat <= 0 {
        return Err(format!(
            "ticks_per_beat must be a positive integer, got {ticks_per_beat}"
        ));
    }
    if ticks_per_beat > 32767 {
        return Err(format!(
            "ticks_per_beat must be <= 32767, got {ticks_per_beat}"
        ));
    }
    if chart.time_sig_num < 1 || chart.time_sig_num > 255 {
        return Err(format!(
            "cannot emit MIDI: time signature numerator must be between 1 and 255, got {}",
            chart.time_sig_num
        ));
    }
    if chart.time_sig_den < 1 || (chart.time_sig_den & (chart.time_sig_den - 1)) != 0 {
        return Err(format!(
            "cannot emit MIDI: time signature denominator must be a power of two, got {}",
            chart.time_sig_den
        ));
    }
    let denom_pow = chart.time_sig_den.trailing_zeros() as u8;

    let mut track: Vec<TrackEvent> = Vec::new();
    if !chart.name.is_empty() {
        track.push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::TrackName(chart.name.as_bytes())),
        });
    }
    if let Some(bpm) = chart.tempo_bpm {
        let tempo = (60_000_000.0 / bpm).round_ties_even();
        if !tempo.is_finite() || tempo < 0.0 || tempo > 16_777_215.0 {
            return Err(format!(
                "cannot emit MIDI: tempo {bpm} BPM cannot be represented in a MIDI tempo event"
            ));
        }
        track.push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(tempo as u32))),
        });
    }
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::TimeSignature(
            chart.time_sig_num as u8,
            denom_pow,
            24,
            8,
        )),
    });

    let bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den);
    struct Pending {
        tick: i64,
        priority: u8,
        note: i32,
        order: usize,
        message: MidiMessage,
    }
    let mut pending: Vec<Pending> = Vec::with_capacity(chart.events.len() * 2);
    for (order, event) in chart.events.iter().enumerate() {
        let abs_beat = event.bar as f64 * bar_beats + event.beat_offset;
        let tick_on = (abs_beat * ticks_per_beat as f64).round_ties_even() as i64;
        let duration_ticks = ((event.duration_beats * ticks_per_beat as f64).round_ties_even()
            as i64)
            .max(1);
        let tick_off = tick_on + duration_ticks;
        let velocity = derive_event_velocity(event).clamp(1, 127) as u8;
        let note = event.midi_note.clamp(0, 127) as u8;
        pending.push(Pending {
            tick: tick_on,
            priority: 1,
            note: note as i32,
            order,
            message: MidiMessage::NoteOn {
                key: u7::new(note),
                vel: u7::new(velocity),
            },
        });
        pending.push(Pending {
            tick: tick_off,
            priority: 0,
            note: note as i32,
            order,
            message: MidiMessage::NoteOff {
                key: u7::new(note),
                vel: u7::new(0),
            },
        });
    }
    pending.sort_by(|left, right| {
        left.tick
            .cmp(&right.tick)
            .then_with(|| left.priority.cmp(&right.priority))
            .then_with(|| left.note.cmp(&right.note))
            .then_with(|| left.order.cmp(&right.order))
    });

    let mut last_tick: i64 = 0;
    for item in pending {
        let delta_i64 = item.tick - last_tick;
        if delta_i64 < 0 || delta_i64 > 0x0FFF_FFFF {
            return Err(format!(
                "cannot emit MIDI: delta time {delta_i64} is outside the MIDI delta range"
            ));
        }
        track.push(TrackEvent {
            delta: u28::new(delta_i64 as u32),
            kind: TrackEventKind::Midi {
                channel: u4::new(DRUM_CHANNEL),
                message: item.message,
            },
        });
        last_tick = item.tick;
    }
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });

    let smf = Smf {
        header: Header::new(
            Format::SingleTrack,
            Timing::Metrical(u15::new(ticks_per_beat as u16)),
        ),
        tracks: vec![track],
    };
    let mut out = Vec::new();
    smf.write(&mut out)
        .map_err(|error| format!("failed to write MIDI file: {error:?}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::model::Chart;
    use crate::profiles::load_builtin_profile;
    use midly::{Smf, Timing, TrackEventKind};

    fn profile() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn base_chart() -> Chart {
        Chart {
            name: "Midi Out".to_string(),
            description: String::new(),
            time_sig_num: 3,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.0,
                    target_group: "snare".into(),
                    target_pad: "snare_head".into(),
                    sticking: "R".into(),
                    accent: true,
                    ghost: false,
                    midi_note: 38,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 0.0,
                    target_group: "kick".into(),
                    target_pad: "kick".into(),
                    sticking: "F".into(),
                    accent: false,
                    ghost: false,
                    midi_note: 36,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 1.0,
                    target_group: "hihat".into(),
                    target_pad: "hihat_closed_bow".into(),
                    sticking: "R".into(),
                    accent: false,
                    ghost: true,
                    midi_note: 42,
                    velocity: None,
                    duration_beats: 0.25,
                },
                ChartEvent {
                    bar: 1,
                    beat_offset: 2.0,
                    target_group: "ride".into(),
                    target_pad: "ride_bow".into(),
                    sticking: "R".into(),
                    accent: false,
                    ghost: false,
                    midi_note: 51,
                    velocity: Some(95),
                    duration_beats: 0.5,
                },
            ],
            tempo_bpm: Some(100.0),
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: Vec::new(),
            notes: String::new(),
            id: String::new(),
        }
    }

    fn make_smf(
        ticks_per_beat: u16,
        build: impl FnOnce(&mut Vec<TrackEvent<'static>>),
    ) -> Vec<u8> {
        let mut track: Vec<TrackEvent<'static>> = Vec::new();
        build(&mut track);
        track.push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });
        let smf = Smf {
            header: Header::new(
                Format::SingleTrack,
                Timing::Metrical(u15::new(ticks_per_beat)),
            ),
            tracks: vec![track],
        };
        let mut out = Vec::new();
        smf.write(&mut out).unwrap();
        out
    }

    fn note_event(delta: u32, note: u8, velocity: u8, channel: u8) -> TrackEvent<'static> {
        TrackEvent {
            delta: u28::new(delta),
            kind: TrackEventKind::Midi {
                channel: u4::new(channel),
                message: MidiMessage::NoteOn {
                    key: u7::new(note),
                    vel: u7::new(velocity),
                },
            },
        }
    }

    #[test]
    fn emit_then_parse_round_trip() {
        let chart = base_chart();
        let data = emit_midi_chart(&chart).unwrap();
        assert_eq!(&data[..4], b"MThd");
        let smf = Smf::parse(&data).unwrap();
        assert_eq!(smf.header.timing, Timing::Metrical(u15::new(480)));

        let parsed = parse_midi_bytes(&data, &profile(), None).unwrap();
        let restored = parsed.0;
        assert!(parsed.1.is_empty());
        assert_eq!(restored.name, "Midi Out");
        assert_eq!(restored.bars, 2);
        assert_eq!(restored.time_sig_num, 3);
        assert_eq!(restored.time_sig_den, 4);
        assert_eq!(restored.tempo_bpm, Some(100.0));
        assert_eq!(restored.events.len(), 4);
        let snare = restored
            .events
            .iter()
            .find(|e| e.midi_note == 38)
            .unwrap();
        assert_eq!(snare.bar, 0);
        assert_eq!(snare.beat_offset, 0.0);
        assert_eq!(snare.velocity, Some(112));
        assert!(snare.accent);
        assert_eq!(snare.sticking, "R");
        let hat = restored
            .events
            .iter()
            .find(|e| e.midi_note == 42)
            .unwrap();
        assert_eq!(hat.beat_offset, 1.0);
        assert!(hat.ghost);
        let ride = restored
            .events
            .iter()
            .find(|e| e.midi_note == 51)
            .unwrap();
        assert_eq!((ride.bar, ride.beat_offset), (1, 2.0));
        assert_eq!(ride.velocity, Some(95));
        let kick = restored
            .events
            .iter()
            .find(|e| e.midi_note == 36)
            .unwrap();
        assert_eq!(kick.sticking, "F");
    }

    #[test]
    fn emit_midi_meta_and_note_durations() {
        let chart = base_chart();
        let data = emit_midi_chart(&chart).unwrap();
        let smf = Smf::parse(&data).unwrap();
        let track = &smf.tracks[0];
        let mut names = Vec::new();
        let mut tempo = None;
        let mut time_sig = None;
        let mut tick = 0i64;
        let mut ride_on = None;
        let mut ride_off = None;
        for event in track {
            tick += event.delta.as_int() as i64;
            match event.kind {
                TrackEventKind::Meta(MetaMessage::TrackName(bytes)) => {
                    names.push(String::from_utf8_lossy(bytes).to_string());
                }
                TrackEventKind::Meta(MetaMessage::Tempo(value)) => tempo = Some(value.as_int()),
                TrackEventKind::Meta(MetaMessage::TimeSignature(n, d, _, _)) => {
                    time_sig = Some((n, d))
                }
                TrackEventKind::Midi {
                    channel, message, ..
                } => match message {
                    MidiMessage::NoteOn { key, vel } => {
                        assert_eq!(channel.as_int(), 9);
                        if key.as_int() == 51 && vel.as_int() > 0 {
                            ride_on = Some(tick);
                        }
                    }
                    MidiMessage::NoteOff { key, .. } => {
                        if key.as_int() == 51 {
                            ride_off = Some(tick);
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        assert_eq!(names, vec!["Midi Out".to_string()]);
        assert_eq!(tempo, Some(600_000));
        assert_eq!(time_sig, Some((3, 2)));
        assert_eq!(ride_on, Some(2400));
        assert_eq!(ride_off, Some(2640));
    }

    #[test]
    fn emit_midi_validation_errors() {
        let chart = base_chart();
        assert!(emit_midi_chart_with_ticks_per_beat(&chart, 0)
            .unwrap_err()
            .contains("ticks_per_beat"));
        assert!(emit_midi_chart_with_ticks_per_beat(&chart, -1)
            .unwrap_err()
            .contains("ticks_per_beat"));
        let mut bad = chart.clone();
        bad.time_sig_den = 3;
        assert!(emit_midi_chart(&bad)
            .unwrap_err()
            .contains("power of two"));
        let mut invalid = chart.clone();
        invalid.events[0].midi_note = 200;
        assert!(emit_midi_chart(&invalid).is_err());
    }

    #[test]
    fn parse_midi_channel10_trim_velocity_quantize_and_warnings() {
        let data = make_smf(480, |track| {
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TrackName(b"MIDI Groove")),
            });
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(600_000))),
            });
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, 24, 8)),
            });
            // Leading empty bar: first hit at beat 4.
            track.push(note_event(4 * 480, 38, 110, 9));
            track.push(note_event(0, 36, 80, 9));
            track.push(TrackEvent {
                delta: u28::new(240),
                kind: TrackEventKind::Midi {
                    channel: u4::new(9),
                    message: MidiMessage::NoteOff {
                        key: u7::new(38),
                        vel: u7::new(0),
                    },
                },
            });
            track.push(note_event(0, 38, 30, 9));
            track.push(TrackEvent {
                delta: u28::new(240),
                kind: TrackEventKind::Midi {
                    channel: u4::new(9),
                    message: MidiMessage::NoteOff {
                        key: u7::new(38),
                        vel: u7::new(0),
                    },
                },
            });
            // Unmapped channel 10 note and melodic channel 1 note.
            track.push(note_event(0, 35, 90, 9));
            track.push(note_event(0, 60, 90, 0));
            track.push(note_event(480, 51, 120, 9));
        });
        let (chart, warnings) = parse_midi_bytes(&data, &profile(), None).unwrap();
        assert_eq!(chart.name, "MIDI Groove");
        assert_eq!(chart.source, "midi");
        assert_eq!(chart.source_path, None);
        assert_eq!((chart.time_sig_num, chart.time_sig_den), (4, 4));
        assert_eq!(chart.tempo_bpm, Some(100.0));
        assert_eq!(chart.bars, 1);
        assert_eq!(chart.events.len(), 4);
        let summary: Vec<(f64, i32, &str)> = chart
            .events
            .iter()
            .map(|e| (e.beat_offset, e.midi_note, e.target_group.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (0.0, 36, "kick"),
                (0.0, 38, "snare"),
                (0.5, 38, "snare"),
                (2.0, 51, "ride")
            ]
        );
        let snare = &chart.events[1];
        assert_eq!(snare.velocity, Some(110));
        assert!(snare.accent);
        assert!(!snare.ghost);
        let ghost = &chart.events[2];
        assert_eq!(ghost.velocity, Some(30));
        assert!(ghost.ghost);
        assert_eq!(chart.events[0].sticking, "F");
        assert_eq!(snare.sticking, "R");
        assert!(chart.events.iter().all(|e| e.duration_beats == 0.25));
        assert!(warnings
            .iter()
            .any(|w| w.contains("35 x1") && w.contains("unmapped")));
        assert!(!chart.events.iter().any(|e| e.midi_note == 60));

        let (explicit, _) =
            parse_midi_bytes_with_options(&data, &profile(), Some("Explicit"), Some("ignored"), Some("/tmp/x.mid"))
                .unwrap();
        assert_eq!(explicit.name, "Explicit");
        assert_eq!(explicit.source_path.as_deref(), Some("/tmp/x.mid"));

        let defaulted_data = make_smf(480, |track| {
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, 24, 8)),
            });
            track.push(note_event(0, 38, 76, 9));
        });
        let (defaulted, _) = parse_midi_bytes_with_options(
            &defaulted_data,
            &profile(),
            None,
            Some("Stem Name"),
            None,
        )
        .unwrap();
        assert_eq!(defaulted.name, "Stem Name");
    }

    #[test]
    fn parse_midi_fallbacks_and_errors() {
        let other_channel = make_smf(480, |track| {
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TimeSignature(3, 2, 24, 8)),
            });
            track.push(note_event(0, 38, 100, 0));
            track.push(note_event(480, 38, 100, 0));
        });
        let (chart, warnings) = parse_midi_bytes(&other_channel, &profile(), None).unwrap();
        assert_eq!(chart.name, "midi chart");
        assert_eq!(chart.time_sig_num, 3);
        assert_eq!(chart.events.len(), 2);
        assert!(warnings.iter().any(|w| w.contains("channel 10")));

        // Channel 10 contains only unmapped notes; fall back to mapped other channels.
        let mixed = make_smf(480, |track| {
            track.push(note_event(0, 35, 100, 9));
            track.push(note_event(0, 38, 100, 0));
        });
        let (chart, warnings) = parse_midi_bytes(&mixed, &profile(), None).unwrap();
        assert_eq!(chart.events.len(), 1);
        assert!(warnings
            .iter()
            .any(|w| w.contains("no mapped drum notes on MIDI channel 10")));
        assert!(warnings.iter().any(|w| w.contains("35 x1")));

        let unmapped_only = make_smf(480, |track| {
            track.push(note_event(0, 35, 100, 9));
        });
        assert!(parse_midi_bytes(&unmapped_only, &profile(), None)
            .unwrap_err()
            .contains("no drum notes recognised"));
        assert!(parse_midi_bytes(b"not a midi file", &profile(), None)
            .unwrap_err()
            .contains("invalid MIDI file"));
    }

    #[test]
    fn parse_midi_chart_path_and_missing_file() {
        let data = make_smf(480, |track| {
            track.push(note_event(0, 38, 100, 9));
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("groove.mid");
        std::fs::write(&path, &data).unwrap();
        let (chart, _) = parse_midi_chart(&path, &profile(), None).unwrap();
        assert_eq!(chart.source_path.as_deref(), Some(path.to_str().unwrap()));
        assert_eq!(chart.events.len(), 1);

        let missing = dir.path().join("missing.mid");
        let error = parse_midi_chart(&missing, &profile(), None).unwrap_err();
        assert!(error.contains("MIDI file not found"));
        assert!(error.contains("missing.mid"));
    }

    #[test]
    fn parse_midi_time_signature_changes_and_bar_boundary() {
        let data = make_smf(480, |track| {
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, 24, 8)),
            });
            track.push(TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Meta(MetaMessage::TimeSignature(3, 2, 24, 8)),
            });
            track.push(note_event(0, 38, 90, 9));
            track.push(note_event(4 * 480 - 1, 38, 90, 9));
        });
        let (chart, warnings) = parse_midi_bytes(&data, &profile(), None).unwrap();
        assert!(warnings
            .iter()
            .any(|w| w.contains("time signature changes ignored")));
        let offsets: Vec<(i32, f64)> = chart
            .events
            .iter()
            .map(|e| (e.bar, e.beat_offset))
            .collect();
        assert_eq!(offsets, vec![(0, 0.0), (1, 0.0)]);
        assert_eq!(chart.bars, 2);
    }

    #[test]
    fn emit_midi_empty_chart_has_no_notes() {
        let mut chart = base_chart();
        chart.name = "Silent".to_string();
        chart.events.clear();
        chart.tempo_bpm = None;
        let data = emit_midi_chart(&chart).unwrap();
        assert!(parse_midi_bytes(&data, &profile(), None)
            .unwrap_err()
            .contains("no drum notes recognised"));
    }

    #[test]
    fn parse_midi_invalid_ticks_per_beat() {
        let data = make_smf(0, |track| {
            track.push(note_event(0, 38, 100, 9));
        });
        let error = parse_midi_bytes(&data, &profile(), None).unwrap_err();
        assert!(error.contains("invalid MIDI ticks_per_beat"));
    }
}
