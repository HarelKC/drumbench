//! MIDI port discovery, raw message conversion and the live input listener.
//!
//! The parser translates [`RawMidiFrame`] values into semantic
//! [`MidiEvent`]s (hits, pedal changes and chokes). The live listener keeps
//! the real-time callback light: timestamping and conversion happen in the
//! backend callback thread, frames are pushed onto a bounded queue and
//! parsing happens on the consumer thread via [`MidiListener::poll`] /
//! [`MidiListener::drain`].

use crate::clock::monotonic_ns;
use drum_bench_core::models::{
    ChokeEvent, HitEvent, KitProfile, MidiEvent, PedalEvent, RawMidiFrame,
};
use midir::{Ignore, MidiInput, MidiInputConnection};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Pad groups that support Roland-style positional sensing (CC#16/CC#17).
///
/// The TD-25 parameter guide documents the position CC for the snare, ride and
/// AUX inputs only. Attaching it to hi-hats stamps them with whatever position
/// the last snare hit left in the cache, which is how a VH-11 ended up
/// reporting five "position zones".
pub const POSITIONAL_GROUPS: &[&str] = &["snare", "ride", "aux"];

/// Callback invoked by a backend for every raw MIDI message.
///
/// `bytes` is the raw MIDI message and `captured_ns` is the monotonic capture
/// time in nanoseconds. The listener applies its latency offset before
/// converting the bytes into a [`RawMidiFrame`].
pub type RawMidiCallback = Arc<dyn Fn(&[u8], i64) + Send + Sync>;

/// Abstraction over a MIDI input backend so listener logic can be tested with
/// a fake source and future GUI backends can be plugged in.
pub trait MidiInputBackend: Send {
    /// Return the names of the currently available input ports.
    fn list_ports(&self) -> Vec<String>;

    /// Open `port` and deliver raw messages to `callback` until closed.
    fn open(&mut self, port: &str, callback: RawMidiCallback) -> Result<(), String>;

    /// Close any open connection. Must be safe to call more than once.
    fn close(&mut self);
}

/// The real midir-backed input backend.
#[derive(Default)]
pub struct MidirInputBackend {
    connection: Option<MidiInputConnection<()>>,
}

impl MidirInputBackend {
    pub fn new() -> Self {
        Self::default()
    }
}

impl MidiInputBackend for MidirInputBackend {
    fn list_ports(&self) -> Vec<String> {
        list_input_ports()
    }

    fn open(&mut self, port: &str, callback: RawMidiCallback) -> Result<(), String> {
        self.close();
        let mut input = MidiInput::new("drum-bench-input")
            .map_err(|err| format!("failed to initialise MIDI input: {err}"))?;
        input.ignore(Ignore::None);
        let ports = input.ports();
        let selected = ports.iter().find_map(|candidate| {
            match input.port_name(candidate) {
                Ok(name) if name == port => Some(candidate.clone()),
                _ => None,
            }
        });
        let Some(selected) = selected else {
            return Err(format!(
                "failed to open MIDI input port '{port}': port not found"
            ));
        };
        let connection = input
            .connect(
                &selected,
                "drum-bench-input",
                move |_timestamp_us, message, _| {
                    callback(message, monotonic_ns());
                },
                (),
            )
            .map_err(|err| format!("failed to open MIDI input port '{port}': {err}"))?;
        self.connection = Some(connection);
        Ok(())
    }

    fn close(&mut self) {
        if let Some(connection) = self.connection.take() {
            let _ = connection.close();
        }
    }
}

/// Return available MIDI input port names, or an empty vector when the
/// backend is unavailable or fails to initialise.
pub fn list_input_ports() -> Vec<String> {
    let Ok(mut input) = MidiInput::new("drum-bench-probe") else {
        return Vec::new();
    };
    input.ignore(Ignore::None);
    let ports = input.ports();
    ports
        .iter()
        .filter_map(|port| input.port_name(port).ok())
        .collect()
}

/// Return available MIDI output port names, or an empty vector when the
/// backend is unavailable or fails to initialise.
pub fn list_output_ports() -> Vec<String> {
    let Ok(output) = midir::MidiOutput::new("drum-bench-probe") else {
        return Vec::new();
    };
    let ports = output.ports();
    ports
        .iter()
        .filter_map(|port| output.port_name(port).ok())
        .collect()
}

/// Pick the most likely MIDI port for `profile`.
///
/// - `preferred` is honored first: an exact match wins, then a
///   case-insensitive substring match. If it is not present at all an error is
///   returned listing the available ports.
/// - Otherwise each `profile.device_match` fingerprint is tried in order as a
///   case-insensitive substring.
/// - Falls back to the first available port, or `None` when `ports` is empty.
pub fn detect_port(
    ports: &[String],
    profile: &KitProfile,
    preferred: Option<&str>,
) -> Result<Option<String>, String> {
    if let Some(preferred) = preferred.filter(|value| !value.is_empty()) {
        if let Some(exact) = ports.iter().find(|port| port.as_str() == preferred) {
            return Ok(Some(exact.clone()));
        }
        let needle = preferred.trim().to_lowercase();
        if !needle.is_empty() {
            for port in ports {
                if port.to_lowercase().contains(&needle) {
                    return Ok(Some(port.clone()));
                }
            }
        }
        let available = if ports.is_empty() {
            "<none>".to_string()
        } else {
            ports.join(", ")
        };
        return Err(format!(
            "MIDI port '{preferred}' not found; available ports: {available}"
        ));
    }

    if ports.is_empty() {
        return Ok(None);
    }

    for device in &profile.device_match {
        let fingerprint = device.trim().to_lowercase();
        if fingerprint.is_empty() {
            continue;
        }
        for port in ports {
            if port.to_lowercase().contains(&fingerprint) {
                return Ok(Some(port.clone()));
            }
        }
    }

    Ok(ports.first().cloned())
}

/// Convert raw MIDI bytes into a [`RawMidiFrame`].
///
/// Only note on, note off, control change and polyphonic aftertouch messages
/// are consumed; other message types (program change, clock, sysex, ...)
/// return `None`.
pub fn raw_midi_to_frame(bytes: &[u8], timestamp_ns: i64) -> Option<RawMidiFrame> {
    if bytes.len() < 3 {
        return None;
    }
    let status = bytes[0];
    if status < 0x80 {
        return None;
    }
    let channel = i32::from(status & 0x0F);
    let data1 = i32::from(bytes[1] & 0x7F);
    let data2 = i32::from(bytes[2] & 0x7F);

    match status & 0xF0 {
        0x80 => Some(RawMidiFrame {
            timestamp_ns,
            msg_type: "note_off".to_string(),
            note: Some(data1),
            velocity: Some(data2),
            control: None,
            value: None,
            channel,
        }),
        0x90 => Some(RawMidiFrame {
            timestamp_ns,
            msg_type: "note_on".to_string(),
            note: Some(data1),
            velocity: Some(data2),
            control: None,
            value: None,
            channel,
        }),
        0xA0 => Some(RawMidiFrame {
            timestamp_ns,
            msg_type: "polytouch".to_string(),
            note: Some(data1),
            velocity: None,
            control: None,
            value: Some(data2),
            channel,
        }),
        0xB0 => Some(RawMidiFrame {
            timestamp_ns,
            msg_type: "control_change".to_string(),
            note: None,
            velocity: None,
            control: Some(data1),
            value: Some(data2),
            channel,
        }),
        _ => None,
    }
}

fn normalize_nonnegative(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn is_positional_group(group: &str) -> bool {
    POSITIONAL_GROUPS.iter().any(|candidate| *candidate == group)
}

/// Stateful translation of raw MIDI frames into semantic events.
///
/// The parser remembers the latest hi-hat (CC#4) and positional (CC#16)
/// controller values so note-on hits can be fused with the pedal state that
/// was active when the stick landed. Optional `debounce_ms` suppression drops
/// retriggers/crosstalk from the same channel + note within the debounce
/// window.
#[derive(Debug, Clone)]
pub struct MidiParser {
    profile: KitProfile,
    start_ns: i64,
    debounce_ms: f64,
    debounce_ns: i64,
    hihat_cc4: Option<i32>,
    position_cc: Option<i32>,
    last_hit_ns: HashMap<(i32, i32), i64>,
}

impl MidiParser {
    /// Create a parser anchored at the current monotonic clock time.
    pub fn new(profile: KitProfile) -> Self {
        Self::with_options(profile, None, 0.0)
    }

    /// Create a parser anchored at an explicit `start_ns`.
    pub fn with_start_ns(profile: KitProfile, start_ns: i64) -> Self {
        Self::with_options(profile, Some(start_ns), 0.0)
    }

    /// Create a parser with explicit start and debounce configuration.
    pub fn with_options(
        profile: KitProfile,
        start_ns: Option<i64>,
        debounce_ms: f64,
    ) -> Self {
        let debounce_ms = normalize_nonnegative(debounce_ms);
        Self {
            profile,
            start_ns: start_ns.unwrap_or_else(monotonic_ns),
            debounce_ms,
            debounce_ns: (debounce_ms * 1_000_000.0) as i64,
            hihat_cc4: None,
            position_cc: None,
            last_hit_ns: HashMap::new(),
        }
    }

    /// Return a copy of this parser with a different debounce window.
    pub fn with_debounce_ms(mut self, debounce_ms: f64) -> Self {
        self.set_debounce_ms(debounce_ms);
        self
    }

    /// Update the debounce window in milliseconds (negative values clamp to 0).
    pub fn set_debounce_ms(&mut self, debounce_ms: f64) {
        self.debounce_ms = normalize_nonnegative(debounce_ms);
        self.debounce_ns = (self.debounce_ms * 1_000_000.0) as i64;
    }

    pub fn profile(&self) -> &KitProfile {
        &self.profile
    }

    pub fn start_ns(&self) -> i64 {
        self.start_ns
    }

    pub fn debounce_ms(&self) -> f64 {
        self.debounce_ms
    }

    /// Latest normalized hi-hat controller value, if any.
    pub fn hihat_cc4(&self) -> Option<i32> {
        self.hihat_cc4
    }

    /// Latest normalized strike-position controller value, if any.
    pub fn position_cc(&self) -> Option<i32> {
        self.position_cc
    }

    /// Seconds elapsed since the parser's session start (never negative).
    pub fn session_time_s(&self, timestamp_ns: i64) -> f64 {
        let delta_ns = timestamp_ns.saturating_sub(self.start_ns);
        (delta_ns as f64 / 1_000_000_000.0).max(0.0)
    }

    /// Clear cached controller state and per-note debounce bookkeeping.
    pub fn reset(&mut self) {
        self.hihat_cc4 = None;
        self.position_cc = None;
        self.last_hit_ns.clear();
    }

    /// Clear parser state and re-anchor the session at `start_ns`.
    pub fn reset_at(&mut self, start_ns: i64) {
        self.start_ns = start_ns;
        self.reset();
    }

    fn debounced(&mut self, channel: i32, note: i32, timestamp_ns: i64) -> bool {
        if self.debounce_ns <= 0 {
            return false;
        }
        let key = (channel, note);
        if let Some(previous) = self.last_hit_ns.get(&key) {
            let delta = timestamp_ns - previous;
            if delta >= 0 && delta < self.debounce_ns {
                return true;
            }
        }
        self.last_hit_ns.insert(key, timestamp_ns);
        false
    }

    /// Translate one frame into a [`HitEvent`], [`PedalEvent`] or
    /// [`ChokeEvent`], or `None` when the frame is ignored.
    pub fn parse(&mut self, frame: &RawMidiFrame) -> Option<MidiEvent> {
        let timestamp_ns = frame.timestamp_ns;
        let session_time_s = self.session_time_s(timestamp_ns);

        match frame.msg_type.as_str() {
            "note_on" => {
                let velocity = frame.velocity.unwrap_or(0);
                if velocity <= 0 {
                    return None;
                }
                let note = frame.note?;
                if self.debounced(frame.channel, note, timestamp_ns) {
                    return None;
                }
                let spec = self.profile.lookup_note(note);
                if velocity < spec.accepts() {
                    // Below the pad's noise floor: crosstalk/bleed, not a stroke.
                    return None;
                }
                let hihat_cc4 = if spec.group == "hihat" {
                    self.hihat_cc4
                } else {
                    None
                };
                let position_cc = if is_positional_group(&spec.group) {
                    self.position_cc
                } else {
                    None
                };
                Some(MidiEvent::Hit(HitEvent {
                    timestamp_ns,
                    session_time_s,
                    note,
                    velocity,
                    pad: spec.pad,
                    group: spec.group,
                    zone: spec.zone,
                    hihat_cc4,
                    position_cc,
                }))
            }
            "note_off" => None,
            "control_change" => {
                let control = frame.control.unwrap_or(-1);
                let value = frame.value.unwrap_or(0);
                if control == self.profile.hihat_cc {
                    let normalized = self.profile.normalize_hihat_cc(value);
                    self.hihat_cc4 = Some(normalized);
                    return Some(MidiEvent::Pedal(PedalEvent {
                        timestamp_ns,
                        session_time_s,
                        control,
                        value: normalized,
                    }));
                }
                if self.profile.positional_cc == Some(control) {
                    let clamped = value.clamp(0, 127);
                    self.position_cc = Some(clamped);
                    // Emitted rather than swallowed: strike position only reaches
                    // a hit through this controller, so it must be timestamped to
                    // tell whether the module sends it before or after the note-on.
                    return Some(MidiEvent::Pedal(PedalEvent {
                        timestamp_ns,
                        session_time_s,
                        control,
                        value: clamped,
                    }));
                }
                None
            }
            "polytouch" => {
                if !self.profile.choke_aftertouch {
                    return None;
                }
                let pressure = frame.value.unwrap_or(0);
                if pressure <= 0 {
                    return None;
                }
                let note = frame.note?;
                let spec = self.profile.lookup_note(note);
                Some(MidiEvent::Choke(ChokeEvent {
                    timestamp_ns,
                    session_time_s,
                    note,
                    pad: spec.pad,
                    pressure,
                }))
            }
            _ => None,
        }
    }

    /// Alias for [`MidiParser::parse`].
    pub fn parse_frame(&mut self, frame: &RawMidiFrame) -> Option<MidiEvent> {
        self.parse(frame)
    }

    /// Alias for [`MidiParser::parse`].
    pub fn feed(&mut self, frame: &RawMidiFrame) -> Option<MidiEvent> {
        self.parse(frame)
    }
}

/// Live MIDI input listener with a real-time-safe producer/consumer split.
///
/// The backend callback timestamps and queues raw frames; parsing happens on
/// the thread calling [`MidiListener::poll`] / [`MidiListener::drain`].
pub struct MidiListener {
    profile: KitProfile,
    backend: Box<dyn MidiInputBackend>,
    requested_port: Option<String>,
    resolved_port: Option<String>,
    debounce_ms: f64,
    latency_offset_ms: f64,
    latency_offset_ns: Arc<AtomicI64>,
    queue_capacity: usize,
    sender: Option<SyncSender<RawMidiFrame>>,
    receiver: Option<Receiver<RawMidiFrame>>,
    parser: Option<MidiParser>,
    running: bool,
    dropped: Arc<AtomicUsize>,
}

impl MidiListener {
    /// Create a listener using the real midir input backend.
    pub fn new(profile: KitProfile) -> Self {
        Self::with_backend(profile, Box::new(MidirInputBackend::new()))
    }

    /// Create a listener with a custom input backend (useful for tests or
    /// virtual MIDI sources).
    pub fn with_backend(profile: KitProfile, backend: Box<dyn MidiInputBackend>) -> Self {
        Self {
            profile,
            backend,
            requested_port: None,
            resolved_port: None,
            debounce_ms: 0.0,
            latency_offset_ms: 0.0,
            latency_offset_ns: Arc::new(AtomicI64::new(0)),
            queue_capacity: 4096,
            sender: None,
            receiver: None,
            parser: None,
            running: false,
            dropped: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Request a specific port name (exact or case-insensitive substring).
    pub fn with_port(mut self, port: Option<impl Into<String>>) -> Self {
        self.requested_port = port.map(Into::into);
        self
    }

    /// Configure the debounce window in milliseconds.
    pub fn with_debounce_ms(mut self, debounce_ms: f64) -> Self {
        self.set_debounce_ms(debounce_ms);
        self
    }

    /// Configure the latency offset in milliseconds (subtracted from capture
    /// timestamps).
    pub fn with_latency_offset_ms(mut self, latency_offset_ms: f64) -> Self {
        self.set_latency_offset_ms(latency_offset_ms);
        self
    }

    /// Configure the maximum number of queued raw frames.
    pub fn with_queue_maxsize(mut self, queue_maxsize: usize) -> Self {
        self.queue_capacity = queue_maxsize.max(1);
        self
    }

    pub fn set_debounce_ms(&mut self, debounce_ms: f64) {
        self.debounce_ms = normalize_nonnegative(debounce_ms);
        if let Some(parser) = self.parser.as_mut() {
            parser.set_debounce_ms(self.debounce_ms);
        }
    }

    pub fn set_latency_offset_ms(&mut self, latency_offset_ms: f64) {
        let offset_ms = if latency_offset_ms.is_finite() {
            latency_offset_ms
        } else {
            0.0
        };
        self.latency_offset_ms = offset_ms;
        self.latency_offset_ns
            .store((offset_ms * 1_000_000.0) as i64, Ordering::Relaxed);
    }

    pub fn debounce_ms(&self) -> f64 {
        self.debounce_ms
    }

    pub fn latency_offset_ms(&self) -> f64 {
        self.latency_offset_ms
    }

    /// The resolved port name once started, else the requested name.
    pub fn port_name(&self) -> Option<&str> {
        self.resolved_port
            .as_deref()
            .or(self.requested_port.as_deref())
    }

    pub fn running(&self) -> bool {
        self.running
    }

    pub fn parser(&self) -> Option<&MidiParser> {
        self.parser.as_ref()
    }

    pub fn parser_mut(&mut self) -> Option<&mut MidiParser> {
        self.parser.as_mut()
    }

    /// Number of raw frames dropped because the queue was full.
    pub fn dropped_frames(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }

    /// Resolve and open the input port, then begin accepting callbacks.
    pub fn start(&mut self) -> Result<(), String> {
        if self.running {
            return Ok(());
        }
        let ports = self.backend.list_ports();
        let resolved = detect_port(&ports, &self.profile, self.requested_port.as_deref())?;
        let Some(resolved) = resolved else {
            return Err(
                "no MIDI input ports available; connect a drum module or use a mock source"
                    .to_string(),
            );
        };

        let (sender, receiver) = mpsc::sync_channel::<RawMidiFrame>(self.queue_capacity.max(1));
        self.dropped.store(0, Ordering::SeqCst);
        let offset_ns = Arc::clone(&self.latency_offset_ns);
        let dropped = Arc::clone(&self.dropped);
        let callback_sender = sender.clone();
        let callback: RawMidiCallback = Arc::new(move |bytes: &[u8], captured_ns: i64| {
            let adjusted_ns = captured_ns.saturating_sub(offset_ns.load(Ordering::Relaxed));
            let Some(frame) = raw_midi_to_frame(bytes, adjusted_ns) else {
                return;
            };
            match callback_sender.try_send(frame) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                    dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        });

        let parser = MidiParser::with_options(
            self.profile.clone(),
            Some(monotonic_ns()),
            self.debounce_ms,
        );
        self.parser = Some(parser);
        match self.backend.open(&resolved, callback) {
            Ok(()) => {
                self.sender = Some(sender);
                self.receiver = Some(receiver);
                self.resolved_port = Some(resolved);
                self.running = true;
                Ok(())
            }
            Err(err) => {
                self.parser = None;
                self.backend.close();
                Err(err)
            }
        }
    }

    /// Close the input port and stop accepting messages.
    pub fn stop(&mut self) {
        self.backend.close();
        self.sender = None;
        self.running = false;
    }

    /// Close the backend, stop accepting new frames, then drain every frame
    /// already queued in the receiver through the parser.
    ///
    /// Closing the backend and dropping the listener's sender before draining
    /// guarantees no producer can enqueue more frames once draining starts, so
    /// callers get the complete tail of captured events exactly once.
    pub fn stop_and_drain(&mut self) -> Vec<MidiEvent> {
        self.backend.close();
        self.sender = None;
        self.running = false;
        self.drain()
    }

    /// Return the next semantic event, waiting up to `timeout`.
    pub fn poll(&mut self, timeout: Duration) -> Option<MidiEvent> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .unwrap_or_else(Instant::now);
        loop {
            let now = Instant::now();
            let frame = if now >= deadline {
                self.receiver.as_mut()?.try_recv().ok()?
            } else {
                let remaining = deadline - now;
                self.receiver.as_mut()?.recv_timeout(remaining).ok()?
            };
            if let Some(parser) = self.parser.as_mut() {
                if let Some(event) = parser.parse(&frame) {
                    return Some(event);
                }
            }
        }
    }

    /// Return all currently queued events without blocking.
    pub fn drain(&mut self) -> Vec<MidiEvent> {
        let mut events = Vec::new();
        loop {
            let Some(receiver) = self.receiver.as_mut() else {
                return events;
            };
            let Ok(frame) = receiver.try_recv() else {
                return events;
            };
            if let Some(parser) = self.parser.as_mut() {
                if let Some(event) = parser.parse(&frame) {
                    events.push(event);
                }
            }
        }
    }
}

impl Drop for MidiListener {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use drum_bench_core::models::{PadSpec, DEFAULT_MIDI_CHANNEL};
    use drum_bench_core::profiles::load_builtin_profile;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    fn frame(
        timestamp_ns: i64,
        msg_type: &str,
        note: Option<i32>,
        velocity: Option<i32>,
        control: Option<i32>,
        value: Option<i32>,
        channel: i32,
    ) -> RawMidiFrame {
        RawMidiFrame {
            timestamp_ns,
            msg_type: msg_type.to_string(),
            note,
            velocity,
            control,
            value,
            channel,
        }
    }

    fn note_on(timestamp_ns: i64, note: i32, velocity: i32) -> RawMidiFrame {
        frame(
            timestamp_ns,
            "note_on",
            Some(note),
            Some(velocity),
            None,
            None,
            DEFAULT_MIDI_CHANNEL,
        )
    }

    fn cc(timestamp_ns: i64, control: i32, value: i32) -> RawMidiFrame {
        frame(
            timestamp_ns,
            "control_change",
            None,
            None,
            Some(control),
            Some(value),
            DEFAULT_MIDI_CHANNEL,
        )
    }

    fn polytouch(timestamp_ns: i64, note: i32, value: i32) -> RawMidiFrame {
        frame(
            timestamp_ns,
            "polytouch",
            Some(note),
            None,
            None,
            Some(value),
            DEFAULT_MIDI_CHANNEL,
        )
    }

    fn roland() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn alesis() -> KitProfile {
        load_builtin_profile("alesis_nitro").unwrap()
    }

    fn inverted_profile() -> KitProfile {
        let mut notes = BTreeMap::new();
        notes.insert(
            38,
            PadSpec {
                pad: "snare_head".into(),
                group: "snare".into(),
                zone: "head".into(),
                min_velocity: 0,
            },
        );
        notes.insert(
            42,
            PadSpec {
                pad: "hihat_closed".into(),
                group: "hihat".into(),
                zone: "closed".into(),
                min_velocity: 0,
            },
        );
        notes.insert(
            49,
            PadSpec {
                pad: "crash1_bow".into(),
                group: "crash1".into(),
                zone: "bow".into(),
                min_velocity: 0,
            },
        );
        KitProfile {
            name: "inverted_kit".into(),
            description: "test kit with inverted hi-hat".into(),
            device_match: vec!["Inverted".into()],
            hihat_cc: 4,
            hihat_invert: true,
            positional_cc: Some(16),
            choke_aftertouch: true,
            notes,
            hihat_cc_max: 127,
        }
    }

    #[test]
    fn raw_midi_to_frame_converts_supported_messages() {
        let note_on = raw_midi_to_frame(&[0x99, 38, 101], 123_456).unwrap();
        assert_eq!(note_on.timestamp_ns, 123_456);
        assert_eq!(note_on.msg_type, "note_on");
        assert_eq!(note_on.note, Some(38));
        assert_eq!(note_on.velocity, Some(101));
        assert_eq!(note_on.channel, 9);

        let note_off = raw_midi_to_frame(&[0x89, 42, 0], 10).unwrap();
        assert_eq!(note_off.msg_type, "note_off");
        assert_eq!(note_off.note, Some(42));
        assert_eq!(note_off.velocity, Some(0));

        let control = raw_midi_to_frame(&[0xB9, 4, 97], 11).unwrap();
        assert_eq!(control.msg_type, "control_change");
        assert_eq!(control.control, Some(4));
        assert_eq!(control.value, Some(97));
        assert_eq!(control.channel, 9);

        let touch = raw_midi_to_frame(&[0xA9, 49, 80], 5).unwrap();
        assert_eq!(touch.msg_type, "polytouch");
        assert_eq!(touch.note, Some(49));
        assert_eq!(touch.value, Some(80));
        assert_eq!(touch.channel, 9);

        let ch0 = raw_midi_to_frame(&[0x90, 36, 100], 0).unwrap();
        assert_eq!(ch0.channel, 0);
    }

    #[test]
    fn raw_midi_to_frame_ignores_other_and_malformed_messages() {
        assert!(raw_midi_to_frame(&[0xC9, 1], 0).is_none());
        assert!(raw_midi_to_frame(&[0xD9, 64], 0).is_none());
        assert!(raw_midi_to_frame(&[0xE9, 0, 64], 0).is_none());
        assert!(raw_midi_to_frame(&[0xF8], 0).is_none());
        assert!(raw_midi_to_frame(&[0xF0, 1, 2, 3, 0xF7], 0).is_none());
        assert!(raw_midi_to_frame(&[0x99, 38], 0).is_none());
        assert!(raw_midi_to_frame(&[], 0).is_none());
        assert!(raw_midi_to_frame(&[38, 100, 0], 0).is_none());
    }

    #[test]
    fn detect_port_prefers_exact_then_substring() {
        let profile = roland();
        let ports = vec!["Yamaha DTX-PRO".to_string(), "Roland TD-25".to_string()];
        assert_eq!(
            detect_port(&ports, &profile, Some("Yamaha DTX-PRO")).unwrap(),
            Some("Yamaha DTX-PRO".to_string())
        );
        assert_eq!(
            detect_port(&ports, &profile, Some("td-25")).unwrap(),
            Some("Roland TD-25".to_string())
        );
        let err = detect_port(&ports, &profile, Some("Nope")).unwrap_err();
        assert!(err.contains("not found"), "{err}");
        assert!(err.contains("available ports"), "{err}");
    }

    #[test]
    fn detect_port_matches_device_fingerprints_in_order() {
        let profile = roland();
        let ports = vec!["Yamaha DTX-PRO".to_string(), "Roland TD-25".to_string()];
        assert_eq!(
            detect_port(&ports, &profile, None).unwrap(),
            Some("Roland TD-25".to_string())
        );
        let only_yamaha = vec!["Yamaha DTX-PRO".to_string()];
        assert_eq!(
            detect_port(&only_yamaha, &profile, None).unwrap(),
            Some("Yamaha DTX-PRO".to_string())
        );
    }

    #[test]
    fn detect_port_falls_back_to_first_or_none() {
        let profile = roland();
        let ports = vec!["Unknown Device".to_string()];
        assert_eq!(
            detect_port(&ports, &profile, None).unwrap(),
            Some("Unknown Device".to_string())
        );
        assert_eq!(detect_port(&[], &profile, None).unwrap(), None);
        let err = detect_port(&[], &profile, Some("TD-25")).unwrap_err();
        assert!(err.contains("not found"), "{err}");
        assert!(err.contains("<none>"), "{err}");
        // Empty preferred behaves like no preference.
        let ports = vec!["Unknown Device".to_string()];
        assert_eq!(
            detect_port(&ports, &profile, Some("")).unwrap(),
            Some("Unknown Device".to_string())
        );
    }

    #[test]
    fn parser_note_on_becomes_hit() {
        let mut parser = MidiParser::with_start_ns(roland(), 1_000_000_000);
        let event = parser
            .parse(&note_on(1_100_000_000, 38, 99))
            .expect("hit event");
        match event {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.timestamp_ns, 1_100_000_000);
                assert!((hit.session_time_s - 0.1).abs() < 1e-12);
                assert_eq!((hit.note, hit.velocity), (38, 99));
                assert_eq!(
                    (hit.pad.as_str(), hit.group.as_str(), hit.zone.as_str()),
                    ("snare_head", "snare", "head")
                );
                assert_eq!(hit.hihat_cc4, None);
                assert_eq!(hit.position_cc, None);
            }
            other => panic!("expected hit, got {other:?}"),
        }
    }

    #[test]
    fn parser_ignores_velocity_zero_and_note_off() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        assert!(parser.parse(&note_on(0, 38, 0)).is_none());
        let off = frame(1, "note_off", Some(38), Some(64), None, None, 9);
        assert!(parser.parse(&off).is_none());
    }

    #[test]
    fn parser_debounce_suppresses_retriggers() {
        let mut parser = MidiParser::with_options(roland(), Some(0), 50.0);
        assert!(parser.parse(&note_on(0, 38, 100)).is_some());
        assert!(parser.parse(&note_on(10_000_000, 38, 90)).is_none());
        assert!(parser.parse(&note_on(20_000_000, 40, 90)).is_some());
        assert!(parser.parse(&note_on(60_000_000, 38, 90)).is_some());
    }

    #[test]
    fn parser_debounce_is_scoped_per_channel() {
        let mut parser = MidiParser::with_options(roland(), Some(0), 10.0);
        let first = parser.parse(&frame(
            1_000_000_000,
            "note_on",
            Some(38),
            Some(90),
            None,
            None,
            9,
        ));
        let second = parser.parse(&frame(
            1_000_000_000,
            "note_on",
            Some(38),
            Some(90),
            None,
            None,
            0,
        ));
        assert!(matches!(first, Some(MidiEvent::Hit(_))));
        assert!(matches!(second, Some(MidiEvent::Hit(_))));
    }

    #[test]
    fn parser_hihat_cc_normalization_and_pedal_event() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        let event = parser.parse(&cc(5_000_000, 4, 97)).unwrap();
        match event {
            MidiEvent::Pedal(pedal) => {
                assert_eq!(pedal.control, 4);
                assert_eq!(pedal.value, 97);
                assert!((pedal.session_time_s - 0.005).abs() < 1e-12);
            }
            other => panic!("expected pedal, got {other:?}"),
        }
        assert_eq!(parser.hihat_cc4(), Some(97));

        let clamped = parser.parse(&cc(6_000_000, 4, 200)).unwrap();
        match clamped {
            MidiEvent::Pedal(pedal) => assert_eq!(pedal.value, 127),
            other => panic!("expected pedal, got {other:?}"),
        }
        assert_eq!(parser.hihat_cc4(), Some(127));
    }

    #[test]
    fn parser_hihat_cc_inversion() {
        let mut parser = MidiParser::with_start_ns(inverted_profile(), 0);
        let event = parser.parse(&cc(0, 4, 30)).unwrap();
        match event {
            MidiEvent::Pedal(pedal) => assert_eq!(pedal.value, 97),
            other => panic!("expected pedal, got {other:?}"),
        }
        assert_eq!(parser.hihat_cc4(), Some(97));
    }

    #[test]
    fn parser_fuses_hihat_and_positional_cc_without_leaking() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        parser.parse(&cc(1_000, 4, 88));
        parser.parse(&cc(2_000, 16, 55));

        let kick = parser.parse(&note_on(3_000, 36, 100)).unwrap();
        let tom = parser.parse(&note_on(4_000, 48, 95)).unwrap();
        let snare = parser.parse(&note_on(5_000, 38, 105)).unwrap();
        let hihat = parser.parse(&note_on(6_000, 42, 80)).unwrap();

        match kick {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.hihat_cc4, None);
                assert_eq!(hit.position_cc, None);
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match tom {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.hihat_cc4, None);
                assert_eq!(hit.position_cc, None);
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match snare {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.hihat_cc4, None);
                assert_eq!(hit.position_cc, Some(55));
            }
            other => panic!("expected hit, got {other:?}"),
        }
        match hihat {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.group, "hihat");
                assert_eq!(hit.pad, "hihat_closed_bow");
                assert_eq!(hit.hihat_cc4, Some(88));
                assert_eq!(hit.position_cc, None);
            }
            other => panic!("expected hit, got {other:?}"),
        }
    }

    #[test]
    fn parser_fuses_positional_cc_into_ride_and_clamps() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        let event = parser.parse(&cc(0, 16, 77)).unwrap();
        match event {
            MidiEvent::Pedal(pedal) => {
                assert_eq!(pedal.control, 16);
                assert_eq!(pedal.value, 77);
            }
            other => panic!("expected pedal, got {other:?}"),
        }
        assert_eq!(parser.position_cc(), Some(77));
        let ride = parser.parse(&note_on(20_000_000, 51, 100)).unwrap();
        match ride {
            MidiEvent::Hit(hit) => assert_eq!(hit.position_cc, Some(77)),
            other => panic!("expected hit, got {other:?}"),
        }
        let clamped = parser.parse(&cc(21_000_000, 16, -20)).unwrap();
        match clamped {
            MidiEvent::Pedal(pedal) => assert_eq!(pedal.value, 0),
            other => panic!("expected pedal, got {other:?}"),
        }
        assert_eq!(parser.position_cc(), Some(0));
    }

    #[test]
    fn parser_ignores_unmapped_control_change() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        assert!(parser.parse(&cc(0, 7, 100)).is_none());
        assert_eq!(parser.hihat_cc4(), None);
        assert_eq!(parser.position_cc(), None);
    }

    #[test]
    fn parser_polytouch_choke_respects_profile() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        let event = parser.parse(&polytouch(4_000_000, 49, 80)).unwrap();
        match event {
            MidiEvent::Choke(choke) => {
                assert_eq!(choke.note, 49);
                assert_eq!(choke.pad, "crash1_bow");
                assert_eq!(choke.pressure, 80);
                assert!((choke.session_time_s - 0.004).abs() < 1e-12);
            }
            other => panic!("expected choke, got {other:?}"),
        }
        assert!(parser.parse(&polytouch(5_000_000, 49, 0)).is_none());

        let alesis = alesis();
        assert!(!alesis.choke_aftertouch);
        let mut parser = MidiParser::with_start_ns(alesis, 0);
        assert!(parser.parse(&polytouch(0, 49, 90)).is_none());
    }

    #[test]
    fn parser_unmapped_note_and_noise_floor() {
        let mut parser = MidiParser::with_start_ns(roland(), 0);
        let event = parser.parse(&note_on(0, 99, 80)).unwrap();
        match event {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.pad, "note_99");
                assert_eq!(hit.group, "unmapped");
                assert_eq!(hit.zone, "unknown");
            }
            other => panic!("expected hit, got {other:?}"),
        }

        let mut notes = BTreeMap::new();
        notes.insert(
            38,
            PadSpec {
                pad: "snare_head".into(),
                group: "snare".into(),
                zone: "head".into(),
                min_velocity: 30,
            },
        );
        let profile = KitProfile {
            name: "noise_floor".into(),
            description: String::new(),
            device_match: vec![],
            hihat_cc: 4,
            hihat_invert: false,
            positional_cc: None,
            choke_aftertouch: true,
            notes,
            hihat_cc_max: 127,
        };
        let mut parser = MidiParser::with_start_ns(profile, 0);
        assert!(parser.parse(&note_on(0, 38, 29)).is_none());
        assert!(parser.parse(&note_on(1, 38, 30)).is_some());
    }

    #[test]
    fn parser_clamps_negative_session_time_and_resets_state() {
        let mut parser = MidiParser::with_start_ns(roland(), 1_000_000_000);
        let event = parser
            .parse(&note_on(1_000_000_000 - 5_000_000_000, 38, 90))
            .unwrap();
        match event {
            MidiEvent::Hit(hit) => assert_eq!(hit.session_time_s, 0.0),
            other => panic!("expected hit, got {other:?}"),
        }

        let mut parser = MidiParser::with_options(roland(), Some(0), 1000.0);
        parser.parse(&cc(1_000_000_000, 4, 80));
        assert_eq!(parser.hihat_cc4(), Some(80));
        parser.parse(&cc(1_000_000_000, 16, 60));
        assert_eq!(parser.position_cc(), Some(60));
        assert!(parser.parse(&note_on(1_100_000_000, 38, 90)).is_some());
        parser.reset_at(1_150_000_000);
        assert_eq!(parser.hihat_cc4(), None);
        assert_eq!(parser.position_cc(), None);
        assert_eq!(parser.start_ns(), 1_150_000_000);
        assert!(parser.parse(&note_on(1_100_000_000, 38, 90)).is_some());

        parser.parse(&cc(1_200_000_000, 4, 40));
        parser.reset();
        assert_eq!(parser.hihat_cc4(), None);
        assert_eq!(parser.start_ns(), 1_150_000_000);
    }

    #[test]
    fn parser_aliases_and_fuzz_never_panic() {
        let mut parser = MidiParser::with_options(roland(), Some(1_000_000_000), 3.0);
        let mut state: u64 = 1234;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let msg_types = ["note_on", "note_off", "control_change", "polytouch"];
        for _ in 0..500 {
            let timestamp = 1_000_000_000 + i64::from(next() % 4_000_000_000);
            let msg_type = msg_types[(next() % 4) as usize];
            let channel = (next() % 16) as i32;
            let frame = if msg_type == "control_change" {
                RawMidiFrame {
                    timestamp_ns: timestamp,
                    msg_type: msg_type.to_string(),
                    note: None,
                    velocity: None,
                    control: Some((next() % 128) as i32),
                    value: Some((next() % 221) as i32 - 20),
                    channel,
                }
            } else if msg_type == "polytouch" {
                RawMidiFrame {
                    timestamp_ns: timestamp,
                    msg_type: msg_type.to_string(),
                    note: Some((next() % 128) as i32),
                    velocity: None,
                    control: None,
                    value: Some((next() % 221) as i32 - 20),
                    channel,
                }
            } else {
                RawMidiFrame {
                    timestamp_ns: timestamp,
                    msg_type: msg_type.to_string(),
                    note: Some((next() % 128) as i32),
                    velocity: Some((next() % 128) as i32),
                    control: None,
                    value: None,
                    channel,
                }
            };
            if let Some(event) = parser.parse_frame(&frame) {
                match event {
                    MidiEvent::Hit(hit) => {
                        assert!(hit.velocity >= 1);
                        assert!(!hit.pad.is_empty());
                        assert!(!hit.group.is_empty());
                    }
                    MidiEvent::Pedal(_) | MidiEvent::Choke(_) => {}
                }
            }
            let _ = parser.feed(&frame);
        }
    }

    #[derive(Default)]
    struct FakeState {
        ports: Vec<String>,
        callback: Option<RawMidiCallback>,
        opened: Option<String>,
        closed: bool,
        open_error: Option<String>,
    }

    #[derive(Clone, Default)]
    struct FakeBackend {
        state: Arc<Mutex<FakeState>>,
    }

    impl FakeBackend {
        fn new(ports: &[&str]) -> Self {
            let backend = Self::default();
            backend.state.lock().unwrap().ports =
                ports.iter().map(|name| (*name).to_string()).collect();
            backend
        }

        fn emit(&self, bytes: &[u8], captured_ns: i64) {
            let callback = self.state.lock().unwrap().callback.clone();
            if let Some(callback) = callback {
                callback(bytes, captured_ns);
            }
        }

        fn opened(&self) -> Option<String> {
            self.state.lock().unwrap().opened.clone()
        }

        fn closed(&self) -> bool {
            self.state.lock().unwrap().closed
        }
    }

    impl MidiInputBackend for FakeBackend {
        fn list_ports(&self) -> Vec<String> {
            self.state.lock().unwrap().ports.clone()
        }

        fn open(&mut self, port: &str, callback: RawMidiCallback) -> Result<(), String> {
            let mut state = self.state.lock().unwrap();
            if let Some(err) = state.open_error.clone() {
                return Err(err);
            }
            state.opened = Some(port.to_string());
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
    fn listener_lifecycle_pushes_and_parses() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        let mut listener =
            MidiListener::with_backend(roland(), Box::new(backend.clone()));
        listener.start().unwrap();
        assert!(listener.running());
        assert_eq!(listener.port_name(), Some("Roland TD-25"));
        assert_eq!(backend.opened().as_deref(), Some("Roland TD-25"));

        let now = monotonic_ns() + 1_000_000_000;
        backend.emit(&[0x99, 38, 100], now);
        backend.emit(&[0x89, 38, 0], now + 1);
        let event = listener.poll(Duration::from_millis(500)).expect("event");
        match event {
            MidiEvent::Hit(hit) => assert_eq!(hit.note, 38),
            other => panic!("expected hit, got {other:?}"),
        }

        listener.stop();
        assert!(!listener.running());
        assert!(backend.closed());
        // poll/drain after stop are safe and drain anything still queued.
        assert!(listener.poll(Duration::from_millis(1)).is_none());
        assert!(listener.drain().is_empty());
    }

    #[test]
    fn listener_debounce_and_latency_offset_are_applied() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        let mut listener = MidiListener::with_backend(roland(), Box::new(backend.clone()))
            .with_debounce_ms(50.0)
            .with_latency_offset_ms(10.0);
        listener.start().unwrap();
        let start_ns = listener.parser().unwrap().start_ns();
        let captured = start_ns + 1_000_000_000;
        backend.emit(&[0x99, 38, 100], captured);
        backend.emit(&[0x99, 38, 90], captured + 10_000_000);
        backend.emit(&[0x99, 38, 90], captured + 60_000_000);

        let first = listener.poll(Duration::from_millis(100)).unwrap();
        match first {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.timestamp_ns, captured - 10_000_000);
                assert!((hit.session_time_s - 0.99).abs() < 1e-6);
            }
            other => panic!("expected hit, got {other:?}"),
        }
        let second = listener.poll(Duration::from_millis(100)).unwrap();
        match second {
            MidiEvent::Hit(hit) => {
                assert_eq!(hit.timestamp_ns, captured + 60_000_000 - 10_000_000);
            }
            other => panic!("expected hit, got {other:?}"),
        }
        assert!(listener.poll(Duration::from_millis(10)).is_none());
    }

    #[test]
    fn listener_counts_dropped_frames_when_queue_is_full() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        let mut listener = MidiListener::with_backend(roland(), Box::new(backend.clone()))
            .with_queue_maxsize(1);
        listener.start().unwrap();
        let now = monotonic_ns();
        backend.emit(&[0x99, 38, 100], now);
        backend.emit(&[0x99, 40, 100], now + 1);
        backend.emit(&[0x99, 45, 100], now + 2);
        assert_eq!(listener.dropped_frames(), 2);
        let events = listener.drain();
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], MidiEvent::Hit(_)));
    }

    #[test]
    fn listener_start_errors_and_preferred_port() {
        let empty = FakeBackend::new(&[]);
        let mut listener = MidiListener::with_backend(roland(), Box::new(empty));
        let err = listener.start().unwrap_err();
        assert!(err.contains("no MIDI input ports available"), "{err}");
        assert!(!listener.running());

        let backend = FakeBackend::new(&["Yamaha DTX-PRO", "Roland TD-25"]);
        let mut listener = MidiListener::with_backend(roland(), Box::new(backend.clone()))
            .with_port(Some("td-25"));
        listener.start().unwrap();
        assert_eq!(listener.port_name(), Some("Roland TD-25"));
        listener.stop();

        let mut listener = MidiListener::with_backend(roland(), Box::new(backend))
            .with_port(Some("Missing Port"));
        let err = listener.start().unwrap_err();
        assert!(err.contains("not found"), "{err}");
        assert!(err.contains("available ports"), "{err}");
    }

    #[test]
    fn listener_propagates_backend_open_error_and_stays_stopped() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        backend.state.lock().unwrap().open_error = Some("backend exploded".to_string());
        let mut listener = MidiListener::with_backend(roland(), Box::new(backend.clone()));
        let err = listener.start().unwrap_err();
        assert_eq!(err, "backend exploded");
        assert!(!listener.running());
        assert!(listener.parser().is_none());
        assert!(backend.closed());
    }

    #[test]
    fn listener_ignores_unsupported_messages_and_restarts() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        let mut listener = MidiListener::with_backend(roland(), Box::new(backend.clone()));
        listener.start().unwrap();
        backend.emit(&[0xF8], monotonic_ns());
        backend.emit(&[0xC9, 1], monotonic_ns());
        let now = monotonic_ns() + 1_000_000_000;
        backend.emit(&[0x99, 36, 110], now);
        match listener.drain().as_slice() {
            [MidiEvent::Hit(hit)] => assert_eq!(hit.note, 36),
            other => panic!("unexpected events: {other:?}"),
        }
        listener.stop();
        listener.start().unwrap();
        assert!(listener.running());
        assert_eq!(listener.port_name(), Some("Roland TD-25"));
        assert!(listener.drain().is_empty());
    }

    #[test]
    fn listener_stop_and_drain_returns_queued_frames_after_close() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        let mut listener =
            MidiListener::with_backend(roland(), Box::new(backend.clone()));
        listener.start().unwrap();
        let start_ns = listener.parser().unwrap().start_ns();
        backend.emit(&[0x99, 38, 100], start_ns + 100_000_000);
        backend.emit(&[0xB9, 4, 80], start_ns + 150_000_000);
        backend.emit(&[0xA9, 49, 60], start_ns + 200_000_000);
        assert!(!backend.closed());

        let events = listener.stop_and_drain();
        assert!(backend.closed());
        assert!(!listener.running());
        assert_eq!(events.len(), 3);
        assert!(matches!(events[0], MidiEvent::Hit(_)));
        assert!(matches!(events[1], MidiEvent::Pedal(_)));
        assert!(matches!(events[2], MidiEvent::Choke(_)));
        assert!(listener.drain().is_empty());
    }

    #[test]
    fn listener_drop_closes_backend() {
        let backend = FakeBackend::new(&["Roland TD-25"]);
        {
            let mut listener =
                MidiListener::with_backend(roland(), Box::new(backend.clone()));
            listener.start().unwrap();
            assert!(!backend.closed());
        }
        assert!(backend.closed());
    }

    #[test]
    fn port_listing_helpers_are_safe_to_call() {
        let inputs = list_input_ports();
        let outputs = list_output_ports();
        // We cannot assume hardware in tests; the helpers must simply never panic.
        let _ = (inputs, outputs);
    }
}
