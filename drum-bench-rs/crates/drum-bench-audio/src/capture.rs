//! Optional CPAL USB audio input capture and crash-safe streaming WAV writer.
//!
//! Electronic drum modules such as the Roland TD-25 expose a stereo USB Audio
//! interface alongside USB MIDI over the same cable, carrying the combined mix
//! of drums and onboard/AUX backing songs. This module captures that input
//! stream directly to a standard PCM-16 little-endian RIFF/WAVE file without
//! blocking or allocating on the realtime audio callback or buffering whole
//! sessions in RAM.
//!
//! Crash safety: [`WavStreamWriter::flush_header`] seeks back and rewrites the
//! RIFF and `data` chunk sizes periodically (every 5 s by default on the
//! background writer thread), so even an abrupt process kill leaves a valid,
//! playable `.wav` file up to the last flushed chunk.
//!
//! Headless safety: [`list_input_devices`] and [`AudioCapture::start`] never
//! panic when no audio hardware exists, and [`select_input_device`] never
//! silently falls back to a laptop microphone — it matches an explicit device
//! (strictly, without falling through when disconnected), the connected MIDI
//! port name, or known drum module fingerprints.

use crate::error::AudioError;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Default interval between periodic WAV header flushes for crash safety.
pub const DEFAULT_FLUSH_INTERVAL: Duration = Duration::from_secs(5);

/// Bounded chunk queue between the realtime audio callback and disk writer.
const CAPTURE_QUEUE_CAPACITY: usize = 256;

/// Size of the standard RIFF/WAVE PCM header in bytes.
const WAV_HEADER_BYTES: u64 = 44;

/// Maximum PCM payload bytes representable in a 32-bit RIFF chunk.
const MAX_WAV_DATA_BYTES: u64 = (u32::MAX as u64) - 36;

/// Default capacity of preallocated recycle buffers for the realtime callback.
const RECYCLE_BUFFER_CAPACITY: usize = 2048;

/// Generic device-name tokens that must never trigger MIDI-to-audio matching.
const GENERIC_AUDIO_TOKENS: &[&str] = &[
    "usb", "audio", "midi", "mic", "microphone", "input", "output", "line", "device", "built-in",
];

/// Case-insensitive substrings that identify drum module USB audio inputs.
pub const DRUM_AUDIO_FINGERPRINTS: &[&str] = &[
    "td-25",
    "td-27",
    "td-50",
    "td-17",
    "td-07",
    "td-1",
    "roland",
    "efnote",
    "atv",
    "dtx",
    "alesis",
    "strike",
    "nitro",
    "surge",
];

/// Current status of the audio capture subsystem.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioCaptureStatus {
    Idle,
    Recording { device: String, path: PathBuf },
    Error(String),
}

/// Instantaneous peak and RMS meter values in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CaptureMeter {
    pub peak: f32,
    pub rms: f32,
}

/// Metadata describing a finalized (or flushed) audio recording.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioRecordingInfo {
    pub path: PathBuf,
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_s: f64,
    pub bytes_written: u64,
    pub peak_level: f32,
    pub dropped_chunks: u64,
}

/// Enumerate available system audio input device names without panicking.
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for device in devices {
        if let Ok(name) = device.name() {
            if !name.trim().is_empty() && !names.iter().any(|existing| existing == &name) {
                names.push(name);
            }
        }
    }
    names
}

fn is_specific_token(token: &str) -> bool {
    let lower = token.trim().to_lowercase();
    lower.len() >= 4 && !GENERIC_AUDIO_TOKENS.iter().any(|g| *g == lower)
}

/// Deterministically choose an audio input device from `devices`.
///
/// Priority:
/// 1. When `preferred` is set and non-empty: exact then substring
///    case-insensitive match, returning `None` if disconnected (never silently
///    substitutes a different device).
/// 2. Specific match against `midi_port` (e.g. `"Roland TD-25"` matches
///    `"TD-25"`), ignoring generic tokens like `"USB"` or `"Mic"`.
/// 3. Known drum module fingerprints in [`DRUM_AUDIO_FINGERPRINTS`].
///
/// Returns `None` rather than silently capturing from a built-in laptop mic.
pub fn select_input_device(
    devices: &[String],
    preferred: Option<&str>,
    midi_port: Option<&str>,
) -> Option<String> {
    if devices.is_empty() {
        return None;
    }
    if let Some(pref) = preferred.map(str::trim).filter(|s| !s.is_empty()) {
        let pref_lower = pref.to_lowercase();
        if let Some(found) = devices.iter().find(|d| d.to_lowercase() == pref_lower) {
            return Some(found.clone());
        }
        return devices
            .iter()
            .find(|d| d.to_lowercase().contains(&pref_lower))
            .cloned();
    }
    if let Some(port) = midi_port.map(str::trim).filter(|s| !s.is_empty()) {
        let port_lower = port.to_lowercase();
        if let Some(found) = devices.iter().find(|d| d.to_lowercase() == port_lower) {
            return Some(found.clone());
        }
        if let Some(found) = devices.iter().find(|d| {
            let dl = d.to_lowercase();
            is_specific_token(&dl)
                && is_specific_token(&port_lower)
                && (port_lower.contains(&dl) || dl.contains(&port_lower))
        }) {
            return Some(found.clone());
        }
    }
    for fingerprint in DRUM_AUDIO_FINGERPRINTS {
        if let Some(found) = devices
            .iter()
            .find(|d| d.to_lowercase().contains(fingerprint))
        {
            return Some(found.clone());
        }
    }
    None
}

fn find_cpal_input_device(
    preferred: Option<&str>,
    midi_port: Option<&str>,
) -> Result<(cpal::Device, String), AudioError> {
    let host = cpal::default_host();
    let devices_iter = host
        .input_devices()
        .map_err(|err| AudioError::DeviceUnavailable(format!("Cannot list audio inputs: {err}")))?;
    let mut devices: Vec<(String, cpal::Device)> = Vec::new();
    for device in devices_iter {
        if let Ok(name) = device.name() {
            if !name.trim().is_empty() {
                devices.push((name, device));
            }
        }
    }
    let names: Vec<String> = devices.iter().map(|(n, _)| n.clone()).collect();
    let Some(chosen) = select_input_device(&names, preferred, midi_port) else {
        return Err(AudioError::DeviceUnavailable(match preferred {
            Some(pref) if !pref.trim().is_empty() => {
                format!("Audio input device '{pref}' is not connected.")
            }
            _ => "No drum USB audio input device found. Plug in your kit or pick an input in Settings."
                .to_string(),
        }));
    };
    let (name, device) = devices
        .into_iter()
        .find(|(name, _)| name == &chosen)
        .ok_or_else(|| {
            AudioError::DeviceUnavailable(format!("Audio input '{chosen}' disappeared."))
        })?;
    Ok((device, name))
}

/// Pure-Rust streaming PCM-16 little-endian RIFF/WAVE writer.
pub struct WavStreamWriter {
    writer: BufWriter<File>,
    path: PathBuf,
    device: String,
    sample_rate: u32,
    channels: u16,
    frames_written: u64,
    data_bytes_written: u64,
    peak_level: f32,
    finalized: bool,
    capped: bool,
}

impl WavStreamWriter {
    /// Create a new WAV file and write a valid placeholder header.
    pub fn create(
        path: impl AsRef<Path>,
        device: impl Into<String>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self, AudioError> {
        if sample_rate == 0 {
            return Err(AudioError::Capture("Sample rate must be greater than 0.".to_string()));
        }
        if channels == 0 {
            return Err(AudioError::Capture("Channel count must be greater than 0.".to_string()));
        }
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|err| {
                    AudioError::Io(format!(
                        "Could not create recordings directory {}: {err}",
                        parent.display()
                    ))
                })?;
            }
        }
        let file = File::create(&path).map_err(|err| {
            AudioError::Io(format!(
                "Could not create audio recording {}: {err}",
                path.display()
            ))
        })?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let header = encode_wav_header(sample_rate, channels, 0);
        writer
            .write_all(&header)
            .map_err(|err| AudioError::Io(format!("Could not write WAV header: {err}")))?;
        writer
            .flush()
            .map_err(|err| AudioError::Io(format!("Could not flush WAV header: {err}")))?;

        Ok(Self {
            writer,
            path,
            device: device.into(),
            sample_rate,
            channels,
            frames_written: 0,
            data_bytes_written: 0,
            peak_level: 0.0,
            finalized: false,
            capped: false,
        })
    }

    /// Encode and append interleaved `f32` samples as PCM-16 little-endian.
    ///
    /// Samples outside `[-1.0, 1.0]` are clamped; `NaN`/infinite values are
    /// replaced with `0.0`. Partial trailing samples that do not fill a whole
    /// multi-channel frame are truncated.
    pub fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<CaptureMeter, AudioError> {
        let ch = self.channels as usize;
        let usable = (samples.len() / ch) * ch;
        if usable == 0 || self.capped {
            return Ok(CaptureMeter::default());
        }
        let remaining_bytes = MAX_WAV_DATA_BYTES.saturating_sub(self.data_bytes_written);
        let frame_bytes = (ch * 2) as u64;
        let max_frames = remaining_bytes / frame_bytes;
        if max_frames == 0 {
            self.capped = true;
            return Ok(CaptureMeter::default());
        }
        let frames_in = (usable / ch) as u64;
        let frames_to_write = frames_in.min(max_frames);
        if frames_to_write < frames_in {
            self.capped = true;
        }
        let sample_count = (frames_to_write as usize) * ch;

        let mut bytes = Vec::with_capacity(sample_count * 2);
        let mut chunk_peak = 0.0f32;
        let mut sum_sq = 0.0f64;

        for &raw in &samples[..sample_count] {
            let s = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let abs = s.abs();
            if abs > chunk_peak {
                chunk_peak = abs;
            }
            sum_sq += (s as f64) * (s as f64);
            let pcm = (s * i16::MAX as f32).round() as i16;
            bytes.extend_from_slice(&pcm.to_le_bytes());
        }

        self.writer
            .write_all(&bytes)
            .map_err(|err| AudioError::Io(format!("Could not write audio samples: {err}")))?;
        self.frames_written = self.frames_written.saturating_add(frames_to_write);
        self.data_bytes_written = self
            .data_bytes_written
            .saturating_add(bytes.len() as u64);
        if chunk_peak > self.peak_level {
            self.peak_level = chunk_peak;
        }
        let rms = if sample_count > 0 {
            (sum_sq / sample_count as f64).sqrt() as f32
        } else {
            0.0
        };
        Ok(CaptureMeter {
            peak: chunk_peak,
            rms,
        })
    }

    /// Rewrite the RIFF and `data` chunk sizes and flush to disk so the file
    /// stays valid and playable even if the process terminates abruptly.
    pub fn flush_header(&mut self) -> Result<(), AudioError> {
        let data_bytes = self.data_bytes_written.min(MAX_WAV_DATA_BYTES) as u32;
        let header = encode_wav_header(self.sample_rate, self.channels, data_bytes);
        let end_pos = WAV_HEADER_BYTES + self.data_bytes_written;
        self.writer
            .flush()
            .map_err(|err| AudioError::Io(format!("Could not flush WAV data: {err}")))?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(|err| AudioError::Io(format!("Could not seek WAV header: {err}")))?;
        self.writer
            .write_all(&header)
            .map_err(|err| AudioError::Io(format!("Could not update WAV header: {err}")))?;
        self.writer
            .seek(SeekFrom::Start(end_pos))
            .map_err(|err| AudioError::Io(format!("Could not restore WAV write position: {err}")))?;
        self.writer
            .flush()
            .map_err(|err| AudioError::Io(format!("Could not flush updated WAV header: {err}")))?;
        Ok(())
    }

    /// Flush final chunk sizes and return recording metadata.
    pub fn finalize(mut self) -> Result<AudioRecordingInfo, AudioError> {
        self.flush_header()?;
        self.finalized = true;
        let duration_s = self.duration_s();
        let bytes_written = WAV_HEADER_BYTES + self.data_bytes_written;
        Ok(AudioRecordingInfo {
            path: self.path.clone(),
            device: self.device.clone(),
            sample_rate: self.sample_rate,
            channels: self.channels,
            frames: self.frames_written,
            duration_s,
            bytes_written,
            peak_level: self.peak_level,
            dropped_chunks: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    pub fn bytes_written(&self) -> u64 {
        WAV_HEADER_BYTES + self.data_bytes_written
    }

    pub fn duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames_written as f64 / self.sample_rate as f64
        }
    }

    pub fn peak_level(&self) -> f32 {
        self.peak_level
    }
}

impl Drop for WavStreamWriter {
    fn drop(&mut self) {
        if !self.finalized {
            let _ = self.flush_header();
        }
    }
}

fn encode_wav_header(sample_rate: u32, channels: u16, data_bytes: u32) -> [u8; 44] {
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let riff_size: u32 = 36u32.saturating_add(data_bytes);

    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    header[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format tag
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    header
}

/// Shared lock-free telemetry updated by the audio callback and writer thread.
pub struct CaptureShared {
    frames_written: AtomicU64,
    dropped_chunks: AtomicU64,
    peak_bits: AtomicU32,
    rms_bits: AtomicU32,
    active: AtomicBool,
    stop_requested: AtomicBool,
    error: Mutex<Option<String>>,
    sample_rate: u32,
}

impl CaptureShared {
    fn new(sample_rate: u32) -> Self {
        Self {
            frames_written: AtomicU64::new(0),
            dropped_chunks: AtomicU64::new(0),
            peak_bits: AtomicU32::new(0.0f32.to_bits()),
            rms_bits: AtomicU32::new(0.0f32.to_bits()),
            active: AtomicBool::new(true),
            stop_requested: AtomicBool::new(false),
            error: Mutex::new(None),
            sample_rate,
        }
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written.load(Ordering::Relaxed)
    }

    pub fn duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames_written() as f64 / self.sample_rate as f64
        }
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.dropped_chunks.load(Ordering::Relaxed)
    }

    pub fn meter(&self) -> CaptureMeter {
        CaptureMeter {
            peak: f32::from_bits(self.peak_bits.load(Ordering::Relaxed)),
            rms: f32::from_bits(self.rms_bits.load(Ordering::Relaxed)),
        }
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    fn set_error(&self, message: String) {
        if let Ok(mut guard) = self.error.lock() {
            if guard.is_none() {
                *guard = Some(message);
            }
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }
}

/// Handle to a background disk writer thread draining PCM chunks into a WAV file.
pub struct CaptureWriterHandle {
    shared: Arc<CaptureShared>,
    join: Option<JoinHandle<Result<AudioRecordingInfo, AudioError>>>,
    device: String,
    path: PathBuf,
}

impl CaptureWriterHandle {
    /// Start a streaming WAV writer on a dedicated background thread.
    ///
    /// Returns the handle (for stopping/joining) plus a bounded sender and
    /// shared telemetry handle suitable for realtime callbacks or tests.
    /// Dropping `tx` drains remaining chunks and exits cleanly; [`Self::finish`]
    /// also sets a shutdown flag so it can never hang even if a sender clone
    /// is still held elsewhere.
    pub fn start(
        path: impl AsRef<Path>,
        device: impl Into<String>,
        sample_rate: u32,
        channels: u16,
        flush_interval: Duration,
    ) -> Result<(Self, SyncSender<Vec<f32>>, Arc<CaptureShared>), AudioError> {
        let (handle, tx, _recycle_rx, shared) =
            Self::start_with_pool(path, device, sample_rate, channels, flush_interval, false)?;
        Ok((handle, tx, shared))
    }

    fn start_with_pool(
        path: impl AsRef<Path>,
        device: impl Into<String>,
        sample_rate: u32,
        channels: u16,
        flush_interval: Duration,
        preallocate_pool: bool,
    ) -> Result<
        (
            Self,
            SyncSender<Vec<f32>>,
            Option<mpsc::Receiver<Vec<f32>>>,
            Arc<CaptureShared>,
        ),
        AudioError,
    > {
        let device_name = device.into();
        let path_buf = path.as_ref().to_path_buf();
        let mut writer =
            WavStreamWriter::create(&path_buf, device_name.clone(), sample_rate, channels)?;
        let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(CAPTURE_QUEUE_CAPACITY);
        let (recycle_tx, recycle_rx) = if preallocate_pool {
            let (rtx, rrx) = mpsc::sync_channel::<Vec<f32>>(CAPTURE_QUEUE_CAPACITY);
            for _ in 0..CAPTURE_QUEUE_CAPACITY {
                let _ = rtx.try_send(Vec::with_capacity(RECYCLE_BUFFER_CAPACITY));
            }
            (Some(rtx), Some(rrx))
        } else {
            (None, None)
        };
        let shared = Arc::new(CaptureShared::new(sample_rate));
        let worker_shared = Arc::clone(&shared);
        let effective_flush = if flush_interval.is_zero() {
            DEFAULT_FLUSH_INTERVAL
        } else {
            flush_interval
        };

        let spawn_result = thread::Builder::new()
            .name("drum-bench-audio-capture".to_string())
            .spawn(move || {
                let mut last_flush = Instant::now();
                let mut dirty_since_flush = false;
                let mut write_err: Option<AudioError> = None;

                fn handle_chunk(
                    mut chunk: Vec<f32>,
                    writer: &mut WavStreamWriter,
                    shared: &CaptureShared,
                    recycle_tx: Option<&SyncSender<Vec<f32>>>,
                    dirty_since_flush: &mut bool,
                    write_err: &mut Option<AudioError>,
                ) {
                    if !chunk.is_empty() && write_err.is_none() {
                        match writer.write_interleaved_f32(&chunk) {
                            Ok(meter) => {
                                shared
                                    .frames_written
                                    .store(writer.frames_written(), Ordering::Relaxed);
                                shared
                                    .peak_bits
                                    .store(meter.peak.to_bits(), Ordering::Relaxed);
                                shared
                                    .rms_bits
                                    .store(meter.rms.to_bits(), Ordering::Relaxed);
                                *dirty_since_flush = true;
                            }
                            Err(err) => {
                                shared.set_error(err.to_string());
                                *write_err = Some(err);
                            }
                        }
                    }
                    if let Some(rtx) = recycle_tx {
                        chunk.clear();
                        let _ = rtx.try_send(chunk);
                    }
                }

                loop {
                    match rx.recv_timeout(Duration::from_millis(250)) {
                        Ok(chunk) => {
                            handle_chunk(
                                chunk,
                                &mut writer,
                                &worker_shared,
                                recycle_tx.as_ref(),
                                &mut dirty_since_flush,
                                &mut write_err,
                            );
                            if dirty_since_flush && last_flush.elapsed() >= effective_flush {
                                if let Err(err) = writer.flush_header() {
                                    worker_shared.set_error(err.to_string());
                                    write_err.get_or_insert(err);
                                }
                                last_flush = Instant::now();
                                dirty_since_flush = false;
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            if dirty_since_flush && last_flush.elapsed() >= effective_flush {
                                if let Err(err) = writer.flush_header() {
                                    worker_shared.set_error(err.to_string());
                                    write_err.get_or_insert(err);
                                }
                                last_flush = Instant::now();
                                dirty_since_flush = false;
                            }
                            if worker_shared.stop_requested.load(Ordering::Acquire) {
                                while let Ok(chunk) = rx.try_recv() {
                                    handle_chunk(
                                        chunk,
                                        &mut writer,
                                        &worker_shared,
                                        recycle_tx.as_ref(),
                                        &mut dirty_since_flush,
                                        &mut write_err,
                                    );
                                }
                                break;
                            }
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }

                worker_shared.active.store(false, Ordering::Relaxed);
                let finalize_result = writer.finalize();
                if let Some(err) = write_err {
                    return Err(err);
                }
                let mut info = finalize_result?;
                info.dropped_chunks = worker_shared.dropped_chunks();
                Ok(info)
            });

        let join = match spawn_result {
            Ok(join) => join,
            Err(err) => {
                // Clean up the empty placeholder WAV if thread creation fails.
                let _ = fs::remove_file(&path_buf);
                return Err(AudioError::Capture(format!(
                    "Could not spawn audio writer: {err}"
                )));
            }
        };

        let handle = Self {
            shared: Arc::clone(&shared),
            join: Some(join),
            device: device_name,
            path: path_buf,
        };
        Ok((handle, tx, recycle_rx, shared))
    }

    pub fn shared(&self) -> Arc<CaptureShared> {
        Arc::clone(&self.shared)
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Request shutdown, drain queued chunks, join the writer thread, and
    /// return finalized WAV metadata.
    pub fn finish(mut self) -> Result<AudioRecordingInfo, AudioError> {
        self.shared.stop_requested.store(true, Ordering::Release);
        let Some(join) = self.join.take() else {
            return Err(AudioError::Capture("Audio writer already stopped.".to_string()));
        };
        join.join()
            .map_err(|_| AudioError::Capture("Audio writer thread panicked.".to_string()))?
    }
}

impl Drop for CaptureWriterHandle {
    fn drop(&mut self) {
        self.shared.stop_requested.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Optional CPAL input stream paired with a crash-safe streaming WAV writer.
pub struct AudioCapture {
    stream: Option<Stream>,
    writer: Option<CaptureWriterHandle>,
    shared: Option<Arc<CaptureShared>>,
    device: Option<String>,
    path: Option<PathBuf>,
    status: AudioCaptureStatus,
}

impl Default for AudioCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCapture {
    pub fn new() -> Self {
        Self {
            stream: None,
            writer: None,
            shared: None,
            device: None,
            path: None,
            status: AudioCaptureStatus::Idle,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.stream.is_some()
    }

    pub fn device(&self) -> Option<&str> {
        self.device.as_deref()
    }

    pub fn output_path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn status(&self) -> &AudioCaptureStatus {
        &self.status
    }

    pub fn duration_s(&self) -> f64 {
        self.shared.as_ref().map_or(0.0, |s| s.duration_s())
    }

    pub fn frames_written(&self) -> u64 {
        self.shared.as_ref().map_or(0, |s| s.frames_written())
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.shared.as_ref().map_or(0, |s| s.dropped_chunks())
    }

    pub fn meter(&self) -> CaptureMeter {
        self.shared
            .as_ref()
            .map_or_else(CaptureMeter::default, |s| s.meter())
    }

    pub fn last_error(&self) -> Option<String> {
        self.shared
            .as_ref()
            .and_then(|s| s.last_error())
            .or_else(|| match &self.status {
                AudioCaptureStatus::Error(msg) => Some(msg.clone()),
                _ => None,
            })
    }

    /// Open a matching CPAL input device and begin streaming audio to `output_path`.
    ///
    /// Returns the selected input device name on success.
    pub fn start(
        &mut self,
        output_path: impl AsRef<Path>,
        preferred_device: Option<&str>,
        midi_port: Option<&str>,
    ) -> Result<String, AudioError> {
        if self.is_recording() {
            let _ = self.stop();
        }
        let (device, device_name) = match find_cpal_input_device(preferred_device, midi_port) {
            Ok(pair) => pair,
            Err(err) => {
                self.status = AudioCaptureStatus::Error(err.to_string());
                return Err(err);
            }
        };
        let default_config = match device.default_input_config() {
            Ok(cfg) => cfg,
            Err(err) => {
                let error = AudioError::DeviceUnavailable(format!(
                    "Cannot query input format for '{device_name}': {err}"
                ));
                self.status = AudioCaptureStatus::Error(error.to_string());
                return Err(error);
            }
        };
        let sample_format = default_config.sample_format();
        let stream_config: StreamConfig = default_config.into();
        let sample_rate = stream_config.sample_rate.0;
        let channels = stream_config.channels;
        let path_buf = output_path.as_ref().to_path_buf();

        let (writer, tx, recycle_rx, shared) = match CaptureWriterHandle::start_with_pool(
            &path_buf,
            device_name.clone(),
            sample_rate,
            channels,
            DEFAULT_FLUSH_INTERVAL,
            true,
        ) {
            Ok(parts) => parts,
            Err(err) => {
                self.status = AudioCaptureStatus::Error(err.to_string());
                return Err(err);
            }
        };
        let recycle_rx = recycle_rx.expect("preallocate_pool = true");

        let err_shared = Arc::clone(&shared);
        let err_fn = move |err: cpal::StreamError| {
            err_shared.set_error(format!("Audio input stream error: {err}"));
        };

        let stream_result = match sample_format {
            SampleFormat::F32 => {
                build_input_stream::<f32>(&device, &stream_config, tx, recycle_rx, Arc::clone(&shared), err_fn)
            }
            SampleFormat::I16 => {
                build_input_stream::<i16>(&device, &stream_config, tx, recycle_rx, Arc::clone(&shared), err_fn)
            }
            SampleFormat::U16 => {
                build_input_stream::<u16>(&device, &stream_config, tx, recycle_rx, Arc::clone(&shared), err_fn)
            }
            SampleFormat::I32 => {
                build_input_stream::<i32>(&device, &stream_config, tx, recycle_rx, Arc::clone(&shared), err_fn)
            }
            SampleFormat::U32 => {
                build_input_stream::<u32>(&device, &stream_config, tx, recycle_rx, Arc::clone(&shared), err_fn)
            }
            other => {
                drop(tx);
                drop(recycle_rx);
                Err(AudioError::UnsupportedFormat(format!(
                    "Unsupported audio input sample format: {other:?}"
                )))
            }
        };

        let stream = match stream_result {
            Ok(stream) => stream,
            Err(err) => {
                let _ = writer.finish();
                let _ = fs::remove_file(&path_buf);
                self.status = AudioCaptureStatus::Error(err.to_string());
                return Err(err);
            }
        };

        if let Err(err) = stream.play() {
            drop(stream);
            let _ = writer.finish();
            let _ = fs::remove_file(&path_buf);
            let error = AudioError::Capture(format!(
                "Could not start audio capture on '{device_name}': {err}"
            ));
            self.status = AudioCaptureStatus::Error(error.to_string());
            return Err(error);
        }

        self.stream = Some(stream);
        self.writer = Some(writer);
        self.shared = Some(shared);
        self.device = Some(device_name.clone());
        self.path = Some(path_buf.clone());
        self.status = AudioCaptureStatus::Recording {
            device: device_name.clone(),
            path: path_buf,
        };
        Ok(device_name)
    }

    /// Stop the CPAL input stream first (so no more callbacks fire), then
    /// finalize the WAV writer thread and return recording metadata.
    pub fn stop(&mut self) -> Option<Result<AudioRecordingInfo, AudioError>> {
        // Drop the stream BEFORE joining the writer thread so the callback
        // cannot enqueue trailing samples after shutdown begins.
        drop(self.stream.take());
        let writer = self.writer.take()?;
        let result = writer.finish();
        self.shared = None;
        self.device = None;
        self.path = None;
        self.status = match &result {
            Ok(_) => AudioCaptureStatus::Idle,
            Err(err) => AudioCaptureStatus::Error(err.to_string()),
        };
        Some(result)
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    sender: SyncSender<Vec<f32>>,
    recycle_rx: mpsc::Receiver<Vec<f32>>,
    shared: Arc<CaptureShared>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, AudioError>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    device
        .build_input_stream(
            config,
            move |data: &[T], _info| {
                if data.is_empty() {
                    return;
                }
                let Ok(mut chunk) = recycle_rx.try_recv() else {
                    shared.dropped_chunks.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                chunk.clear();
                for &sample in data {
                    chunk.push(sample.to_sample::<f32>());
                }
                if sender.try_send(chunk).is_err() {
                    shared.dropped_chunks.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        )
        .map_err(|err| AudioError::Capture(format!("Could not open audio input stream: {err}")))
}
