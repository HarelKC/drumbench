//! Audio file decoding through Symphonia (WAV, FLAC, MP3, OGG/Vorbis).

use crate::error::AudioError;
use std::fs::File;
use std::path::Path;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Decoded audio in interleaved `f32` sample order (frame-major: L, R, L, R…).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    /// Interleaved `f32` samples in `[-1.0, 1.0]` (decoders may emit slightly
    /// hotter values; playback clamps on output).
    pub samples: Vec<f32>,
    /// Number of interleaved channels (1 = mono, 2 = stereo, …).
    pub channels: u16,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Duration in seconds derived from frame count and sample rate.
    pub duration_s: f64,
}

/// Lightweight metadata describing a decoded track without cloning samples.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackInfo {
    pub channels: u16,
    pub sample_rate: u32,
    pub frames: usize,
    pub duration_s: f64,
}

impl DecodedAudio {
    /// Build a decoded buffer, deriving `duration_s` from frames and rate.
    pub fn from_samples(
        samples: Vec<f32>,
        channels: u16,
        sample_rate: u32,
    ) -> Result<Self, AudioError> {
        if channels == 0 {
            return Err(AudioError::Decode(
                "Decoded audio has zero channels.".to_string(),
            ));
        }
        if sample_rate == 0 {
            return Err(AudioError::Decode(
                "Decoded audio has a zero sample rate.".to_string(),
            ));
        }
        let channels_usize = channels as usize;
        if samples.len() % channels_usize != 0 {
            return Err(AudioError::Decode(format!(
                "Decoded audio sample count {} is not a multiple of {} channel(s).",
                samples.len(),
                channels
            )));
        }
        let frames = samples.len() / channels_usize;
        let duration_s = frames as f64 / sample_rate as f64;
        Ok(Self {
            samples,
            channels,
            sample_rate,
            duration_s,
        })
    }

    /// Number of interleaved frames (samples per channel).
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    /// True when there are no sample frames.
    pub fn is_empty(&self) -> bool {
        self.frames() == 0
    }

    /// Sample for a frame/channel, or `0.0` when out of bounds.
    pub fn sample(&self, frame: usize, channel: usize) -> f32 {
        let channels = self.channels as usize;
        if channel >= channels || frame >= self.frames() {
            return 0.0;
        }
        self.samples
            .get(frame * channels + channel)
            .copied()
            .unwrap_or(0.0)
    }

    /// Metadata summary without sample data.
    pub fn info(&self) -> TrackInfo {
        TrackInfo {
            channels: self.channels,
            sample_rate: self.sample_rate,
            frames: self.frames(),
            duration_s: self.duration_s,
        }
    }

    /// Average all channels into a mono buffer (used by WSOLA search and
    /// mono output conversion helpers).
    pub fn to_mono(&self) -> Vec<f32> {
        let channels = self.channels.max(1) as usize;
        let frames = self.frames();
        let mut mono = Vec::with_capacity(frames);
        for frame in 0..frames {
            let base = frame * channels;
            let mut sum = 0.0f32;
            for channel in 0..channels {
                sum += self.samples.get(base + channel).copied().unwrap_or(0.0);
            }
            mono.push(sum / channels as f32);
        }
        mono
    }
}

/// Decode an audio file into interleaved `f32` samples.
///
/// Supported containers/codecs: WAV/PCM, FLAC, MP3 and OGG/Vorbis. Returns a
/// user-facing [`AudioError`] for missing files, unsupported formats and
/// malformed streams instead of panicking.
pub fn decode_audio_file(path: impl AsRef<Path>) -> Result<DecodedAudio, AudioError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|error| {
        AudioError::Io(format!(
            "Could not open audio file '{}': {error}",
            path.display()
        ))
    })?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|ext| ext.to_str()) {
        hint.with_extension(extension);
    }

    let format_options = FormatOptions::default();
    let metadata_options = MetadataOptions::default();
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, format_options, metadata_options)
        .map_err(|error| map_format_error(path, error))?;

    let track = format.default_track(TrackType::Audio).ok_or_else(|| {
        AudioError::UnsupportedFormat(format!(
            "Audio file '{}' contains no decodable audio track.",
            path.display()
        ))
    })?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| {
            AudioError::UnsupportedFormat(format!(
                "Audio file '{}' has no audio codec parameters.",
                path.display()
            ))
        })?
        .clone();

    let decoder_options = AudioDecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &decoder_options)
        .map_err(|error| {
            AudioError::UnsupportedFormat(format!(
                "Unsupported audio codec in '{}': {error}",
                path.display()
            ))
        })?;

    let mut samples: Vec<f32> = Vec::new();
    let mut channels: Option<u16> = codec_params
        .channels
        .as_ref()
        .map(|channels| channels.count() as u16)
        .filter(|count| *count > 0);
    let mut sample_rate: Option<u32> = codec_params.sample_rate.filter(|rate| *rate > 0);
    let mut packet_scratch: Vec<f32> = Vec::new();
    let mut decoded_packets = 0usize;
    let mut skipped_errors = 0usize;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(error) => {
                if samples.is_empty() {
                    return Err(map_decode_error(path, error));
                }
                break;
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buffer) => {
                let spec = buffer.spec();
                let packet_channels = spec.channels().count() as u16;
                let packet_rate = spec.rate();
                if packet_channels == 0 || packet_rate == 0 {
                    skipped_errors += 1;
                    continue;
                }
                // Keep the first valid format for the whole track. MP3
                // decoders can report format only on the first decoded frame.
                match (channels, sample_rate) {
                    (Some(existing_channels), Some(existing_rate))
                        if existing_channels != packet_channels || existing_rate != packet_rate =>
                    {
                        return Err(AudioError::Decode(format!(
                            "Audio file '{}' changes format mid-stream ({existing_channels}ch @ {existing_rate} Hz -> {packet_channels}ch @ {packet_rate} Hz).",
                            path.display()
                        )));
                    }
                    _ => {}
                }
                if channels.is_none() {
                    channels = Some(packet_channels);
                }
                if sample_rate.is_none() {
                    sample_rate = Some(packet_rate);
                }
                let interleaved = buffer.samples_interleaved();
                if interleaved == 0 {
                    continue;
                }
                packet_scratch.resize(interleaved, 0.0);
                buffer.copy_to_slice_interleaved(&mut packet_scratch);
                samples.extend_from_slice(&packet_scratch);
                decoded_packets += 1;
            }
            Err(SymphoniaError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::DecodeError(_)) | Err(SymphoniaError::IoError(_)) => {
                // Skip corrupt packets, keep decoding the rest of the track.
                skipped_errors += 1;
                continue;
            }
            Err(error) => {
                if samples.is_empty() {
                    return Err(map_decode_error(path, error));
                }
                break;
            }
        }
    }

    let channels = channels.ok_or_else(|| {
        AudioError::Decode(format!(
            "Could not determine channel count for '{}'.",
            path.display()
        ))
    })?;
    let sample_rate = sample_rate.ok_or_else(|| {
        AudioError::Decode(format!(
            "Could not determine sample rate for '{}'.",
            path.display()
        ))
    })?;
    if samples.is_empty() || decoded_packets == 0 {
        let detail = if skipped_errors > 0 {
            format!(" ({skipped_errors} corrupt packet(s) skipped)")
        } else {
            String::new()
        };
        return Err(AudioError::Decode(format!(
            "Audio file '{}' decoded to zero samples{detail}.",
            path.display()
        )));
    }
    DecodedAudio::from_samples(samples, channels, sample_rate)
}

fn map_format_error(path: &Path, error: SymphoniaError) -> AudioError {
    match error {
        SymphoniaError::IoError(error) => AudioError::Io(format!(
            "Could not read audio file '{}': {error}",
            path.display()
        )),
        SymphoniaError::Unsupported(message) => AudioError::UnsupportedFormat(format!(
            "Unsupported audio format in '{}': {message}",
            path.display()
        )),
        other => AudioError::UnsupportedFormat(format!(
            "Could not identify audio file '{}': {other}",
            path.display()
        )),
    }
}

fn map_decode_error(path: &Path, error: SymphoniaError) -> AudioError {
    match error {
        SymphoniaError::Unsupported(message) => AudioError::UnsupportedFormat(format!(
            "Unsupported audio feature in '{}': {message}",
            path.display()
        )),
        SymphoniaError::IoError(error) => AudioError::Io(format!(
            "Error reading audio file '{}': {error}",
            path.display()
        )),
        other => AudioError::Decode(format!(
            "Could not decode audio file '{}': {other}",
            path.display()
        )),
    }
}
