//! Optional backing-track audio engine for drum-bench.
//!
//! The crate is split into three layers so the heavy state machine is testable
//! without an audio device:
//!
//! - [`decode`] decodes WAV, FLAC, MP3 and OGG/Vorbis files via Symphonia into
//!   interleaved `f32` samples ([`DecodedAudio`]).
//! - [`stretch`] provides deterministic, pitch-preserving WSOLA time stretching
//!   for the 0.5x–1.5x practice speed range.
//! - [`playback`] holds pure playback state (play/pause/stop/seek/loop/volume)
//!   and renders deterministic buffers.
//! - [`output`] streams the shared playback state to the default CPAL output
//!   device, returning clear errors when no device is available.
//! - [`capture`] captures live USB audio input (e.g. a Roland TD-25 stereo
//!   song + drums mix) to a crash-safe streaming PCM-16 WAV file.

pub mod capture;
pub mod decode;
pub mod error;
pub mod fingerprint;
pub mod identify;
pub mod output;
pub mod playback;
pub mod stretch;

pub use capture::{
    list_input_devices, select_input_device, AudioCapture, AudioCaptureStatus, AudioRecordingInfo,
    CaptureMeter, CaptureShared, CaptureWriterHandle, WavStreamWriter, DEFAULT_FLUSH_INTERVAL,
    DRUM_AUDIO_FINGERPRINTS,
};
pub use decode::{decode_audio_file, DecodedAudio, TrackInfo};
pub use error::AudioError;
pub use fingerprint::{
    decode_hashes, encode_hashes, fingerprint_audio_file, fingerprint_samples, frame_duration_s,
    match_fingerprint, AudioFingerprint, ChannelMixMode, FingerprintHash, FingerprintMatch,
    DEFAULT_MIDI_MASK_HALF_S, DEFAULT_MIN_MATCH_CONFIDENCE, DEFAULT_MIN_MATCH_SCORE,
    FINGERPRINT_SAMPLE_RATE,
};
pub use identify::{fpcalc_available, identify_with_acoustid, parse_acoustid_response, IdentifiedTrack};
pub use output::{AudioOutput, OutputBackendStatus, OutputConfigInfo};
pub use playback::{clamp_volume, PlaybackController, PlaybackSnapshot, VOLUME_MAX, VOLUME_MIN};
pub use stretch::{time_stretch, MAX_SPEED, MIN_SPEED};
