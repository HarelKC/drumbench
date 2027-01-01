//! Error type for decoding, stretching, playback state and audio output.

use std::fmt;

/// Errors returned by the audio crate. All variants carry a user-facing
/// message so the GUI can show them inline without a modal.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioError {
    /// File could not be opened or read.
    Io(String),
    /// The container or codec is unsupported.
    UnsupportedFormat(String),
    /// The stream was recognized but could not be decoded.
    Decode(String),
    /// Speed was outside the supported 0.5x–1.5x practice range.
    UnsupportedSpeed(f64),
    /// No output device / host could be opened.
    DeviceUnavailable(String),
    /// The output stream failed to build or start.
    Playback(String),
    /// An audio input device or capture writer failed.
    Capture(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AudioError::Io(message) => write!(f, "{message}"),
            AudioError::UnsupportedFormat(message) => write!(f, "{message}"),
            AudioError::Decode(message) => write!(f, "{message}"),
            AudioError::UnsupportedSpeed(speed) => write!(
                f,
                "Unsupported playback speed {speed:.2}x (supported: 0.50x–1.50x)."
            ),
            AudioError::DeviceUnavailable(message) => write!(f, "{message}"),
            AudioError::Playback(message) => write!(f, "{message}"),
            AudioError::Capture(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for AudioError {}
