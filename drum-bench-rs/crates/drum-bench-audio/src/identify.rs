//! Optional AcoustID / MusicBrainz lookup for untagged commercial songs.
//!
//! Strictly opt-in and zero-extra-crate: no network request is ever made
//! unless the caller explicitly invokes [`identify_with_acoustid`] with a
//! user-supplied AcoustID API key and `fpcalc` (Chromaprint) installed.

use crate::error::AudioError;
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Best track metadata returned by AcoustID / MusicBrainz.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentifiedTrack {
    pub title: String,
    pub artist: Option<String>,
    pub score: f64,
    pub recording_id: Option<String>,
}

/// True when Chromaprint's `fpcalc` binary is available on `PATH`.
///
/// Probed once and cached so GUI views can check it on every render frame
/// without spawning subprocesses.
pub fn fpcalc_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("fpcalc")
            .arg("-version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false)
    })
}

/// Compute a Chromaprint fingerprint via `fpcalc` and query AcoustID.
pub fn identify_with_acoustid(
    audio_path: impl AsRef<Path>,
    api_key: &str,
) -> Result<IdentifiedTrack, AudioError> {
    let key = api_key.trim();
    if key.is_empty() {
        return Err(AudioError::Capture(
            "AcoustID API key is not configured. Add one in Settings or tag the song manually."
                .to_string(),
        ));
    }
    let path = audio_path.as_ref();
    if !path.exists() {
        return Err(AudioError::Io(format!(
            "Audio file not found: {}",
            path.display()
        )));
    }
    let fp_out = Command::new("fpcalc")
        .arg("-json")
        .arg(path)
        .output()
        .map_err(|_| {
            AudioError::DeviceUnavailable(
                "fpcalc (Chromaprint) is not installed. Install chromaprint or tag the song manually."
                    .to_string(),
            )
        })?;
    if !fp_out.status.success() {
        let stderr = String::from_utf8_lossy(&fp_out.stderr);
        return Err(AudioError::Capture(format!(
            "fpcalc failed: {}",
            stderr.trim()
        )));
    }
    let fp_json: Value = serde_json::from_slice(&fp_out.stdout)
        .map_err(|err| AudioError::Decode(format!("Invalid fpcalc output: {err}")))?;
    let duration = fp_json
        .get("duration")
        .and_then(Value::as_f64)
        .map(|d| d.round() as u64)
        .ok_or_else(|| AudioError::Decode("fpcalc output missing duration.".to_string()))?;
    let fingerprint = fp_json
        .get("fingerprint")
        .and_then(Value::as_str)
        .ok_or_else(|| AudioError::Decode("fpcalc output missing fingerprint.".to_string()))?;

    // Pass client key and long Chromaprint string via stdin so the API key is
    // not exposed in process listings and long fingerprints cannot hit ARG_MAX.
    let body = format!(
        "client={}&meta=recordings+releasegroups+compress&duration={}&fingerprint={}",
        url_encode(key),
        duration,
        url_encode(fingerprint),
    );
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "--max-time",
            "10",
            "-X",
            "POST",
            "--data-binary",
            "@-",
            "https://api.acoustid.org/v2/lookup",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| AudioError::Io(format!("Could not invoke curl for AcoustID: {err}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(body.as_bytes())
            .map_err(|err| AudioError::Io(format!("Could not send AcoustID request: {err}")))?;
    }
    let lookup_out = child
        .wait_with_output()
        .map_err(|err| AudioError::Io(format!("AcoustID curl failed: {err}")))?;
    if !lookup_out.status.success() {
        let stderr = String::from_utf8_lossy(&lookup_out.stderr);
        return Err(AudioError::Capture(format!(
            "AcoustID lookup failed: {}",
            stderr.trim()
        )));
    }
    parse_acoustid_response(&lookup_out.stdout)
}

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => {
                out.push('%');
                out.push_str(&format!("{byte:02X}"));
            }
        }
    }
    out
}

/// Parse an AcoustID JSON lookup payload into the best [`IdentifiedTrack`].
pub fn parse_acoustid_response(bytes: &[u8]) -> Result<IdentifiedTrack, AudioError> {
    let payload: Value = serde_json::from_slice(bytes)
        .map_err(|err| AudioError::Decode(format!("Invalid AcoustID response: {err}")))?;
    if payload.get("status").and_then(Value::as_str) != Some("ok") {
        let message = payload
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("AcoustID returned an error status.");
        return Err(AudioError::Capture(message.to_string()));
    }
    let results = payload
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| AudioError::Capture("No matching song found on AcoustID.".to_string()))?;

    let mut best: Option<IdentifiedTrack> = None;
    for result in results {
        let score = result.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        let Some(recordings) = result.get("recordings").and_then(Value::as_array) else {
            continue;
        };
        for rec in recordings {
            let Some(title) = rec.get("title").and_then(Value::as_str) else {
                continue;
            };
            if title.trim().is_empty() {
                continue;
            }
            let artist = rec
                .get("artists")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|a| a.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let recording_id = rec
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string);
            let candidate = IdentifiedTrack {
                title: title.to_string(),
                artist,
                score,
                recording_id,
            };
            if best.as_ref().map_or(true, |prev| candidate.score > prev.score) {
                best = Some(candidate);
            }
        }
    }
    best.ok_or_else(|| AudioError::Capture("No matching recording title found on AcoustID.".to_string()))
}
