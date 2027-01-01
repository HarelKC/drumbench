//! Deterministic pitch-preserving time stretching (WSOLA).
//!
//! Speed `> 1.0` shortens the buffer, speed `< 1.0` lengthens it, while pitch
//! is preserved because frames are copied at their original sample rate and
//! overlap-added using Hann windows with a similarity search (WSOLA).
//! The supported practice range is 0.5x–1.5x; values outside it (or non-finite
//! values) return [`AudioError::UnsupportedSpeed`].

use crate::decode::DecodedAudio;
use crate::error::AudioError;

/// Minimum supported playback/stretch speed (0.5x = half speed).
pub const MIN_SPEED: f64 = 0.5;
/// Maximum supported playback/stretch speed (1.5x = 1.5x speed).
pub const MAX_SPEED: f64 = 1.5;

/// Validate a requested speed against the supported practice range.
pub fn validate_speed(speed: f64) -> Result<f64, AudioError> {
    if !speed.is_finite() || speed < MIN_SPEED || speed > MAX_SPEED {
        return Err(AudioError::UnsupportedSpeed(speed));
    }
    Ok(speed)
}

struct StretchLayout {
    frame_len: usize,
    hop_out: usize,
    hop_in: f64,
    search_radius: isize,
}

impl StretchLayout {
    fn for_rate(sample_rate: u32, speed: f64) -> Self {
        // ~24 ms windows keep the search cheap while giving enough overlap for
        // smooth low-frequency backing tracks. Clamp for very low rates.
        let target = (sample_rate as f64 * 0.024).round() as usize;
        let frame_len = (target.max(256) / 2 * 2).min(4096);
        let hop_out = (frame_len / 2).max(1);
        let hop_in = hop_out as f64 * speed;
        // At 0.5x/1.5x the ideal alignment offset relative to the nominal
        // analysis position is ±0.5 * hop_out; allow one full hop for drift.
        let search_radius = hop_out as isize;
        Self {
            frame_len,
            hop_out,
            hop_in,
            search_radius,
        }
    }
}

fn hann_window(frame_len: usize) -> Vec<f32> {
    let denominator = frame_len as f32;
    (0..frame_len)
        .map(|i| {
            let phase = std::f32::consts::TAU * i as f32 / denominator;
            0.5 - 0.5 * phase.cos()
        })
        .collect()
}

fn mono_sample(mono: &[f32], index: isize) -> f32 {
    if index < 0 {
        return 0.0;
    }
    mono.get(index as usize).copied().unwrap_or(0.0)
}

/// Normalized cross-correlation score for a candidate frame start against the
/// target (natural continuation) frame start. Correlating only the overlap
/// region (one synthesis hop) and decimating keeps WSOLA fast enough for
/// multi-minute practice tracks.
fn similarity(
    mono: &[f32],
    candidate_start: isize,
    target_start: isize,
    corr_len: usize,
    stride: usize,
) -> f64 {
    let mut dot = 0.0f64;
    let mut energy = 0.0f64;
    let mut offset = 0usize;
    while offset < corr_len {
        let candidate = mono_sample(mono, candidate_start + offset as isize) as f64;
        let target = mono_sample(mono, target_start + offset as isize) as f64;
        dot += candidate * target;
        energy += candidate * candidate;
        offset += stride;
    }
    if energy <= 1.0e-12 {
        0.0
    } else {
        dot / energy.sqrt()
    }
}

/// Pick the best matching input frame start around `nominal` using a coarse
/// then fine deterministic search.
fn best_frame_start(
    mono: &[f32],
    input_frames: usize,
    nominal: isize,
    target_start: isize,
    layout: &StretchLayout,
) -> isize {
    let max_start = input_frames as isize;
    let lo = (nominal - layout.search_radius).clamp(0, max_start);
    let hi = (nominal + layout.search_radius).clamp(0, max_start);
    let center = nominal.clamp(lo, hi);
    let corr_len = layout.hop_out.max(1);
    let stride = (corr_len / 64).max(1);

    let coarse_step = 4isize;
    let mut best_start = center;
    let mut best_score = similarity(mono, center, target_start, corr_len, stride);

    let mut cursor = lo;
    while cursor <= hi {
        let score = similarity(mono, cursor, target_start, corr_len, stride);
        if score > best_score + 1.0e-9 {
            best_score = score;
            best_start = cursor;
        }
        cursor += coarse_step;
    }

    let fine_lo = (best_start - coarse_step + 1).max(lo);
    let fine_hi = (best_start + coarse_step - 1).min(hi);
    let mut cursor = fine_lo;
    while cursor <= fine_hi {
        let score = similarity(mono, cursor, target_start, corr_len, stride);
        if score > best_score + 1.0e-9 {
            best_score = score;
            best_start = cursor;
        }
        cursor += 1;
    }
    let _ = best_score;
    best_start
}

/// Time-stretch `audio` by `speed` while preserving pitch.
///
/// Deterministic: identical inputs and speed always produce identical samples.
/// `speed == 1.0` returns a clone of the input unchanged. The resulting
/// duration is `input.duration_s / speed` (within one sample frame).
pub fn time_stretch(audio: &DecodedAudio, speed: f64) -> Result<DecodedAudio, AudioError> {
    validate_speed(speed)?;
    if (speed - 1.0).abs() < 1.0e-9 {
        return Ok(audio.clone());
    }
    if audio.channels == 0 || audio.sample_rate == 0 {
        return Err(AudioError::Decode(
            "Cannot stretch audio with zero channels or sample rate.".to_string(),
        ));
    }
    let input_frames = audio.frames();
    if input_frames == 0 {
        return Ok(DecodedAudio {
            samples: Vec::new(),
            channels: audio.channels,
            sample_rate: audio.sample_rate,
            duration_s: 0.0,
        });
    }

    let layout = StretchLayout::for_rate(audio.sample_rate, speed);
    let channels = audio.channels as usize;
    let mono = audio.to_mono();
    let window = hann_window(layout.frame_len);
    let out_frames = ((input_frames as f64 / speed).round() as usize).max(1);
    let mut output = vec![0.0f32; out_frames * channels];

    let mut previous_chosen: isize = 0;
    let mut frame_index = 0usize;
    loop {
        let out_frame = frame_index * layout.hop_out;
        if out_frame >= out_frames {
            break;
        }
        let nominal = (frame_index as f64 * layout.hop_in).round() as isize;
        let chosen = if frame_index == 0 {
            0
        } else {
            let target_start = previous_chosen + layout.hop_out as isize;
            best_frame_start(&mono, input_frames, nominal, target_start, &layout)
        };

        for window_index in 0..layout.frame_len {
            let destination = out_frame + window_index;
            if destination >= out_frames {
                break;
            }
            let gain = window[window_index];
            if gain == 0.0 {
                continue;
            }
            let source = chosen + window_index as isize;
            if source < 0 || source as usize >= input_frames {
                continue;
            }
            let source_base = source as usize * channels;
            let destination_base = destination * channels;
            for channel in 0..channels {
                let sample = audio.samples[source_base + channel];
                output[destination_base + channel] += sample * gain;
            }
        }

        previous_chosen = chosen;
        frame_index += 1;
    }

    // Gentle fade-out on the tail to avoid a click if playback ends mid-frame.
    let fade = layout.hop_out.min(out_frames);
    if fade > 0 {
        for index in 0..fade {
            let frame = out_frames - fade + index;
            let gain = 1.0 - (index + 1) as f32 / (fade + 1) as f32;
            let base = frame * channels;
            for channel in 0..channels {
                output[base + channel] *= gain;
            }
        }
    }

    Ok(DecodedAudio {
        samples: output,
        channels: audio.channels,
        sample_rate: audio.sample_rate,
        duration_s: out_frames as f64 / audio.sample_rate as f64,
    })
}
