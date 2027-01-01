//! Pure-Rust offline audio fingerprinting with MIDI-hit frame masking.
//!
//! Produces compact Shazam/Wang-style spectral peak-pair constellation hashes
//! suitable for matching a drum-over-backing-track recording (e.g. a Roland
//! TD-25 stereo USB audio mix) against either a clean backing track or an
//! earlier tagged recording of the same song.
//!
//! Key drum-specific feature: callers can pass `mask_hit_times_s` (the exact
//! timestamps of live drum hits captured via MIDI). STFT frames overlapping a
//! drum transient are skipped so the fingerprint locks onto the backing song
//! rather than snare cracks or crash washes.

use crate::decode::decode_audio_file;
use crate::error::AudioError;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

/// Analysis sample rate after linear resampling (covers up to 5.5 kHz).
pub const FINGERPRINT_SAMPLE_RATE: u32 = 11_025;

/// FFT window size in analysis samples (~92.9 ms).
pub const FFT_SIZE: usize = 1024;

/// Hop size between consecutive STFT frames (~46.4 ms).
pub const HOP_SIZE: usize = 512;

/// Half-width around each MIDI hit time (seconds) masked out as a transient.
pub const DEFAULT_MIDI_MASK_HALF_S: f64 = 0.045;

/// Default minimum aligned-hash votes required to accept a match.
pub const DEFAULT_MIN_MATCH_SCORE: usize = 12;

/// Default minimum match confidence (`aligned_score / query_hashes` proxy).
pub const DEFAULT_MIN_MATCH_CONFIDENCE: f64 = 0.06;

/// Frequency bands inside the 1024-pt FFT (skipping sub-bass kick rumble and
/// hi-hat/crash sizzle above ~4.1 kHz).
const BANDS: &[(usize, usize)] = &[
    (10, 26),   // ~108–280 Hz
    (26, 52),   // ~280–560 Hz
    (52, 96),   // ~560–1034 Hz
    (96, 168),  // ~1034–1809 Hz
    (168, 272), // ~1809–2928 Hz
    (272, 384), // ~2928–4134 Hz
];

/// Maximum target peaks paired per anchor peak.
const FAN_OUT: usize = 5;

/// Minimum/maximum frame distance between anchor and target peaks.
const MIN_TARGET_DT: usize = 1;
const MAX_TARGET_DT: usize = 20;

/// Maximum frequency bin delta between paired peaks.
const MAX_TARGET_DF: usize = 128;

/// Channel downmix strategy prior to STFT analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelMixMode {
    /// Average all channels (standard symmetric mono mix).
    #[default]
    Mono,
    /// Stereo side channel `(L - R) * 0.5`, suppressing centered kick/snare.
    /// Falls back to mono for mono sources.
    Side,
}

/// One time-anchored constellation peak-pair hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FingerprintHash {
    pub hash: u32,
    pub time_frame: u32,
}

/// Extracted fingerprint for one audio clip or take.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFingerprint {
    pub hashes: Vec<FingerprintHash>,
    pub duration_s: f64,
    pub masked_frames: usize,
    pub total_frames: usize,
}

/// Best matching song returned by [`match_fingerprint`].
#[derive(Debug, Clone, PartialEq)]
pub struct FingerprintMatch {
    pub song_id: String,
    /// Highest aligned-offset hash vote count (within ±1 frame bucket).
    pub score: usize,
    /// Normalized confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Estimated start offset of the query clip inside the reference song (s).
    pub song_offset_s: f64,
    /// Exact number of query hashes that matched any reference hash.
    pub matched_hashes: usize,
    pub query_hashes: usize,
}

/// Duration of one STFT frame hop in seconds.
pub fn frame_duration_s() -> f64 {
    HOP_SIZE as f64 / FINGERPRINT_SAMPLE_RATE as f64
}

/// Extract a fingerprint from interleaved `f32` audio samples.
///
/// When `mask_hit_times_s` is provided, STFT frames centered within
/// `DEFAULT_MIDI_MASK_HALF_S` of any hit are skipped unless masking would
/// eliminate more than 75% of frames (in which case all frames are retained so
/// dense rock grooves still produce a usable fingerprint).
pub fn fingerprint_samples(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    mask_hit_times_s: &[f64],
    mix: ChannelMixMode,
) -> AudioFingerprint {
    if samples.is_empty() || sample_rate == 0 || channels == 0 {
        return AudioFingerprint {
            hashes: Vec::new(),
            duration_s: 0.0,
            masked_frames: 0,
            total_frames: 0,
        };
    }

    let mono = mix_to_mono(samples, channels as usize, mix);
    let duration_s = mono.len() as f64 / sample_rate as f64;
    let resampled = resample_linear(&mono, sample_rate, FINGERPRINT_SAMPLE_RATE);
    if resampled.len() < FFT_SIZE {
        return AudioFingerprint {
            hashes: Vec::new(),
            duration_s,
            masked_frames: 0,
            total_frames: 0,
        };
    }

    let window = hann_window(FFT_SIZE);
    let total_frames = (resampled.len() - FFT_SIZE) / HOP_SIZE + 1;
    let mut sorted_hits: Vec<f64> = mask_hit_times_s
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .collect();
    sorted_hits.sort_by(|a, b| a.total_cmp(b));

    let mut frame_masked = vec![false; total_frames];
    let mut masked_count = 0usize;
    if !sorted_hits.is_empty() {
        for (idx, flag) in frame_masked.iter_mut().enumerate() {
            let center_s = (idx * HOP_SIZE + FFT_SIZE / 2) as f64 / FINGERPRINT_SAMPLE_RATE as f64;
            if hits_overlap(&sorted_hits, center_s, DEFAULT_MIDI_MASK_HALF_S) {
                *flag = true;
                masked_count += 1;
            }
        }
        // Keep fingerprinting usable on very dense drum fills.
        if masked_count * 4 > total_frames * 3 {
            frame_masked.fill(false);
            masked_count = 0;
        }
    }

    // Extract per-frame peaks across the 6 mid/upper-bass bands.
    let mut peaks_by_frame: Vec<(usize, Vec<usize>)> = Vec::with_capacity(total_frames);
    let mut real = vec![0.0f32; FFT_SIZE];
    let mut imag = vec![0.0f32; FFT_SIZE];
    let mut mag = vec![0.0f32; FFT_SIZE / 2];

    for frame_idx in 0..total_frames {
        if frame_masked[frame_idx] {
            continue;
        }
        let start = frame_idx * HOP_SIZE;
        for i in 0..FFT_SIZE {
            real[i] = resampled[start + i] * window[i];
            imag[i] = 0.0;
        }
        fft_in_place(&mut real, &mut imag);
        for bin in 0..(FFT_SIZE / 2) {
            mag[bin] = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
        }

        // Compute adaptive energy threshold across all bands.
        let mut band_peaks: Vec<(usize, f32)> = Vec::with_capacity(BANDS.len());
        let mut sum_peak = 0.0f32;
        for &(lo, hi) in BANDS {
            let mut best_bin = lo;
            let mut best_val = 0.0f32;
            for (bin, &val) in mag[lo..hi].iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_bin = lo + bin;
                }
            }
            band_peaks.push((best_bin, best_val));
            sum_peak += best_val;
        }
        let mean_peak = sum_peak / BANDS.len() as f32;
        let floor = (mean_peak * 0.65).max(1e-3);
        let mut kept: Vec<usize> = band_peaks
            .into_iter()
            .filter(|(_, val)| *val >= floor)
            .map(|(bin, _)| bin)
            .collect();
        if !kept.is_empty() {
            kept.sort_unstable();
            peaks_by_frame.push((frame_idx, kept));
        }
    }

    // Build constellation peak-pair hashes using real frame indices so dt stays
    // exact even when masked drum frames are skipped in between.
    let mut hashes: Vec<FingerprintHash> = Vec::new();
    for i in 0..peaks_by_frame.len() {
        let (t1, ref f1_list) = peaks_by_frame[i];
        for &f1 in f1_list {
            let mut paired = 0usize;
            for &(t2, ref f2_list) in &peaks_by_frame[(i + 1)..] {
                let dt = t2.saturating_sub(t1);
                if dt < MIN_TARGET_DT {
                    continue;
                }
                if dt > MAX_TARGET_DT {
                    break;
                }
                for &f2 in f2_list {
                    if f1.abs_diff(f2) > MAX_TARGET_DF {
                        continue;
                    }
                    let hash = pack_pair_hash(f1, f2, dt);
                    hashes.push(FingerprintHash {
                        hash,
                        time_frame: t1 as u32,
                    });
                    paired += 1;
                    if paired >= FAN_OUT {
                        break;
                    }
                }
                if paired >= FAN_OUT {
                    break;
                }
            }
        }
    }

    AudioFingerprint {
        hashes,
        duration_s,
        masked_frames: masked_count,
        total_frames,
    }
}

/// Decode an audio file slice `[start_s, end_s)` and fingerprint it.
///
/// `mask_hit_times_s` are relative to `start_s` (slice-local seconds).
pub fn fingerprint_audio_file(
    path: impl AsRef<Path>,
    start_s: f64,
    end_s: Option<f64>,
    mask_hit_times_s: &[f64],
    mix: ChannelMixMode,
) -> Result<AudioFingerprint, AudioError> {
    let decoded = decode_audio_file(path.as_ref())?;
    let sr = decoded.sample_rate as f64;
    let ch = decoded.channels as usize;
    let total_frames = decoded.samples.len() / ch.max(1);
    let start_frame = (start_s.max(0.0) * sr).floor() as usize;
    let end_frame = end_s
        .map(|e| (e.max(start_s) * sr).ceil() as usize)
        .unwrap_or(total_frames)
        .min(total_frames);
    if start_frame >= end_frame {
        return Ok(AudioFingerprint {
            hashes: Vec::new(),
            duration_s: 0.0,
            masked_frames: 0,
            total_frames: 0,
        });
    }
    let slice = &decoded.samples[(start_frame * ch)..(end_frame * ch)];
    Ok(fingerprint_samples(
        slice,
        decoded.sample_rate,
        decoded.channels,
        mask_hit_times_s,
        mix,
    ))
}

/// Match a query fingerprint against stored `(song_id, hashes)` candidates
/// using Shazam-style time-offset histogram voting.
pub fn match_fingerprint(
    query: &AudioFingerprint,
    candidates: &[(String, &[FingerprintHash])],
    min_score: usize,
    min_confidence: f64,
) -> Option<FingerprintMatch> {
    if query.hashes.is_empty() || candidates.is_empty() {
        return None;
    }

    // Build an inverted index over candidate hashes once: hash -> [(cand_idx, ref_time)].
    let mut index: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    for (cand_idx, (_, hashes)) in candidates.iter().enumerate() {
        for h in *hashes {
            index.entry(h.hash).or_default().push((cand_idx, h.time_frame));
        }
    }

    let mut histograms: Vec<HashMap<i32, usize>> =
        (0..candidates.len()).map(|_| HashMap::new()).collect();
    let mut matched_counts = vec![0usize; candidates.len()];

    for qh in &query.hashes {
        if let Some(hits) = index.get(&qh.hash) {
            let qt = qh.time_frame as i32;
            let mut seen_cand: Option<usize> = None;
            for &(cand_idx, rt) in hits {
                let delta = rt as i32 - qt;
                *histograms[cand_idx].entry(delta).or_insert(0) += 1;
                if seen_cand != Some(cand_idx) {
                    matched_counts[cand_idx] += 1;
                    seen_cand = Some(cand_idx);
                }
            }
        }
    }

    let mut best: Option<FingerprintMatch> = None;
    let query_len = query.hashes.len() as f64;
    for (cand_idx, hist) in histograms.into_iter().enumerate() {
        if hist.is_empty() {
            continue;
        }
        // Score each delta with ±1 frame tolerance to absorb slight jitter.
        let mut best_delta = 0i32;
        let mut best_score = 0usize;
        for (&delta, &count) in &hist {
            let smooth = count
                + hist.get(&(delta - 1)).copied().unwrap_or(0)
                + hist.get(&(delta + 1)).copied().unwrap_or(0);
            if smooth > best_score {
                best_score = smooth;
                best_delta = delta;
            }
        }
        let confidence = (best_score as f64 / query_len).clamp(0.0, 1.0);
        if best_score < min_score || confidence < min_confidence {
            continue;
        }
        let song_offset_s = (best_delta.max(0) as f64) * frame_duration_s();
        let candidate_match = FingerprintMatch {
            song_id: candidates[cand_idx].0.clone(),
            score: best_score,
            confidence,
            song_offset_s,
            matched_hashes: matched_counts[cand_idx],
            query_hashes: query.hashes.len(),
        };
        let replace = match &best {
            None => true,
            Some(prev) => {
                candidate_match.score > prev.score
                    || (candidate_match.score == prev.score
                        && candidate_match.confidence > prev.confidence)
            }
        };
        if replace {
            best = Some(candidate_match);
        }
    }
    best
}

/// Serialize fingerprint hashes to a compact little-endian byte blob (8 bytes/hash).
pub fn encode_hashes(hashes: &[FingerprintHash]) -> Vec<u8> {
    let mut out = Vec::with_capacity(hashes.len() * 8);
    for h in hashes {
        out.extend_from_slice(&h.hash.to_le_bytes());
        out.extend_from_slice(&h.time_frame.to_le_bytes());
    }
    out
}

/// Deserialize fingerprint hashes from a blob written by [`encode_hashes`].
pub fn decode_hashes(bytes: &[u8]) -> Result<Vec<FingerprintHash>, AudioError> {
    if bytes.len() % 8 != 0 {
        return Err(AudioError::Decode(format!(
            "Corrupt fingerprint blob length {} (expected multiple of 8).",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let hash = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let time_frame = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        out.push(FingerprintHash { hash, time_frame });
    }
    Ok(out)
}

fn pack_pair_hash(f1: usize, f2: usize, dt: usize) -> u32 {
    let a = (f1 as u32) & 0x3FF;
    let b = (f2 as u32) & 0x3FF;
    let d = (dt as u32) & 0x3F;
    (a << 16) | (b << 6) | d
}

fn hits_overlap(sorted_hits: &[f64], center_s: f64, half_window_s: f64) -> bool {
    let lo = center_s - half_window_s;
    let hi = center_s + half_window_s;
    let idx = sorted_hits.partition_point(|&t| t < lo);
    idx < sorted_hits.len() && sorted_hits[idx] <= hi
}

fn mix_to_mono(samples: &[f32], channels: usize, mix: ChannelMixMode) -> Vec<f32> {
    let frames = samples.len() / channels;
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let base = f * channels;
        if channels == 1 {
            out.push(sanitize_sample(samples[base]));
        } else {
            let l = sanitize_sample(samples[base]);
            let r = sanitize_sample(samples[base + 1]);
            let val = match mix {
                ChannelMixMode::Mono => 0.5 * (l + r),
                ChannelMixMode::Side => 0.5 * (l - r),
            };
            out.push(val);
        }
    }
    out
}

fn sanitize_sample(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == to_rate {
        return samples.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).floor() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    // Simple boxcar anti-aliasing pre-filter when downsampling so cymbal /
    // hi-hat energy above Nyquist (~5.5 kHz) does not fold into analysis bands.
    let smoothed;
    let src: &[f32] = if ratio > 1.5 {
        let win = (ratio.round() as usize).max(2);
        let mut buf = Vec::with_capacity(samples.len());
        let mut acc = 0.0f64;
        for (i, &s) in samples.iter().enumerate() {
            acc += s as f64;
            if i >= win {
                acc -= samples[i - win] as f64;
            }
            let denom = (i + 1).min(win) as f64;
            buf.push((acc / denom) as f32);
        }
        smoothed = buf;
        &smoothed
    } else {
        samples
    };
    let mut out = Vec::with_capacity(out_len);
    let max_idx = src.len() - 1;
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(max_idx);
        let frac = (pos - idx as f64) as f32;
        let a = src[idx];
        let b = src[(idx + 1).min(max_idx)];
        out.push(a + (b - a) * frac);
    }
    out
}

fn hann_window(size: usize) -> Vec<f32> {
    (0..size)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / (size - 1) as f32).cos()))
        .collect()
}

/// Iterative radix-2 Cooley-Tukey in-place FFT (`len` must be a power of 2).
fn fft_in_place(real: &mut [f32], imag: &mut [f32]) {
    let n = real.len();
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            real.swap(i, j);
            imag.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = real[start + k];
                let u_im = imag[start + k];
                let vr = real[start + k + half] * w_re - imag[start + k + half] * w_im;
                let vi = real[start + k + half] * w_im + imag[start + k + half] * w_re;
                real[start + k] = u_re + vr;
                imag[start + k] = u_im + vi;
                real[start + k + half] = u_re - vr;
                imag[start + k + half] = u_im - vi;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
}
