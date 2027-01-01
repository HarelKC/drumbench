//! Tests for pure-Rust constellation fingerprinting, MIDI-hit masking,
//! offset voting, serialization, and AcoustID JSON parsing.

use drum_bench_audio::{
    decode_hashes, encode_hashes, fingerprint_samples, frame_duration_s, match_fingerprint,
    parse_acoustid_response, ChannelMixMode, DEFAULT_MIN_MATCH_CONFIDENCE, DEFAULT_MIN_MATCH_SCORE,
};
use std::f32::consts::PI;

/// Synthesize a deterministic multi-voice melodic "song" with distinct chords
/// over time so constellation peak pairs uniquely identify time offsets.
fn synth_song(sample_rate: u32, duration_s: f64, seed_shift_hz: f32, channels: u16) -> Vec<f32> {
    let chord_prog: &[(f32, f32, f32)] = &[
        (261.63, 329.63, 392.00), // C
        (220.00, 261.63, 329.63), // Am
        (349.23, 440.00, 523.25), // F
        (293.66, 369.99, 440.00), // D
        (392.00, 493.88, 587.33), // G
        (246.94, 311.13, 369.99), // B
    ];
    let frames = (sample_rate as f64 * duration_s) as usize;
    let mut out = Vec::with_capacity(frames * channels as usize);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let chord_idx = ((t / 0.8) as usize) % chord_prog.len();
        let (f1, f2, f3) = chord_prog[chord_idx];
        let melody = 523.25 + 90.0 * ((t * 2.5).floor() % 7.0);
        let l = 0.16 * (2.0 * PI * (f1 + seed_shift_hz) * t).sin()
            + 0.16 * (2.0 * PI * (f2 + seed_shift_hz) * t).sin()
            + 0.14 * (2.0 * PI * (f3 + seed_shift_hz) * t).sin()
            + 0.12 * (2.0 * PI * (melody + seed_shift_hz * 0.5) * t).sin();
        let r = 0.14 * (2.0 * PI * (f1 * 1.0 + seed_shift_hz) * t).sin()
            + 0.18 * (2.0 * PI * (f2 * 2.0 + seed_shift_hz) * t).sin()
            + 0.12 * (2.0 * PI * (f3 + seed_shift_hz) * t).sin()
            + 0.15 * (2.0 * PI * (melody + seed_shift_hz * 0.5) * t).sin();
        if channels == 1 {
            out.push(0.5 * (l + r));
        } else {
            out.push(l);
            out.push(r);
        }
    }
    out
}

/// Overlay short loud centered drum-like transients onto a stereo song mix.
fn overlay_drum_hits(samples: &mut [f32], sample_rate: u32, channels: u16, hit_times_s: &[f64]) {
    let burst_len = (sample_rate as f64 * 0.03) as usize;
    let ch = channels as usize;
    for &t_s in hit_times_s {
        let start = (t_s * sample_rate as f64) as usize;
        for k in 0..burst_len {
            let f = start + k;
            if f * ch + ch > samples.len() {
                break;
            }
            let env = (1.0 - k as f32 / burst_len as f32).max(0.0);
            let burst = 0.65 * env * (((k * 1103515245) & 0xFF) as f32 / 128.0 - 1.0);
            for c in 0..ch {
                samples[f * ch + c] = (samples[f * ch + c] + burst).clamp(-1.0, 1.0);
            }
        }
    }
}

#[test]
fn fingerprint_matches_offset_slice_with_drums_and_midi_masking() {
    let sr = 44_100u32;
    let song_a = synth_song(sr, 12.0, 0.0, 2);
    let song_b = synth_song(sr, 12.0, 113.0, 2);

    let fp_a = fingerprint_samples(&song_a, sr, 2, &[], ChannelMixMode::Mono);
    let fp_b = fingerprint_samples(&song_b, sr, 2, &[], ChannelMixMode::Mono);
    assert!(fp_a.hashes.len() > 100);
    assert!(fp_b.hashes.len() > 100);

    // Slice song A starting at 3.2 s, overlay loud centered drum bursts, and
    // mask them out using MIDI hit timestamps.
    let offset_s = 3.2f64;
    let clip_dur_s = 6.0f64;
    let s0 = (offset_s * sr as f64) as usize * 2;
    let s1 = ((offset_s + clip_dur_s) * sr as f64) as usize * 2;
    let mut query_audio = song_a[s0..s1].to_vec();
    let hit_times: Vec<f64> = (0..8).map(|i| 0.35 + i as f64 * 0.7).collect();
    overlay_drum_hits(&mut query_audio, sr, 2, &hit_times);

    let query_fp = fingerprint_samples(&query_audio, sr, 2, &hit_times, ChannelMixMode::Mono);
    assert!(query_fp.masked_frames > 0);
    assert!(!query_fp.hashes.is_empty());

    let candidates = vec![
        ("song-a".to_string(), fp_a.hashes.as_slice()),
        ("song-b".to_string(), fp_b.hashes.as_slice()),
    ];
    let matched = match_fingerprint(
        &query_fp,
        &candidates,
        DEFAULT_MIN_MATCH_SCORE,
        DEFAULT_MIN_MATCH_CONFIDENCE,
    )
    .expect("should match song-a");
    assert_eq!(matched.song_id, "song-a");
    assert!(
        (matched.song_offset_s - offset_s).abs() < 0.25,
        "offset was {}, expected ~{offset_s}",
        matched.song_offset_s
    );
    assert!(matched.score >= DEFAULT_MIN_MATCH_SCORE);
    assert!(frame_duration_s() > 0.04 && frame_duration_s() < 0.05);
}

#[test]
fn fingerprint_rejects_unrelated_song_below_threshold() {
    let sr = 44_100u32;
    let song_a = synth_song(sr, 10.0, 0.0, 2);
    let song_c = synth_song(sr, 8.0, 277.0, 2);

    let fp_a = fingerprint_samples(&song_a, sr, 2, &[], ChannelMixMode::Mono);
    let fp_c = fingerprint_samples(&song_c, sr, 2, &[], ChannelMixMode::Mono);
    let candidates = vec![("song-a".to_string(), fp_a.hashes.as_slice())];
    assert!(match_fingerprint(&fp_c, &candidates, 25, 0.15).is_none());
}

#[test]
fn encode_and_decode_hashes_roundtrip_and_reject_corrupt_length() {
    let sr = 44_100u32;
    let song = synth_song(sr, 4.0, 0.0, 1);
    let fp = fingerprint_samples(&song, sr, 1, &[], ChannelMixMode::Mono);
    let blob = encode_hashes(&fp.hashes);
    assert_eq!(blob.len(), fp.hashes.len() * 8);
    let decoded = decode_hashes(&blob).unwrap();
    assert_eq!(decoded, fp.hashes);
    assert!(decode_hashes(&[1, 2, 3]).is_err());
}

#[test]
fn parse_acoustid_response_picks_highest_score_and_handles_errors() {
    let payload = br#"{
        "status": "ok",
        "results": [
            {
                "score": 0.72,
                "recordings": [{"id": "r1", "title": "Older Match", "artists": [{"name": "A"}]}]
            },
            {
                "score": 0.94,
                "recordings": [{"id": "r2", "title": "Back in Black", "artists": [{"name": "AC/DC"}]}]
            }
        ]
    }"#;
    let track = parse_acoustid_response(payload).unwrap();
    assert_eq!(track.title, "Back in Black");
    assert_eq!(track.artist.as_deref(), Some("AC/DC"));
    assert_eq!(track.recording_id.as_deref(), Some("r2"));
    assert!((track.score - 0.94).abs() < 1e-6);

    let err_payload = br#"{"status":"error","error":{"message":"invalid API key"}}"#;
    assert!(parse_acoustid_response(err_payload)
        .unwrap_err()
        .to_string()
        .contains("invalid API key"));
}
