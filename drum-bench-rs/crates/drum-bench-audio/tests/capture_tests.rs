//! Tests for USB audio device selection, crash-safe PCM-16 WAV streaming, and
//! Symphonia playback compatibility.

use drum_bench_audio::{
    decode_audio_file, list_input_devices, select_input_device, AudioCapture, CaptureWriterHandle,
    WavStreamWriter,
};
use std::f32::consts::PI;
use std::fs;
use std::time::Duration;
use tempfile::tempdir;

fn synth_sine_interleaved(sample_rate: u32, channels: u16, frames: usize, freq_hz: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels as usize);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let left = 0.5 * (2.0 * PI * freq_hz * t).sin();
        let right = 0.5 * (2.0 * PI * (freq_hz * 1.5) * t).sin();
        for ch in 0..channels {
            out.push(if ch == 0 { left } else { right });
        }
    }
    out
}

#[test]
fn select_input_device_prefers_explicit_then_midi_match_then_fingerprint_never_mic() {
    let devices = vec![
        "MacBook Air Microphone".to_string(),
        "TD-25".to_string(),
        "BlackHole 2ch".to_string(),
    ];

    // Explicit preference wins (case-insensitive exact, then substring).
    assert_eq!(
        select_input_device(&devices, Some("blackhole 2ch"), Some("TD-25")).as_deref(),
        Some("BlackHole 2ch")
    );
    assert_eq!(
        select_input_device(&devices, Some("macbook"), Some("TD-25")).as_deref(),
        Some("MacBook Air Microphone")
    );

    // No explicit pref -> match connected MIDI port name.
    assert_eq!(
        select_input_device(&devices, None, Some("Roland TD-25")).as_deref(),
        Some("TD-25")
    );

    // No explicit pref and unrelated MIDI port -> drum fingerprint match.
    assert_eq!(
        select_input_device(&devices, None, Some("Generic USB MIDI")).as_deref(),
        Some("TD-25")
    );

    // Only built-in mic present -> NEVER silently capture from it.
    let mic_only = vec!["MacBook Air Microphone".to_string()];
    assert_eq!(select_input_device(&mic_only, None, Some("Some Kit")), None);
    assert_eq!(select_input_device(&mic_only, None, Some("a")), None);
    assert_eq!(select_input_device(&[], None, None), None);

    // Generic "USB" audio device must NOT match an unrelated MIDI port.
    let generic_usb = vec!["USB".to_string(), "USB Audio".to_string()];
    assert_eq!(
        select_input_device(&generic_usb, None, Some("Generic USB MIDI")),
        None
    );

    // Explicit preferred device that is disconnected must NOT fall through.
    assert_eq!(
        select_input_device(&devices, Some("Missing Interface"), Some("Roland TD-25")),
        None
    );
}

#[test]
fn wav_writer_roundtrips_stereo_and_mono_via_symphonia() {
    let dir = tempdir().unwrap();

    for (name, sample_rate, channels, frames) in [
        ("stereo.wav", 44_100u32, 2u16, 4_410usize),
        ("mono.wav", 48_000u32, 1u16, 2_400usize),
    ] {
        let path = dir.path().join(name);
        let mut writer = WavStreamWriter::create(&path, "TD-25", sample_rate, channels).unwrap();
        let samples = synth_sine_interleaved(sample_rate, channels, frames, 440.0);
        let meter = writer.write_interleaved_f32(&samples).unwrap();
        assert!(meter.peak > 0.45 && meter.peak <= 0.51);
        assert!(meter.rms > 0.25);

        let info = writer.finalize().unwrap();
        assert_eq!(info.sample_rate, sample_rate);
        assert_eq!(info.channels, channels);
        assert_eq!(info.frames, frames as u64);
        assert!((info.duration_s - (frames as f64 / sample_rate as f64)).abs() < 1e-6);
        assert_eq!(info.bytes_written, 44 + (frames as u64) * (channels as u64) * 2);

        let decoded = decode_audio_file(&path).unwrap();
        assert_eq!(decoded.sample_rate, sample_rate);
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.samples.len(), frames * channels as usize);
        let max_err = decoded
            .samples
            .iter()
            .zip(samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.002, "max PCM-16 quantization error was {max_err}");
    }
}

#[test]
fn wav_writer_flush_header_is_playable_before_finalize() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("crash_safe.wav");
    let mut writer = WavStreamWriter::create(&path, "TD-25", 44_100, 2).unwrap();

    let chunk1 = synth_sine_interleaved(44_100, 2, 2_205, 220.0);
    writer.write_interleaved_f32(&chunk1).unwrap();
    writer.flush_header().unwrap();

    // Simulate process death after chunk 1: a fresh reader MUST decode valid audio.
    let mid = decode_audio_file(&path).unwrap();
    assert_eq!(mid.sample_rate, 44_100);
    assert_eq!(mid.channels, 2);
    assert_eq!(mid.samples.len(), chunk1.len());

    // Continue appending after flush_header() and verify both chunks survive.
    let chunk2 = synth_sine_interleaved(44_100, 2, 2_205, 440.0);
    writer.write_interleaved_f32(&chunk2).unwrap();
    let info = writer.finalize().unwrap();
    assert_eq!(info.frames, 4_410);

    let full = decode_audio_file(&path).unwrap();
    assert_eq!(full.samples.len(), chunk1.len() + chunk2.len());
}

#[test]
fn wav_writer_clamps_out_of_range_and_sanitizes_nan_inf() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("sanitize.wav");
    let mut writer = WavStreamWriter::create(&path, "TD-25", 44_100, 2).unwrap();
    let tricky = vec![2.5, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5, 0.25]; // trailing partial sample ignored
    let meter = writer.write_interleaved_f32(&tricky).unwrap();
    assert!((meter.peak - 1.0).abs() < 1e-6);
    let info = writer.finalize().unwrap();
    assert_eq!(info.frames, 3);

    let decoded = decode_audio_file(&path).unwrap();
    assert_eq!(decoded.samples.len(), 6);
    assert!((decoded.samples[0] - 1.0).abs() < 0.001);
    assert!((decoded.samples[1] + 1.0).abs() < 0.001);
    assert!(decoded.samples[2].abs() < 0.001); // NaN -> 0
    assert!(decoded.samples[3].abs() < 0.001); // +Inf -> 0
    assert!(decoded.samples[4].abs() < 0.001); // -Inf -> 0
    assert!((decoded.samples[5] - 0.5).abs() < 0.001);
}

#[test]
fn capture_writer_thread_streams_and_finalizes_cleanly() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("nested").join("streamed.wav");
    let (handle, tx, shared) =
        CaptureWriterHandle::start(&path, "TD-25", 44_100, 2, Duration::from_millis(50)).unwrap();

    for _ in 0..4 {
        let chunk = synth_sine_interleaved(44_100, 2, 1_102, 330.0);
        tx.send(chunk).unwrap();
    }
    drop(tx);

    let info = handle.finish().unwrap();
    assert_eq!(info.frames, 4 * 1_102);
    assert_eq!(info.dropped_chunks, 0);
    assert_eq!(shared.frames_written(), 4 * 1_102);
    assert!(!shared.is_active());
    assert!(shared.last_error().is_none());
    assert!(fs::metadata(&path).unwrap().len() == info.bytes_written);

    let decoded = decode_audio_file(&path).unwrap();
    assert_eq!(decoded.samples.len(), (4 * 1_102 * 2) as usize);
}

#[test]
fn list_input_devices_and_start_missing_device_are_headless_safe() {
    let _ = list_input_devices();
    let dir = tempdir().unwrap();
    let path = dir.path().join("missing.wav");
    let mut capture = AudioCapture::new();
    let err = capture
        .start(&path, Some("DEFINITELY_NONEXISTENT_DRUM_DEVICE_9999"), None)
        .unwrap_err();
    assert!(err.to_string().contains("DEFINITELY_NONEXISTENT_DRUM_DEVICE_9999"));
    assert!(!capture.is_recording());
    assert!(capture.stop().is_none());
}

#[test]
fn wav_writer_drop_without_finalize_stays_decodable() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("dropped.wav");
    {
        let mut writer = WavStreamWriter::create(&path, "TD-25", 44_100, 2).unwrap();
        let samples = synth_sine_interleaved(44_100, 2, 1_102, 440.0);
        writer.write_interleaved_f32(&samples).unwrap();
        // Dropped without calling finalize().
    }
    let decoded = decode_audio_file(&path).unwrap();
    assert_eq!(decoded.sample_rate, 44_100);
    assert_eq!(decoded.channels, 2);
    assert_eq!(decoded.samples.len(), 1_102 * 2);
}

#[test]
fn capture_writer_flushes_header_periodically_and_finishes_even_if_tx_held() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("periodic.wav");
    let (handle, tx, shared) =
        CaptureWriterHandle::start(&path, "TD-25", 44_100, 2, Duration::from_millis(40)).unwrap();

    let chunk = synth_sine_interleaved(44_100, 2, 2_205, 440.0);
    tx.send(chunk.clone()).unwrap();
    // Empty chunk must not clobber meter peak/rms.
    tx.send(Vec::new()).unwrap();
    std::thread::sleep(Duration::from_millis(320));

    // File must already be readable mid-stream before finish().
    let mid = decode_audio_file(&path).unwrap();
    assert_eq!(mid.samples.len(), chunk.len());
    assert!(shared.meter().peak > 0.45);

    // Deliberately keep `tx` alive while calling finish(): shutdown flag
    // guarantees it returns cleanly without hanging.
    let info = handle.finish().unwrap();
    assert_eq!(info.frames, 2_205);
    assert!(!shared.is_active());
    drop(tx);
}
