//! Integration tests for decode, WSOLA time-stretching, playback state and
//! the optional CPAL output wrapper. All tests are deterministic and run
//! headlessly; WAV fixtures are generated at runtime in temp directories.

use drum_bench_audio::output::OutputBackendStatus;
use drum_bench_audio::{
    decode_audio_file, time_stretch, AudioError, AudioOutput, DecodedAudio, PlaybackController,
};
use std::f32::consts::TAU;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

fn write_pcm16_wav(path: &Path, channels: u16, sample_rate: u32, samples: &[f32]) {
    assert_eq!(samples.len() % channels as usize, 0);
    let data_len = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let int = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        bytes.extend_from_slice(&int.to_le_bytes());
    }
    let mut file = File::create(path).unwrap();
    file.write_all(&bytes).unwrap();
}

fn sine(rate: u32, duration_s: f32, freq: f32, amplitude: f32) -> Vec<f32> {
    let frames = (rate as f32 * duration_s).round() as usize;
    (0..frames)
        .map(|i| {
            let t = i as f32 / rate as f32;
            (TAU * freq * t).sin() * amplitude
        })
        .collect()
}

fn write_temp_wav(dir: &Path, name: &str, channels: u16, rate: u32, samples: &[f32]) -> PathBuf {
    let path = dir.join(name);
    write_pcm16_wav(&path, channels, rate, samples);
    path
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Estimate frequency via rising zero-crossings inside a mid-track slice.
fn zero_crossing_frequency(samples: &[f32], sample_rate: u32) -> f32 {
    let mut crossings = 0usize;
    for pair in samples.windows(2) {
        if pair[0] <= 0.0 && pair[1] > 0.0 {
            crossings += 1;
        }
    }
    let seconds = samples.len() as f32 / sample_rate as f32;
    crossings as f32 / seconds
}

/// Single-bin DFT magnitude (Goertzel-style) for a target frequency.
fn dft_magnitude(samples: &[f32], sample_rate: u32, freq: f32) -> f32 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let omega = std::f64::consts::TAU * freq as f64 / sample_rate as f64;
    for (i, sample) in samples.iter().enumerate() {
        let angle = omega * i as f64;
        re += *sample as f64 * angle.cos();
        im -= *sample as f64 * angle.sin();
    }
    ((re * re + im * im).sqrt() / samples.len().max(1) as f64) as f32
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

#[test]
fn decodes_generated_mono_pcm16_wav_metadata_and_samples() {
    let dir = tempfile::tempdir().unwrap();
    let rate = 8_000u32;
    let input = sine(rate, 0.5, 440.0, 0.5);
    let path = write_temp_wav(dir.path(), "mono.wav", 1, rate, &input);
    let audio = decode_audio_file(&path).unwrap();
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.sample_rate, rate);
    assert_eq!(audio.frames(), 4_000);
    assert_eq!(audio.samples.len(), 4_000);
    assert!((audio.duration_s - 0.5).abs() < 1.0e-4);
    assert!((audio.info().duration_s - 0.5).abs() < 1.0e-4);
    assert!(!audio.is_empty());
    // PCM16 quantization tolerance.
    for index in [0usize, 1, 100, 1234, 3999] {
        assert!(
            (audio.samples[index] - input[index]).abs() < 1.0e-3,
            "mono sample mismatch at {index}: {} vs {}",
            audio.samples[index],
            input[index]
        );
    }
}

#[test]
fn decodes_generated_stereo_pcm16_wav_and_helpers() {
    let dir = tempfile::tempdir().unwrap();
    let rate = 16_000u32;
    let frames = 3_200usize;
    let mut interleaved = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / rate as f32;
        interleaved.push((TAU * 440.0 * t).sin() * 0.4); // left
        interleaved.push((TAU * 880.0 * t).sin() * 0.25); // right
    }
    let path = write_temp_wav(dir.path(), "stereo.wav", 2, rate, &interleaved);
    let audio = decode_audio_file(&path).unwrap();
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.sample_rate, rate);
    assert_eq!(audio.frames(), frames);
    assert_eq!(audio.samples.len(), frames * 2);
    assert!((audio.duration_s - 0.2).abs() < 1.0e-4);
    // Left and right channels carry distinct signals.
    let left: Vec<f32> = audio.samples.iter().step_by(2).copied().collect();
    let right: Vec<f32> = audio.samples.iter().skip(1).step_by(2).copied().collect();
    assert!(rms(&left) > 0.2 && rms(&right) > 0.12);
    assert!(rms(&left) > rms(&right));
    assert!((audio.sample(100, 0) - interleaved[200]).abs() < 1.0e-3);
    assert!((audio.sample(100, 1) - interleaved[201]).abs() < 1.0e-3);
    assert_eq!(audio.sample(frames + 10, 0), 0.0);
    assert_eq!(audio.sample(0, 5), 0.0);
    let mono = audio.to_mono();
    assert_eq!(mono.len(), frames);
    assert!((mono[0] - 0.0).abs() < 1.0e-3);
}

#[test]
fn decode_reports_missing_invalid_and_unsupported_files_cleanly() {
    let dir = tempfile::tempdir().unwrap();

    let missing = dir.path().join("does-not-exist.wav");
    let error = decode_audio_file(&missing).unwrap_err();
    assert!(matches!(error, AudioError::Io(_)), "{error:?}");
    assert!(error.to_string().contains("Could not open"));

    let unsupported = dir.path().join("notes.xyz");
    std::fs::write(&unsupported, b"not audio data at all").unwrap();
    let error = decode_audio_file(&unsupported).unwrap_err();
    assert!(
        matches!(
            error,
            AudioError::UnsupportedFormat(_) | AudioError::Decode(_)
        ),
        "{error:?}"
    );

    let corrupt = dir.path().join("corrupt.wav");
    std::fs::write(&corrupt, b"RIFF\x10\x00\x00\x00WAVEjunkjunk").unwrap();
    let error = decode_audio_file(&corrupt).unwrap_err();
    assert!(
        matches!(
            error,
            AudioError::Decode(_) | AudioError::UnsupportedFormat(_) | AudioError::Io(_)
        ),
        "{error:?}"
    );

    let empty = dir.path().join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    assert!(decode_audio_file(&empty).is_err());

    // Opening a directory should fail cleanly too.
    assert!(decode_audio_file(dir.path()).is_err());
}

#[test]
fn decoded_audio_constructor_validates_shape() {
    assert!(matches!(
        DecodedAudio::from_samples(vec![0.1], 2, 44_100),
        Err(AudioError::Decode(_))
    ));
    assert!(matches!(
        DecodedAudio::from_samples(vec![0.1], 0, 44_100),
        Err(AudioError::Decode(_))
    ));
    assert!(matches!(
        DecodedAudio::from_samples(vec![0.1], 1, 0),
        Err(AudioError::Decode(_))
    ));
    let ok = DecodedAudio::from_samples(vec![0.1, 0.2, 0.3, 0.4], 2, 1000).unwrap();
    assert_eq!(ok.frames(), 2);
    assert!((ok.duration_s - 0.002).abs() < 1.0e-9);
}

// ---------------------------------------------------------------------------
// Time stretch (WSOLA)
// ---------------------------------------------------------------------------

#[test]
fn wsola_preserves_duration_amplitude_and_pitch_at_practice_speeds() {
    let rate = 16_000u32;
    let input_samples = sine(rate, 1.0, 440.0, 0.5);
    let input = DecodedAudio::from_samples(input_samples, 1, rate).unwrap();

    for speed in [0.5f64, 0.75, 1.0, 1.25, 1.5] {
        let output = time_stretch(&input, speed).unwrap();
        assert_eq!(output.channels, 1);
        assert_eq!(output.sample_rate, rate);
        let expected_duration = 1.0 / speed;
        assert!(
            (output.duration_s - expected_duration).abs() < 0.002,
            "speed {speed}: duration {} expected {expected_duration}",
            output.duration_s
        );
        assert!((output.samples.len() as f64 / rate as f64 - expected_duration).abs() < 0.002);

        if (speed - 1.0).abs() < 1.0e-9 {
            assert_eq!(output.samples, input.samples);
            continue;
        }

        // Ignore edges where frames fade in/out.
        let margin = (output.samples.len() as f32 * 0.1) as usize;
        let middle = &output.samples[margin..output.samples.len() - margin];
        let rms_value = rms(middle);
        // 0.5 amplitude sine has RMS ~0.3536. WSOLA overlap-add should stay
        // within a few percent of unity gain.
        assert!(
            (rms_value - 0.3536).abs() < 0.04,
            "speed {speed}: RMS {rms_value} drifted from expected 0.3536"
        );
        let measured = zero_crossing_frequency(middle, rate);
        assert!(
            (measured - 440.0).abs() < 20.0,
            "speed {speed}: zero-crossing frequency {measured} Hz not ~440 Hz"
        );
        let mag_440 = dft_magnitude(middle, rate, 440.0);
        let mag_660 = dft_magnitude(middle, rate, 660.0);
        let mag_220 = dft_magnitude(middle, rate, 220.0);
        assert!(
            mag_440 > mag_660 * 8.0 && mag_440 > mag_220 * 8.0,
            "speed {speed}: DFT 440Hz={mag_440}, 660Hz={mag_660}, 220Hz={mag_220}"
        );
    }
}

#[test]
fn wsola_is_deterministic_stereo_safe_and_validates_speed() {
    let rate = 8_000u32;
    let frames = 2_000usize;
    let mut interleaved = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / rate as f32;
        interleaved.push((TAU * 300.0 * t).sin() * 0.4);
        interleaved.push((TAU * 500.0 * t).sin() * 0.3);
    }
    let stereo = DecodedAudio::from_samples(interleaved, 2, rate).unwrap();
    let first = time_stretch(&stereo, 0.75).unwrap();
    let second = time_stretch(&stereo, 0.75).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.channels, 2);
    assert_eq!(first.samples.len() % 2, 0);
    assert!((first.duration_s - (stereo.duration_s / 0.75)).abs() < 0.002);
    let left_rms = rms(&first.samples.iter().step_by(2).copied().collect::<Vec<_>>());
    let right_rms = rms(&first
        .samples
        .iter()
        .skip(1)
        .step_by(2)
        .copied()
        .collect::<Vec<_>>());
    assert!(left_rms > 0.15, "left RMS {left_rms}");
    assert!(right_rms > 0.1, "right RMS {right_rms}");

    for bad in [0.49, 1.51, 0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = time_stretch(&stereo, bad).unwrap_err();
        assert!(
            matches!(error, AudioError::UnsupportedSpeed(_)),
            "speed {bad}: {error:?}"
        );
    }

    let empty = DecodedAudio::from_samples(Vec::new(), 1, rate).unwrap();
    let stretched = time_stretch(&empty, 0.5).unwrap();
    assert!(stretched.is_empty());
    assert_eq!(stretched.duration_s, 0.0);
}

// ---------------------------------------------------------------------------
// Playback controller (pure)
// ---------------------------------------------------------------------------

fn constant_audio(rate: u32, duration_s: usize, channels: u16, value: f32) -> DecodedAudio {
    let frames = rate as usize * duration_s;
    DecodedAudio::from_samples(vec![value; frames * channels as usize], channels, rate).unwrap()
}

#[test]
fn playback_transport_play_pause_stop_seek_and_finish() {
    let audio = constant_audio(1_000, 1, 1, 0.25);
    let mut controller = PlaybackController::new(audio);
    assert_eq!(controller.duration_s(), 1.0);
    assert!(!controller.is_playing());

    // Paused rendering is silent.
    let mut buffer = vec![9.0f32; 100];
    controller.render_into(&mut buffer, 1);
    assert!(buffer.iter().all(|sample| *sample == 0.0));

    controller.play();
    assert!(controller.is_playing());
    let rendered = controller.render_mono(100);
    assert_eq!(rendered.len(), 100);
    assert!(rendered
        .iter()
        .all(|sample| (*sample - 0.25).abs() < 1.0e-6));
    assert!((controller.position_s() - 0.1).abs() < 1.0e-4);

    controller.pause();
    let paused = controller.render_mono(50);
    assert!(paused.iter().all(|sample| *sample == 0.0));
    assert!((controller.position_s() - 0.1).abs() < 1.0e-4);

    controller.play();
    let _ = controller.render_mono(100);
    assert!((controller.position_s() - 0.2).abs() < 1.0e-4);

    controller.seek_s(0.5);
    assert!((controller.position_s() - 0.5).abs() < 1.0e-4);
    controller.seek_s(-10.0);
    assert_eq!(controller.position_s(), 0.0);
    controller.seek_s(99.0);
    assert!((controller.position_s() - 1.0).abs() < 1.0e-4);

    // Playing past the end stops and marks finished.
    controller.seek_s(0.95);
    controller.play();
    let tail = controller.render_mono(100);
    assert_eq!(tail.len(), 100);
    assert!(!controller.is_playing());
    assert!(controller.is_finished());
    assert!((controller.position_s() - 1.0).abs() < 1.0e-4);
    assert!(tail[0..50]
        .iter()
        .all(|sample| (*sample - 0.25).abs() < 1.0e-6));
    assert!(tail[50..].iter().all(|sample| *sample == 0.0));

    // Play after finish restarts from the beginning.
    controller.play();
    assert!(controller.is_playing());
    assert!(!controller.is_finished());
    assert_eq!(controller.position_s(), 0.0);
    let restarted = controller.render_mono(10);
    assert!(restarted
        .iter()
        .all(|sample| (*sample - 0.25).abs() < 1.0e-6));

    controller.stop();
    assert!(!controller.is_playing());
    assert_eq!(controller.position_s(), 0.0);
}

#[test]
fn playback_volume_clamps_and_scales_samples() {
    let mut controller = PlaybackController::new(constant_audio(1_000, 1, 1, 0.5));
    controller.play();

    controller.set_volume(2.0);
    assert_eq!(controller.volume(), 1.0);
    controller.set_volume(-1.0);
    assert_eq!(controller.volume(), 0.0);
    let silent = controller.render_mono(10);
    assert!(silent.iter().all(|sample| *sample == 0.0));

    controller.set_volume(0.5);
    assert_eq!(controller.volume(), 0.5);
    let half = controller.render_mono(10);
    assert!(half.iter().all(|sample| (*sample - 0.25).abs() < 1.0e-6));

    controller.set_volume(f32::NAN);
    assert_eq!(controller.volume(), 0.0);
    controller.set_volume(f32::INFINITY);
    assert_eq!(controller.volume(), 1.0);
}

#[test]
fn playback_channel_mapping_mono_stereo() {
    // Stereo source: [0.2, 0.8], [0.4, -0.4]
    let stereo = DecodedAudio::from_samples(vec![0.2, 0.8, 0.4, -0.4], 2, 1_000).unwrap();
    let mut controller = PlaybackController::new(stereo);
    controller.play();
    let rendered = controller.render_stereo(2);
    assert_eq!(rendered, vec![0.2, 0.8, 0.4, -0.4]);

    controller.seek_s(0.0);
    controller.play();
    let mono = controller.render_mono(2);
    assert!((mono[0] - 0.5).abs() < 1.0e-6);
    assert!((mono[1] - 0.0).abs() < 1.0e-6);

    // Mono source duplicates into stereo.
    let mono_source = DecodedAudio::from_samples(vec![0.3, -0.1], 1, 1_000).unwrap();
    let mut mono_controller = PlaybackController::new(mono_source);
    mono_controller.play();
    let stereo_out = mono_controller.render_stereo(2);
    assert_eq!(stereo_out, vec![0.3, 0.3, -0.1, -0.1]);
}

#[test]
fn playback_loop_seconds_map_to_stretched_timeline_and_wrap() {
    let rate = 1_000u32;
    let audio = constant_audio(rate, 4, 1, 0.5);
    let mut controller = PlaybackController::new(audio);

    assert!(controller.set_speed(0.5).is_ok());
    assert_eq!(controller.speed(), 0.5);
    assert!((controller.stretched_duration_s() - 8.0).abs() < 0.02);

    // Loop 1.0s..2.0s in original seconds -> 2.0s..4.0s in stretched
    // (0.5x) timeline: frames 2000..4000 at 1 kHz.
    controller.set_loop_range(1.0, 2.0);
    controller.set_loop_enabled(true);
    assert!(controller.loop_active());
    controller.seek_s(1.5);
    assert!((controller.position_s() - 1.5).abs() < 0.002);
    assert_eq!(controller.position_frame(), 3_000);

    controller.play();
    // 1500 stretched frames = 1.5s stretched = 0.75s original. Starting at
    // 1.5s original: reaches loop end at 2.0s after 1000 frames, wraps to
    // loop start (1.0s), and plays 500 more frames -> 1.25s original.
    let rendered = controller.render_mono(1_500);
    assert!(controller.is_playing());
    assert!(
        (controller.position_s() - 1.25).abs() < 0.002,
        "position {} frames {}",
        controller.position_s(),
        controller.position_frame()
    );
    assert!(rendered.iter().all(|sample| *sample > 0.01));

    // Setting loop points stays ordered and clamped.
    controller.set_loop_range(99.0, -5.0);
    assert_eq!(controller.loop_range_s(), (0.0, 4.0));
    controller.set_loop_start_s(3.0);
    assert_eq!(controller.loop_range_s(), (3.0, 4.0));
    controller.set_loop_end_s(0.5);
    assert_eq!(controller.loop_range_s(), (0.0, 0.5));
    controller.set_loop_range(2.0, 2.0);
    assert!(!controller.loop_active());

    // Invalid/empty range falls back to normal end-of-track behavior.
    controller.set_loop_enabled(true);
    controller.seek_s(3.9);
    controller.play();
    let _ = controller.render_mono(500);
    assert!(!controller.is_playing());
    assert!(controller.is_finished());
}

#[test]
fn playback_speed_change_preserves_original_position_and_rejects_bad_speed() {
    let rate = 1_000u32;
    let audio = constant_audio(rate, 2, 1, 0.25);
    let mut controller = PlaybackController::new(audio);
    controller.seek_s(1.0);
    assert_eq!(controller.position_frame(), 1_000);

    controller.set_speed(0.5).unwrap();
    assert_eq!(controller.speed(), 0.5);
    assert!((controller.stretched_duration_s() - 4.0).abs() < 0.02);
    assert!((controller.position_s() - 1.0).abs() < 0.002);
    assert_eq!(controller.position_frame(), 2_000);

    controller.set_speed(1.5).unwrap();
    assert!((controller.position_s() - 1.0).abs() < 0.002);
    assert!((controller.stretched_duration_s() - 2.0 / 1.5).abs() < 0.02);

    let before_speed = controller.speed();
    let before_frames = controller.position_frame();
    let error = controller.set_speed(2.0).unwrap_err();
    assert!(matches!(error, AudioError::UnsupportedSpeed(_)));
    assert_eq!(controller.speed(), before_speed);
    assert_eq!(controller.position_frame(), before_frames);

    // Same speed is a no-op.
    controller.set_speed(before_speed).unwrap();
    assert_eq!(controller.speed(), before_speed);

    // Deterministic rendering across identical controllers.
    let audio = constant_audio(1_000, 2, 2, 0.3);
    let mut left = PlaybackController::new(audio.clone());
    let mut right = PlaybackController::new(audio);
    for c in [&mut left, &mut right] {
        c.set_speed(0.75).unwrap();
        c.set_volume(0.4);
        c.play();
    }
    let a = left.render_stereo(777);
    let b = right.render_stereo(777);
    assert_eq!(a, b);
    assert_eq!(left.snapshot(), right.snapshot());
}

// ---------------------------------------------------------------------------
// Optional CPAL output wrapper
// ---------------------------------------------------------------------------

#[test]
fn audio_output_loads_headlessly_and_play_failure_is_graceful_if_no_device() {
    let mut output = AudioOutput::new();
    assert_eq!(output.status(), &OutputBackendStatus::NotOpened);
    assert!(!output.has_device());
    assert!(!output.snapshot().has_audio);

    let audio = constant_audio(8_000, 1, 1, 0.5);
    output.load_audio(audio, 0.75).unwrap();
    let snapshot = output.snapshot();
    assert!(snapshot.has_audio);
    assert_eq!(snapshot.speed, 0.75);
    assert!((snapshot.duration_s - 1.0).abs() < 0.01);
    assert!((snapshot.stretched_duration_s - 1.0 / 0.75).abs() < 0.02);
    assert_eq!(output.status(), &OutputBackendStatus::NotOpened);

    output.set_volume(3.0);
    assert_eq!(output.snapshot().volume, 1.0);
    output.set_loop_range(0.2, 0.8);
    output.set_loop_enabled(true);
    let snapshot = output.snapshot();
    assert_eq!((snapshot.loop_start_s, snapshot.loop_end_s), (0.2, 0.8));
    assert!(snapshot.loop_active);
    output.seek_s(0.4);
    assert!((output.snapshot().position_s - 0.4).abs() < 0.01);

    // Invalid speed rejected before touching state.
    assert!(matches!(
        output.set_speed(2.0),
        Err(AudioError::UnsupportedSpeed(_))
    ));
    assert!(matches!(
        output.load_audio(constant_audio(8_000, 1, 1, 0.5), 0.1),
        Err(AudioError::UnsupportedSpeed(_))
    ));

    // Opening the real device either works or returns a clear error; must not
    // panic in a headless environment.
    match output.play() {
        Ok(()) => {
            assert!(output.has_device());
            assert!(matches!(output.status(), OutputBackendStatus::Ready(_)));
            assert!(output.snapshot().playing);
            output.pause();
            assert!(!output.snapshot().playing);
        }
        Err(error) => {
            assert!(!error.to_string().is_empty());
            assert!(matches!(
                output.status(),
                OutputBackendStatus::Unavailable(_)
            ));
            assert!(!output.snapshot().playing);
        }
    }
    output.stop();
    assert!(!output.snapshot().playing);
}
