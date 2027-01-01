//! Pure, deterministic playback state and buffer rendering.
//!
//! [`PlaybackController`] owns the original track, the current time-stretched
//! copy and all transport state. It performs no I/O and never touches an audio
//! device, so tests can drive rendering in fixed-size blocks and assert exact
//! positions, loop wraps and sample values.

use crate::decode::{DecodedAudio, TrackInfo};
use crate::error::AudioError;
use crate::stretch::{time_stretch, validate_speed, MAX_SPEED, MIN_SPEED};
use std::sync::Arc;

/// Minimum playback volume (silent).
pub const VOLUME_MIN: f32 = 0.0;
/// Maximum playback volume (unity gain).
pub const VOLUME_MAX: f32 = 1.0;

/// Clamp a requested volume into the supported range; non-finite values
/// become silence rather than propagating NaN into the mixer.
pub fn clamp_volume(volume: f32) -> f32 {
    if volume.is_nan() {
        0.0
    } else {
        volume.clamp(VOLUME_MIN, VOLUME_MAX)
    }
}

/// Shared, cloneable snapshot of playback state (for GUI/status displays).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackSnapshot {
    pub has_audio: bool,
    pub playing: bool,
    pub finished: bool,
    pub speed: f64,
    pub volume: f32,
    /// Playback position mapped back to original (un-stretched) seconds.
    pub position_s: f64,
    /// Original track duration in seconds.
    pub duration_s: f64,
    /// Current stretched duration in seconds (`duration_s / speed`).
    pub stretched_duration_s: f64,
    pub loop_enabled: bool,
    pub loop_start_s: f64,
    pub loop_end_s: f64,
    /// True when looping is enabled and the start/end range is non-empty.
    pub loop_active: bool,
    pub channels: u16,
    pub sample_rate: u32,
    pub frames: usize,
}

/// Pure playback state machine plus deterministic block renderer.
#[derive(Debug, Clone)]
pub struct PlaybackController {
    original: Arc<DecodedAudio>,
    stretched: Arc<DecodedAudio>,
    speed: f64,
    /// Current frame index into `stretched`.
    pos_frames: usize,
    playing: bool,
    finished: bool,
    volume: f32,
    loop_enabled: bool,
    loop_start_s: f64,
    loop_end_s: f64,
}

impl PlaybackController {
    /// Create a controller at speed 1.0, paused at the start.
    pub fn new(audio: DecodedAudio) -> Self {
        let duration_s = audio.duration_s;
        let stretched = Arc::new(audio.clone());
        Self {
            original: Arc::new(audio),
            stretched,
            speed: 1.0,
            pos_frames: 0,
            playing: false,
            finished: false,
            volume: 1.0,
            loop_enabled: false,
            loop_start_s: 0.0,
            loop_end_s: duration_s,
        }
    }

    /// A silent controller with no track loaded (used by the output wrapper
    /// before any audio file is imported).
    pub fn silent() -> Self {
        Self::new(DecodedAudio {
            samples: Vec::new(),
            channels: 1,
            sample_rate: 44_100,
            duration_s: 0.0,
        })
    }

    /// Replace the loaded track at `speed`, resetting transport and loop
    /// points while preserving volume. The stretched buffer is computed by
    /// the caller (outside any audio callback lock).
    pub fn replace_audio(
        &mut self,
        original: Arc<DecodedAudio>,
        speed: f64,
        stretched: Arc<DecodedAudio>,
    ) {
        self.original = original;
        self.stretched = stretched;
        self.speed = speed;
        self.pos_frames = 0;
        self.playing = false;
        self.finished = false;
        self.loop_enabled = false;
        self.loop_start_s = 0.0;
        self.loop_end_s = self.duration_s();
    }

    /// Load a decoded track, stretching to the current speed. Resets transport
    /// and loop range to the whole track.
    pub fn load_audio(&mut self, audio: DecodedAudio, speed: f64) -> Result<(), AudioError> {
        validate_speed(speed)?;
        let stretched = Arc::new(time_stretch(&audio, speed)?);
        self.replace_audio(Arc::new(audio), speed, stretched);
        Ok(())
    }

    /// Clone of the original (un-stretched) buffer handle.
    pub fn original_arc(&self) -> Arc<DecodedAudio> {
        Arc::clone(&self.original)
    }

    /// Clone of the current stretched buffer handle.
    pub fn stretched_arc(&self) -> Arc<DecodedAudio> {
        Arc::clone(&self.stretched)
    }

    /// Apply a stretched buffer that was prepared outside the lock. Maps the
    /// current original-time position onto the new stretched timeline.
    pub fn apply_stretched(&mut self, speed: f64, stretched: Arc<DecodedAudio>) {
        let original_position = self.position_s();
        let was_finished_at_end = self.finished && original_position >= self.duration_s() - 1.0e-9;
        self.speed = speed;
        self.stretched = stretched;
        self.pos_frames = self.original_to_stretched_frames(original_position);
        if was_finished_at_end {
            self.pos_frames = self.stretched.frames();
            self.finished = true;
        } else {
            self.finished = false;
        }
    }

    /// Metadata for the loaded (un-stretched) track.
    pub fn track_info(&self) -> TrackInfo {
        self.original.info()
    }

    /// True when a non-empty track is loaded.
    pub fn has_audio(&self) -> bool {
        !self.stretched.is_empty()
    }

    /// Original (un-stretched) track duration in seconds.
    pub fn duration_s(&self) -> f64 {
        self.original.duration_s
    }

    /// Stretched duration in seconds (`duration_s / speed`).
    pub fn stretched_duration_s(&self) -> f64 {
        self.stretched.duration_s
    }

    /// Current playback speed in the supported 0.5x–1.5x range.
    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// Current volume in `[0.0, 1.0]`.
    pub fn volume(&self) -> f32 {
        self.volume
    }

    /// Playback position in original (un-stretched) seconds.
    pub fn position_s(&self) -> f64 {
        let rate = self.original.sample_rate;
        if rate == 0 || self.speed <= 0.0 {
            return 0.0;
        }
        let seconds = self.pos_frames as f64 / rate as f64 * self.speed;
        seconds.clamp(0.0, self.duration_s())
    }

    /// Position in the stretched buffer's timeline, in seconds.
    pub fn position_stretched_s(&self) -> f64 {
        let rate = self.stretched.sample_rate;
        if rate == 0 {
            0.0
        } else {
            (self.pos_frames as f64 / rate as f64).clamp(0.0, self.stretched_duration_s())
        }
    }

    /// Current stretched frame index (exposed for deterministic tests).
    pub fn position_frame(&self) -> usize {
        self.pos_frames
    }

    pub fn is_playing(&self) -> bool {
        self.playing
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn is_loop_enabled(&self) -> bool {
        self.loop_enabled
    }

    pub fn loop_start_s(&self) -> f64 {
        self.loop_start_s
    }

    pub fn loop_end_s(&self) -> f64 {
        self.loop_end_s
    }

    /// Loop range in original seconds, ordered with `start <= end`.
    pub fn loop_range_s(&self) -> (f64, f64) {
        (self.loop_start_s, self.loop_end_s)
    }

    /// True when looping is enabled and the selected range is non-empty.
    pub fn loop_active(&self) -> bool {
        self.loop_enabled && self.loop_frame_bounds().is_some()
    }

    /// Start or resume playback. If the track previously finished (and is not
    /// actively looping), playback restarts from the beginning.
    pub fn play(&mut self) {
        if !self.has_audio() {
            return;
        }
        if self.finished || self.pos_frames >= self.stretched.frames() {
            if self.loop_frame_bounds().is_some() {
                self.pos_frames = self.loop_start_frame();
            } else {
                self.pos_frames = 0;
            }
            self.finished = false;
        }
        self.playing = true;
    }

    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Toggle between playing and paused (does not stop/rewind).
    pub fn toggle_play(&mut self) {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
    }

    /// Stop playback and rewind to 0.
    pub fn stop(&mut self) {
        self.playing = false;
        self.pos_frames = 0;
        self.finished = false;
    }

    /// Seek to a position in original (un-stretched) seconds. Keeps the
    /// current play/pause state.
    pub fn seek_s(&mut self, seconds: f64) {
        if seconds.is_nan() {
            return;
        }
        let duration = self.duration_s();
        let clamped = seconds.clamp(0.0, duration);
        self.pos_frames = self.original_to_stretched_frames(clamped);
        self.finished = false;
    }

    /// Change playback speed, recomputing the stretched buffer synchronously
    /// while preserving the current original-time position.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), AudioError> {
        validate_speed(speed)?;
        if (speed - self.speed).abs() < 1.0e-9 {
            return Ok(());
        }
        let stretched = Arc::new(time_stretch(&self.original, speed)?);
        self.apply_stretched(speed, stretched);
        Ok(())
    }

    /// Set volume, clamped to `[0.0, 1.0]`.
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = clamp_volume(volume);
    }

    /// Enable or disable looping over the saved loop range.
    pub fn set_loop_enabled(&mut self, enabled: bool) {
        self.loop_enabled = enabled;
    }

    /// Set loop points in original seconds, clamped to the track duration and
    /// kept ordered (`start <= end`).
    pub fn set_loop_range(&mut self, start_s: f64, end_s: f64) {
        let duration = self.duration_s();
        let a = clamp_loop_point(start_s, duration);
        let b = clamp_loop_point(end_s, duration);
        if a <= b {
            self.loop_start_s = a;
            self.loop_end_s = b;
        } else {
            self.loop_start_s = b;
            self.loop_end_s = a;
        }
    }

    /// Set loop start in original seconds, clamped to `[0, duration]`. If the
    /// new start is past the current end, the end extends to the track end (or
    /// start when start is at the very end).
    pub fn set_loop_start_s(&mut self, start_s: f64) {
        let duration = self.duration_s();
        let start = clamp_loop_point(start_s, duration);
        self.loop_start_s = start;
        if self.loop_end_s < start {
            self.loop_end_s = duration.max(start);
        }
    }

    /// Set loop end in original seconds, clamped to `[0, duration]`. If the
    /// new end is before the current start, the start moves to 0.
    pub fn set_loop_end_s(&mut self, end_s: f64) {
        let duration = self.duration_s();
        let end = clamp_loop_point(end_s, duration);
        self.loop_end_s = end;
        if self.loop_start_s > end {
            self.loop_start_s = 0.0;
        }
    }

    /// Snapshot of state for UI/status and shared playback wrappers.
    pub fn snapshot(&self) -> PlaybackSnapshot {
        PlaybackSnapshot {
            has_audio: self.has_audio(),
            playing: self.playing,
            finished: self.finished,
            speed: self.speed,
            volume: self.volume,
            position_s: self.position_s(),
            duration_s: self.duration_s(),
            stretched_duration_s: self.stretched_duration_s(),
            loop_enabled: self.loop_enabled,
            loop_start_s: self.loop_start_s,
            loop_end_s: self.loop_end_s,
            loop_active: self.loop_active(),
            channels: self.original.channels,
            sample_rate: self.original.sample_rate,
            frames: self.original.frames(),
        }
    }

    fn original_to_stretched_frames(&self, seconds: f64) -> usize {
        let rate = self.stretched.sample_rate as f64;
        let total = self.stretched.frames();
        if rate <= 0.0 || self.speed <= 0.0 || total == 0 {
            return 0;
        }
        let frames = (seconds.clamp(0.0, self.duration_s()) * rate / self.speed).round();
        (frames.max(0.0) as usize).min(total)
    }

    fn loop_start_frame(&self) -> usize {
        self.original_to_stretched_frames(self.loop_start_s)
    }

    fn loop_end_frame(&self) -> usize {
        self.original_to_stretched_frames(self.loop_end_s)
    }

    /// Effective stretched-frame loop bounds when looping can actually wrap.
    fn loop_frame_bounds(&self) -> Option<(usize, usize)> {
        if !self.loop_enabled || self.stretched.is_empty() {
            return None;
        }
        if !(self.loop_end_s > self.loop_start_s + 1.0e-9) {
            return None;
        }
        let start = self.loop_start_frame();
        let end = self.loop_end_frame();
        if end > start {
            Some((start, end))
        } else {
            None
        }
    }

    /// Render `out.len() / out_channels` interleaved frames into `out`.
    ///
    /// Mono sources are duplicated to all output channels; stereo and
    /// multi-channel sources map the first channels (and average down to mono
    /// when `out_channels == 1`). Output is zeroed when paused, stopped or out
    /// of audio. Loops wrap within the requested block; reaching the end of a
    /// non-looping track stops playback and marks it finished.
    pub fn render_into(&mut self, out: &mut [f32], out_channels: u16) {
        out.fill(0.0);
        if out_channels == 0 || !self.playing || self.stretched.is_empty() {
            return;
        }
        let output_channels = out_channels as usize;
        let output_frames = out.len() / output_channels;
        let total_frames = self.stretched.frames();
        let loop_bounds = self.loop_frame_bounds();
        let mut generated = 0usize;

        while generated < output_frames {
            if let Some((_, loop_end)) = loop_bounds {
                if self.pos_frames >= loop_end {
                    self.pos_frames = self.loop_start_frame();
                }
            }
            if self.pos_frames >= total_frames {
                self.playing = false;
                self.finished = true;
                break;
            }
            let boundary = match loop_bounds {
                Some((_, loop_end)) if self.pos_frames < loop_end => loop_end,
                _ => total_frames,
            };
            let available = boundary.saturating_sub(self.pos_frames).max(1);
            let chunk = available.min(output_frames - generated);
            for offset in 0..chunk {
                let source_frame = self.pos_frames + offset;
                let destination_frame = generated + offset;
                let destination_base = destination_frame * output_channels;
                for out_channel in 0..output_channels {
                    let sample =
                        mapped_sample(&self.stretched, source_frame, out_channel, output_channels);
                    out[destination_base + out_channel] = (sample * self.volume).clamp(-1.0, 1.0);
                }
            }
            self.pos_frames += chunk;
            generated += chunk;

            if let Some((loop_start, loop_end)) = loop_bounds {
                if self.pos_frames >= loop_end {
                    let _ = loop_start;
                    self.pos_frames = self.loop_start_frame();
                }
            } else if self.pos_frames >= total_frames {
                self.playing = false;
                self.finished = true;
                break;
            }
        }
    }

    /// Convenience helper: render `frames` stereo frames (interleaved L/R).
    pub fn render_stereo(&mut self, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames * 2];
        self.render_into(&mut out, 2);
        out
    }

    /// Convenience helper: render `frames` mono frames.
    pub fn render_mono(&mut self, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames];
        self.render_into(&mut out, 1);
        out
    }
}

fn clamp_loop_point(value: f64, duration: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            duration
        } else {
            0.0
        }
    } else {
        value.clamp(0.0, duration.max(0.0))
    }
}

fn mapped_sample(
    audio: &DecodedAudio,
    frame: usize,
    out_channel: usize,
    out_channels: usize,
) -> f32 {
    let source_channels = audio.channels as usize;
    if source_channels == 0 || frame >= audio.frames() {
        return 0.0;
    }
    let base = frame * source_channels;
    if source_channels == out_channels {
        audio
            .samples
            .get(base + out_channel)
            .copied()
            .unwrap_or(0.0)
    } else if source_channels == 1 {
        audio.samples.get(base).copied().unwrap_or(0.0)
    } else if out_channels == 1 {
        let mut sum = 0.0f32;
        for channel in 0..source_channels {
            sum += audio.samples.get(base + channel).copied().unwrap_or(0.0);
        }
        sum / source_channels as f32
    } else {
        let channel = out_channel.min(source_channels - 1);
        audio.samples.get(base + channel).copied().unwrap_or(0.0)
    }
}

/// Expose the supported speed constants for docs/tests.
pub fn speed_range() -> (f64, f64) {
    (MIN_SPEED, MAX_SPEED)
}
