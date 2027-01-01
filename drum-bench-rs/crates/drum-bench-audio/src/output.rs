//! Optional CPAL realtime output backend.
//!
//! The output stream is opened lazily on the first `play()` so importing or
//! decoding tracks works headlessly even when no audio device exists. Any
//! device/open failure is converted to [`AudioError::DeviceUnavailable`] (or
//! [`AudioError::Playback`]) and stored in [`OutputBackendStatus`]; nothing in
//! this module panics when the host has no audio hardware.
//!
//! All playback state lives behind `Arc<Mutex<PlaybackController>>`. Heavy
//! time-stretch work is always performed outside the lock; the realtime
//! callback only briefly locks to render one buffer and skips (outputs
//! silence) if the lock is contended.

use crate::decode::DecodedAudio;
use crate::error::AudioError;
use crate::playback::{PlaybackController, PlaybackSnapshot};
use crate::stretch::time_stretch;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use std::sync::{Arc, Mutex};

/// Status of the optional audio output backend.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputBackendStatus {
    /// No output device has been opened yet (opened lazily on play).
    NotOpened,
    /// Stream is ready for playback.
    Ready(OutputConfigInfo),
    /// No device or stream is available; the message is user-facing.
    Unavailable(String),
}

/// Negotiated output stream configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConfigInfo {
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Shared playback state plus an optional CPAL output stream.
pub struct AudioOutput {
    controller: Arc<Mutex<PlaybackController>>,
    stream: Option<Stream>,
    config: Option<OutputConfigInfo>,
    status: OutputBackendStatus,
    runtime_error: Arc<Mutex<Option<String>>>,
}

impl Default for AudioOutput {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioOutput {
    /// Create an output wrapper with no audio loaded and no device opened.
    pub fn new() -> Self {
        Self {
            controller: Arc::new(Mutex::new(PlaybackController::silent())),
            stream: None,
            config: None,
            status: OutputBackendStatus::NotOpened,
            runtime_error: Arc::new(Mutex::new(None)),
        }
    }

    /// Shared controller handle (mostly useful for advanced/testing callers).
    pub fn controller(&self) -> Arc<Mutex<PlaybackController>> {
        Arc::clone(&self.controller)
    }

    /// Current output backend status.
    pub fn status(&self) -> &OutputBackendStatus {
        &self.status
    }

    /// Negotiated output configuration once opened.
    pub fn output_config(&self) -> Option<&OutputConfigInfo> {
        self.config.as_ref()
    }

    /// Latest runtime stream error reported asynchronously by CPAL, if any.
    pub fn runtime_error(&self) -> Option<String> {
        self.runtime_error
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// True when a live output stream has been opened.
    pub fn has_device(&self) -> bool {
        self.stream.is_some()
    }

    /// Load decoded audio at `speed`, stretching outside the controller lock.
    ///
    /// If a stream is already open at a different sample rate it is closed so
    /// the next play reopens the device to match the new track's native rate
    /// (the backend does not silently resample audio).
    pub fn load_audio(&mut self, audio: DecodedAudio, speed: f64) -> Result<(), AudioError> {
        crate::stretch::validate_speed(speed)?;
        let stretched = time_stretch(&audio, speed)?;
        let new_rate = audio.sample_rate;
        let mut controller = self
            .controller
            .lock()
            .map_err(|_| AudioError::Playback("Playback state lock is poisoned.".to_string()))?;
        controller.replace_audio(Arc::new(audio), speed, Arc::new(stretched));
        drop(controller);
        if self
            .config
            .as_ref()
            .is_some_and(|config| config.sample_rate != new_rate)
        {
            self.stream = None;
            self.config = None;
            self.status = OutputBackendStatus::NotOpened;
        }
        Ok(())
    }

    /// Unload the current track and stop playback (keeps the device stream).
    pub fn unload(&mut self) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.stop();
            controller.replace_audio(
                Arc::new(DecodedAudio {
                    samples: Vec::new(),
                    channels: 1,
                    sample_rate: 44_100,
                    duration_s: 0.0,
                }),
                1.0,
                Arc::new(DecodedAudio {
                    samples: Vec::new(),
                    channels: 1,
                    sample_rate: 44_100,
                    duration_s: 0.0,
                }),
            );
        }
    }

    /// Open the default output device/stream if it is not already open.
    /// Returns a clear error instead of panicking when unavailable.
    pub fn ensure_device(&mut self) -> Result<(), AudioError> {
        if self.stream.is_some() {
            return Ok(());
        }
        match build_default_stream(
            Arc::clone(&self.controller),
            Arc::clone(&self.runtime_error),
        ) {
            Ok((stream, info)) => {
                self.config = Some(info.clone());
                self.status = OutputBackendStatus::Ready(info);
                self.stream = Some(stream);
                Ok(())
            }
            Err(error) => {
                let message = error.to_string();
                self.status = OutputBackendStatus::Unavailable(message);
                Err(error)
            }
        }
    }

    /// Start playback (opening the output stream lazily). When no device is
    /// available this returns an error and leaves transport paused.
    pub fn play(&mut self) -> Result<(), AudioError> {
        self.ensure_device()?;
        if let Some(stream) = self.stream.as_ref() {
            if let Err(error) = stream.play() {
                let message = format!("Could not start audio output stream: {error}");
                self.status = OutputBackendStatus::Unavailable(message.clone());
                return Err(AudioError::Playback(message));
            }
        }
        let mut controller = self
            .controller
            .lock()
            .map_err(|_| AudioError::Playback("Playback state lock is poisoned.".to_string()))?;
        controller.play();
        Ok(())
    }

    pub fn pause(&mut self) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.pause();
        }
    }

    /// Toggle playback, returning any device error from starting.
    pub fn toggle_play(&mut self) -> Result<(), AudioError> {
        let playing = self
            .controller
            .lock()
            .map(|controller| controller.is_playing())
            .unwrap_or(false);
        if playing {
            self.pause();
            Ok(())
        } else {
            self.play()
        }
    }

    pub fn stop(&mut self) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.stop();
        }
    }

    pub fn seek_s(&mut self, seconds: f64) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.seek_s(seconds);
        }
    }

    /// Change playback speed, stretching outside the lock before swapping the
    /// buffer and mapping the current original-time position.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), AudioError> {
        crate::stretch::validate_speed(speed)?;
        let original = self
            .controller
            .lock()
            .map_err(|_| AudioError::Playback("Playback state lock is poisoned.".to_string()))?
            .original_arc();
        let current_speed = self
            .controller
            .lock()
            .map(|controller| controller.speed())
            .unwrap_or(1.0);
        if (speed - current_speed).abs() < 1.0e-9 {
            return Ok(());
        }
        let stretched = Arc::new(time_stretch(&original, speed)?);
        let mut controller = self
            .controller
            .lock()
            .map_err(|_| AudioError::Playback("Playback state lock is poisoned.".to_string()))?;
        controller.apply_stretched(speed, stretched);
        Ok(())
    }

    pub fn set_volume(&mut self, volume: f32) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.set_volume(volume);
        }
    }

    pub fn set_loop_enabled(&mut self, enabled: bool) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.set_loop_enabled(enabled);
        }
    }

    pub fn set_loop_range(&mut self, start_s: f64, end_s: f64) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.set_loop_range(start_s, end_s);
        }
    }

    pub fn set_loop_start_s(&mut self, start_s: f64) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.set_loop_start_s(start_s);
        }
    }

    pub fn set_loop_end_s(&mut self, end_s: f64) {
        if let Ok(mut controller) = self.controller.lock() {
            controller.set_loop_end_s(end_s);
        }
    }

    /// Clone a snapshot of the current playback state.
    pub fn snapshot(&self) -> PlaybackSnapshot {
        self.controller
            .lock()
            .map(|controller| controller.snapshot())
            .unwrap_or_else(|_| PlaybackController::silent().snapshot())
    }
}

fn build_default_stream(
    controller: Arc<Mutex<PlaybackController>>,
    runtime_error: Arc<Mutex<Option<String>>>,
) -> Result<(Stream, OutputConfigInfo), AudioError> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or_else(|| {
        AudioError::DeviceUnavailable(
            "No default audio output device is available (headless system?).".to_string(),
        )
    })?;
    let device_name = device
        .name()
        .unwrap_or_else(|_| "default output device".to_string());
    let default_supported = device.default_output_config().map_err(|error| {
        AudioError::DeviceUnavailable(format!(
            "Could not query output configuration for '{device_name}': {error}"
        ))
    })?;
    // Prefer opening the device at the loaded track's native sample rate so
    // pitch-preserving speed changes stay truly at-pitch on real hardware. If
    // the device cannot run at that rate we report a clear error instead of
    // silently playing at the wrong speed/pitch.
    let desired_rate = controller
        .lock()
        .map(|guard| guard.track_info().sample_rate)
        .unwrap_or(0);
    let mut supported = default_supported.clone();
    if desired_rate > 0 && default_supported.sample_rate().0 != desired_rate {
        let mut matched = None;
        if let Ok(ranges) = device.supported_output_configs() {
            let ranges: Vec<_> = ranges.collect();
            let preferred_channels = default_supported.channels();
            for range in &ranges {
                if range.channels() == preferred_channels {
                    if let Some(candidate) =
                        range.try_with_sample_rate(cpal::SampleRate(desired_rate))
                    {
                        matched = Some(candidate);
                        break;
                    }
                }
            }
            if matched.is_none() {
                for range in &ranges {
                    if let Some(candidate) =
                        range.try_with_sample_rate(cpal::SampleRate(desired_rate))
                    {
                        matched = Some(candidate);
                        break;
                    }
                }
            }
        }
        match matched {
            Some(candidate) => supported = candidate,
            None => {
                return Err(AudioError::DeviceUnavailable(format!(
                    "Output device '{device_name}' does not support the track sample rate {desired_rate} Hz (default {} Hz); resampling is not enabled.",
                    default_supported.sample_rate().0
                )));
            }
        }
    }
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.config();
    let info = OutputConfigInfo {
        device: device_name,
        sample_rate: config.sample_rate.0,
        channels: config.channels,
    };
    let channels = config.channels as usize;
    let error_callback = move |error| {
        if let Ok(mut slot) = runtime_error.lock() {
            *slot = Some(format!("Audio stream error: {error}"));
        }
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            build_typed_stream::<f32>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::F64 => {
            build_typed_stream::<f64>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::I16 => {
            build_typed_stream::<i16>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::I32 => {
            build_typed_stream::<i32>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::I64 => {
            build_typed_stream::<i64>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::U8 => {
            build_typed_stream::<u8>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::U16 => {
            build_typed_stream::<u16>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::U32 => {
            build_typed_stream::<u32>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::U64 => {
            build_typed_stream::<u64>(&device, &config, channels, controller, error_callback)
        }
        SampleFormat::I8 => {
            build_typed_stream::<i8>(&device, &config, channels, controller, error_callback)
        }
        other => Err(AudioError::Playback(format!(
            "Output sample format {other:?} is not supported."
        ))),
    }?;
    Ok((stream, info))
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    channels: usize,
    controller: Arc<Mutex<PlaybackController>>,
    mut error_callback: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, AudioError>
where
    T: SizedSample + FromSample<f32>,
{
    let mut scratch: Vec<f32> = Vec::new();
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                if scratch.len() != data.len() {
                    scratch.resize(data.len(), 0.0);
                }
                match controller.try_lock() {
                    Ok(mut guard) => guard.render_into(&mut scratch, channels as u16),
                    Err(_) => scratch.fill(0.0),
                }
                for (destination, sample) in data.iter_mut().zip(scratch.iter()) {
                    *destination = T::from_sample(*sample);
                }
            },
            move |error| error_callback(error),
            None,
        )
        .map_err(|error| {
            AudioError::Playback(format!("Could not build audio output stream: {error}"))
        })?;
    stream.play().map_err(|error| {
        AudioError::Playback(format!("Could not start audio output stream: {error}"))
    })?;
    Ok(stream)
}

// Keep the Sample trait import used on all feature combinations.
#[allow(dead_code)]
fn _sample_equilibrium<T: Sample + FromSample<f32>>() -> T {
    T::from_sample(0.0f32)
}
