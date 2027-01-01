//! Monotonic timing helpers, the drift-free hybrid metronome, best-effort
//! MIDI output, click-cycle cue construction and the cue scheduler.

use drum_bench_core::models::{ClickPattern, GridSlot};
use midir::MidiOutputConnection;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Switch from coarse condition-variable sleeping to a busy spin this close to
/// the target, trading a little CPU for sub-millisecond scheduling accuracy.
pub const SPIN_THRESHOLD_NS: i64 = 1_500_000;

/// Drop cues that are already further behind wall time than this threshold so
/// resuming after a long pause never triggers a burst of stale clicks.
pub const MAX_STALE_CUE_NS: i64 = 50_000_000;

/// Default General MIDI note for metronome / count-in clicks (side stick).
pub const CLICK_NOTE: i32 = 37;

/// Callback invoked by [`HybridClock`] on every grid step.
pub type StepCallback = Box<dyn FnMut(i32, i64, bool, bool) + Send + 'static>;

/// A `(due_ns, note, velocity)` MIDI cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cue {
    pub due_ns: i64,
    pub note: i32,
    pub velocity: i32,
}

impl From<(i64, i32, i32)> for Cue {
    fn from((due_ns, note, velocity): (i64, i32, i32)) -> Self {
        Self {
            due_ns,
            note,
            velocity,
        }
    }
}

impl From<&Cue> for Cue {
    fn from(cue: &Cue) -> Self {
        *cue
    }
}

impl From<Cue> for (i64, i32, i32) {
    fn from(cue: Cue) -> Self {
        (cue.due_ns, cue.note, cue.velocity)
    }
}

fn lock_guard<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Monotonic nanosecond timestamp anchored once per process.
pub fn monotonic_ns() -> i64 {
    let epoch = MONOTONIC_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_nanos() as i64
}

/// Interruptible zero-latency generation signal used by both clock waits and
/// clue-scheduler wakeups.
struct WaitSignal {
    generation: AtomicU64,
    guard: Mutex<()>,
    cvar: Condvar,
}

impl WaitSignal {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            guard: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn notify(&self) {
        let _guard = lock_guard(&self.guard);
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.cvar.notify_all();
    }

    fn wait_timeout(&self, observed_generation: u64, timeout: Duration) {
        let guard = lock_guard(&self.guard);
        if self.generation.load(Ordering::Acquire) != observed_generation {
            return;
        }
        let _ = self.cvar.wait_timeout(guard, timeout);
    }

    fn wait_for_change(&self, observed_generation: u64) {
        let mut guard = lock_guard(&self.guard);
        while self.generation.load(Ordering::Acquire) == observed_generation {
            guard = match self.cvar.wait(guard) {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
    }
}

/// Hybrid sleep + busy-spin until `target_ns`; returns `false` if interrupted.
fn wait_until_ns<F>(
    target_ns: i64,
    signal: &WaitSignal,
    observed_generation: u64,
    spin_threshold_ns: i64,
    cancelled: F,
) -> bool
where
    F: Fn() -> bool,
{
    let spin_threshold_ns = spin_threshold_ns.max(0);
    loop {
        if cancelled() || signal.generation() != observed_generation {
            return false;
        }
        let remaining = target_ns.saturating_sub(monotonic_ns());
        if remaining <= 0 {
            return true;
        }
        if remaining > spin_threshold_ns {
            let wait_ns = (remaining - spin_threshold_ns).max(1) as u64;
            signal.wait_timeout(observed_generation, Duration::from_nanos(wait_ns));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Return absolute nanosecond timestamps for a grid of steps.
///
/// Every timestamp is computed directly from `start_ns + index * step_ns` so
/// floating point error never accumulates.
pub fn compute_step_timestamps_ns(
    start_ns: i64,
    bpm: f64,
    subdivisions_per_beat: i32,
    total_steps: i32,
) -> Result<Vec<i64>, String> {
    validate_bpm(bpm)?;
    if subdivisions_per_beat <= 0 {
        return Err(format!(
            "subdivisions_per_beat must be positive, got {subdivisions_per_beat}"
        ));
    }
    if total_steps < 0 {
        return Err(format!(
            "total_steps must be non-negative, got {total_steps}"
        ));
    }
    let step_ns = 60_000_000_000.0 / bpm / f64::from(subdivisions_per_beat);
    Ok((0..total_steps)
        .map(|index| {
            let timestamp = start_ns as f64 + f64::from(index) * step_ns;
            // Python round() rounds ties to even.
            timestamp.round_ties_even() as i64
        })
        .collect())
}

fn validate_bpm(bpm: f64) -> Result<(), String> {
    if !bpm.is_finite() || bpm <= 0.0 {
        return Err(format!("bpm must be positive, got {bpm}"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HybridClock
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ClockState {
    bpm: f64,
    pending_bpm: Option<f64>,
}

struct ClockShared {
    state: Mutex<ClockState>,
    running: AtomicBool,
    stop: AtomicBool,
    signal: WaitSignal,
    callbacks: Mutex<Option<StepCallback>>,
    lifecycle: Mutex<()>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// A cloneable control handle for a [`HybridClock`].
///
/// Useful for callbacks that need to adjust the tempo while the clock runs:
/// changes take effect at the next bar boundary.
#[derive(Clone)]
pub struct HybridClockHandle {
    shared: Arc<ClockShared>,
}

impl HybridClockHandle {
    /// The currently effective tempo.
    pub fn bpm(&self) -> f64 {
        lock_guard(&self.shared.state).bpm
    }

    /// Set the tempo; while running the change applies at the next bar.
    pub fn set_bpm(&self, bpm: f64) -> Result<(), String> {
        set_clock_bpm(&self.shared, bpm)
    }

    pub fn running(&self) -> bool {
        self.shared.running.load(Ordering::Acquire)
    }
}

fn set_clock_bpm(shared: &ClockShared, value: f64) -> Result<(), String> {
    validate_bpm(value)?;
    let mut state = lock_guard(&shared.state);
    if shared.running.load(Ordering::Acquire) {
        state.pending_bpm = Some(value);
    } else {
        state.bpm = value;
        state.pending_bpm = None;
    }
    Ok(())
}

/// A metronome whose events are anchored to an absolute grid.
///
/// Events are always scheduled at `t0_ns + step_index * step_ns` rather than
/// by cumulative sleeps, so a late wake-up never permanently shifts the grid.
/// Close to each target the thread spin-waits on [`monotonic_ns`] for accurate
/// timing. Tempo changes take effect at the next bar boundary.
pub struct HybridClock {
    shared: Arc<ClockShared>,
    subdivisions_per_beat: i32,
    beats_per_bar: i32,
    start_ns: Option<i64>,
    realtime: bool,
}

impl HybridClock {
    /// Create a clock with explicit tempo and grid configuration.
    pub fn new(
        bpm: f64,
        subdivisions_per_beat: i32,
        beats_per_bar: i32,
    ) -> Result<Self, String> {
        validate_bpm(bpm)?;
        if subdivisions_per_beat <= 0 {
            return Err(format!(
                "subdivisions_per_beat must be positive, got {subdivisions_per_beat}"
            ));
        }
        if beats_per_bar <= 0 {
            return Err(format!(
                "beats_per_bar must be positive, got {beats_per_bar}"
            ));
        }
        let shared = Arc::new(ClockShared {
            state: Mutex::new(ClockState {
                bpm,
                pending_bpm: None,
            }),
            running: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            signal: WaitSignal::new(),
            callbacks: Mutex::new(None),
            lifecycle: Mutex::new(()),
            thread: Mutex::new(None),
        });
        Ok(Self {
            shared,
            subdivisions_per_beat,
            beats_per_bar,
            start_ns: None,
            realtime: true,
        })
    }

    /// Use real-time waiting (default) or run the grid as fast as possible.
    pub fn with_realtime(mut self, realtime: bool) -> Self {
        self.realtime = realtime;
        self
    }

    /// Anchor the grid at an explicit timestamp when started.
    pub fn with_start_ns(mut self, start_ns: i64) -> Self {
        self.start_ns = Some(start_ns);
        self
    }

    /// Install the per-step callback.
    pub fn with_on_step<F>(self, callback: F) -> Self
    where
        F: FnMut(i32, i64, bool, bool) + Send + 'static,
    {
        *lock_guard(&self.shared.callbacks) = Some(Box::new(callback));
        self
    }

    /// Return a cloneable tempo-control handle for this clock.
    pub fn handle(&self) -> HybridClockHandle {
        HybridClockHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn steps_per_bar(&self) -> i32 {
        self.beats_per_bar
            .saturating_mul(self.subdivisions_per_beat)
    }

    /// The currently effective tempo (pending changes apply at the next bar).
    pub fn bpm(&self) -> f64 {
        lock_guard(&self.shared.state).bpm
    }

    /// Set the tempo; while running the change applies at the next bar.
    pub fn set_bpm(&self, bpm: f64) -> Result<(), String> {
        set_clock_bpm(&self.shared, bpm)
    }

    pub fn running(&self) -> bool {
        self.shared.running.load(Ordering::Acquire)
    }

    /// Nanoseconds per grid step at `bpm` (or the current tempo).
    pub fn step_duration_ns(&self, bpm: Option<f64>) -> f64 {
        let tempo = bpm.unwrap_or_else(|| self.bpm());
        60_000_000_000.0 / tempo / f64::from(self.subdivisions_per_beat)
    }

    /// Start the background scheduling thread (idempotent).
    pub fn start(&self) -> Result<(), String> {
        let _lifecycle = lock_guard(&self.shared.lifecycle);
        if self.shared.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.shared.stop.store(false, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        let subdivisions = self.subdivisions_per_beat;
        let beats_per_bar = self.beats_per_bar;
        let realtime = self.realtime;
        let start_ns = self.start_ns;

        self.shared.running.store(true, Ordering::Release);
        match thread::Builder::new()
            .name("drum-bench-hybrid-clock".to_string())
            .spawn(move || run_clock(shared, subdivisions, beats_per_bar, realtime, start_ns))
        {
            Ok(handle) => {
                *lock_guard(&self.shared.thread) = Some(handle);
                Ok(())
            }
            Err(err) => {
                self.shared.running.store(false, Ordering::Release);
                Err(format!("failed to start hybrid clock thread: {err}"))
            }
        }
    }

    /// Stop the scheduling thread and clear any pending tempo change.
    pub fn stop(&self) {
        let _lifecycle = lock_guard(&self.shared.lifecycle);
        self.shared.stop.store(true, Ordering::Release);
        self.shared.signal.notify();
        let handle = lock_guard(&self.shared.thread).take();
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
        self.shared.running.store(false, Ordering::Release);
        let mut state = lock_guard(&self.shared.state);
        state.pending_bpm = None;
    }
}

impl Default for HybridClock {
    fn default() -> Self {
        Self::new(120.0, 4, 4).expect("default clock configuration is valid")
    }
}

impl Drop for HybridClock {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_clock(
    shared: Arc<ClockShared>,
    subdivisions: i32,
    beats_per_bar: i32,
    realtime: bool,
    start_ns: Option<i64>,
) {
    let subs = subdivisions.max(1);
    let steps_per_bar = beats_per_bar.max(1).saturating_mul(subs);
    let mut anchor_ns = start_ns.unwrap_or_else(monotonic_ns);
    let mut anchor_step: i32 = 0;
    let mut step_index: i32 = 0;
    let mut current_bpm = lock_guard(&shared.state).bpm;

    loop {
        if shared.stop.load(Ordering::Acquire) {
            break;
        }

        if step_index > anchor_step && step_index % steps_per_bar == 0 {
            let step_ns = 60_000_000_000.0 / current_bpm / f64::from(subs);
            let boundary_offset =
                (f64::from(step_index - anchor_step) * step_ns).round_ties_even() as i64;
            let boundary_ns = anchor_ns.saturating_add(boundary_offset);
            let pending = lock_guard(&shared.state).pending_bpm;
            if let Some(pending) = pending {
                anchor_ns = boundary_ns;
                anchor_step = step_index;
                current_bpm = pending;
                let mut state = lock_guard(&shared.state);
                state.bpm = pending;
                state.pending_bpm = None;
            }
        }

        let step_ns = 60_000_000_000.0 / current_bpm / f64::from(subs);
        let offset = (f64::from(step_index - anchor_step) * step_ns).round_ties_even() as i64;
        let scheduled_ns = anchor_ns.saturating_add(offset);

        if realtime {
            let observed = shared.signal.generation();
            let cancelled = || shared.stop.load(Ordering::Acquire);
            if !wait_until_ns(
                scheduled_ns,
                &shared.signal,
                observed,
                SPIN_THRESHOLD_NS,
                cancelled,
            ) {
                break;
            }
        } else if shared.stop.load(Ordering::Acquire) {
            break;
        }

        {
            let mut slot = lock_guard(&shared.callbacks);
            if let Some(callback) = slot.as_mut() {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    callback(
                        step_index,
                        scheduled_ns,
                        step_index % steps_per_bar == 0,
                        step_index % subs == 0,
                    );
                }));
            }
        }

        if !realtime {
            thread::yield_now();
        }
        step_index = step_index.saturating_add(1);
    }

    shared.running.store(false, Ordering::Release);
}

// ---------------------------------------------------------------------------
// MIDI output
// ---------------------------------------------------------------------------

/// A minimal raw MIDI output port abstraction.
pub trait MidiOutputPort: Send {
    fn send(&mut self, message: &[u8]) -> Result<(), String>;
    fn close(&mut self);
}

/// Anything that can play a short MIDI note, used by the cue scheduler.
pub trait MidiNoteSender: Send + Sync {
    fn send_note(&self, note: i32, velocity: i32, channel: i32, duration_s: f64) -> bool;
}

struct MidirOutputPort {
    connection: Option<MidiOutputConnection>,
}

impl MidiOutputPort for MidirOutputPort {
    fn send(&mut self, message: &[u8]) -> Result<(), String> {
        match self.connection.as_mut() {
            Some(connection) => connection.send(message).map_err(|err| err.to_string()),
            None => Err("MIDI output port is closed".to_string()),
        }
    }

    fn close(&mut self) {
        if let Some(connection) = self.connection.take() {
            let _ = connection.close();
        }
    }
}

fn open_midir_output(port_name: &str) -> Result<Box<dyn MidiOutputPort>, String> {
    let output = midir::MidiOutput::new("drum-bench-output")
        .map_err(|err| format!("MIDI output unavailable: {err}"))?;
    let ports = output.ports();
    let selected = ports.iter().find_map(|candidate| {
        match output.port_name(candidate) {
            Ok(name) if name == port_name => Some(candidate.clone()),
            _ => None,
        }
    });
    let Some(selected) = selected else {
        return Err(format!("MIDI output port '{port_name}' not found"));
    };
    let connection = output
        .connect(&selected, "drum-bench-output")
        .map_err(|err| format!("failed to open MIDI output port '{port_name}': {err}"))?;
    Ok(Box::new(MidirOutputPort {
        connection: Some(connection),
    }))
}

struct TimerEntry {
    cancel: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

struct OutputInner {
    port: Mutex<Option<Box<dyn MidiOutputPort>>>,
    timers: Mutex<HashMap<u64, TimerEntry>>,
    next_timer_id: AtomicU64,
    last_error: Mutex<Option<String>>,
}

/// Best-effort MIDI output wrapper (cue clicks, note feedback).
///
/// Construction never fails when the backend or port is missing: the sender
/// simply becomes a no-op. This keeps monitor/drill modes usable without a
/// connected output device.
pub struct MidiOutputSender {
    port_name: Option<String>,
    enabled: bool,
    inner: Arc<OutputInner>,
}

impl MidiOutputSender {
    /// Open `port_name` if `enabled`; failures are recorded in `last_error`
    /// and leave the sender as a safe no-op.
    pub fn new(port_name: Option<String>, enabled: bool) -> Self {
        let mut last_error = None;
        let port = if enabled {
            match port_name.as_deref() {
                Some(name) => match open_midir_output(name) {
                    Ok(port) => Some(port),
                    Err(err) => {
                        last_error = Some(err);
                        None
                    }
                },
                None => None,
            }
        } else {
            None
        };
        Self::from_parts(port_name, enabled, port, last_error)
    }

    fn from_parts(
        port_name: Option<String>,
        enabled: bool,
        port: Option<Box<dyn MidiOutputPort>>,
        last_error: Option<String>,
    ) -> Self {
        Self {
            port_name,
            enabled,
            inner: Arc::new(OutputInner {
                port: Mutex::new(port),
                timers: Mutex::new(HashMap::new()),
                next_timer_id: AtomicU64::new(0),
                last_error: Mutex::new(last_error),
            }),
        }
    }

    pub fn port_name(&self) -> Option<&str> {
        self.port_name.as_deref()
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn available(&self) -> bool {
        lock_guard(&self.inner.port).is_some()
    }

    pub fn last_error(&self) -> Option<String> {
        lock_guard(&self.inner.last_error).clone()
    }

    /// Send a note-on followed by a delayed note-off.
    ///
    /// Returns `true` when at least the note-on was handed to the backend.
    pub fn send_note(
        &self,
        note: i32,
        velocity: i32,
        channel: i32,
        duration_s: f64,
    ) -> bool {
        let note_u8 = note.clamp(0, 127) as u8;
        let velocity_u8 = velocity.clamp(0, 127) as u8;
        let channel_u8 = channel.clamp(0, 15) as u8;
        let duration_s = if duration_s.is_finite() && duration_s > 0.0 {
            duration_s
        } else {
            0.0
        };

        let note_on = [0x90 | channel_u8, note_u8, velocity_u8];
        {
            let mut port_guard = lock_guard(&self.inner.port);
            let Some(port) = port_guard.as_mut() else {
                return false;
            };
            if let Err(err) = port.send(&note_on) {
                drop(port_guard);
                *lock_guard(&self.inner.last_error) = Some(err);
                return false;
            }
        }

        let id = self.inner.next_timer_id.fetch_add(1, Ordering::Relaxed);
        let cancel = Arc::new((Mutex::new(false), Condvar::new()));
        lock_guard(&self.inner.timers).insert(
            id,
            TimerEntry {
                cancel: Arc::clone(&cancel),
                handle: None,
            },
        );

        let inner = Arc::clone(&self.inner);
        let spawned = thread::Builder::new()
            .name(format!("drum-bench-note-off-{id}"))
            .spawn(move || {
                run_note_off_timer(inner, id, note_u8, channel_u8, duration_s, cancel);
            });

        match spawned {
            Ok(handle) => {
                let mut timers = lock_guard(&self.inner.timers);
                if let Some(entry) = timers.get_mut(&id) {
                    entry.handle = Some(handle);
                }
                // Else the timer completed before we stored the handle; the
                // detached thread is already exiting cleanly.
                true
            }
            Err(err) => {
                lock_guard(&self.inner.timers).remove(&id);
                *lock_guard(&self.inner.last_error) =
                    Some(format!("failed to start note-off timer: {err}"));
                let note_off = [0x80 | channel_u8, note_u8, 0];
                let mut port_guard = lock_guard(&self.inner.port);
                if let Some(port) = port_guard.as_mut() {
                    let _ = port.send(&note_off);
                }
                // The note-on was already handed to the backend.
                true
            }
        }
    }

    /// Cancel pending note-offs and close the output port.
    pub fn close(&self) {
        let entries: Vec<TimerEntry> = {
            let mut timers = lock_guard(&self.inner.timers);
            timers.drain().map(|(_, entry)| entry).collect()
        };
        for entry in &entries {
            let (lock, cvar) = &*entry.cancel;
            {
                let mut cancelled = lock_guard(lock);
                *cancelled = true;
            }
            cvar.notify_all();
        }
        {
            let mut port_guard = lock_guard(&self.inner.port);
            if let Some(mut port) = port_guard.take() {
                port.close();
            }
        }
        for entry in entries {
            if let Some(handle) = entry.handle {
                if handle.thread().id() != thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
    }
}

impl MidiNoteSender for MidiOutputSender {
    fn send_note(&self, note: i32, velocity: i32, channel: i32, duration_s: f64) -> bool {
        MidiOutputSender::send_note(self, note, velocity, channel, duration_s)
    }
}

impl Drop for MidiOutputSender {
    fn drop(&mut self) {
        self.close();
    }
}

fn run_note_off_timer(
    inner: Arc<OutputInner>,
    id: u64,
    note: u8,
    channel: u8,
    duration_s: f64,
    cancel: Arc<(Mutex<bool>, Condvar)>,
) {
    let (cancel_lock, cancel_cvar) = &*cancel;
    let deadline = Duration::try_from_secs_f64(duration_s)
        .ok()
        .and_then(|duration| Instant::now().checked_add(duration));
    let mut cancelled = false;
    {
        let mut guard = lock_guard(cancel_lock);
        loop {
            if *guard {
                cancelled = true;
                break;
            }
            match deadline {
                None => {
                    guard = match cancel_cvar.wait(guard) {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let remaining = deadline - now;
                    guard = match cancel_cvar.wait_timeout(guard, remaining) {
                        Ok((guard, _)) => guard,
                        Err(poisoned) => poisoned.into_inner().0,
                    };
                }
            }
        }
    }

    if !cancelled {
        let mut port_guard = lock_guard(&inner.port);
        if let Some(port) = port_guard.as_mut() {
            let note_off = [0x80 | channel, note, 0];
            let _ = port.send(&note_off);
        }
    }
    lock_guard(&inner.timers).remove(&id);
}

// ---------------------------------------------------------------------------
// Click cue construction
// ---------------------------------------------------------------------------

fn append_phase_clicks(
    cues: &mut Vec<Cue>,
    phase_start_ns: i64,
    beat_ns: f64,
    bars: i32,
    beat_count: i32,
    click: &ClickPattern,
) {
    let mut beats: Vec<i32> = click
        .beats
        .iter()
        .copied()
        .filter(|beat| *beat >= 0 && *beat < beat_count)
        .collect();
    beats.sort_unstable();
    beats.dedup();
    if beats.is_empty() {
        return;
    }

    let subdivisions = click.subdivisions_per_beat.max(1);
    for local_bar in 0..bars.max(0) {
        if !click.bar_is_active(local_bar) {
            continue;
        }
        for beat in &beats {
            for sub in 0..subdivisions {
                let offset = f64::from(local_bar * beat_count + *beat)
                    + f64::from(sub) / f64::from(subdivisions);
                let due_ns = phase_start_ns
                    .saturating_add((offset * beat_ns).round_ties_even() as i64);
                let velocity = if *beat == 0 && sub == 0 {
                    click.accent_velocity
                } else if sub == 0 {
                    click.normal_velocity
                } else {
                    click.subdivision_velocity
                };
                cues.push(Cue {
                    due_ns,
                    note: click.click_note,
                    velocity,
                });
            }
        }
    }
}

/// Build sorted cues for one drill cycle.
///
/// * `start_ns`: first count-in click.
/// * `beat_ns`: nanoseconds per beat at the cycle tempo.
/// * `bars`: response/call bars in the phase.
/// * `beats_per_bar`: time-signature beats per bar (may be fractional).
/// * `call_slots`: cue grid for the call phase.
/// * `response_start_ns`: first response-phase click.
/// * `count_in_bars`: count-in length in bars; always clicked every beat.
/// * `click_note`: legacy click note used when `click` is `None`.
/// * `click`: click pattern for the call/response phases. When omitted the
///   classic all-beats pattern is used. A supplied pattern's `click_note`
///   always wins over `click_note`.
pub fn build_cycle_cues(
    start_ns: i64,
    beat_ns: f64,
    bars: i32,
    beats_per_bar: f64,
    call_slots: &[GridSlot],
    response_start_ns: i64,
    count_in_bars: i32,
    click_note: i32,
    click: Option<&ClickPattern>,
) -> Result<Vec<Cue>, String> {
    let fallback;
    let pattern = match click {
        Some(pattern) => pattern,
        None => {
            fallback = ClickPattern {
                click_note,
                ..ClickPattern::default()
            };
            &fallback
        }
    };
    pattern.validate()?;

    let beat_count = (beats_per_bar.round_ties_even() as i32).max(1);
    let mut cues = Vec::new();
    let count_in_beats = count_in_bars.saturating_mul(beat_count);
    for beat in 0..count_in_beats {
        let due_ns = start_ns.saturating_add((f64::from(beat) * beat_ns).round_ties_even() as i64);
        let velocity = if beat % beat_count == 0 { 108 } else { 76 };
        cues.push(Cue {
            due_ns,
            note: pattern.click_note,
            velocity,
        });
    }
    for slot in call_slots {
        cues.push(Cue {
            due_ns: slot.expected_ns,
            note: slot.step.midi_note,
            velocity: slot.step.cue_velocity,
        });
    }
    append_phase_clicks(
        &mut cues,
        response_start_ns,
        beat_ns,
        bars,
        beat_count,
        pattern,
    );
    // Python's list.sort(key=due_ns) is stable; sort_by_key is stable too.
    cues.sort_by_key(|cue| cue.due_ns);
    Ok(cues)
}

// ---------------------------------------------------------------------------
// HybridCueScheduler
// ---------------------------------------------------------------------------

/// Mute predicate type used by the cue scheduler.
pub type MutedFn = Arc<dyn Fn() -> bool + Send + Sync + 'static>;

struct SchedulerState {
    shutdown: bool,
    generation: u64,
    events: Vec<Cue>,
    thread: Option<JoinHandle<()>>,
    muted_fn: Option<MutedFn>,
    channel: i32,
    duration_s: f64,
    spin_threshold_ns: i64,
}

struct SchedulerShared {
    sender: Option<Arc<dyn MidiNoteSender>>,
    state: Mutex<SchedulerState>,
    signal: WaitSignal,
    sent_count: AtomicUsize,
}

/// Dedicated sub-millisecond scheduler for MIDI click and call cue sequences.
///
/// Uses the same hybrid sleep + busy-spin wait as [`HybridClock`] on a
/// background daemon thread, decoupling MIDI-out click accuracy from any GUI
/// refresh rate.
pub struct HybridCueScheduler {
    shared: Arc<SchedulerShared>,
}

impl HybridCueScheduler {
    /// Create a scheduler with default channel 9, 30 ms notes and no mute
    /// predicate. The worker thread starts lazily on the first `schedule`.
    pub fn new(sender: Option<Arc<dyn MidiNoteSender>>) -> Self {
        Self {
            shared: Arc::new(SchedulerShared {
                sender,
                state: Mutex::new(SchedulerState {
                    shutdown: false,
                    generation: 0,
                    events: Vec::new(),
                    thread: None,
                    muted_fn: None,
                    channel: 9,
                    duration_s: 0.03,
                    spin_threshold_ns: SPIN_THRESHOLD_NS,
                }),
                signal: WaitSignal::new(),
                sent_count: AtomicUsize::new(0),
            }),
        }
    }

    /// Set the default mute predicate consulted before each cue.
    pub fn with_muted_fn<F>(self, muted_fn: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        lock_guard(&self.shared.state).muted_fn = Some(Arc::new(muted_fn));
        self
    }

    /// Set the MIDI channel used for cues.
    pub fn with_channel(self, channel: i32) -> Self {
        lock_guard(&self.shared.state).channel = channel;
        self
    }

    /// Set the note duration in seconds.
    pub fn with_duration_s(self, duration_s: f64) -> Self {
        lock_guard(&self.shared.state).duration_s = duration_s;
        self
    }

    /// Set the spin threshold in nanoseconds.
    pub fn with_spin_threshold_ns(self, spin_threshold_ns: i64) -> Self {
        lock_guard(&self.shared.state).spin_threshold_ns = spin_threshold_ns;
        self
    }

    pub fn running(&self) -> bool {
        let state = lock_guard(&self.shared.state);
        !state.shutdown
            && state
                .thread
                .as_ref()
                .is_some_and(|thread| !thread.is_finished())
    }

    /// Number of cues successfully handed to the sender so far.
    pub fn sent_count(&self) -> usize {
        self.shared.sent_count.load(Ordering::SeqCst)
    }

    /// Replace any pending queue with `cues`, sorted by due time.
    pub fn schedule<I, C>(&self, cues: I) -> Result<(), String>
    where
        I: IntoIterator<Item = C>,
        C: Into<Cue>,
    {
        self.schedule_internal(cues, None)
    }

    /// Replace any pending queue with `cues` and install a mute predicate for
    /// this and subsequent schedules.
    pub fn schedule_with_muted<I, C, F>(&self, cues: I, muted_fn: F) -> Result<(), String>
    where
        I: IntoIterator<Item = C>,
        C: Into<Cue>,
        F: Fn() -> bool + Send + Sync + 'static,
    {
        self.schedule_internal(cues, Some(Arc::new(muted_fn)))
    }

    fn schedule_internal<I, C>(&self, cues: I, muted_fn: Option<MutedFn>) -> Result<(), String>
    where
        I: IntoIterator<Item = C>,
        C: Into<Cue>,
    {
        let mut ordered: Vec<Cue> = cues.into_iter().map(Into::into).collect();
        ordered.sort_by_key(|cue| cue.due_ns);

        let mut state = lock_guard(&self.shared.state);
        if let Some(muted_fn) = muted_fn {
            state.muted_fn = Some(muted_fn);
        }
        state.events = ordered;
        state.generation = state.generation.wrapping_add(1);
        let need_thread = match state.thread.as_ref() {
            Some(thread) => thread.is_finished(),
            None => true,
        };
        if need_thread {
            state.shutdown = false;
            let shared = Arc::clone(&self.shared);
            match thread::Builder::new()
                .name("drum-bench-cue-scheduler".to_string())
                .spawn(move || run_cue_scheduler(shared))
            {
                Ok(handle) => state.thread = Some(handle),
                Err(err) => {
                    state.events.clear();
                    return Err(format!("failed to start cue scheduler thread: {err}"));
                }
            }
        }
        // Notify while holding the state lock so a worker snapshot of
        // (events, generation, wake_generation) cannot miss this update.
        self.shared.signal.notify();
        Ok(())
    }

    /// Clear all pending cues without terminating the worker thread.
    pub fn cancel(&self) {
        let mut state = lock_guard(&self.shared.state);
        state.events.clear();
        state.generation = state.generation.wrapping_add(1);
        self.shared.signal.notify();
    }

    /// Cancel pending cues and shut down the background thread cleanly.
    pub fn stop(&self) {
        let handle = {
            let mut state = lock_guard(&self.shared.state);
            state.shutdown = true;
            state.events.clear();
            state.generation = state.generation.wrapping_add(1);
            let handle = state.thread.take();
            self.shared.signal.notify();
            handle
        };
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
        lock_guard(&self.shared.state).thread = None;
    }
}

impl Drop for HybridCueScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_cue_scheduler(shared: Arc<SchedulerShared>) {
    loop {
        let (events, generation, wake_generation, spin_threshold_ns) = {
            let state = lock_guard(&shared.state);
            if state.shutdown {
                return;
            }
            let events = state.events.clone();
            let generation = state.generation;
            let wake_generation = shared.signal.generation();
            let spin_threshold_ns = state.spin_threshold_ns;
            (events, generation, wake_generation, spin_threshold_ns)
        };

        if events.is_empty() {
            shared.signal.wait_for_change(wake_generation);
            continue;
        }

        for cue in events {
            let cancelled = || shared.signal.generation() != wake_generation;
            if !wait_until_ns(
                cue.due_ns,
                &shared.signal,
                wake_generation,
                spin_threshold_ns,
                cancelled,
            ) {
                break;
            }

            let (shutdown, current_generation, muted_fn, channel, duration_s) = {
                let state = lock_guard(&shared.state);
                (
                    state.shutdown,
                    state.generation,
                    state.muted_fn.clone(),
                    state.channel,
                    state.duration_s,
                )
            };
            if shutdown || current_generation != generation {
                break;
            }

            if monotonic_ns().saturating_sub(cue.due_ns) > MAX_STALE_CUE_NS {
                continue;
            }

            let Some(sender) = shared.sender.as_ref() else {
                continue;
            };
            let muted = match muted_fn {
                Some(muted_fn) => {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| muted_fn()))
                        .unwrap_or(false)
                }
                None => false,
            };
            if muted {
                continue;
            }
            let sent = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sender.send_note(cue.note, cue.velocity, channel, duration_s)
            }))
            .unwrap_or(false);
            if sent {
                shared.sent_count.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut state = lock_guard(&shared.state);
        if state.generation == generation {
            state.events.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use drum_bench_core::models::PatternStep;
    use std::sync::atomic::AtomicBool;

    fn grid_slot(expected_ns: i64) -> GridSlot {
        GridSlot {
            slot_index: 0,
            bar_index: 0,
            expected_ns,
            step: PatternStep {
                bar_offset_beats: 0.0,
                subdivision_index: 8,
                target_group: "snare".to_string(),
                target_pad: "snare_head".to_string(),
                sticking: "R".to_string(),
                accent: true,
                midi_note: 38,
                cue_velocity: 90,
            },
        }
    }

    #[test]
    fn monotonic_ns_is_non_decreasing() {
        let first = monotonic_ns();
        let second = monotonic_ns();
        assert!(first >= 0);
        assert!(second >= first);
    }

    #[test]
    fn compute_step_timestamps_ns_matches_grid() {
        let timestamps = compute_step_timestamps_ns(1_000, 120.0, 4, 5).unwrap();
        assert_eq!(
            timestamps,
            vec![
                1_000,
                1_000 + 125_000_000,
                1_000 + 250_000_000,
                1_000 + 375_000_000,
                1_000 + 500_000_000
            ]
        );
        let deltas: Vec<i64> = timestamps
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert_eq!(deltas, vec![125_000_000; 4]);

        assert_eq!(
            compute_step_timestamps_ns(0, 60.0, 1, 3).unwrap(),
            vec![0, 1_000_000_000, 2_000_000_000]
        );
        assert!(compute_step_timestamps_ns(0, 120.0, 4, 0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn compute_step_timestamps_ns_rejects_invalid() {
        for (bpm, subdivisions, total) in [
            (0.0, 4, 4),
            (-10.0, 4, 4),
            (f64::NAN, 4, 4),
            (120.0, 0, 4),
            (120.0, 4, -1),
        ] {
            assert!(compute_step_timestamps_ns(0, bpm, subdivisions, total).is_err());
        }
    }

    #[test]
    fn compute_step_timestamps_ns_has_zero_cumulative_drift() {
        let start_ns = 123_456_789;
        let bpm = 137.0;
        let subdivisions = 4;
        let steps = 64;
        let timestamps =
            compute_step_timestamps_ns(start_ns, bpm, subdivisions, steps).unwrap();
        let step_ns = 60_000_000_000.0 / bpm / f64::from(subdivisions);
        assert_eq!(timestamps.len(), steps as usize);
        for (index, timestamp) in timestamps.iter().enumerate() {
            assert_eq!(
                *timestamp,
                (start_ns as f64 + index as f64 * step_ns).round_ties_even() as i64
            );
        }
        assert_eq!(
            timestamps[steps as usize - 1] - timestamps[0],
            ((steps - 1) as f64 * step_ns).round_ties_even() as i64
        );
    }

    #[test]
    fn hybrid_clock_non_realtime_grid() {
        let observed = Arc::new(Mutex::new(Vec::<(i32, i64, bool, bool)>::new()));
        let sink = Arc::clone(&observed);
        let clock = HybridClock::new(120.0, 4, 4)
            .unwrap()
            .with_realtime(false)
            .with_on_step(move |step, scheduled, downbeat, beat| {
                sink.lock().unwrap().push((step, scheduled, downbeat, beat));
            });
        clock.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while observed.lock().unwrap().len() < 5 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        clock.stop();
        assert!(!clock.running());

        let observed = observed.lock().unwrap();
        assert!(observed.len() >= 5);
        let scheduled: Vec<i64> = observed.iter().take(5).map(|entry| entry.1).collect();
        let deltas: Vec<i64> = scheduled
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert_eq!(deltas, vec![125_000_000; 4]);

        assert_eq!(observed[0].0, 0);
        assert!(observed[0].2);
        assert!(observed[0].3);
        assert!(!observed[1].2);
        assert!(!observed[1].3);
        assert!(!observed[4].2);
        assert!(observed[4].3);
    }

    #[test]
    fn hybrid_clock_realtime_applies_bpm_at_bar_boundary() {
        let scheduled = Arc::new(Mutex::new(Vec::<i64>::new()));
        let sink = Arc::clone(&scheduled);
        let builder = HybridClock::new(600.0, 1, 2)
            .unwrap()
            .with_realtime(true);
        let handle = builder.handle();
        let clock = builder.with_on_step(move |step, at_ns, _downbeat, _beat| {
            sink.lock().unwrap().push(at_ns);
            if step == 0 {
                handle.set_bpm(300.0).unwrap();
            }
        });
        clock.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while scheduled.lock().unwrap().len() < 6 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        clock.stop();

        let values = scheduled.lock().unwrap();
        assert!(values.len() >= 6);
        let deltas: Vec<i64> = values[..6]
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert_eq!(
            deltas,
            vec![100_000_000, 100_000_000, 200_000_000, 200_000_000, 200_000_000]
        );
    }

    #[test]
    fn hybrid_clock_bpm_setter_validation_and_idle_change() {
        let clock = HybridClock::new(120.0, 4, 4).unwrap();
        assert_eq!(clock.bpm(), 120.0);
        assert_eq!(clock.steps_per_bar(), 16);
        assert!((clock.step_duration_ns(None) - 125_000_000.0).abs() < 1e-6);
        clock.set_bpm(90.0).unwrap();
        assert_eq!(clock.bpm(), 90.0);
        assert!(clock.set_bpm(0.0).is_err());
        assert!(clock.set_bpm(-5.0).is_err());
        assert!(clock.set_bpm(f64::INFINITY).is_err());
        assert!(HybridClock::new(0.0, 4, 4).is_err());
        assert!(HybridClock::new(120.0, 0, 4).is_err());
        assert!(HybridClock::new(120.0, 4, 0).is_err());
        assert_eq!(HybridClock::default().bpm(), 120.0);
        assert_eq!(clock.handle().bpm(), 90.0);
    }

    #[test]
    fn hybrid_clock_stop_interrupts_long_wait() {
        let clock = HybridClock::new(60.0, 1, 1)
            .unwrap()
            .with_start_ns(monotonic_ns() + 10_000_000_000)
            .with_realtime(true);
        clock.start().unwrap();
        thread::sleep(Duration::from_millis(10));
        let before = Instant::now();
        clock.stop();
        assert!(before.elapsed() < Duration::from_secs(1));
        assert!(!clock.running());
    }

    #[test]
    fn hybrid_clock_bad_callback_does_not_kill_clock() {
        let observed = Arc::new(Mutex::new(0usize));
        let sink = Arc::clone(&observed);
        let clock = HybridClock::new(120.0, 4, 4)
            .unwrap()
            .with_realtime(false)
            .with_on_step(move |_step, _scheduled, _downbeat, _beat| {
                *sink.lock().unwrap() += 1;
                panic!("callback failure");
            });
        clock.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while *observed.lock().unwrap() < 3 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        clock.stop();
        assert!(*observed.lock().unwrap() >= 3);
    }

    #[test]
    fn midi_output_sender_is_safe_without_port() {
        let sender = MidiOutputSender::new(None, true);
        assert!(!sender.available());
        assert!(!sender.send_note(38, 100, 9, 0.03));
        assert_eq!(sender.last_error(), None);
        sender.close();
        sender.close();

        let disabled =
            MidiOutputSender::new(Some("Unused".to_string()), false);
        assert!(!disabled.available());
        assert!(!disabled.enabled());
        assert!(!disabled.send_note(38, 100, 9, 0.03));
        disabled.close();
    }

    #[test]
    fn midi_output_sender_missing_port_is_noop() {
        let sender = MidiOutputSender::new(
            Some("Definitely Missing Drum Port XYZ".to_string()),
            true,
        );
        assert!(!sender.available());
        assert!(sender.last_error().is_some());
        assert!(!sender.send_note(38, 100, 9, 0.03));
        sender.close();
    }

    struct FakeOutputPort {
        sent: Arc<Mutex<Vec<Vec<u8>>>>,
        closed: Arc<AtomicBool>,
        fail_send: Arc<AtomicBool>,
    }

    impl MidiOutputPort for FakeOutputPort {
        fn send(&mut self, message: &[u8]) -> Result<(), String> {
            if self.fail_send.load(Ordering::SeqCst) {
                return Err("send failed".to_string());
            }
            self.sent.lock().unwrap().push(message.to_vec());
            Ok(())
        }

        fn close(&mut self) {
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    fn fake_output_sender() -> (
        MidiOutputSender,
        Arc<Mutex<Vec<Vec<u8>>>>,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
    ) {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let closed = Arc::new(AtomicBool::new(false));
        let fail_send = Arc::new(AtomicBool::new(false));
        let port = FakeOutputPort {
            sent: Arc::clone(&sent),
            closed: Arc::clone(&closed),
            fail_send: Arc::clone(&fail_send),
        };
        let sender = MidiOutputSender::from_parts(
            Some("Fake Out".to_string()),
            true,
            Some(Box::new(port)),
            None,
        );
        (sender, sent, closed, fail_send)
    }

    #[test]
    fn midi_output_sender_sends_note_on_and_delayed_note_off() {
        let (sender, sent, closed, _) = fake_output_sender();
        assert!(sender.available());
        assert!(sender.send_note(38, 110, 9, 0.01));
        let deadline = Instant::now() + Duration::from_secs(1);
        while sent.lock().unwrap().len() < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        let messages = sent.lock().unwrap().clone();
        assert!(messages.len() >= 2);
        assert_eq!(messages[0], vec![0x99, 38, 110]);
        assert_eq!(messages[1], vec![0x89, 38, 0]);

        sender.close();
        assert!(closed.load(Ordering::SeqCst));
        assert!(!sender.available());
    }

    #[test]
    fn midi_output_sender_clamps_and_cancels_on_close() {
        let (sender, sent, closed, fail_send) = fake_output_sender();
        assert!(sender.send_note(300, 500, 20, 0.0));
        let deadline = Instant::now() + Duration::from_secs(1);
        while sent.lock().unwrap().len() < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        {
            let messages = sent.lock().unwrap();
            assert_eq!(messages[0], vec![0x9F, 127, 127]);
            assert_eq!(messages[1], vec![0x8F, 127, 0]);
            assert_eq!(messages.len(), 2);
        }

        // A pending long note-off is cancelled and no further bytes sent.
        assert!(sender.send_note(40, 80, 0, 5.0));
        assert_eq!(sent.lock().unwrap().len(), 3);
        sender.close();
        assert!(closed.load(Ordering::SeqCst));
        thread::sleep(Duration::from_millis(20));
        assert_eq!(sent.lock().unwrap().len(), 3);
        assert!(!sender.send_note(40, 80, 0, 0.01));

        let (sender, sent, _, fail_flag) = fake_output_sender();
        fail_flag.store(true, Ordering::SeqCst);
        let _ = fail_send;
        assert!(!sender.send_note(38, 100, 9, 0.01));
        assert_eq!(sender.last_error().as_deref(), Some("send failed"));
        assert!(sent.lock().unwrap().is_empty());
        sender.close();
    }

    fn make_slot(expected_ns: i64) -> GridSlot {
        grid_slot(expected_ns)
    }

    #[test]
    fn build_cycle_cues_default_matches_legacy_sequence() {
        let start_ns = 1_000_000_000;
        let beat_ns = 500_000_000.0;
        let response_start = start_ns + 12 * 500_000_000;
        let call_slot = make_slot(start_ns + 8 * 500_000_000);
        let expected: Vec<Cue> = vec![
            (1_000_000_000, CLICK_NOTE, 108),
            (1_500_000_000, CLICK_NOTE, 76),
            (2_000_000_000, CLICK_NOTE, 76),
            (2_500_000_000, CLICK_NOTE, 76),
            (3_000_000_000, CLICK_NOTE, 108),
            (3_500_000_000, CLICK_NOTE, 76),
            (4_000_000_000, CLICK_NOTE, 76),
            (4_500_000_000, CLICK_NOTE, 76),
            (5_000_000_000, 38, 90),
            (7_000_000_000, CLICK_NOTE, 104),
            (7_500_000_000, CLICK_NOTE, 72),
            (8_000_000_000, CLICK_NOTE, 72),
            (8_500_000_000, CLICK_NOTE, 72),
        ]
        .into_iter()
        .map(Cue::from)
        .collect();

        let legacy = build_cycle_cues(
            start_ns,
            beat_ns,
            1,
            4.0,
            &[call_slot.clone()],
            response_start,
            2,
            CLICK_NOTE,
            None,
        )
        .unwrap();
        let explicit_default = build_cycle_cues(
            start_ns,
            beat_ns,
            1,
            4.0,
            &[call_slot],
            response_start,
            2,
            CLICK_NOTE,
            Some(&ClickPattern::default()),
        )
        .unwrap();
        assert_eq!(legacy, expected);
        assert_eq!(explicit_default, expected);
    }

    #[test]
    fn build_cycle_cues_legacy_click_note_and_pattern_override() {
        let cues = build_cycle_cues(
            0,
            1_000_000_000.0,
            1,
            4.0,
            &[],
            4_000_000_000,
            1,
            99,
            None,
        )
        .unwrap();
        let notes: Vec<i32> = cues.iter().map(|cue| cue.note).collect();
        assert!(notes.iter().all(|note| *note == 99));

        let pattern = ClickPattern {
            click_note: 42,
            ..ClickPattern::default()
        };
        let cues = build_cycle_cues(
            0,
            1_000_000_000.0,
            1,
            4.0,
            &[],
            4_000_000_000,
            1,
            99,
            Some(&pattern),
        )
        .unwrap();
        assert!(cues.iter().all(|cue| cue.note == 42));
    }

    #[test]
    fn build_cycle_cues_custom_beats_and_subdivisions() {
        let response_start = 5_000_000_000;
        let beat_ns = 250_000_000.0;
        let pattern = ClickPattern {
            beats: vec![0, 2],
            ..ClickPattern::default()
        };
        let cues = build_cycle_cues(
            0,
            beat_ns,
            2,
            4.0,
            &[],
            response_start,
            0,
            CLICK_NOTE,
            Some(&pattern),
        )
        .unwrap();
        let expected: Vec<Cue> = [
            (response_start, 104),
            (response_start + 2 * 250_000_000, 72),
            (response_start + 4 * 250_000_000, 104),
            (response_start + 6 * 250_000_000, 72),
        ]
        .into_iter()
        .map(|(due_ns, velocity)| Cue {
            due_ns,
            note: CLICK_NOTE,
            velocity,
        })
        .collect();
        assert_eq!(cues, expected);

        let pattern = ClickPattern {
            beats: vec![0],
            subdivisions_per_beat: 2,
            ..ClickPattern::default()
        };
        let cues = build_cycle_cues(
            0,
            1_000_000_000.0,
            1,
            4.0,
            &[],
            10_000_000_000,
            0,
            CLICK_NOTE,
            Some(&pattern),
        )
        .unwrap();
        assert_eq!(
            cues,
            vec![
                Cue {
                    due_ns: 10_000_000_000,
                    note: CLICK_NOTE,
                    velocity: 104
                },
                Cue {
                    due_ns: 10_500_000_000,
                    note: CLICK_NOTE,
                    velocity: 60
                }
            ]
        );
    }

    #[test]
    fn build_cycle_cues_gap_click_restarts_at_response() {
        let response_start = 100_000_000_000;
        let beat_ns = 100_000_000.0;
        let pattern = ClickPattern {
            click_bars: 1,
            gap_bars: 1,
            ..ClickPattern::default()
        };
        let slot = make_slot(4 * 100_000_000);
        let cues = build_cycle_cues(
            0,
            beat_ns,
            4,
            4.0,
            &[slot],
            response_start,
            0,
            CLICK_NOTE,
            Some(&pattern),
        )
        .unwrap();
        let response_cues: Vec<Cue> = cues
            .iter()
            .copied()
            .filter(|cue| cue.due_ns >= response_start)
            .collect();
        let expected_offsets = [
            (0, 104),
            (1, 72),
            (2, 72),
            (3, 72),
            (8, 104),
            (9, 72),
            (10, 72),
            (11, 72),
        ];
        let expected: Vec<Cue> = expected_offsets
            .iter()
            .map(|(beat, velocity)| Cue {
                due_ns: response_start + beat * 100_000_000,
                note: CLICK_NOTE,
                velocity: *velocity,
            })
            .collect();
        assert_eq!(response_cues, expected);
        assert!(cues.iter().any(|cue| cue.due_ns == 400_000_000
            && cue.note == 38
            && cue.velocity == 90));
    }

    #[test]
    fn build_cycle_cues_empty_beats_and_validation() {
        let pattern = ClickPattern {
            beats: vec![],
            ..ClickPattern::default()
        };
        let cues = build_cycle_cues(
            0,
            500_000_000.0,
            2,
            4.0,
            &[],
            10_000_000_000,
            1,
            CLICK_NOTE,
            Some(&pattern),
        )
        .unwrap();
        assert_eq!(cues.len(), 4);
        assert!(cues.iter().all(|cue| cue.note == CLICK_NOTE));
        assert_eq!(
            cues.iter().map(|cue| cue.velocity).collect::<Vec<_>>(),
            vec![108, 76, 76, 76]
        );

        let invalid = ClickPattern {
            subdivisions_per_beat: 0,
            ..ClickPattern::default()
        };
        assert!(build_cycle_cues(
            0,
            1_000_000_000.0,
            1,
            4.0,
            &[],
            4_000_000_000,
            0,
            CLICK_NOTE,
            Some(&invalid)
        )
        .is_err());
    }

    #[test]
    fn build_cycle_cues_sorts_by_due_time() {
        let slot = make_slot(1_500_000_000);
        let cues = build_cycle_cues(
            0,
            500_000_000.0,
            1,
            4.0,
            &[slot],
            3_000_000_000,
            0,
            CLICK_NOTE,
            None,
        )
        .unwrap();
        let due: Vec<i64> = cues.iter().map(|cue| cue.due_ns).collect();
        assert!(due.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[derive(Clone, Default)]
    struct RecordingSender {
        sent: Arc<Mutex<Vec<(i64, i32, i32, i32, f64)>>>,
        accept: Arc<AtomicBool>,
    }

    impl RecordingSender {
        fn new() -> Self {
            Self {
                sent: Arc::new(Mutex::new(Vec::new())),
                accept: Arc::new(AtomicBool::new(true)),
            }
        }

        fn events(&self) -> Vec<(i64, i32, i32, i32, f64)> {
            self.sent.lock().unwrap().clone()
        }
    }

    impl MidiNoteSender for RecordingSender {
        fn send_note(
            &self,
            note: i32,
            velocity: i32,
            channel: i32,
            duration_s: f64,
        ) -> bool {
            if !self.accept.load(Ordering::SeqCst) {
                return false;
            }
            self.sent
                .lock()
                .unwrap()
                .push((monotonic_ns(), note, velocity, channel, duration_s));
            true
        }
    }

    #[test]
    fn cue_scheduler_dispatches_in_order_with_accurate_timing() {
        let sender = RecordingSender::new();
        let scheduler = HybridCueScheduler::new(Some(Arc::new(sender.clone())));
        let base = monotonic_ns() + 50_000_000;
        let targets = [
            Cue {
                due_ns: base,
                note: 37,
                velocity: 108,
            },
            Cue {
                due_ns: base + 30_000_000,
                note: 38,
                velocity: 100,
            },
            Cue {
                due_ns: base + 60_000_000,
                note: 36,
                velocity: 104,
            },
        ];
        scheduler.schedule(targets).unwrap();
        assert!(scheduler.running());
        let deadline = Instant::now() + Duration::from_secs(2);
        while sender.events().len() < 3 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        let events = sender.events();
        assert_eq!(events.len(), 3);
        assert_eq!(
            events.iter().map(|event| event.1).collect::<Vec<_>>(),
            vec![37, 38, 36]
        );
        for (event, target) in events.iter().zip(targets.iter()) {
            let error_ms = (event.0 - target.due_ns).abs() as f64 / 1_000_000.0;
            assert!(error_ms < 25.0, "cue jitter too high: {error_ms} ms");
            assert_eq!(event.2, target.velocity);
            assert_eq!(event.3, 9);
            assert!((event.4 - 0.03).abs() < 1e-12);
        }
        assert_eq!(scheduler.sent_count(), 3);
        scheduler.stop();
        assert!(!scheduler.running());
    }

    #[test]
    fn cue_scheduler_cancel_and_replace_drop_pending_cues() {
        let sender = RecordingSender::new();
        let scheduler = HybridCueScheduler::new(Some(Arc::new(sender.clone())));
        let far = monotonic_ns() + 300_000_000;
        scheduler
            .schedule([Cue {
                due_ns: far,
                note: 49,
                velocity: 110,
            }])
            .unwrap();
        scheduler.cancel();
        thread::sleep(Duration::from_millis(50));
        assert!(sender.events().is_empty());

        // Replace a far-future schedule with a near cue; only the new one fires.
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 200_000_000,
                note: 49,
                velocity: 110,
            }])
            .unwrap();
        let near_due = monotonic_ns() + 20_000_000;
        scheduler
            .schedule([Cue {
                due_ns: near_due,
                note: 38,
                velocity: 90,
            }])
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while sender.events().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(sender.events().len(), 1);
        assert_eq!(sender.events()[0].1, 38);
        thread::sleep(Duration::from_millis(40));
        assert_eq!(sender.events().len(), 1);
        assert_eq!(scheduler.sent_count(), 1);
        scheduler.stop();
    }

    #[test]
    fn cue_scheduler_mute_predicate_and_failed_sender() {
        let sender = RecordingSender::new();
        let muted = Arc::new(AtomicBool::new(true));
        let muted_for_fn = Arc::clone(&muted);
        let scheduler = HybridCueScheduler::new(Some(Arc::new(sender.clone())))
            .with_muted_fn(move || muted_for_fn.load(Ordering::SeqCst))
            .with_channel(4)
            .with_duration_s(0.05);
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 20_000_000,
                note: 37,
                velocity: 108,
            }])
            .unwrap();
        thread::sleep(Duration::from_millis(80));
        assert!(sender.events().is_empty());
        assert_eq!(scheduler.sent_count(), 0);

        muted.store(false, Ordering::SeqCst);
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 20_000_000,
                note: 37,
                velocity: 108,
            }])
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while sender.events().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        let events = sender.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].3, 4);
        assert!((events[0].4 - 0.05).abs() < 1e-12);
        assert_eq!(scheduler.sent_count(), 1);

        sender.accept.store(false, Ordering::SeqCst);
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 10_000_000,
                note: 38,
                velocity: 90,
            }])
            .unwrap();
        thread::sleep(Duration::from_millis(60));
        assert_eq!(scheduler.sent_count(), 1);
        scheduler.stop();
    }

    #[test]
    fn cue_scheduler_drops_stale_cues() {
        let sender = RecordingSender::new();
        let scheduler = HybridCueScheduler::new(Some(Arc::new(sender.clone())));
        let stale_due = monotonic_ns() - MAX_STALE_CUE_NS - 100_000_000;
        scheduler
            .schedule([Cue {
                due_ns: stale_due,
                note: 37,
                velocity: 108,
            }])
            .unwrap();
        thread::sleep(Duration::from_millis(80));
        assert!(sender.events().is_empty());
        assert_eq!(scheduler.sent_count(), 0);

        // A fresh cue after the stale one is still delivered.
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 10_000_000,
                note: 38,
                velocity: 90,
            }])
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while sender.events().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(sender.events().len(), 1);
        scheduler.stop();
    }

    #[test]
    fn cue_scheduler_restarts_after_stop_and_drop_stops_thread() {
        let sender = RecordingSender::new();
        let scheduler = HybridCueScheduler::new(Some(Arc::new(sender.clone())));
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 10_000_000,
                note: 37,
                velocity: 108,
            }])
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while sender.events().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        scheduler.stop();
        assert!(!scheduler.running());
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns() + 10_000_000,
                note: 38,
                velocity: 90,
            }])
            .unwrap();
        assert!(scheduler.running());
        let deadline = Instant::now() + Duration::from_secs(1);
        while sender.events().len() < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(sender.events().len(), 2);

        // Dropping stops the worker; verified indirectly by no new dispatch after
        // scheduling is impossible and the old sender isn't called again.
        let before = sender.events().len();
        drop(scheduler);
        thread::sleep(Duration::from_millis(30));
        assert_eq!(sender.events().len(), before);
    }

    #[test]
    fn cue_scheduler_without_sender_is_safe() {
        let scheduler = HybridCueScheduler::new(None);
        scheduler
            .schedule([Cue {
                due_ns: monotonic_ns(),
                note: 37,
                velocity: 108,
            }])
            .unwrap();
        thread::sleep(Duration::from_millis(40));
        assert_eq!(scheduler.sent_count(), 0);
        scheduler.stop();
    }
}
