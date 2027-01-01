//! Structured practice routines and a deterministic block timer.
//!
//! A [`RoutinePlan`] is an ordered list of timed practice blocks with a
//! category, human-facing instructions and an optional action hint that the GUI
//! can turn into a quick jump (for example opening Drill with a suggested
//! pattern or opening Progress).
//!
//! [`RoutineSession`] drives one plan against explicit nanosecond timestamps.
//! It is completely deterministic: callers pass `now_ns` to `start`, `pause`,
//! `resume`, `advance` and the navigation helpers, so unit tests never sleep.
//! Paused time is never consumed, block transitions carry leftover time into
//! the next block, and completion is derived from per-block status/elapsed
//! accounting.

use crate::engine::generator::PATTERN_NAMES;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Nanoseconds in one second (the clock domain used by the rest of the engine).
pub const NANOS_PER_SECOND: i64 = 1_000_000_000;
/// Nanoseconds in one minute.
pub const NANOS_PER_MINUTE: i64 = 60 * NANOS_PER_SECOND;

/// Default built-in plan id used by new installations and legacy settings.
pub const DEFAULT_ROUTINE_PLAN_ID: &str = "quick-15";

/// Broad purpose of a routine block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutineCategory {
    Warmup,
    Technique,
    Timing,
    Chart,
    Groove,
    CoolDown,
}

impl RoutineCategory {
    pub const ALL: [RoutineCategory; 6] = [
        RoutineCategory::Warmup,
        RoutineCategory::Technique,
        RoutineCategory::Timing,
        RoutineCategory::Chart,
        RoutineCategory::Groove,
        RoutineCategory::CoolDown,
    ];

    /// Stable snake_case identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            RoutineCategory::Warmup => "warmup",
            RoutineCategory::Technique => "technique",
            RoutineCategory::Timing => "timing",
            RoutineCategory::Chart => "chart",
            RoutineCategory::Groove => "groove",
            RoutineCategory::CoolDown => "cool_down",
        }
    }

    /// Short human-facing label for badges and timeline rows.
    pub fn label(self) -> &'static str {
        match self {
            RoutineCategory::Warmup => "Warm-up",
            RoutineCategory::Technique => "Rudiments & technique",
            RoutineCategory::Timing => "Timing & gap-click",
            RoutineCategory::Chart => "Chart & weak bars",
            RoutineCategory::Groove => "Groove / free play",
            RoutineCategory::CoolDown => "Cool-down",
        }
    }
}

impl fmt::Display for RoutineCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Optional quick-jump action attached to a routine block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RoutineAction {
    /// Open the Drill screen, optionally selecting a built-in pattern. When
    /// `pattern` is `None`, the GUI drills the selected (or first) library
    /// chart and falls back gracefully if the library is empty.
    OpenDrill {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pattern: Option<String>,
    },
    /// Open the Progress screen (weak bars, history and next suggestions).
    OpenProgress,
    /// Open the Settings screen (click/gap trainer, kit and display options).
    OpenSettings,
    /// Open the Library screen to choose or import a chart.
    OpenLibrary,
}

impl RoutineAction {
    /// Short button label for the GUI quick-jump action.
    pub fn label(&self) -> String {
        match self {
            RoutineAction::OpenDrill {
                pattern: Some(pattern),
            } => format!("Open Drill · {pattern}"),
            RoutineAction::OpenDrill { pattern: None } => "Open Drill · chart".to_string(),
            RoutineAction::OpenProgress => "Open Progress".to_string(),
            RoutineAction::OpenSettings => "Open Settings".to_string(),
            RoutineAction::OpenLibrary => "Open Library".to_string(),
        }
    }
}

/// One timed practice block inside a [`RoutinePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineBlock {
    /// Stable unique id within the plan (and catalog).
    pub id: String,
    pub category: RoutineCategory,
    /// Human title shown on the current-block card and timeline.
    pub title: String,
    /// Practical instruction text for the block.
    pub description: String,
    /// Planned duration in whole seconds (always > 0 for valid plans).
    pub duration_secs: u32,
    /// Optional quick-jump hint into another screen or pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<RoutineAction>,
}

impl RoutineBlock {
    /// Planned duration in nanoseconds.
    pub fn duration_ns(&self) -> i64 {
        i64::from(self.duration_secs).saturating_mul(NANOS_PER_SECOND)
    }
}

/// A complete structured practice routine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutinePlan {
    /// Stable unique plan id persisted in GUI settings.
    pub id: String,
    pub title: String,
    /// One-line summary shown on selector cards.
    pub description: String,
    pub blocks: Vec<RoutineBlock>,
}

impl RoutinePlan {
    /// Exact total duration in whole seconds (sum of all block durations).
    pub fn total_duration_secs(&self) -> u32 {
        self.blocks
            .iter()
            .map(|block| block.duration_secs)
            .sum::<u32>()
    }

    /// Exact total duration in nanoseconds.
    pub fn total_duration_ns(&self) -> i64 {
        self.blocks
            .iter()
            .map(RoutineBlock::duration_ns)
            .sum::<i64>()
    }

    pub fn total_duration_minutes(&self) -> u32 {
        (self.total_duration_secs() + 30) / 60
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Find a block by stable id.
    pub fn block_by_id(&self, id: &str) -> Option<&RoutineBlock> {
        self.blocks.iter().find(|block| block.id == id)
    }
}

fn block(
    id: &str,
    category: RoutineCategory,
    title: &str,
    description: &str,
    duration_secs: u32,
    action: Option<RoutineAction>,
) -> RoutineBlock {
    RoutineBlock {
        id: id.to_string(),
        category,
        title: title.to_string(),
        description: description.to_string(),
        duration_secs,
        action,
    }
}

fn pattern_action(pattern: &str) -> Option<RoutineAction> {
    Some(RoutineAction::OpenDrill {
        pattern: Some(pattern.to_string()),
    })
}

/// Complete built-in routine catalog.
///
/// Durations are exact:
/// - `quick-15`: 900 s (15 min)
/// - `focused-30`: 1800 s (30 min)
/// - `full-50`: 3000 s (50 min)
pub fn routine_catalog() -> Vec<RoutinePlan> {
    vec![
        RoutinePlan {
            id: "quick-15".to_string(),
            title: "Quick 15".to_string(),
            description:
                "A compact all-round session: warm up, hit one rudiment, sharpen timing, touch a chart and play out."
                    .to_string(),
            blocks: vec![
                block(
                    "quick-15-warmup",
                    RoutineCategory::Warmup,
                    "Stick warm-up",
                    "Loosen the wrists and play even single strokes at a comfortable tempo. Stay relaxed before adding speed.",
                    120,
                    pattern_action("single_stroke"),
                ),
                block(
                    "quick-15-rudiment",
                    RoutineCategory::Technique,
                    "Rudiment focus: paradiddles",
                    "Run paradiddles with a steady pulse. Keep the accents clear and listen for an even lead-hand transition.",
                    180,
                    pattern_action("paradiddle"),
                ),
                block(
                    "quick-15-timing",
                    RoutineCategory::Timing,
                    "Gap-click timing",
                    "Shape a gap-click pattern in Settings: a few clicked bars followed by silent bars you keep in time by ear.",
                    180,
                    Some(RoutineAction::OpenSettings),
                ),
                block(
                    "quick-15-chart",
                    RoutineCategory::Chart,
                    "Chart weak bars",
                    "Open Progress, pick the weakest bar in a chart and loop it slowly before reconnecting the full groove.",
                    180,
                    Some(RoutineAction::OpenProgress),
                ),
                block(
                    "quick-15-groove",
                    RoutineCategory::Groove,
                    "Groove play-along",
                    "Take the rudiments to the kit: play a relaxed syncopated groove and keep your pulse steady through fills.",
                    150,
                    pattern_action("syncopated_groove"),
                ),
                block(
                    "quick-15-cooldown",
                    RoutineCategory::CoolDown,
                    "Cool-down & stretch",
                    "Drop the tempo with light singles or a quiet groove. Stretch forearms and wrists, then note one thing to improve next time.",
                    90,
                    Some(RoutineAction::OpenProgress),
                ),
            ],
        },
        RoutinePlan {
            id: "focused-30".to_string(),
            title: "Focused 30".to_string(),
            description:
                "A balanced half-hour block session with two technique slots and a dedicated weak-bar chart loop."
                    .to_string(),
            blocks: vec![
                block(
                    "focused-30-warmup",
                    RoutineCategory::Warmup,
                    "Full stick warm-up",
                    "Start with slow single strokes, then build speed in small steps. Keep shoulders and grip loose throughout.",
                    180,
                    pattern_action("single_stroke"),
                ),
                block(
                    "focused-30-rudiment",
                    RoutineCategory::Technique,
                    "Double strokes & control",
                    "Work double strokes at an even volume. Focus on rebound and keep both hands matching in height and tone.",
                    300,
                    pattern_action("double_stroke"),
                ),
                block(
                    "focused-30-timing",
                    RoutineCategory::Timing,
                    "Gap-click discipline",
                    "In Settings, set a click/gap pattern that gives you one or two bars of silence. Stay locked when the click returns.",
                    300,
                    Some(RoutineAction::OpenSettings),
                ),
                block(
                    "focused-30-chart",
                    RoutineCategory::Chart,
                    "Chart weak-bar loop",
                    "Drill your current chart and isolate the weakest bars. Use progress history to pick the loop, then play through.",
                    360,
                    Some(RoutineAction::OpenDrill { pattern: None }),
                ),
                block(
                    "focused-30-rudiment-2",
                    RoutineCategory::Technique,
                    "Paradiddle diddles",
                    "Slow paradiddle-diddles until the doubles are relaxed, then raise the tempo while keeping the pulse even.",
                    240,
                    pattern_action("paradiddle_diddle"),
                ),
                block(
                    "focused-30-groove",
                    RoutineCategory::Groove,
                    "Groove & dynamics",
                    "Play a syncopated groove and shape ghost notes against the backbeat. Keep the time-feel steady while varying volume.",
                    300,
                    pattern_action("syncopated_groove"),
                ),
                block(
                    "focused-30-cooldown",
                    RoutineCategory::CoolDown,
                    "Cool-down & review",
                    "Finish with slow, quiet singles and check Progress. Write down one win and one focus for tomorrow.",
                    120,
                    Some(RoutineAction::OpenProgress),
                ),
            ],
        },
        RoutinePlan {
            id: "full-50".to_string(),
            title: "Full 50".to_string(),
            description:
                "A deep fifty-minute session: extended warm-up, two technique blocks, gap-click timing, chart work and a long groove finish."
                    .to_string(),
            blocks: vec![
                block(
                    "full-50-warmup",
                    RoutineCategory::Warmup,
                    "Extended stick warm-up",
                    "Begin with slow full strokes and gentle wrist circles. Work through single strokes from slow to medium tempo.",
                    240,
                    pattern_action("single_stroke"),
                ),
                block(
                    "full-50-technique-1",
                    RoutineCategory::Technique,
                    "Double-stroke endurance",
                    "Build clean double strokes over longer runs. Keep the sticks low, relax the grip and avoid squeezing.",
                    420,
                    pattern_action("double_stroke"),
                ),
                block(
                    "full-50-timing",
                    RoutineCategory::Timing,
                    "Gap-click deep work",
                    "In Settings, design a gap-click pattern with several silent bars. Re-enter on time and check against the click.",
                    360,
                    Some(RoutineAction::OpenSettings),
                ),
                block(
                    "full-50-chart-1",
                    RoutineCategory::Chart,
                    "Weak bars & transitions",
                    "Open Drill on your selected chart. Loop the bars that break down, then practice the transitions into and out of them.",
                    480,
                    Some(RoutineAction::OpenDrill { pattern: None }),
                ),
                block(
                    "full-50-technique-2",
                    RoutineCategory::Technique,
                    "Polyrhythm control",
                    "Practice a 3:2 polyrhythm inside the pulse. Say the grouping out loud and keep the downbeats steady.",
                    360,
                    pattern_action("polyrhythm_3_2"),
                ),
                block(
                    "full-50-groove",
                    RoutineCategory::Groove,
                    "Kit groove & feel",
                    "Play a syncopated groove at a relaxed tempo. Focus on pocket, consistent backbeat and controlled dynamics.",
                    540,
                    pattern_action("syncopated_groove"),
                ),
                block(
                    "full-50-review",
                    RoutineCategory::Chart,
                    "Progress review & weak bars",
                    "Review Progress for your weakest bars and clean BPM. Pick one target to carry into tomorrow's session.",
                    300,
                    Some(RoutineAction::OpenProgress),
                ),
                block(
                    "full-50-cooldown",
                    RoutineCategory::CoolDown,
                    "Cool-down & stretch",
                    "Ease off with quiet slow singles or a simple groove, then stretch wrists, forearms and shoulders.",
                    300,
                    None,
                ),
            ],
        },
    ]
}

/// Alias for [`routine_catalog`] matching other engine list helpers.
pub fn list_routine_plans() -> Vec<RoutinePlan> {
    routine_catalog()
}

/// Find a built-in plan by id.
pub fn find_routine_plan(id: &str) -> Option<RoutinePlan> {
    routine_catalog().into_iter().find(|plan| plan.id == id)
}

/// Look up a built-in plan, returning a user-facing error when unknown.
pub fn lookup_routine_plan(id: &str) -> Result<RoutinePlan, String> {
    if let Some(plan) = find_routine_plan(id) {
        return Ok(plan);
    }
    let available = routine_catalog()
        .into_iter()
        .map(|plan| plan.id)
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unknown routine plan '{id}'; available plans: {available}"
    ))
}

/// True when `id` names a built-in routine plan.
pub fn routine_plan_exists(id: &str) -> bool {
    find_routine_plan(id).is_some()
}

/// Validate one plan's ids, durations, text and action hints.
pub fn validate_routine_plan(plan: &RoutinePlan) -> Result<(), String> {
    if plan.id.trim().is_empty() {
        return Err("Routine plan id must not be empty.".to_string());
    }
    if plan.title.trim().is_empty() {
        return Err(format!("Routine '{}' needs a title.", plan.id));
    }
    if plan.blocks.is_empty() {
        return Err(format!("Routine '{}' has no blocks.", plan.id));
    }
    let mut seen = BTreeSet::new();
    for (index, block) in plan.blocks.iter().enumerate() {
        if block.id.trim().is_empty() {
            return Err(format!(
                "Routine '{}' block {} has an empty id.",
                plan.id,
                index + 1
            ));
        }
        if !seen.insert(block.id.as_str()) {
            return Err(format!(
                "Routine '{}' has duplicate block id '{}'.",
                plan.id, block.id
            ));
        }
        if block.title.trim().is_empty() {
            return Err(format!(
                "Routine '{}' block '{}' needs a title.",
                plan.id, block.id
            ));
        }
        if block.description.trim().is_empty() {
            return Err(format!(
                "Routine '{}' block '{}' needs a description.",
                plan.id, block.id
            ));
        }
        if block.duration_secs == 0 {
            return Err(format!(
                "Routine '{}' block '{}' must have a positive duration.",
                plan.id, block.id
            ));
        }
        if let Some(RoutineAction::OpenDrill {
            pattern: Some(pattern),
        }) = &block.action
        {
            if !PATTERN_NAMES.contains(&pattern.as_str()) {
                return Err(format!(
                    "Routine '{}' block '{}' references unknown drill pattern '{}'; available patterns: {}.",
                    plan.id,
                    block.id,
                    pattern,
                    PATTERN_NAMES.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Validate the built-in catalog, including global plan/block id uniqueness.
pub fn validate_routine_catalog() -> Result<(), String> {
    let plans = routine_catalog();
    let mut plan_ids = BTreeSet::new();
    let mut block_ids = BTreeSet::new();
    for plan in &plans {
        validate_routine_plan(plan)?;
        if !plan_ids.insert(plan.id.as_str()) {
            return Err(format!("Duplicate routine plan id '{}'.", plan.id));
        }
        for block in &plan.blocks {
            if !block_ids.insert(block.id.as_str()) {
                return Err(format!(
                    "Duplicate routine block id '{}' across plans.",
                    block.id
                ));
            }
        }
    }
    Ok(())
}

/// Lifecycle state of a routine timer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutineTimerState {
    #[default]
    Idle,
    Running,
    Paused,
    Finished,
}

impl RoutineTimerState {
    pub fn as_str(self) -> &'static str {
        match self {
            RoutineTimerState::Idle => "idle",
            RoutineTimerState::Running => "running",
            RoutineTimerState::Paused => "paused",
            RoutineTimerState::Finished => "finished",
        }
    }
}

impl fmt::Display for RoutineTimerState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Resolution status of one block in a session (the active block is derived
/// from the session's current index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutineBlockStatus {
    #[default]
    Pending,
    Completed,
    Skipped,
}

/// Deterministic timer for one [`RoutinePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutineSession {
    plan: RoutinePlan,
    state: RoutineTimerState,
    block_statuses: Vec<RoutineBlockStatus>,
    block_elapsed_ns: Vec<i64>,
    current_index: Option<usize>,
    last_tick_ns: Option<i64>,
    started_at_ns: Option<i64>,
    finished_at_ns: Option<i64>,
}

impl RoutineSession {
    /// Build an idle session for a validated plan.
    pub fn new(plan: RoutinePlan) -> Result<Self, String> {
        validate_routine_plan(&plan)?;
        let count = plan.blocks.len();
        Ok(Self {
            plan,
            state: RoutineTimerState::Idle,
            block_statuses: vec![RoutineBlockStatus::Pending; count],
            block_elapsed_ns: vec![0; count],
            current_index: Some(0),
            last_tick_ns: None,
            started_at_ns: None,
            finished_at_ns: None,
        })
    }

    /// Build an idle session from a built-in plan id.
    pub fn with_plan_id(id: &str) -> Result<Self, String> {
        Self::new(lookup_routine_plan(id)?)
    }

    pub fn plan(&self) -> &RoutinePlan {
        &self.plan
    }

    pub fn plan_id(&self) -> &str {
        &self.plan.id
    }

    pub fn state(&self) -> RoutineTimerState {
        self.state
    }

    pub fn is_idle(&self) -> bool {
        self.state == RoutineTimerState::Idle
    }

    pub fn is_running(&self) -> bool {
        self.state == RoutineTimerState::Running
    }

    pub fn is_paused(&self) -> bool {
        self.state == RoutineTimerState::Paused
    }

    pub fn is_finished(&self) -> bool {
        self.state == RoutineTimerState::Finished
    }

    pub fn is_complete(&self) -> bool {
        self.is_finished()
    }

    pub fn is_started(&self) -> bool {
        self.state != RoutineTimerState::Idle
    }

    pub fn started_at_ns(&self) -> Option<i64> {
        self.started_at_ns
    }

    pub fn finished_at_ns(&self) -> Option<i64> {
        self.finished_at_ns
    }

    pub fn current_index(&self) -> Option<usize> {
        self.current_index
    }

    pub fn current_block(&self) -> Option<&RoutineBlock> {
        self.current_index
            .and_then(|index| self.plan.blocks.get(index))
    }

    pub fn block_status(&self, index: usize) -> Option<RoutineBlockStatus> {
        self.block_statuses.get(index).copied()
    }

    /// True when `index` is the session's current block.
    pub fn is_active_block(&self, index: usize) -> bool {
        self.state != RoutineTimerState::Finished && self.current_index == Some(index)
    }

    pub fn is_block_completed(&self, index: usize) -> bool {
        self.block_statuses.get(index) == Some(&RoutineBlockStatus::Completed)
    }

    pub fn is_block_skipped(&self, index: usize) -> bool {
        self.block_statuses.get(index) == Some(&RoutineBlockStatus::Skipped)
    }

    /// Elapsed timer nanoseconds for one block (capped at its duration).
    pub fn elapsed_block_ns(&self, index: usize) -> i64 {
        let Some(block) = self.plan.blocks.get(index) else {
            return 0;
        };
        let elapsed = self.block_elapsed_ns.get(index).copied().unwrap_or(0);
        elapsed.clamp(0, block.duration_ns())
    }

    /// Remaining nanoseconds for one block. Completed and skipped blocks have
    /// no remaining time.
    pub fn remaining_block_ns(&self, index: usize) -> i64 {
        let Some(block) = self.plan.blocks.get(index) else {
            return 0;
        };
        match self
            .block_status(index)
            .unwrap_or(RoutineBlockStatus::Pending)
        {
            RoutineBlockStatus::Completed | RoutineBlockStatus::Skipped => 0,
            RoutineBlockStatus::Pending => {
                (block.duration_ns() - self.elapsed_block_ns(index)).max(0)
            }
        }
    }

    /// Progress fraction (0..=1) inside one block.
    pub fn block_fraction(&self, index: usize) -> f32 {
        let Some(block) = self.plan.blocks.get(index) else {
            return 0.0;
        };
        let duration = block.duration_ns();
        if duration <= 0 {
            return 0.0;
        }
        (self.elapsed_block_ns(index) as f32 / duration as f32).clamp(0.0, 1.0)
    }

    pub fn elapsed_in_block_ns(&self) -> i64 {
        self.current_index
            .map(|index| self.elapsed_block_ns(index))
            .unwrap_or(0)
    }

    pub fn remaining_in_block_ns(&self) -> i64 {
        self.current_index
            .map(|index| self.remaining_block_ns(index))
            .unwrap_or(0)
    }

    pub fn current_block_fraction(&self) -> f32 {
        if self.state == RoutineTimerState::Finished {
            return 1.0;
        }
        self.current_index
            .map(|index| self.block_fraction(index))
            .unwrap_or(0.0)
    }

    /// Sum of per-block elapsed timer time.
    pub fn elapsed_total_ns(&self) -> i64 {
        (0..self.plan.blocks.len())
            .map(|index| self.elapsed_block_ns(index))
            .sum()
    }

    /// Remaining planned time across pending (and current) blocks.
    pub fn remaining_total_ns(&self) -> i64 {
        if self.state == RoutineTimerState::Finished {
            return 0;
        }
        (0..self.plan.blocks.len())
            .map(|index| self.remaining_block_ns(index))
            .sum()
    }

    pub fn total_duration_ns(&self) -> i64 {
        self.plan.total_duration_ns()
    }

    /// Overall plan progress: elapsed current work plus resolved skipped
    /// blocks, divided by the total planned duration.
    pub fn overall_fraction(&self) -> f32 {
        if self.state == RoutineTimerState::Finished {
            return 1.0;
        }
        let total = self.plan.total_duration_ns();
        if total <= 0 {
            return 0.0;
        }
        let remaining = self.remaining_total_ns().clamp(0, total);
        ((total - remaining) as f32 / total as f32).clamp(0.0, 1.0)
    }

    pub fn completed_blocks(&self) -> usize {
        self.block_statuses
            .iter()
            .filter(|status| **status == RoutineBlockStatus::Completed)
            .count()
    }

    pub fn skipped_blocks(&self) -> usize {
        self.block_statuses
            .iter()
            .filter(|status| **status == RoutineBlockStatus::Skipped)
            .count()
    }

    fn reset_blocks(&mut self) {
        let count = self.plan.blocks.len();
        self.block_statuses = vec![RoutineBlockStatus::Pending; count];
        self.block_elapsed_ns = vec![0; count];
        self.current_index = if count == 0 { None } else { Some(0) };
        self.last_tick_ns = None;
        self.started_at_ns = None;
        self.finished_at_ns = None;
    }

    /// Replace the selected plan and return to an idle timer at block 0.
    pub fn select_plan(&mut self, plan: RoutinePlan) -> Result<(), String> {
        validate_routine_plan(&plan)?;
        *self = Self::new(plan)?;
        Ok(())
    }

    /// Replace the selected plan by built-in id and return to idle block 0.
    pub fn select_plan_by_id(&mut self, id: &str) -> Result<(), String> {
        self.select_plan(lookup_routine_plan(id)?)
    }

    /// Restore the idle, unstarted state for the current plan.
    pub fn reset(&mut self) {
        self.reset_blocks();
        self.state = RoutineTimerState::Idle;
    }

    /// Start an idle routine at explicit timestamp `now_ns`.
    pub fn start(&mut self, now_ns: i64) -> Result<(), String> {
        match self.state {
            RoutineTimerState::Idle => {
                if self.plan.blocks.is_empty() {
                    return Err("Cannot start an empty routine.".to_string());
                }
                if self.current_index.is_none() {
                    self.current_index = Some(0);
                }
                self.state = RoutineTimerState::Running;
                self.last_tick_ns = Some(now_ns);
                self.started_at_ns = Some(now_ns);
                self.finished_at_ns = None;
                Ok(())
            }
            RoutineTimerState::Running => Err("Routine is already running.".to_string()),
            RoutineTimerState::Paused => {
                Err("Routine is paused; resume it instead of starting again.".to_string())
            }
            RoutineTimerState::Finished => {
                Err("Routine is finished; restart it to run it again.".to_string())
            }
        }
    }

    /// Pause a running routine at explicit timestamp `now_ns`, consuming time
    /// up to that instant but never during the pause.
    pub fn pause(&mut self, now_ns: i64) -> Result<(), String> {
        match self.state {
            RoutineTimerState::Running => {
                self.advance(now_ns);
                if self.state == RoutineTimerState::Running {
                    self.state = RoutineTimerState::Paused;
                    self.last_tick_ns = None;
                }
                Ok(())
            }
            RoutineTimerState::Paused => Ok(()),
            RoutineTimerState::Idle => Err("Routine has not started yet.".to_string()),
            RoutineTimerState::Finished => Ok(()),
        }
    }

    /// Resume a paused routine at explicit timestamp `now_ns`.
    ///
    /// The paused interval is not consumed because the next tick anchor is set
    /// to `now_ns` without advancing the timer.
    pub fn resume(&mut self, now_ns: i64) -> Result<(), String> {
        if self.state != RoutineTimerState::Paused {
            return Err("Routine is not paused.".to_string());
        }
        self.state = RoutineTimerState::Running;
        self.last_tick_ns = Some(now_ns);
        Ok(())
    }

    /// Start, pause, resume or (when finished) restart at explicit time.
    pub fn toggle_start_pause(&mut self, now_ns: i64) -> Result<(), String> {
        match self.state {
            RoutineTimerState::Idle => self.start(now_ns),
            RoutineTimerState::Running => self.pause(now_ns),
            RoutineTimerState::Paused => self.resume(now_ns),
            RoutineTimerState::Finished => {
                self.restart(now_ns);
                Ok(())
            }
        }
    }

    /// Advance the running timer to explicit timestamp `now_ns`.
    ///
    /// Paused, idle and finished sessions ignore this. Time beyond a block's
    /// remaining duration carries into following pending blocks; going past
    /// the final block finishes the session.
    pub fn advance(&mut self, now_ns: i64) {
        if self.state != RoutineTimerState::Running {
            return;
        }
        let Some(last) = self.last_tick_ns else {
            return;
        };
        if now_ns <= last {
            return;
        }
        let delta = now_ns - last;
        self.last_tick_ns = Some(now_ns);
        self.consume(delta, now_ns);
    }

    fn consume(&mut self, mut delta: i64, now_ns: i64) {
        while delta > 0 {
            let Some(index) = self.current_index else {
                self.finish_at(now_ns);
                return;
            };
            if index >= self.plan.blocks.len() {
                self.finish_at(now_ns);
                return;
            }
            match self.block_statuses[index] {
                RoutineBlockStatus::Completed | RoutineBlockStatus::Skipped => {
                    if let Some(next) = self.next_pending_after(index) {
                        self.current_index = Some(next);
                        continue;
                    }
                    self.finish_at(now_ns);
                    return;
                }
                RoutineBlockStatus::Pending => {}
            }

            let duration = self.plan.blocks[index].duration_ns();
            let elapsed = self.block_elapsed_ns[index].clamp(0, duration);
            let remaining = (duration - elapsed).max(0);
            if remaining == 0 {
                self.block_elapsed_ns[index] = duration;
                self.block_statuses[index] = RoutineBlockStatus::Completed;
                match self.next_pending_after(index) {
                    Some(next) => {
                        self.current_index = Some(next);
                        continue;
                    }
                    None => {
                        self.finish_at(now_ns);
                        return;
                    }
                }
            }

            if delta < remaining {
                self.block_elapsed_ns[index] = elapsed + delta;
                break;
            }

            self.block_elapsed_ns[index] = duration;
            self.block_statuses[index] = RoutineBlockStatus::Completed;
            delta -= remaining;
            match self.next_pending_after(index) {
                Some(next) => {
                    self.current_index = Some(next);
                    if delta == 0 {
                        break;
                    }
                }
                None => {
                    self.finish_at(now_ns);
                    return;
                }
            }
        }
    }

    fn next_pending_after(&self, index: usize) -> Option<usize> {
        (index + 1..self.plan.blocks.len())
            .find(|candidate| self.block_statuses[*candidate] == RoutineBlockStatus::Pending)
    }

    fn finish_at(&mut self, now_ns: i64) {
        self.state = RoutineTimerState::Finished;
        self.current_index = None;
        self.last_tick_ns = None;
        self.finished_at_ns = Some(now_ns);
    }

    /// Reset all progress and immediately run again from block 0 at `now_ns`.
    pub fn restart(&mut self, now_ns: i64) {
        self.reset_blocks();
        self.state = RoutineTimerState::Running;
        self.last_tick_ns = Some(now_ns);
        self.started_at_ns = Some(now_ns);
    }

    fn require_active_block(&self, action: &str) -> Result<usize, String> {
        if self.state == RoutineTimerState::Finished {
            return Err(format!("Cannot {action}: routine is already complete."));
        }
        if self.state == RoutineTimerState::Idle {
            return Err(format!("Cannot {action}: start the routine first."));
        }
        self.current_index
            .filter(|index| self.block_statuses.get(*index).is_some())
            .ok_or_else(|| format!("Cannot {action}: no current block."))
    }

    /// Mark the current block completed (full duration counts toward progress)
    /// and move to the next pending block, or finish if it was the last one.
    pub fn mark_complete(&mut self, now_ns: i64) -> Result<(), String> {
        let index = self.require_active_block("mark the block done")?;
        if self.state == RoutineTimerState::Running {
            self.advance(now_ns);
        }
        if self.state == RoutineTimerState::Finished {
            return Ok(());
        }
        let Some(index) = self.current_index.or(Some(index)) else {
            return Ok(());
        };
        let duration = self.plan.blocks[index].duration_ns();
        self.block_elapsed_ns[index] = duration;
        self.block_statuses[index] = RoutineBlockStatus::Completed;
        self.move_after_resolved(index, now_ns);
        Ok(())
    }

    /// Skip the current block without consuming its remaining duration and
    /// move to the next pending block, or finish if it was the last one.
    pub fn skip_block(&mut self, now_ns: i64) -> Result<(), String> {
        let _ = self.require_active_block("skip the block")?;
        if self.state == RoutineTimerState::Running {
            self.advance(now_ns);
        }
        if self.state == RoutineTimerState::Finished {
            return Ok(());
        }
        let Some(index) = self.current_index else {
            return Ok(());
        };
        self.block_statuses[index] = RoutineBlockStatus::Skipped;
        self.move_after_resolved(index, now_ns);
        Ok(())
    }

    /// Alias for [`RoutineSession::skip_block`]: move to the next block.
    pub fn next_block(&mut self, now_ns: i64) -> Result<(), String> {
        self.skip_block(now_ns)
    }

    /// Alias for [`RoutineSession::skip_block`].
    pub fn skip(&mut self, now_ns: i64) -> Result<(), String> {
        self.skip_block(now_ns)
    }

    fn move_after_resolved(&mut self, index: usize, now_ns: i64) {
        match self.next_pending_after(index) {
            Some(next) => {
                self.current_index = Some(next);
            }
            None => self.finish_at(now_ns),
        }
    }

    /// Move to the previous block, pausing if needed. A completed/skipped
    /// target is reopened as pending with zero elapsed time.
    pub fn previous_block(&mut self, now_ns: i64) -> Result<(), String> {
        if self.plan.blocks.is_empty() {
            return Err("Routine has no blocks.".to_string());
        }
        let target = match self.state {
            RoutineTimerState::Finished => self.plan.blocks.len() - 1,
            _ => {
                let Some(index) = self.current_index else {
                    return Err("No current block.".to_string());
                };
                if index == 0 {
                    return Err("Already at the first block.".to_string());
                }
                index - 1
            }
        };
        self.go_to_block_internal(target, now_ns)
    }

    /// Jump to any block by zero-based index, reopening it if it was already
    /// completed or skipped.
    pub fn go_to_block(&mut self, index: usize, now_ns: i64) -> Result<(), String> {
        if index >= self.plan.blocks.len() {
            return Err(format!(
                "Block index {index} is out of range for routine '{}' ({} blocks).",
                self.plan.id,
                self.plan.blocks.len()
            ));
        }
        self.go_to_block_internal(index, now_ns)
    }

    fn go_to_block_internal(&mut self, index: usize, now_ns: i64) -> Result<(), String> {
        let was_running = self.state == RoutineTimerState::Running;
        if was_running {
            self.advance(now_ns);
        }
        let still_running = was_running && self.state == RoutineTimerState::Running;
        if matches!(
            self.block_statuses[index],
            RoutineBlockStatus::Completed | RoutineBlockStatus::Skipped
        ) {
            self.block_statuses[index] = RoutineBlockStatus::Pending;
            self.block_elapsed_ns[index] = 0;
        }
        self.current_index = Some(index);
        self.finished_at_ns = None;
        self.state = if still_running {
            RoutineTimerState::Running
        } else if was_running || self.state == RoutineTimerState::Finished {
            RoutineTimerState::Paused
        } else {
            self.state
        };
        if self.state == RoutineTimerState::Running {
            self.last_tick_ns = Some(self.last_tick_ns.map_or(now_ns, |last| last.max(now_ns)));
        } else {
            self.last_tick_ns = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(id: &str) -> RoutinePlan {
        lookup_routine_plan(id).unwrap()
    }

    fn session(id: &str) -> RoutineSession {
        RoutineSession::with_plan_id(id).unwrap()
    }

    #[test]
    fn catalog_has_expected_plans_exact_durations_and_variety() {
        validate_routine_catalog().unwrap();
        let plans = list_routine_plans();
        assert_eq!(plans.len(), 3);
        let ids: Vec<&str> = plans.iter().map(|plan| plan.id.as_str()).collect();
        assert_eq!(ids, vec!["quick-15", "focused-30", "full-50"]);
        assert!(routine_plan_exists(DEFAULT_ROUTINE_PLAN_ID));

        let expected = [
            ("quick-15", 900u32, 6usize),
            ("focused-30", 1800, 7),
            ("full-50", 3000, 8),
        ];
        for (id, seconds, blocks) in expected {
            let plan = plan(id);
            let summed: u32 = plan.blocks.iter().map(|block| block.duration_secs).sum();
            assert_eq!(summed, seconds, "{id} exact seconds");
            assert_eq!(plan.total_duration_secs(), seconds);
            assert_eq!(
                plan.total_duration_ns(),
                i64::from(seconds) * NANOS_PER_SECOND
            );
            assert_eq!(plan.block_count(), blocks);
            assert_eq!(plan.total_duration_minutes(), seconds / 60);
            for block in &plan.blocks {
                assert!(block.duration_secs > 0);
                assert!(!block.title.trim().is_empty());
                assert!(!block.description.trim().is_empty());
            }
        }

        // Every category appears across the catalog.
        for category in RoutineCategory::ALL {
            assert!(
                plans
                    .iter()
                    .flat_map(|plan| plan.blocks.iter())
                    .any(|block| block.category == category),
                "missing category {category:?}"
            );
        }

        // Action hints cover Drill patterns, chart drill, Progress, Settings and Library.
        let actions: Vec<RoutineAction> = plans
            .iter()
            .flat_map(|plan| plan.blocks.iter())
            .filter_map(|block| block.action.clone())
            .collect();
        assert!(actions.iter().any(|action| matches!(
            action,
            RoutineAction::OpenDrill { pattern: Some(pattern) } if pattern == "single_stroke"
        )));
        assert!(actions.iter().any(|action| matches!(
            action,
            RoutineAction::OpenDrill { pattern: Some(pattern) } if pattern == "paradiddle"
        )));
        assert!(actions
            .iter()
            .any(|action| matches!(action, RoutineAction::OpenDrill { pattern: None })));
        assert!(actions
            .iter()
            .any(|action| matches!(action, RoutineAction::OpenProgress)));
        assert!(actions
            .iter()
            .any(|action| matches!(action, RoutineAction::OpenSettings)));

        let full = plan("full-50");
        assert!(full.blocks.iter().any(|block| block.action.is_none()));
    }

    #[test]
    fn catalog_lookup_and_validation_errors() {
        let err = lookup_routine_plan("nope").unwrap_err();
        assert!(err.contains("unknown routine plan 'nope'"), "{err}");
        assert!(err.contains("quick-15"), "{err}");
        assert!(find_routine_plan("focused-30").is_some());

        let mut empty_blocks = plan("quick-15");
        empty_blocks.blocks.clear();
        assert!(validate_routine_plan(&empty_blocks)
            .unwrap_err()
            .contains("no blocks"));

        let mut duplicate = plan("quick-15");
        duplicate.blocks[1].id = duplicate.blocks[0].id.clone();
        assert!(validate_routine_plan(&duplicate)
            .unwrap_err()
            .contains("duplicate block id"));

        let mut zero = plan("quick-15");
        zero.blocks[0].duration_secs = 0;
        assert!(validate_routine_plan(&zero)
            .unwrap_err()
            .contains("positive duration"));

        let mut bad_pattern = plan("quick-15");
        bad_pattern.blocks[0].action = Some(RoutineAction::OpenDrill {
            pattern: Some("not_a_pattern".to_string()),
        });
        let err = validate_routine_plan(&bad_pattern).unwrap_err();
        assert!(err.contains("unknown drill pattern"), "{err}");

        let mut blank_title = plan("quick-15");
        blank_title.title = "  ".to_string();
        assert!(validate_routine_plan(&blank_title).is_err());

        assert!(RoutineSession::with_plan_id("missing").is_err());
    }

    #[test]
    fn plans_roundtrip_through_serde() {
        for plan in routine_catalog() {
            let json = serde_json::to_string(&plan).unwrap();
            let decoded: RoutinePlan = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, plan);
            validate_routine_plan(&decoded).unwrap();
        }
    }

    #[test]
    fn timer_start_advance_pause_resume_never_consumes_pause() {
        let mut session = session("quick-15");
        assert!(session.is_idle());
        assert_eq!(session.current_index(), Some(0));
        assert_eq!(session.remaining_in_block_ns(), 120 * NANOS_PER_SECOND);

        // Idle advance does nothing.
        session.advance(50 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 0);

        let t0 = 1_000_000_000i64;
        session.start(t0).unwrap();
        assert!(session.is_running());
        assert_eq!(session.started_at_ns(), Some(t0));
        session.advance(t0 + 10 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_in_block_ns(), 10 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 10 * NANOS_PER_SECOND);
        assert_eq!(session.remaining_in_block_ns(), 110 * NANOS_PER_SECOND);

        // Pause at +10s, then time passes while paused.
        session.pause(t0 + 10 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_paused());
        assert_eq!(session.elapsed_in_block_ns(), 10 * NANOS_PER_SECOND);
        session.advance(t0 + 500 * NANOS_PER_SECOND);
        session.advance(t0 + 900 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_in_block_ns(), 10 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 10 * NANOS_PER_SECOND);

        // Backwards timestamps are ignored.
        session.resume(t0 + 900 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_running());
        session.advance(t0 + 800 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_in_block_ns(), 10 * NANOS_PER_SECOND);

        // Resume at +900s, then 5 more seconds elapsed -> 15s total.
        session.advance(t0 + 905 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_in_block_ns(), 15 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 15 * NANOS_PER_SECOND);
        let expected_fraction = (15.0 / 900.0) as f32;
        assert!((session.overall_fraction() - expected_fraction).abs() < 1e-6);

        // Pausing again consumes up to the pause timestamp.
        session.pause(t0 + 907 * NANOS_PER_SECOND).unwrap();
        assert_eq!(session.elapsed_in_block_ns(), 17 * NANOS_PER_SECOND);
    }

    #[test]
    fn timer_transitions_blocks_with_carryover() {
        let mut session = session("quick-15");
        let warmup = 120 * NANOS_PER_SECOND;
        session.start(0).unwrap();

        // Exactly finish block 0: the next block becomes current at 0 elapsed.
        session.advance(warmup);
        assert_eq!(session.current_index(), Some(1));
        assert!(session.is_block_completed(0));
        assert_eq!(session.block_status(0), Some(RoutineBlockStatus::Completed));
        assert_eq!(session.elapsed_block_ns(0), warmup);
        assert_eq!(session.elapsed_block_ns(1), 0);
        assert_eq!(session.elapsed_total_ns(), warmup);
        assert_eq!(session.completed_blocks(), 1);
        assert!((session.current_block_fraction() - 0.0).abs() < 1e-6);

        // Overflow carries into block 1 (180s long).
        session.advance(warmup + 30 * NANOS_PER_SECOND);
        assert_eq!(session.current_index(), Some(1));
        assert_eq!(session.elapsed_block_ns(1), 30 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 150 * NANOS_PER_SECOND);
        assert_eq!(session.remaining_in_block_ns(), 150 * NANOS_PER_SECOND);

        // Jump across two full blocks plus a partial one in one advance.
        session.advance(
            warmup + 180 * NANOS_PER_SECOND + 180 * NANOS_PER_SECOND + 10 * NANOS_PER_SECOND,
        );
        assert_eq!(session.current_index(), Some(3));
        assert!(session.is_block_completed(1));
        assert!(session.is_block_completed(2));
        assert_eq!(session.elapsed_block_ns(3), 10 * NANOS_PER_SECOND);
        assert_eq!(session.completed_blocks(), 3);
    }

    #[test]
    fn timer_finishes_and_caps_progress() {
        let plan = plan("quick-15");
        let total = plan.total_duration_ns();
        let block_count = plan.block_count();
        let mut session = RoutineSession::new(plan).unwrap();
        let t0 = 5_000_000_000i64;
        session.start(t0).unwrap();
        session.advance(t0 + total - NANOS_PER_SECOND);
        assert!(session.is_running());
        assert_eq!(session.current_index(), Some(block_count - 1));
        assert_eq!(session.remaining_total_ns(), NANOS_PER_SECOND);
        assert!((session.overall_fraction() - (1.0 - 1.0 / 900.0)).abs() < 1e-6);

        session.advance(t0 + total + 60 * NANOS_PER_SECOND);
        assert!(session.is_finished());
        assert!(session.is_complete());
        assert_eq!(session.state(), RoutineTimerState::Finished);
        assert_eq!(session.current_index(), None);
        assert_eq!(session.current_block(), None);
        assert_eq!(session.remaining_total_ns(), 0);
        assert_eq!(session.remaining_in_block_ns(), 0);
        assert!((session.overall_fraction() - 1.0).abs() < 1e-6);
        assert_eq!(session.completed_blocks(), block_count);
        assert_eq!(session.elapsed_total_ns(), total);
        assert_eq!(
            session.finished_at_ns(),
            Some(t0 + total + 60 * NANOS_PER_SECOND)
        );

        // Further advances and pause/resume are safe.
        session.advance(t0 + total + 120 * NANOS_PER_SECOND);
        assert!(session.is_finished());
        assert!(session.start(t0).is_err());
        assert!(session.pause(t0).is_ok());
        assert!(session.resume(t0).is_err());
        assert!(session.mark_complete(t0).is_err());
        assert!(session.skip_block(t0).is_err());
    }

    #[test]
    fn timer_mark_complete_skip_navigation_and_restart() {
        let mut session = session("quick-15");
        let t0 = 1_000_000_000i64;
        // Idle cannot resolve blocks.
        assert!(session.mark_complete(t0).is_err());
        assert!(session.skip_block(t0).is_err());
        session.start(t0).unwrap();

        // Mark done early sets full elapsed for block 0 and moves to block 1.
        session.mark_complete(t0 + 5 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_block_completed(0));
        assert_eq!(session.elapsed_block_ns(0), 120 * NANOS_PER_SECOND);
        assert_eq!(session.current_index(), Some(1));
        assert_eq!(session.elapsed_block_ns(1), 0);
        assert!(session.is_running());
        assert_eq!(session.elapsed_total_ns(), 120 * NANOS_PER_SECOND);

        // Skip block 1 at +7s: elapsed actual time stays recorded, status skipped.
        session.skip_block(t0 + 7 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_block_skipped(1));
        assert_eq!(session.elapsed_block_ns(1), 2 * NANOS_PER_SECOND);
        assert_eq!(session.remaining_block_ns(1), 0);
        assert_eq!(session.current_index(), Some(2));
        assert_eq!(session.skipped_blocks(), 1);
        // Overall progress: full block 0 + skipped block 1 + 0 of block 2.
        let expected = (120.0 + 180.0) / 900.0;
        assert!((session.overall_fraction() as f64 - expected).abs() < 1e-5);

        // Previous reopens skipped block 1 as pending with reset elapsed.
        session.previous_block(t0 + 9 * NANOS_PER_SECOND).unwrap();
        assert_eq!(session.current_index(), Some(1));
        assert_eq!(session.block_status(1), Some(RoutineBlockStatus::Pending));
        assert_eq!(session.elapsed_block_ns(1), 0);
        assert_eq!(session.skipped_blocks(), 0);
        assert!(session.is_running());

        // Goto block 3 and navigate; out-of-range is rejected.
        session.go_to_block(3, t0 + 12 * NANOS_PER_SECOND).unwrap();
        assert_eq!(session.current_index(), Some(3));
        assert_eq!(session.elapsed_block_ns(3), 0);
        assert!(session.go_to_block(99, t0 + 12 * NANOS_PER_SECOND).is_err());

        session.previous_block(t0 + 13 * NANOS_PER_SECOND).unwrap();
        assert_eq!(session.current_index(), Some(2));
        // Already at first block error after jumping back to 0.
        session.go_to_block(0, t0 + 14 * NANOS_PER_SECOND).unwrap();
        assert_eq!(session.current_index(), Some(0));
        // Block 0 was completed; goto reopened it.
        assert_eq!(session.block_status(0), Some(RoutineBlockStatus::Pending));
        assert_eq!(session.elapsed_block_ns(0), 0);
        assert!(session.previous_block(t0 + 14 * NANOS_PER_SECOND).is_err());

        // Restart resets statuses and runs from block 0.
        session.restart(t0 + 20 * NANOS_PER_SECOND);
        assert!(session.is_running());
        assert_eq!(session.current_index(), Some(0));
        assert_eq!(session.completed_blocks(), 0);
        assert_eq!(session.skipped_blocks(), 0);
        assert_eq!(session.elapsed_total_ns(), 0);
        assert_eq!(session.remaining_total_ns(), 900 * NANOS_PER_SECOND);
        session.advance(t0 + 25 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 5 * NANOS_PER_SECOND);
    }

    #[test]
    fn marking_last_block_complete_finishes_and_previous_reopens() {
        let mut session = session("quick-15");
        let t0 = 0i64;
        session.start(t0).unwrap();
        let count = session.plan().block_count();
        for _ in 0..count - 1 {
            session.mark_complete(t0 + 1_000_000_000).unwrap();
        }
        assert_eq!(session.current_index(), Some(count - 1));
        assert!(session.is_running());
        session.mark_complete(t0 + 2_000_000_000).unwrap();
        assert!(session.is_finished());
        assert_eq!(session.current_index(), None);
        assert_eq!(session.completed_blocks(), count);
        assert_eq!(session.remaining_total_ns(), 0);

        // Previous from finished reopens the final block in a paused state.
        session.previous_block(t0 + 3_000_000_000).unwrap();
        assert!(session.is_paused());
        assert_eq!(session.current_index(), Some(count - 1));
        assert_eq!(
            session.block_status(count - 1),
            Some(RoutineBlockStatus::Pending)
        );
        assert_eq!(session.elapsed_block_ns(count - 1), 0);
        assert!(!session.is_finished());

        // Skipping the reopened last block finishes again.
        session.skip_block(t0 + 4_000_000_000).unwrap();
        assert!(session.is_finished());
    }

    #[test]
    fn selecting_a_plan_resets_session_and_toggle_handles_all_states() {
        let mut session = session("quick-15");
        session.start(0).unwrap();
        session.advance(10 * NANOS_PER_SECOND);
        session.select_plan_by_id("focused-30").unwrap();
        assert_eq!(session.plan_id(), "focused-30");
        assert_eq!(session.plan().total_duration_secs(), 1800);
        assert!(session.is_idle());
        assert_eq!(session.current_index(), Some(0));
        assert_eq!(session.elapsed_total_ns(), 0);

        // toggle: Idle -> start, Running -> pause, Paused -> resume, Finished -> restart.
        session.toggle_start_pause(0).unwrap();
        assert!(session.is_running());
        session.toggle_start_pause(5 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_paused());
        assert_eq!(session.elapsed_total_ns(), 5 * NANOS_PER_SECOND);
        session.toggle_start_pause(50 * NANOS_PER_SECOND).unwrap();
        assert!(session.is_running());
        session.advance(55 * NANOS_PER_SECOND);
        assert_eq!(session.elapsed_total_ns(), 10 * NANOS_PER_SECOND);

        let total = session.total_duration_ns();
        session.advance(55 * NANOS_PER_SECOND + total);
        assert!(session.is_finished());
        session
            .toggle_start_pause(100 * NANOS_PER_SECOND + total)
            .unwrap();
        assert!(session.is_running());
        assert_eq!(session.elapsed_total_ns(), 0);

        // Invalid plan selection leaves the current session intact.
        let before = session.clone();
        assert!(session.select_plan_by_id("unknown").is_err());
        assert_eq!(session, before);
    }
}
