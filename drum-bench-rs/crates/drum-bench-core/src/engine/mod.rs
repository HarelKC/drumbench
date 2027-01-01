pub mod drill;
pub mod generator;
pub mod ladder;
pub mod routine;
pub mod rudiments;

pub use drill::{
    DrillConfig, DrillEngine, DrillPhase, DrillSnapshot, ProgressionEvent, BOUNDARY_GRACE_NS,
    COUNT_IN_BARS, GOOD_MS, PREVIEW_RADIUS_MS, TIGHT_MS,
};
pub use generator::{build_grid_slots, generate_pattern, list_patterns, PATTERN_NAMES};
pub use rudiments::{
    build_rudiment, find_rudiment, rudiment_infos, RudimentCategory, RudimentInfo, RUDIMENTS,
};
pub use ladder::{
    next_bpm, summarize_ladder, summarize_ladder_with_thresholds, LadderResult, LadderRung,
    DEFAULT_CLEAN_ACCURACY, DEFAULT_MAX_ABS_OFFSET_MS, DEFAULT_MAX_JITTER_MS,
};
pub use routine::{
    find_routine_plan, list_routine_plans, lookup_routine_plan, routine_catalog,
    routine_plan_exists, validate_routine_catalog, validate_routine_plan, RoutineAction,
    RoutineBlock, RoutineBlockStatus, RoutineCategory, RoutinePlan, RoutineSession,
    RoutineTimerState, DEFAULT_ROUTINE_PLAN_ID, NANOS_PER_MINUTE, NANOS_PER_SECOND,
};
