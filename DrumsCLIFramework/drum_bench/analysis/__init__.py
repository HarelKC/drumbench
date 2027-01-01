"""Pure analytics engine for drum-bench.

This package is framework-independent: it consumes the dataclasses from
:mod:`drum_bench.models` and produces timing, dynamics and fatigue metrics.
"""

from __future__ import annotations

from drum_bench.analysis.calibration import (
    CalibrationSample,
    LatencyCalibration,
    estimate_latency_offset,
)
from drum_bench.analysis.dynamics import (
    AccentTapSplit,
    DynamicsTracker,
    calibrate_velocity_bands,
    compute_accent_tap_by_pad,
    compute_dynamic_metrics,
    compute_pad_stats,
    compute_sticking_hand_balance,
    detect_alternating_runs,
    is_bimodal_split,
    otsu_threshold,
    percentile,
    split_accent_tap,
)
from drum_bench.analysis.fatigue import FatigueTracker
from drum_bench.analysis.profile_learn import (
    LearnedNote,
    LearnedProfile,
    learn_profile,
    learned_profile_to_dict,
)
from drum_bench.analysis.sticking import (
    StickingInference,
    StickingModel,
    infer_sticking,
    summarize_by_pad,
)
from drum_bench.analysis.timing import (
    TempoEstimate,
    align_hits_to_grid,
    compute_iois_ms,
    estimate_bpm,
    estimate_tempo,
    score_bar,
)

__all__ = [
    "AccentTapSplit",
    "CalibrationSample",
    "DynamicsTracker",
    "FatigueTracker",
    "LatencyCalibration",
    "LearnedNote",
    "LearnedProfile",
    "StickingInference",
    "StickingModel",
    "TempoEstimate",
    "align_hits_to_grid",
    "calibrate_velocity_bands",
    "compute_accent_tap_by_pad",
    "compute_dynamic_metrics",
    "compute_iois_ms",
    "compute_pad_stats",
    "compute_sticking_hand_balance",
    "detect_alternating_runs",
    "estimate_bpm",
    "estimate_latency_offset",
    "estimate_tempo",
    "infer_sticking",
    "is_bimodal_split",
    "learn_profile",
    "learned_profile_to_dict",
    "otsu_threshold",
    "percentile",
    "score_bar",
    "split_accent_tap",
    "summarize_by_pad",
]
