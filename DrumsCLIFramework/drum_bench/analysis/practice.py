"""Turn a measured session into a concrete practice plan.

This is the "prescribe" step of the loop. It is deliberately deterministic: the
same session always produces the same plan, and every recommendation points at
a statistic the doctor or the dynamics analysis actually measured. A generative
model has no business inventing a tempo target when the numbers are right here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from drum_bench.analysis.diagnostics import HealthReport
from drum_bench.models import DynamicMetrics, SessionSummary
from drum_bench.midi.generator import PATTERN_NAMES

#: How much slower than the session tempo to start a corrective drill.
PLAN_TEMPO_FACTOR = 0.75

#: Bounds for the prescribed starting tempo.
MIN_PLAN_TEMPO = 50.0
MAX_PLAN_TEMPO = 160.0


@dataclass(frozen=True)
class PlanStep:
    """One drill prescription."""

    pattern: str
    bpm: float
    bars: int
    level: int
    reason: str

    @property
    def command(self) -> str:
        return (
            f"drum-bench drill --pattern {self.pattern} --bpm {self.bpm:.0f} "
            f"--bars {self.bars} --level {self.level}"
        )


@dataclass(frozen=True)
class PracticePlan:
    """A short, ordered plan plus the observations that produced it."""

    session_id: str
    focus: tuple[str, ...] = field(default_factory=tuple)
    steps: tuple[PlanStep, ...] = field(default_factory=tuple)
    hardware_notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not self.steps and not self.hardware_notes and not self.focus


def _clamp_tempo(value: float) -> float:
    return max(MIN_PLAN_TEMPO, min(MAX_PLAN_TEMPO, round(value)))


def _tempo_basis(summary: SessionSummary) -> float | None:
    for candidate in (summary.bpm_peak, summary.bpm_start):
        if candidate and candidate > 0.0:
            return float(candidate)
    return None


def build_practice_plan(
    summary: SessionSummary,
    health: HealthReport,
    dynamics: DynamicMetrics | None = None,
) -> PracticePlan:
    """Derive drills from measured weaknesses.

    Priorities, in order:

    1. Hardware faults (retriggers, bleed, pedal travel) — drills cannot fix a
       pad that fires twice per stroke.
    2. Velocity control when most snare hits live in one band and the ghost /
       backbeat split is flat.
    3. Stroke evenness when trailing strokes are much softer than leading ones.
    4. A default single-stroke maintenance block when nothing stands out.
    """
    focus: list[str] = []
    steps: list[PlanStep] = []
    hardware: list[str] = list(health.recommendations)

    basis = _tempo_basis(summary)
    tempo = _clamp_tempo((basis or 90.0) * PLAN_TEMPO_FACTOR)

    if health.retriggers:
        pads = ", ".join(finding.pad for finding in health.retriggers[:3])
        focus.append(f"fix retriggers on {pads} before trusting any timing score")

    if dynamics is not None and dynamics.snare_hits >= 20:
        spread = dynamics.dynamic_spread
        if spread < 20.0:
            focus.append("snare dynamics are flat (spread under 20 velocity points)")
            steps.append(
                PlanStep(
                    pattern="single_stroke",
                    bpm=tempo,
                    bars=2,
                    level=1,
                    reason=(
                        f"p90-p10 snare spread is {spread:.0f}; play one bar at "
                        "ghost level and one at backbeat level to rebuild the gap"
                    ),
                )
            )
        if dynamics.ghost_ratio < 0.10:
            focus.append("almost no ghost notes detected")
            steps.append(
                PlanStep(
                    pattern="paradiddle",
                    bpm=tempo,
                    bars=2,
                    level=1,
                    reason="paradiddles add unaccented strokes between accents",
                )
            )

    if dynamics is not None and dynamics.stroke_symmetry is not None:
        if dynamics.stroke_symmetry < 0.85:
            focus.append(
                f"trailing strokes are at {dynamics.stroke_symmetry:.0%} of "
                "leading-stroke velocity"
            )
            steps.append(
                PlanStep(
                    pattern="double_stroke",
                    bpm=max(MIN_PLAN_TEMPO, tempo - 10.0),
                    bars=2,
                    level=1,
                    reason="even double strokes force both strokes to match",
                )
            )

    if health.pedal is not None and health.pedal.missing_top:
        focus.append("hi-hat pedal never reaches the top of its travel")

    if not steps:
        steps.append(
            PlanStep(
                pattern=PATTERN_NAMES[0],
                bpm=tempo,
                bars=2,
                level=1,
                reason="maintenance block: clean singles at the target tempo",
            )
        )
        if not hardware:
            focus.append("no specific weakness found; keep the groove clean")

    return PracticePlan(
        session_id=summary.session_id,
        focus=tuple(focus),
        steps=tuple(steps),
        hardware_notes=tuple(hardware),
    )


__all__ = ["PLAN_TEMPO_FACTOR", "PlanStep", "PracticePlan", "build_practice_plan"]
