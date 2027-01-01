"""Fatigue detection: rolling-window stamina and degradation tracking.

The tracker intentionally requires *both* a velocity drop and a timing-jitter
increase before it warns. Playing deliberately quiet (or deliberately loose)
is a musical choice, not fatigue; only the combination of getting quieter and
shakier across consecutive active windows is treated as a stamina problem.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from drum_bench.models import (
    FatigueAlert,
    FatigueGroupState,
    FatigueSnapshot,
    HitEvent,
)

#: Window jitter is floored at this value (milliseconds) so that an
#: ultra-robotic baseline cannot produce absurd percentage increases.
JITTER_FLOOR_MS = 2.0


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _population_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def _window_jitter_ms(hits: Sequence[HitEvent], idle_gap_s: float) -> float:
    """Return IOI jitter for one window, excluding idle gaps.

    Gaps longer than *idle_gap_s* are breaks, not playing, so they must not
    pollute the jitter estimate. The result is floored at
    :data:`JITTER_FLOOR_MS`.
    """
    ordered = sorted(hit.timestamp_ns for hit in hits)
    if len(ordered) < 2:
        return JITTER_FLOOR_MS
    iois = [
        (later - earlier) / 1_000_000.0
        for earlier, later in zip(ordered, ordered[1:])
    ]
    max_active_ioi = max(0.0, idle_gap_s) * 1_000.0
    active = [ioi for ioi in iois if 0.0 < ioi <= max_active_ioi]
    if len(active) < 2:
        return JITTER_FLOOR_MS
    return max(_population_std(active), JITTER_FLOOR_MS)


def _velocity_drop_pct(baseline: float, current: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return (baseline - current) / baseline * 100.0


def _jitter_increase_pct(baseline: float, current: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return (current - baseline) / baseline * 100.0


class FatigueTracker:
    """Streaming rolling-window fatigue detector.

    Windows are aligned from the first ingested event and span ``window_s``
    seconds. A window is *active* for a group when it contains at least
    ``min_hits_per_window`` hits. The first ``baseline_windows`` active windows
    per group establish baseline velocity (median of per-window median
    velocities) and baseline jitter (median of per-window IOI jitter, floored
    at :data:`JITTER_FLOOR_MS`).

    After the baseline is ready, a window is *degraded* for a group when its
    velocity dropped by at least ``vel_drop_threshold_pct`` **and** its jitter
    rose by at least ``jitter_increase_threshold_pct`` relative to baseline.
    An alert is emitted once the group accumulates ``consecutive_windows``
    consecutive degraded windows. Its timestamp is the start of the first
    degraded window in that streak (the fatigue onset); inactive windows break
    the streak.

    Args:
        window_s: Rolling window length in seconds.
        baseline_windows: Number of qualifying active windows used for baseline.
        vel_drop_threshold_pct: Minimum velocity drop (%) to count as degraded.
        jitter_increase_threshold_pct: Minimum jitter increase (%) to count as
            degraded.
        consecutive_windows: Consecutive degraded windows needed for an alert.
        idle_gap_s: IOIs longer than this are treated as rest and excluded from
            jitter calculations.
        min_hits_per_window: Minimum hits for a window to count as active.
        tracked_groups: Limb groups monitored independently.
    """

    def __init__(
        self,
        window_s: float = 60.0,
        baseline_windows: int = 2,
        vel_drop_threshold_pct: float = 15.0,
        jitter_increase_threshold_pct: float = 25.0,
        consecutive_windows: int = 2,
        idle_gap_s: float = 5.0,
        min_hits_per_window: int = 8,
        tracked_groups: tuple[str, ...] = ("snare", "kick", "hihat"),
    ) -> None:
        if window_s <= 0.0:
            raise ValueError("window_s must be positive")
        if baseline_windows < 1:
            raise ValueError("baseline_windows must be at least 1")
        if consecutive_windows < 1:
            raise ValueError("consecutive_windows must be at least 1")
        if min_hits_per_window < 2:
            raise ValueError("min_hits_per_window must be at least 2")
        if not tracked_groups:
            raise ValueError("tracked_groups must not be empty")

        self.window_s = float(window_s)
        self.baseline_windows = int(baseline_windows)
        self.vel_drop_threshold_pct = float(vel_drop_threshold_pct)
        self.jitter_increase_threshold_pct = float(jitter_increase_threshold_pct)
        self.consecutive_windows = int(consecutive_windows)
        self.idle_gap_s = float(idle_gap_s)
        self.min_hits_per_window = int(min_hits_per_window)
        self.tracked_groups = tuple(tracked_groups)

        self._window_start: float | None = None
        self._window_end: float | None = None
        self._current: dict[str, list[HitEvent]] = {
            group: [] for group in self.tracked_groups
        }
        self._baseline_samples: dict[str, list[tuple[float, float]]] = {
            group: [] for group in self.tracked_groups
        }
        self._baseline: dict[str, tuple[float, float]] = {}
        self._last_metrics: dict[str, tuple[float, float]] = {}
        self._streak: dict[str, int] = {}
        self._streak_start: dict[str, float] = {}
        self._alerted_streak: dict[str, bool] = {}
        self._alerts: list[FatigueAlert] = []
        self._seen_groups: set[str] = set()

    # -- public API -----------------------------------------------------

    def add_event(self, event: HitEvent) -> list[FatigueAlert]:
        """Ingest one hit, closing any windows it has passed.

        Returns:
            Alerts emitted as a result of closing windows during this call.
        """
        emitted: list[FatigueAlert] = []
        timestamp = event.session_time_s

        if self._window_start is None:
            self._window_start = timestamp
            self._window_end = timestamp + self.window_s
        elif timestamp >= (self._window_end or 0.0):
            emitted.extend(self._finalize_current_window())

            end = self._window_end or timestamp
            skipped = int((timestamp - end) // self.window_s)
            if skipped > 0:
                # Whole windows with no events at all: inactive, so they reset
                # any in-progress degradation streak.
                self._reset_all_streaks()
                self._window_start = end + skipped * self.window_s
            else:
                self._window_start = end
            self._window_end = self._window_start + self.window_s
            self._current = {group: [] for group in self.tracked_groups}

        if event.group in self._current:
            self._current[event.group].append(event)
            self._seen_groups.add(event.group)

        return emitted

    def flush(self) -> list[FatigueAlert]:
        """Evaluate the final in-progress window (e.g. at session end).

        Calling ``flush()`` repeatedly without new hits is a safe no-op.
        """
        if self._window_start is None:
            return []
        if not any(self._current.values()):
            return []
        emitted = self._finalize_current_window()
        if self._window_end is not None:
            self._window_start = self._window_end
            self._window_end = self._window_start + self.window_s
        return emitted

    def snapshot(self) -> FatigueSnapshot:
        """Return the current baseline/current picture and all alerts."""
        group_states: dict[str, FatigueGroupState] = {}
        for group in self.tracked_groups:
            hits = self._current.get(group, [])
            if len(hits) >= 2:
                current_vel = _median([float(hit.velocity) for hit in hits])
                current_jitter = _window_jitter_ms(hits, self.idle_gap_s)
            elif group in self._last_metrics:
                current_vel, current_jitter = self._last_metrics[group]
            else:
                current_vel, current_jitter = 0.0, 0.0

            baseline = self._baseline.get(group)
            if baseline is not None:
                baseline_vel = baseline[0]
                baseline_jitter = baseline[1]
                velocity_drop = _velocity_drop_pct(baseline_vel, current_vel)
                jitter_increase = _jitter_increase_pct(baseline_jitter, current_jitter)
            else:
                baseline_vel = None
                baseline_jitter = None
                velocity_drop = 0.0
                jitter_increase = 0.0

            fatigued = (
                baseline is not None
                and self._streak.get(group, 0) >= self.consecutive_windows
            )

            group_states[group] = FatigueGroupState(
                group=group,
                baseline_vel=baseline_vel,
                baseline_jitter_ms=baseline_jitter,
                current_vel=current_vel,
                current_jitter_ms=current_jitter,
                velocity_drop_pct=velocity_drop,
                jitter_increase_pct=jitter_increase,
                fatigued=fatigued,
            )

        baseline_ready = bool(self._seen_groups) and all(
            group in self._baseline for group in self._seen_groups
        )
        return FatigueSnapshot(
            baseline_ready=baseline_ready,
            group_states=group_states,
            alerts=list(self._alerts),
        )

    @property
    def fatigue_onset_s(self) -> float | None:
        """Earliest alert timestamp (the detected fatigue onset), if any."""
        return min((alert.timestamp_s for alert in self._alerts), default=None)

    @property
    def alerts(self) -> tuple[FatigueAlert, ...]:
        """All alerts emitted so far, in emission order."""
        return tuple(self._alerts)

    # -- internals ------------------------------------------------------

    def _finalize_current_window(self) -> list[FatigueAlert]:
        emitted: list[FatigueAlert] = []
        window_start = self._window_start or 0.0

        for group in self.tracked_groups:
            hits = sorted(self._current.get(group, []), key=lambda hit: hit.timestamp_ns)
            if len(hits) < self.min_hits_per_window:
                # Not enough playing in this window: treat it as a break.
                self._reset_group_streak(group)
                continue

            velocity = _median([float(hit.velocity) for hit in hits])
            jitter = _window_jitter_ms(hits, self.idle_gap_s)
            self._last_metrics[group] = (velocity, jitter)

            if group not in self._baseline:
                samples = self._baseline_samples[group]
                samples.append((velocity, jitter))
                if len(samples) >= self.baseline_windows:
                    self._baseline[group] = (
                        _median([sample[0] for sample in samples]),
                        _median([sample[1] for sample in samples]),
                    )
                continue

            baseline_vel, baseline_jitter = self._baseline[group]
            drop = _velocity_drop_pct(baseline_vel, velocity)
            jitter_increase = _jitter_increase_pct(baseline_jitter, jitter)
            degraded = (
                drop >= self.vel_drop_threshold_pct
                and jitter_increase >= self.jitter_increase_threshold_pct
            )

            if not degraded:
                self._reset_group_streak(group)
                continue

            if self._streak.get(group, 0) == 0:
                self._streak_start[group] = window_start
            self._streak[group] = self._streak.get(group, 0) + 1

            confirmed = (
                self._streak[group] >= self.consecutive_windows
                and not self._alerted_streak.get(group, False)
            )
            if confirmed:
                alert = FatigueAlert(
                    timestamp_s=self._streak_start[group],
                    group=group,
                    velocity_drop_pct=drop,
                    jitter_increase_pct=jitter_increase,
                    message=(
                        f"{group}: possible fatigue - velocity down "
                        f"{drop:.1f}% and timing jitter up {jitter_increase:.1f}% "
                        f"across {self._streak[group]} consecutive windows"
                    ),
                )
                self._alerts.append(alert)
                self._alerted_streak[group] = True
                emitted.append(alert)

        self._current = {group: [] for group in self.tracked_groups}
        return emitted

    def _reset_group_streak(self, group: str) -> None:
        self._streak[group] = 0
        self._streak_start.pop(group, None)
        self._alerted_streak[group] = False

    def _reset_all_streaks(self) -> None:
        for group in self.tracked_groups:
            self._reset_group_streak(group)


__all__ = ["FatigueTracker", "JITTER_FLOOR_MS"]
