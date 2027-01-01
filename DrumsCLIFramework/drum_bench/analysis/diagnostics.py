"""Electronic-kit health checks derived from a recorded session.

Crosstalk, pad retriggering and half-travel hi-hat pedals are invisible in the
usual timing/dynamics summaries but poison every metric built on top of them:
a single mesh-head retrigger becomes a "ghost note", a bleed trigger becomes a
"played" cymbal, and a pedal that never reads past 90 makes every open hat
impossible.  These checks make that visible.

Everything here is pure: it consumes :mod:`drum_bench.models` events (or the
persisted :class:`~drum_bench.models.PadStats`) and returns plain dataclasses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from drum_bench.analysis.dynamics import percentile
from drum_bench.models import HitEvent, MidiEvent, PadStats, PedalEvent

#: Two hits on the same pad closer than this cannot be two intentional strokes.
RETRIGGER_MAX_GAP_MS = 45.0

#: Minimum hit-count for a pad to be considered for diagnostics at all.
MIN_PAD_HITS = 5

#: Velocity at or below which a cymbal/tom hit is treated as noise.
BLEED_VELOCITY = 20

#: A "phantom" pad is one whose hits are almost all at noise level.
PHANTOM_MEDIAN_VELOCITY = 30.0
PHANTOM_LOW_SHARE = 0.50

#: Hi-hat pedal travel below this maximum means the top of the range is missing.
PEDAL_MIN_MAX = 100

#: Pedal span (max - min) below this means the pedal barely moves.
PEDAL_MIN_SPAN = 40


@dataclass(frozen=True)
class RetriggerFinding:
    """One pad that double-triggers."""

    pad: str
    count: int
    pad_hits: int
    median_gap_ms: float
    median_drop: float

    @property
    def share(self) -> float:
        return self.count / self.pad_hits if self.pad_hits else 0.0


@dataclass(frozen=True)
class PhantomPadFinding:
    """A pad whose hits are almost all at noise level."""

    pad: str
    group: str
    count: int
    median_velocity: float

    @property
    def severe(self) -> bool:
        """Enough hits to be worth acting on; a rare soft pad is just information."""
        return self.count >= 20

    @property
    def advice(self) -> str:
        return (
            f"{self.pad}: {self.count} hits, median velocity "
            f"{self.median_velocity:.0f} — soft-only zone"
        )


@dataclass(frozen=True)
class PedalReport:
    """Hi-hat controller travel observed during a session."""

    samples: int
    value_min: int
    value_max: int
    low_band: int
    high_band: int
    expected_max: int = 127

    @property
    def span(self) -> int:
        return self.value_max - self.value_min

    @property
    def missing_top(self) -> bool:
        # Compare against what the module can actually send: the TD-25 caps the
        # pedal at 90, so 127 would flag every healthy session.
        floor = min(PEDAL_MIN_MAX, int(self.expected_max * 0.85))
        return self.value_max < floor

    @property
    def barely_moves(self) -> bool:
        return self.span < PEDAL_MIN_SPAN


@dataclass(frozen=True)
class PositionReport:
    """Strike-position controller behaviour observed during a session.

    The parser fuses the last-seen position onto a hit, which is only correct
    when the module sends the controller *before* the note-on.  This report
    measures which side the controller usually lands on, so a one-hit-lagged
    module can be recognised instead of silently trusted.
    """

    samples: int
    value_min: int
    value_max: int
    distinct_values: int
    lead_median_ms: float
    leading: int
    lagging: int

    @property
    def mostly_leads(self) -> bool:
        return self.samples > 0 and self.leading >= self.lagging

    @property
    def usable(self) -> bool:
        """A working position sensor varies over more than a single value."""
        return self.samples >= 4 and self.distinct_values >= 2 and self.leading > 0


@dataclass(frozen=True)
class HealthReport:
    """Everything the kit doctor found, plus human-readable advice."""

    total_hits: int
    has_raw_events: bool
    retriggers: tuple[RetriggerFinding, ...] = ()
    phantoms: tuple[PhantomPadFinding, ...] = ()
    pedal: PedalReport | None = None
    position: PositionReport | None = None
    recommendations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_issues(self) -> bool:
        return bool(self.retriggers or self.phantoms or self.recommendations)


def detect_retriggers(
    hits: Sequence[HitEvent],
    max_gap_ms: float = RETRIGGER_MAX_GAP_MS,
    min_drop: int = 1,
    min_pad_hits: int = MIN_PAD_HITS,
) -> list[RetriggerFinding]:
    """Find pads where a hit is followed almost immediately by a quieter one.

    A retrigger (mesh-head bounce, hot rim sensor, loose cable) shows up as a
    second event 10-45 ms later at a lower velocity.  Requiring the second hit
    to be quieter keeps genuine fast doubles — where the player re-accelerates
    the stick — out of the report.
    """
    if max_gap_ms <= 0.0:
        raise ValueError("max_gap_ms must be positive")

    by_pad: dict[str, list[HitEvent]] = {}
    for hit in hits:
        by_pad.setdefault(hit.pad, []).append(hit)

    findings: list[RetriggerFinding] = []
    for pad, events in sorted(by_pad.items()):
        if len(events) < min_pad_hits:
            continue
        ordered = sorted(events, key=lambda event: event.timestamp_ns)
        gaps: list[float] = []
        drops: list[float] = []
        for first, second in zip(ordered, ordered[1:]):
            gap_ms = (second.timestamp_ns - first.timestamp_ns) / 1_000_000.0
            if gap_ms <= 0.0 or gap_ms > max_gap_ms:
                continue
            drop = float(first.velocity - second.velocity)
            if drop < min_drop:
                continue
            gaps.append(gap_ms)
            drops.append(drop)
        if len(gaps) >= 2:
            findings.append(
                RetriggerFinding(
                    pad=pad,
                    count=len(gaps),
                    pad_hits=len(ordered),
                    median_gap_ms=percentile(gaps, 50.0),
                    median_drop=percentile(drops, 50.0),
                )
            )
    findings.sort(key=lambda finding: -finding.count)
    return findings


def detect_phantoms_from_hits(
    hits: Sequence[HitEvent],
    velocity_ceiling: int = BLEED_VELOCITY,
    min_pad_hits: int = 3,
) -> list[PhantomPadFinding]:
    """Find pads whose hits are almost entirely at noise level."""
    by_pad: dict[str, list[HitEvent]] = {}
    for hit in hits:
        by_pad.setdefault(hit.pad, []).append(hit)

    findings: list[PhantomPadFinding] = []
    for pad, events in sorted(by_pad.items()):
        if len(events) < min_pad_hits:
            continue
        velocities = [event.velocity for event in events]
        low_share = sum(1 for value in velocities if value <= velocity_ceiling) / len(
            velocities
        )
        median = percentile(velocities, 50.0)
        if low_share >= PHANTOM_LOW_SHARE and median <= PHANTOM_MEDIAN_VELOCITY:
            findings.append(
                PhantomPadFinding(
                    pad=pad,
                    group=events[0].group,
                    count=len(events),
                    median_velocity=median,
                )
            )
    findings.sort(key=lambda finding: -finding.count)
    return findings


def detect_phantoms_from_stats(
    pad_stats: Sequence[PadStats],
) -> list[PhantomPadFinding]:
    """Same check as :func:`detect_phantoms_from_hits`, without raw events."""
    findings: list[PhantomPadFinding] = []
    for stats in pad_stats:
        if stats.hit_count < 3:
            continue
        median = percentile(
            [stats.vel_p10, stats.vel_avg, stats.vel_p90], 50.0
        )
        if stats.vel_p90 <= PHANTOM_MEDIAN_VELOCITY:
            findings.append(
                PhantomPadFinding(
                    pad=stats.pad,
                    group=stats.group,
                    count=stats.hit_count,
                    median_velocity=median,
                )
            )
    findings.sort(key=lambda finding: -finding.count)
    return findings


def analyze_pedal(
    events: Sequence[MidiEvent],
    control: int = 4,
    expected_max: int = 127,
) -> PedalReport | None:
    """Summarize hi-hat pedal travel from the recorded controller events.

    Args:
        events: All raw events; non-controller events and other CC numbers are
            ignored, so a snare-position controller cannot masquerade as pedal
            travel.
        control: Controller number of the hi-hat pedal (Roland/GM default 4).
        expected_max: Highest CC value the module sends at fully open.
    """
    pedal = [
        event
        for event in events
        if isinstance(event, PedalEvent) and event.control == control
    ]
    if not pedal:
        return None

    values = [int(event.value) for event in pedal]
    low = min(values)
    high = max(values)
    # Report the occupied band as the 5th..95th percentile so a single stray
    # reading cannot make a stuck pedal look like full travel.
    band_low = int(round(percentile(values, 5.0)))
    band_high = int(round(percentile(values, 95.0)))
    return PedalReport(
        samples=len(values),
        value_min=low,
        value_max=high,
        low_band=band_low,
        high_band=band_high,
        expected_max=max(1, int(expected_max)),
    )


def analyze_position(
    events: Sequence[MidiEvent],
    control: int = 16,
    window_ms: float = 30.0,
) -> PositionReport | None:
    """Summarize strike-position controller behaviour.

    Measures whether the position controller arrives before or after the hit it
    belongs to, which decides whether the parser's last-seen fusion is correct
    or one stroke late.
    """
    if window_ms <= 0.0:
        raise ValueError("window_ms must be positive")

    hits = [event for event in events if isinstance(event, HitEvent)]
    positions = [
        event
        for event in events
        if isinstance(event, PedalEvent) and event.control == control
    ]
    if not positions:
        return None

    values = [int(event.value) for event in positions]
    window_ns = int(window_ms * 1_000_000)
    deltas: list[float] = []
    for position_event in positions:
        nearest = min(
            hits,
            key=lambda hit: abs(hit.timestamp_ns - position_event.timestamp_ns),
            default=None,
        )
        if nearest is None:
            continue
        delta_ms = (position_event.timestamp_ns - nearest.timestamp_ns) / 1_000_000.0
        if abs(delta_ms) <= window_ms:
            deltas.append(delta_ms)

    leading = sum(1 for delta in deltas if delta < 0.0)
    lagging = sum(1 for delta in deltas if delta > 0.0)
    median_delta = percentile(deltas, 50.0) if deltas else 0.0
    return PositionReport(
        samples=len(positions),
        value_min=min(values),
        value_max=max(values),
        distinct_values=len(set(values)),
        lead_median_ms=median_delta,
        leading=leading,
        lagging=lagging,
    )


def analyze_session_health(
    hits: Sequence[HitEvent],
    events: Sequence[MidiEvent] = (),
    pad_stats: Sequence[PadStats] = (),
    hihat_cc: int = 4,
    positional_cc: int = 16,
    hihat_cc_max: int = 127,
) -> HealthReport:
    """Run every health check and turn the findings into advice.

    Args:
        hits: Hit events, when raw events were recorded.
        events: All raw events (used for the pedal and position reports).
        pad_stats: Persisted per-pad statistics, used as a fallback when the
            session has no raw events.
        hihat_cc: Controller number of the hi-hat pedal.
        positional_cc: Controller number of strike position.
        hihat_cc_max: Highest pedal CC value the module sends.
    """
    hit_list = list(hits)
    retriggers = tuple(detect_retriggers(hit_list)) if hit_list else ()
    phantoms = tuple(
        detect_phantoms_from_hits(hit_list)
        if hit_list
        else detect_phantoms_from_stats(pad_stats)
    )
    pedal = (
        analyze_pedal(events, control=hihat_cc, expected_max=hihat_cc_max)
        if events
        else None
    )
    position = analyze_position(events, control=positional_cc) if events else None

    recommendations: list[str] = []
    for finding in retriggers:
        if finding.share >= 0.01 or finding.count >= 5:
            recommendations.append(
                f"{finding.pad} retriggers {finding.count}x "
                f"(median {finding.median_gap_ms:.0f} ms, -{finding.median_drop:.0f} "
                "velocity): lower Sensitivity, raise Threshold, or set Retrig Cancel "
                "to 4-8 on the module."
            )
    for phantom in phantoms:
        if not phantom.severe:
            continue
        recommendations.append(
            f"{phantom.advice}; if you do not play it that quietly, raise its "
            "Threshold or remove the note from the profile."
        )
    if pedal is not None and pedal.missing_top:
        recommendations.append(
            f"Hi-hat pedal only reaches CC4 {pedal.value_max} of "
            f"{pedal.expected_max} ({pedal.samples} samples): run the module's "
            "pedal calibration so closed and fully-open are both reachable."
        )
    elif pedal is not None and pedal.barely_moves:
        recommendations.append(
            f"Hi-hat pedal travel is only {pedal.span} CC4 steps: check the pedal "
            "spring/linkage or recalibrate."
        )

    if position is not None:
        if position.distinct_values <= 1:
            recommendations.append(
                f"Strike position was recorded {position.samples}x but never "
                "varied: check the snare cable is stereo (TRS) and that the "
                "module's Snare CC matches the profile."
            )
        elif position.lagging > position.leading:
            recommendations.append(
                f"Strike position arrives after the hit (median "
                f"{position.lead_median_ms:+.1f} ms), so each hit currently "
                "carries the previous stroke's position; treat position as "
                "one-stroke-lagged evidence until it is re-associated."
            )

    return HealthReport(
        total_hits=len(hit_list),
        has_raw_events=bool(events) or bool(hit_list),
        retriggers=retriggers,
        phantoms=phantoms,
        pedal=pedal,
        position=position,
        recommendations=tuple(recommendations),
    )


__all__ = [
    "HealthReport",
    "PedalReport",
    "PositionReport",
    "PhantomPadFinding",
    "RetriggerFinding",
    "analyze_pedal",
    "analyze_position",
    "analyze_session_health",
    "detect_phantoms_from_hits",
    "detect_phantoms_from_stats",
    "detect_retriggers",
]
