"""Compare a recorded take against a reference drum part.

The reference comes from a MIDI file (a song's drum track, a Guitar Pro export,
or anything an external transcriber such as ADTOF produced).  The take is the
MIDI stream drum-bench recorded.  Alignment is banded dynamic time warping with
pad-aware substitution costs, which tolerates tempo drift and skipped bars
without pretending the player was late by half a song.

Nothing here is learned: a model that invents a deviation the player did not
play is worse than useless in a practice tool.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from drum_bench.analysis.dynamics import percentile
from drum_bench.models import HitEvent, KitProfile

#: Pad mismatch cost, expressed in units of the insertion/deletion cost.
SUBSTITUTION_PENALTY = 0.45

#: Maximum deviation (ms) that still counts as one matched stroke.
DEFAULT_TOLERANCE_MS = 120.0

#: Share of the reference length used as the DTW band (handles tempo drift).
BAND_FRACTION = 0.12
MIN_BAND = 40


@dataclass(frozen=True, slots=True)
class ReferenceHit:
    """One expected stroke from the reference part."""

    time_s: float
    note: int
    velocity: int
    pad: str
    group: str


@dataclass(frozen=True)
class AlignmentPair:
    """A reference stroke and the take stroke matched to it."""

    reference: ReferenceHit
    take: HitEvent
    offset_ms: float
    same_pad: bool


@dataclass(frozen=True)
class GroupSummary:
    """Timing summary for one drum group."""

    group: str
    matched: int
    missed: int
    extras: int
    mean_offset_ms: float
    median_offset_ms: float
    p95_abs_offset_ms: float


@dataclass(frozen=True)
class CompareReport:
    """Full comparison between a reference part and a take."""

    reference_count: int
    take_count: int
    matched: int
    missed: int
    extra: int
    wrong_pad: int
    mean_offset_ms: float
    median_offset_ms: float
    p95_abs_offset_ms: float
    velocity_correlation: float | None
    start_offset_ms: float = 0.0
    groups: dict[str, GroupSummary] = field(default_factory=dict)
    pairs: tuple[AlignmentPair, ...] = ()

    @property
    def accuracy_pct(self) -> float:
        """Share of reference strokes that were matched on the right pad."""
        if not self.reference_count:
            return 0.0
        correct = self.matched - self.wrong_pad
        return max(0.0, min(100.0, 100.0 * correct / self.reference_count))


def load_reference_midi(path: Path | str, profile: KitProfile) -> list[ReferenceHit]:
    """Read note-on events from a MIDI file using a kit profile's note map.

    Raises:
        FileNotFoundError: if *path* does not exist.
        ValueError: if the file is not readable as MIDI.
    """
    import mido  # imported lazily so the CLI works without a MIDI stack

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"reference file not found: {source}")
    try:
        midi = mido.MidiFile(str(source))
    except Exception as exc:  # noqa: BLE001 - mido raises several types
        raise ValueError(f"cannot read MIDI file {source}: {exc}") from exc

    hits: list[ReferenceHit] = []
    current_time = 0.0
    for message in midi:
        # mido yields delta-time in seconds per message; accumulate to absolute.
        current_time += float(getattr(message, "time", 0.0) or 0.0)
        if message.type != "note_on" or not getattr(message, "velocity", 0):
            continue
        spec = profile.lookup_note(int(message.note))
        hits.append(
            ReferenceHit(
                time_s=current_time,
                note=int(message.note),
                velocity=int(message.velocity),
                pad=spec.pad,
                group=spec.group,
            )
        )
    hits.sort(key=lambda hit: hit.time_s)
    return hits


def _normalize(times: Sequence[float], origin: float) -> list[float]:
    """Shift *times* so the comparison keeps the take's real lateness."""
    return [time - origin for time in times]


def estimate_start_offset(
    reference: Sequence[ReferenceHit],
    take: Sequence[HitEvent],
    search_s: float = 30.0,
    bin_s: float = 0.02,
) -> float:
    """Estimate how far the take started after the reference began.

    Recorders are started before the count-in and the song, so the two clocks
    rarely share an origin.  The modal ``take - reference`` delta over the first
    reference strokes is a robust alignment seed: the correct offset is the one
    that puts most strokes near *some* reference stroke.
    """
    if not reference or not take:
        return 0.0
    ref_times = [hit.time_s for hit in sorted(reference, key=lambda hit: hit.time_s)[:64]]
    take_times = [hit.session_time_s for hit in take]
    deltas: list[float] = []
    for ref_time in ref_times:
        for take_time in take_times:
            delta = take_time - ref_time
            if -search_s <= delta <= search_s:
                deltas.append(delta)
    if not deltas:
        return 0.0

    histogram: dict[int, int] = {}
    for delta in deltas:
        bucket = int(delta / bin_s)
        histogram[bucket] = histogram.get(bucket, 0) + 1
    best_bucket = max(histogram, key=lambda bucket: histogram[bucket])
    centre = best_bucket * bin_s
    near = [delta for delta in deltas if abs(delta - centre) <= bin_s]
    near.sort()
    return near[len(near) // 2]


def align_performance(
    reference: Sequence[ReferenceHit],
    take: Sequence[HitEvent],
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
    start_offset_s: float = 0.0,
) -> tuple[list[AlignmentPair], int, int, int]:
    """Align *take* to *reference* with banded DTW.

    Times are compared on a shared origin: both the reference and the take are
    measured from the moment the part starts.  A take recorded a few seconds
    early (count-in, talking) can be shifted with *start_offset_s*.

    Returns:
        ``(pairs, missed, extras, wrong_pad)``.  ``pairs`` only contains
        substitutions within *tolerance_ms*; a pair whose pad differs is still
        returned (and counted in ``wrong_pad``), because "right time, wrong
        drum" is exactly the mistake a player wants to see.
    """
    if tolerance_ms <= 0.0:
        raise ValueError("tolerance_ms must be positive")
    if not reference or not take:
        return [], len(reference), len(take), 0

    ref = list(reference)
    hits = sorted(take, key=lambda hit: hit.timestamp_ns)
    ref_times = _normalize([hit.time_s for hit in ref], 0.0)
    # The recorder's session clock is the shared origin. Normalizing to the
    # first take hit would cancel exactly the lateness the player wants to see.
    take_times = _normalize([hit.session_time_s for hit in hits], start_offset_s)

    n, m = len(ref_times), len(take_times)
    band = max(MIN_BAND, int(BAND_FRACTION * max(n, m)))
    ratio = m / n
    inf = float("inf")

    cost = array("d", [inf]) * ((n + 1) * (m + 1))
    step = array("b", [0]) * ((n + 1) * (m + 1))  # 0 diag, 1 up, 2 left

    for i in range(n + 1):
        cost[i * (m + 1)] = float(i)
        step[i * (m + 1)] = 1
    for j in range(m + 1):
        cost[j] = float(j)
        step[j] = 2

    tol_s = tolerance_ms / 1000.0
    for i in range(1, n + 1):
        # Band follows the scaled diagonal so a reference that is a subset of a
        # much longer take (or vice versa) still has a contiguous path.
        centre = i * ratio
        lo = max(1, int(centre) - band)
        hi = min(m, int(centre) + band)
        row = i * (m + 1)
        prev_row = (i - 1) * (m + 1)
        for j in range(lo, hi + 1):
            delta = abs(take_times[j - 1] - ref_times[i - 1])
            substitute = cost[prev_row + j - 1] + delta / tol_s
            if ref[i - 1].group != hits[j - 1].group:
                substitute += SUBSTITUTION_PENALTY
            delete = cost[prev_row + j] + 1.0
            insert = cost[row + j - 1] + 1.0
            best = substitute
            direction = 0
            if delete < best:
                best = delete
                direction = 1
            if insert < best:
                best = insert
                direction = 2
            cost[row + j] = best
            step[row + j] = direction

    pairs: list[AlignmentPair] = []
    missed = 0
    extras = 0
    wrong_pad = 0
    i, j = n, m
    while i > 0 or j > 0:
        direction = step[i * (m + 1) + j]
        if direction == 0 and i > 0 and j > 0:
            offset_ms = (take_times[j - 1] - ref_times[i - 1]) * 1000.0
            same_pad = ref[i - 1].group == hits[j - 1].group
            pairs.append(
                AlignmentPair(
                    reference=ref[i - 1],
                    take=hits[j - 1],
                    offset_ms=offset_ms,
                    same_pad=same_pad,
                )
            )
            i -= 1
            j -= 1
        elif direction == 1 and i > 0:
            missed += 1
            i -= 1
        elif direction == 2 and j > 0:
            extras += 1
            j -= 1
        else:  # pragma: no cover - defensive; boundaries are seeded
            break

    pairs.reverse()
    # Any reference stroke paired further than the tolerance is not a match at
    # all: DTW had to route through it, but the player did not play it there.
    kept: list[AlignmentPair] = []
    for pair in pairs:
        if abs(pair.offset_ms) > tolerance_ms:
            missed += 1
            continue
        kept.append(pair)
        if not pair.same_pad:
            wrong_pad += 1
    return kept, missed, extras, wrong_pad


def summarize_comparison(
    reference: Sequence[ReferenceHit],
    take: Sequence[HitEvent],
    pairs: Sequence[AlignmentPair],
    missed: int,
    extras: int,
    wrong_pad: int,
) -> CompareReport:
    """Build the aggregate report from aligned pairs."""
    offsets = [pair.offset_ms for pair in pairs]
    if offsets:
        ordered = sorted(offsets)
        mean = sum(offsets) / len(offsets)
        median = ordered[len(ordered) // 2]
        p95_abs = percentile([abs(value) for value in offsets], 95.0)
    else:
        mean = median = p95_abs = 0.0

    correlation: float | None = None
    if len(pairs) >= 3:
        ref_vel = [pair.reference.velocity for pair in pairs]
        take_vel = [pair.take.velocity for pair in pairs]
        correlation = _pearson(ref_vel, take_vel)

    groups: dict[str, GroupSummary] = {}
    for pair in pairs:
        bucket = groups.setdefault(
            pair.reference.group,
            {"n": 0, "offsets": [], "wrong": 0},
        )
        bucket["n"] += 1
        bucket["offsets"].append(pair.offset_ms)
        if not pair.same_pad:
            bucket["wrong"] += 1

    summaries: dict[str, GroupSummary] = {}
    for group, bucket in groups.items():
        values = sorted(bucket["offsets"])
        summaries[group] = GroupSummary(
            group=group,
            matched=bucket["n"],
            missed=0,
            extras=0,
            mean_offset_ms=sum(values) / len(values),
            median_offset_ms=values[len(values) // 2],
            p95_abs_offset_ms=max(abs(values[0]), abs(values[-1])),
        )

    return CompareReport(
        reference_count=len(reference),
        take_count=len(take),
        matched=len(pairs),
        missed=missed,
        extra=extras,
        wrong_pad=wrong_pad,
        mean_offset_ms=mean,
        median_offset_ms=median,
        p95_abs_offset_ms=p95_abs,
        velocity_correlation=correlation,
        groups=summaries,
        pairs=tuple(pairs),
    )


def compare_take_to_reference(
    reference: Sequence[ReferenceHit],
    take: Sequence[HitEvent],
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
    start_offset_s: float | None = None,
) -> CompareReport:
    """Align and summarize in one call.

    When *start_offset_s* is ``None`` the offset is estimated from the onsets,
    so a take recorded a few seconds before the song still lines up.
    """
    offset = (
        estimate_start_offset(reference, take)
        if start_offset_s is None
        else float(start_offset_s)
    )
    pairs, missed, extras, wrong_pad = align_performance(
        reference, take, tolerance_ms=tolerance_ms, start_offset_s=offset
    )
    report = summarize_comparison(
        reference, take, pairs, missed, extras, wrong_pad
    )
    return CompareReport(
        reference_count=report.reference_count,
        take_count=report.take_count,
        matched=report.matched,
        missed=report.missed,
        extra=report.extra,
        wrong_pad=report.wrong_pad,
        mean_offset_ms=report.mean_offset_ms,
        median_offset_ms=report.median_offset_ms,
        p95_abs_offset_ms=report.p95_abs_offset_ms,
        velocity_correlation=report.velocity_correlation,
        start_offset_ms=offset * 1000.0,
        groups=report.groups,
        pairs=report.pairs,
    )


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    return cov / (var_x * var_y) ** 0.5


__all__ = [
    "AlignmentPair",
    "CompareReport",
    "DEFAULT_TOLERANCE_MS",
    "GroupSummary",
    "ReferenceHit",
    "align_performance",
    "compare_take_to_reference",
    "estimate_start_offset",
    "load_reference_midi",
    "summarize_comparison",
]
