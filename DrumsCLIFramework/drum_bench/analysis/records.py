"""Personal bests and streaks over recorded practice history.

The input is a chronological sequence of ``(SessionSummary, drill_bars)``
pairs — oldest session first.  Callers own the ordering; this module never
sorts sessions so a deliberately scoped history (a time window, a mode filter)
keeps its own chronology.

All functions are pure and tolerant of partial data.  Sessions without drill
bars still count towards session totals and practice-day streaks; malformed
timestamps are skipped rather than raising.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import TypeAlias

from drum_bench.models import DrillBarResult, SessionSummary

#: One session summary paired with its stored drill bars, oldest first.
SessionBars: TypeAlias = tuple[SessionSummary, Sequence[DrillBarResult]]


@dataclass(frozen=True)
class CleanStreak:
    """A run of consecutive clean bars (or the current trailing run)."""

    bars: int
    session_id: str | None
    started_at: str | None


@dataclass(frozen=True)
class PracticeDayStreak:
    """A run of consecutive calendar days with at least one session."""

    days: int
    start_date: str | None
    end_date: str | None


@dataclass(frozen=True)
class PersonalBest:
    """One named record with the session that set it."""

    label: str
    value: float
    unit: str
    session_id: str
    started_at: str
    detail: str


@dataclass(frozen=True)
class RecordsReport:
    """Everything the ``bests`` command needs for one history window."""

    best_session_accuracy: PersonalBest | None
    highest_clean_bpm: PersonalBest | None
    longest_clean_streak: CleanStreak
    current_clean_streak: CleanStreak
    longest_practice_day_streak: PracticeDayStreak
    current_practice_day_streak: PracticeDayStreak
    per_pattern_best_bpm: tuple[tuple[str, float], ...]
    session_count: int
    drill_session_count: int


def _session_date(value: str | None) -> date | None:
    """Parse an ISO-8601 timestamp into a UTC calendar date.

    Naive timestamps keep their own date; aware timestamps are converted to
    UTC first.  Anything unparseable returns ``None`` so day streaks simply
    skip it.
    """

    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.date()


def _practice_day_streaks(sessions: Sequence[SessionBars]) -> tuple[
    PracticeDayStreak, PracticeDayStreak
]:
    """Return ``(longest, current)`` consecutive-day runs.

    ``current`` is the trailing run ending on the most recent practice day in
    the supplied history, not necessarily today: a window that ends last week
    still has a current streak within that window.
    """

    days = sorted(
        {
            day
            for summary, _bars in sessions
            if (day := _session_date(summary.started_at)) is not None
        }
    )
    if not days:
        empty = PracticeDayStreak(days=0, start_date=None, end_date=None)
        return empty, empty

    runs: list[list[date]] = []
    run = [days[0]]
    for previous, current in zip(days, days[1:]):
        if (current - previous).days == 1:
            run.append(current)
        else:
            runs.append(run)
            run = [current]
    runs.append(run)

    longest = max(runs, key=len)  # max() keeps the first run on a tie.
    current = runs[-1]
    return (
        PracticeDayStreak(
            days=len(longest),
            start_date=longest[0].isoformat(),
            end_date=longest[-1].isoformat(),
        ),
        PracticeDayStreak(
            days=len(current),
            start_date=current[0].isoformat(),
            end_date=current[-1].isoformat(),
        ),
    )


def _clean_streaks(
    sessions: Sequence[SessionBars], clean_accuracy: float
) -> tuple[CleanStreak, CleanStreak]:
    """Return ``(longest, current)`` clean-bar runs in history order."""

    longest = CleanStreak(bars=0, session_id=None, started_at=None)
    current_bars = 0
    current_session_id: str | None = None
    current_started_at: str | None = None

    for summary, bars in sessions:
        for bar in bars:
            if bar.accuracy_pct >= clean_accuracy:
                current_bars += 1
                current_session_id = summary.session_id
                current_started_at = summary.started_at
                if current_bars > longest.bars:
                    longest = CleanStreak(
                        bars=current_bars,
                        session_id=summary.session_id,
                        started_at=summary.started_at,
                    )
            else:
                current_bars = 0
                current_session_id = None
                current_started_at = None

    current = CleanStreak(
        bars=current_bars,
        session_id=current_session_id,
        started_at=current_started_at,
    )
    return longest, current


def build_records(
    sessions: Sequence[SessionBars],
    *,
    clean_accuracy: float = 90.0,
) -> RecordsReport:
    """Compute personal bests and streaks over a chronological history.

    A "clean" bar is one whose ``accuracy_pct`` is at least
    ``clean_accuracy``.  Ties are resolved deterministically:

    * best session accuracy — later session wins;
    * highest clean BPM — higher accuracy wins, then the later session;
    * longest clean/day streak — the earliest run wins.

    Sessions without bars are ignored for bar-based records but still count
    towards ``session_count`` and the practice-day streak.
    """

    history = list(sessions)
    session_count = len(history)
    drill_session_count = sum(1 for _summary, bars in history if bars)

    best_accuracy: PersonalBest | None = None
    best_bpm: PersonalBest | None = None
    best_bpm_key: tuple[float, float, int] | None = None
    per_pattern: dict[str, float] = {}

    for index, (summary, bars) in enumerate(history):
        bar_list = list(bars)
        if bar_list:
            mean_accuracy = sum(bar.accuracy_pct for bar in bar_list) / len(bar_list)
            # ``>=`` keeps the later session when two sessions tie.
            if best_accuracy is None or mean_accuracy >= best_accuracy.value:
                best_accuracy = PersonalBest(
                    label="Best session accuracy",
                    value=mean_accuracy,
                    unit="%",
                    session_id=summary.session_id,
                    started_at=summary.started_at,
                    detail=f"mean of {len(bar_list)} bars",
                )

        for bar in bar_list:
            if bar.accuracy_pct < clean_accuracy:
                continue

            key = (float(bar.bpm), float(bar.accuracy_pct), index)
            if best_bpm_key is None or key > best_bpm_key:
                best_bpm_key = key
                best_bpm = PersonalBest(
                    label="Highest clean BPM",
                    value=float(bar.bpm),
                    unit="BPM",
                    session_id=summary.session_id,
                    started_at=summary.started_at,
                    detail=(
                        f"{bar.pattern_name} · {bar.accuracy_pct:.1f}% accuracy"
                    ),
                )

            name = bar.pattern_name
            previous = per_pattern.get(name)
            if previous is None or bar.bpm > previous:
                per_pattern[name] = float(bar.bpm)

    longest_clean, current_clean = _clean_streaks(history, clean_accuracy)
    longest_days, current_days = _practice_day_streaks(history)

    return RecordsReport(
        best_session_accuracy=best_accuracy,
        highest_clean_bpm=best_bpm,
        longest_clean_streak=longest_clean,
        current_clean_streak=current_clean,
        longest_practice_day_streak=longest_days,
        current_practice_day_streak=current_days,
        per_pattern_best_bpm=tuple(sorted(per_pattern.items())),
        session_count=session_count,
        drill_session_count=drill_session_count,
    )


__all__ = [
    "CleanStreak",
    "PersonalBest",
    "PracticeDayStreak",
    "RecordsReport",
    "SessionBars",
    "build_records",
]
