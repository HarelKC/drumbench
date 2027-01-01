"""Compile charts to drill patterns and slice charts/patterns by bar."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from drum_bench.charts.model import Chart, beats_per_bar, derive_event_velocity
from drum_bench.models import DrillPattern, PatternStep


def compile_chart(
    chart: Chart,
    *,
    level: int = 1,
    name: str | None = None,
) -> DrillPattern:
    """Compile a :class:`Chart` into a :class:`DrillPattern`.

    Each chart event is placed at ``bar * beats_per_bar + beat_offset`` beats.
    Its ``subdivision_index`` is the bar-local rounding of
    ``beat_offset * chart.subdivisions_per_beat`` and the cue velocity is
    derived from the event's explicit velocity/accent/ghost flags.  Steps are
    sorted by ``(bar_offset_beats, target_group, subdivision_index)``.
    """

    chart.validate()
    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    steps: list[PatternStep] = []
    for event in chart.events:
        steps.append(
            PatternStep(
                bar_offset_beats=float(event.bar) * bar_beats + float(event.beat_offset),
                subdivision_index=int(
                    round(float(event.beat_offset) * chart.subdivisions_per_beat)
                ),
                target_group=event.target_group,
                target_pad=event.target_pad,
                sticking=event.sticking,
                accent=bool(event.accent),
                midi_note=int(event.midi_note),
                cue_velocity=derive_event_velocity(event),
            )
        )
    steps.sort(
        key=lambda step: (
            step.bar_offset_beats,
            step.target_group,
            step.subdivision_index,
        )
    )

    if chart.description:
        description = chart.description
    elif chart.source:
        description = f"Imported chart ({chart.source})"
    else:
        description = "Custom chart"

    return DrillPattern(
        name=name or chart.name,
        description=description,
        time_sig_num=int(chart.time_sig_num),
        time_sig_den=int(chart.time_sig_den),
        subdivisions_per_beat=int(chart.subdivisions_per_beat),
        bars=int(chart.bars),
        level=int(level),
        steps=tuple(steps),
    )


def _validate_bar_range(start_bar: int, end_bar: int | None, total_bars: int) -> tuple[int, int]:
    """Validate a 1-based inclusive bar range and return ``(start, end)``."""

    if isinstance(start_bar, bool) or not isinstance(start_bar, int):
        raise ValueError(f"start_bar must be an integer, got {start_bar!r}")
    if end_bar is None:
        resolved_end = total_bars
    else:
        if isinstance(end_bar, bool) or not isinstance(end_bar, int):
            raise ValueError(f"end_bar must be an integer, got {end_bar!r}")
        resolved_end = end_bar
    if start_bar < 1 or start_bar > total_bars:
        raise ValueError(
            f"start_bar must be between 1 and {total_bars}, got {start_bar!r}"
        )
    if resolved_end < start_bar or resolved_end > total_bars:
        raise ValueError(
            f"end_bar must be between {start_bar} and {total_bars}, got {resolved_end!r}"
        )
    return start_bar, resolved_end


def slice_chart(
    chart: Chart,
    start_bar: int,
    end_bar: int | None = None,
    *,
    rename: str | None = None,
) -> Chart:
    """Return bars ``start_bar..end_bar`` of *chart* (1-based, inclusive).

    When ``end_bar`` is omitted it defaults to the chart's last bar.  Events
    are reindexed so that the first selected bar becomes bar 0.  All metadata
    (description, time signature, subdivisions, tempo, book/page, source,
    tags, notes) is preserved, except that ``name`` is replaced when *rename*
    is provided.
    """

    chart.validate()
    start, end = _validate_bar_range(start_bar, end_bar, int(chart.bars))
    if start == 1 and end == int(chart.bars) and rename is None:
        return chart

    offset = start - 1
    events = tuple(
        replace(event, bar=event.bar - offset)
        for event in chart.events
        if offset <= event.bar <= end - 1
    )
    changes: dict[str, object] = {
        "bars": end - start + 1,
        "events": events,
    }
    if rename is not None:
        changes["name"] = rename
    return replace(chart, **changes)


def slice_pattern(
    pattern: DrillPattern,
    start_bar: int,
    end_bar: int | None = None,
    *,
    rename: str | None = None,
) -> DrillPattern:
    """Return bars ``start_bar..end_bar`` of *pattern* (1-based, inclusive).

    Steps outside the range are dropped; remaining steps have their
    ``bar_offset_beats`` shifted so the first selected bar starts at beat 0.
    ``subdivision_index`` and all targets are preserved.
    """

    start, end = _validate_bar_range(start_bar, end_bar, int(pattern.bars))
    bar_beats = beats_per_bar(pattern.time_sig_num, pattern.time_sig_den)
    offset = (start - 1) * bar_beats
    steps = []
    for step in pattern.steps:
        bar_index = int((float(step.bar_offset_beats) + 1e-9) // bar_beats)
        if start - 1 <= bar_index <= end - 1:
            steps.append(
                replace(step, bar_offset_beats=float(step.bar_offset_beats) - offset)
            )
    return replace(
        pattern,
        bars=end - start + 1,
        steps=tuple(steps),
        name=rename or pattern.name,
    )


def infer_subdivisions(
    offsets: Sequence[float],
    *,
    default: int = 4,
    max_value: int = 48,
) -> int:
    """Pick the smallest subdivision count that aligns every beat offset.

    Starts at *default* and tests integers up to *max_value* until
    ``offset * subdivisions`` is within ``1e-4`` of an integer for every
    offset.  Returns *max_value* when nothing aligns (or when the sequence is
    empty and no smaller value exists, which yields *default*).
    """

    if isinstance(default, bool) or not isinstance(default, int) or default < 1:
        raise ValueError(f"default must be an integer >= 1, got {default!r}")
    if isinstance(max_value, bool) or not isinstance(max_value, int) or max_value < default:
        raise ValueError(
            f"max_value must be an integer >= default ({default}), got {max_value!r}"
        )
    values = [float(offset) for offset in offsets]
    tolerance = 1e-4
    for subdivisions in range(default, max_value + 1):
        if all(
            abs(value * subdivisions - round(value * subdivisions)) <= tolerance
            for value in values
        ):
            return subdivisions
    return max_value


__all__ = [
    "compile_chart",
    "infer_subdivisions",
    "slice_chart",
    "slice_pattern",
]
