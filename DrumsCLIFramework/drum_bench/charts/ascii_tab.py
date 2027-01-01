"""Parse and emit human-friendly ASCII drum tab.

The accepted format is a small, forgiving text grid::

    # optional comment
    NAME: Rock beat
    M: 4/4
    BPM: 100
    SUB: 4
    HH: x-x-x-x-x-x-x-x-
    SD: ----o-------o---
    BD: o-------o-------

Single-bar lanes may also use pipe walls, multiple bars per line are separated
by ``|``::

    HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|

Each column is one subdivision; ``-``/``.`` is a rest, ``X`` an accent,
``x``/``o``/``O`` a normal stroke and ``g`` a ghost stroke.  ASCII tab has no
sticking syntax: hand instruments default to ``"R"`` and kick / hi-hat pedal
default to ``"F"``.  Sticking therefore does not survive an emit -> parse
round trip; canonical JSON (``chart export --format json``) is lossless.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from drum_bench.charts.model import Chart, ChartEvent, beats_per_bar

#: Canonical label order used by the emitter.
_LABEL_ORDER: tuple[str, ...] = (
    "HH",
    "OH",
    "HF",
    "RD",
    "CC",
    "SD",
    "CS",
    "HT",
    "MT",
    "FT",
    "BD",
)


@dataclass(frozen=True)
class _LabelSpec:
    group: str
    pad: str
    midi_note: int


_LABEL_SPECS: dict[str, _LabelSpec] = {
    "HH": _LabelSpec("hihat", "hihat_closed", 42),
    "OH": _LabelSpec("hihat", "hihat_open", 46),
    "HF": _LabelSpec("hihat", "hihat_pedal", 44),
    "RD": _LabelSpec("ride", "ride_bow", 51),
    "CC": _LabelSpec("crash1", "crash1_bow", 49),
    "SD": _LabelSpec("snare", "snare_head", 38),
    "CS": _LabelSpec("snare", "snare_xstick", 37),
    "HT": _LabelSpec("tom1", "tom1_head", 48),
    "MT": _LabelSpec("tom2", "tom2_head", 45),
    "FT": _LabelSpec("tom3", "tom3_head", 43),
    "BD": _LabelSpec("kick", "kick", 36),
}

_ALIASES: dict[str, str] = {
    "HH": "HH",
    "HIHAT": "HH",
    "HI_HAT": "HH",
    "HHC": "HH",
    "HIHAT_CLOSED": "HH",
    "CLOSED": "HH",
    "OH": "OH",
    "OPEN": "OH",
    "OPENHAT": "OH",
    "OPEN_HAT": "OH",
    "HIHAT_OPEN": "OH",
    "HF": "HF",
    "PEDAL": "HF",
    "HH_PEDAL": "HF",
    "HIHAT_PEDAL": "HF",
    "RD": "RD",
    "RIDE": "RD",
    "RIDE_BOW": "RD",
    "CC": "CC",
    "CRASH": "CC",
    "CRASH1": "CC",
    "CRASH_1": "CC",
    "CRASH1_BOW": "CC",
    "SD": "SD",
    "SNARE": "SD",
    "SNARE_HEAD": "SD",
    "CS": "CS",
    "CROSS": "CS",
    "XSTICK": "CS",
    "CROSS_STICK": "CS",
    "SNARE_XSTICK": "CS",
    "RIM": "CS",
    "HT": "HT",
    "TOM1": "HT",
    "HIGH_TOM": "HT",
    "HIGHTOM": "HT",
    "MT": "MT",
    "TOM2": "MT",
    "MID_TOM": "MT",
    "MIDTOM": "MT",
    "FT": "FT",
    "FLOOR": "FT",
    "FLOOR_TOM": "FT",
    "TOM3": "FT",
    "LOW_TOM": "FT",
    "BD": "BD",
    "B": "BD",
    "K": "BD",
    "KICK": "BD",
}

_DIRECTIVE_KEYS = frozenset(
    {
        "NAME",
        "M",
        "TIME",
        "BPM",
        "T",
        "SUB",
        "SUBDIV",
        "BOOK",
        "PAGE",
        "NOTE",
        "NOTES",
        "TAGS",
    }
)


def _normalize_label(raw: str) -> str | None:
    """Map a label or alias to its canonical two-letter code."""

    key = re.sub(r"[\s\-]+", "_", raw.strip().upper())
    return _ALIASES.get(key)


def _label_for_target(target_group: str, target_pad: str) -> str:
    """Map a chart event target back to an ASCII lane label.

    Exact standard pairs use the primary label; other pads map by group and
    pad keywords so imported charts (e.g. MusicXML pad names) still export,
    though the mapping is intentionally lossy (documented in the module
    docstring).  Unknown groups raise :class:`ValueError`.
    """

    group = (target_group or "").strip().lower()
    pad = (target_pad or "").strip().lower()

    for label, spec in _LABEL_SPECS.items():
        if spec.group == group and spec.pad == pad:
            return label

    if group == "hihat":
        if "open" in pad:
            return "OH"
        if "pedal" in pad:
            return "HF"
        return "HH"
    if group == "snare":
        if "xstick" in pad or "rim" in pad or "cross" in pad:
            return "CS"
        return "SD"
    if group == "ride":
        return "RD"
    if group == "crash1" or group.startswith("crash"):
        return "CC"
    if group == "tom1":
        return "HT"
    if group == "tom2":
        return "MT"
    if group == "tom3":
        return "FT"
    if group == "kick":
        return "BD"
    raise ValueError(
        f"cannot represent pad {target_pad!r} (group {target_group!r}) in ASCII tab"
    )


#: Public alias used by renderers that want the same canonical lane names.
label_for_target = _label_for_target


def _parse_directive_value(key: str, value: str, lineno: int) -> Any:
    """Parse one directive value, raising ValueError with the line number."""

    if key in {"M", "TIME"}:
        match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value)
        if match is None:
            raise ValueError(
                f"line {lineno}: invalid time signature {value!r}; expected e.g. '4/4'"
            )
        return (int(match.group(1)), int(match.group(2)))
    if key in {"BPM", "T"}:
        try:
            bpm = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"line {lineno}: invalid BPM {value!r}") from exc
        if not math.isfinite(bpm) or bpm <= 0.0:
            raise ValueError(
                f"line {lineno}: BPM must be a positive number, got {value!r}"
            )
        return bpm
    if key in {"SUB", "SUBDIV"}:
        try:
            subs = int(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"line {lineno}: invalid subdivision count {value!r}"
            ) from exc
        if subs < 1:
            raise ValueError(
                f"line {lineno}: subdivisions must be >= 1, got {subs}"
            )
        return subs
    if key == "PAGE":
        try:
            page = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"line {lineno}: invalid page number {value!r}") from exc
        if page < 0:
            raise ValueError(f"line {lineno}: page must be >= 0, got {page}")
        return page
    if key == "TAGS":
        return tuple(tag.strip() for tag in value.split(",") if tag.strip())
    return value.strip()


def parse_ascii_chart(
    text: str,
    *,
    name: str = "",
    description: str = "",
    book: str = "",
    page: int | None = None,
    notes: str = "",
    tags: tuple[str, ...] = (),
    tempo_bpm: float | None = None,
    source_path: str | None = None,
) -> Chart:
    """Parse an ASCII drum tab into a validated :class:`Chart`.

    Explicit keyword arguments override header directives when they are
    non-empty (or non-``None`` for ``page`` / ``tempo_bpm``).  ``source`` is
    always ``"ascii"``.

    Raises:
        ValueError: with line/column context for malformed directives, unknown
            labels, invalid cells, inconsistent bar counts/widths or a chart
            with no grid lanes.
    """

    if not isinstance(text, str):
        raise ValueError(f"ASCII chart text must be a string, got {type(text).__name__}")

    directives: dict[str, Any] = {}
    grid_lines: list[tuple[int, str, str, list[str]]] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "|" in line:
            label_part, remainder = line.split("|", 1)
            raw_label = label_part.strip()
            label = _normalize_label(raw_label)
            if label is None:
                raise ValueError(
                    f"line {lineno}: unknown drum label {raw_label!r}"
                )
            # Split on pipes; outer walls leave empty leading/trailing tokens
            # which are simply dropped.  Interior empty tokens become rests.
            tokens = [part.strip() for part in remainder.split("|")]
            while tokens and tokens[-1] == "":
                tokens.pop()
            if not tokens:
                raise ValueError(
                    f"line {lineno}: grid line for {label} has no bars"
                )
            grid_lines.append((lineno, label, raw_label, tokens))
            continue

        if ":" in line:
            key_part, value = line.split(":", 1)
            key = key_part.strip().upper()
            if key in _DIRECTIVE_KEYS:
                directives[key] = _parse_directive_value(key, value, lineno)
                continue
            raw_label = key_part.strip()
            label = _normalize_label(raw_label)
            if label is None:
                raise ValueError(
                    f"line {lineno}: unknown drum label {raw_label!r}"
                )
            grid_lines.append((lineno, label, raw_label, [value.strip()]))
            continue

        raise ValueError(
            f"line {lineno}: expected a directive ('NAME: ...') or a grid line "
            f"('HH|x-x-|'), got {line!r}"
        )

    if not grid_lines:
        raise ValueError("ASCII chart has no grid lines")

    time_sig_num, time_sig_den = directives.get("M", (4, 4))
    subdivisions = int(directives.get("SUB", 4))
    bar_beats = beats_per_bar(time_sig_num, time_sig_den)
    columns_float = bar_beats * subdivisions
    columns = int(round(columns_float))
    if abs(columns_float - columns) > 1e-6 or columns < 1:
        raise ValueError(
            f"time signature {time_sig_num}/{time_sig_den} with SUB {subdivisions} "
            f"does not produce an integer number of columns ({columns_float:g})"
        )

    bar_count = len(grid_lines[0][3])
    for lineno, label, _raw, tokens in grid_lines:
        if len(tokens) != bar_count:
            raise ValueError(
                f"line {lineno}: {label} has {len(tokens)} bar(s), expected {bar_count}"
            )

    events: list[ChartEvent] = []
    for lineno, label, _raw, tokens in grid_lines:
        spec = _LABEL_SPECS[label]
        foot = label in {"BD", "HF"}
        for bar_index, token in enumerate(tokens):
            cells = "".join(token.split())
            if cells == "":
                # An empty bar token (e.g. "HH||x-|") means all rests.
                cells = "-" * columns
            if len(cells) != columns:
                raise ValueError(
                    f"line {lineno}: {label} bar {bar_index + 1} has {len(cells)} "
                    f"column(s), expected {columns}"
                )
            for column, char in enumerate(cells):
                accent = False
                ghost = False
                if char in {"-", "."}:
                    continue
                if char == "X":
                    accent = True
                elif char in {"x", "o", "O"}:
                    pass
                elif char == "g":
                    ghost = True
                else:
                    raise ValueError(
                        f"line {lineno}: invalid cell {char!r} in {label} bar "
                        f"{bar_index + 1} column {column + 1}"
                    )
                events.append(
                    ChartEvent(
                        bar=bar_index,
                        beat_offset=column / subdivisions,
                        target_group=spec.group,
                        target_pad=spec.pad,
                        sticking="F" if foot else "R",
                        accent=accent,
                        ghost=ghost,
                        midi_note=spec.midi_note,
                        velocity=None,
                        duration_beats=1.0 / subdivisions,
                    )
                )

    resolved_name = (
        name.strip()
        if name and name.strip()
        else str(directives.get("NAME", "")).strip() or "untitled"
    )
    resolved_book = (
        book if book else str(directives.get("BOOK", ""))
    )
    if page is not None:
        resolved_page = page
    else:
        resolved_page = directives.get("PAGE")
    if notes:
        resolved_notes = notes
    else:
        resolved_notes = str(
            directives.get("NOTES", directives.get("NOTE", ""))
        )
    if tags:
        resolved_tags = tuple(tags)
    else:
        resolved_tags = tuple(directives.get("TAGS", ()))
    if tempo_bpm is not None:
        resolved_tempo = float(tempo_bpm)
    else:
        resolved_tempo = directives.get("BPM")

    return Chart(
        name=resolved_name,
        description=description,
        time_sig_num=int(time_sig_num),
        time_sig_den=int(time_sig_den),
        bars=bar_count,
        subdivisions_per_beat=subdivisions,
        events=tuple(events),
        tempo_bpm=resolved_tempo,
        book=resolved_book,
        page=resolved_page,
        source="ascii",
        source_path=source_path,
        tags=resolved_tags,
        notes=resolved_notes,
    )


def _format_number(value: float) -> str:
    """Format a tempo without a trailing ``.0`` for integral values."""

    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def emit_ascii_chart(chart: Chart) -> str:
    """Serialize *chart* to ASCII drum tab.

    Emits a header (name, meter, optional tempo/book/page/tags, and notes as
    ``#`` comments) followed by one pipe-separated grid line per drum lane used
    by the chart, in a stable canonical order.  Pads not in the standard label
    map fall back to their instrument group when possible; truly unknown
    groups raise :class:`ValueError`.
    """

    chart.validate()
    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    columns_float = bar_beats * chart.subdivisions_per_beat
    columns = int(round(columns_float))
    if abs(columns_float - columns) > 1e-6 or columns < 1:
        raise ValueError(
            f"cannot emit ASCII tab: {chart.time_sig_num}/{chart.time_sig_den} "
            f"with SUB {chart.subdivisions_per_beat} does not produce an integer "
            f"column count ({columns_float:g})"
        )

    # Map every event to its lane + (bar, column) cell.
    lanes: dict[str, list[list[str]]] = {}
    for event in chart.events:
        label = _label_for_target(event.target_group, event.target_pad)
        column = int(round(float(event.beat_offset) * chart.subdivisions_per_beat))
        if column < 0 or column >= columns:
            raise ValueError(
                f"cannot emit ASCII tab: event beat_offset {event.beat_offset!r} "
                f"maps to column {column}, outside 0..{columns - 1}"
            )
        bar_cells = lanes.setdefault(
            label, [["-"] * columns for _ in range(int(chart.bars))]
        )
        current = bar_cells[event.bar][column]
        token = "X" if event.accent else "g" if event.ghost else "o"
        # Priority when several events share a cell: accent > ghost > normal.
        if token == "X":
            bar_cells[event.bar][column] = "X"
        elif current not in {"X"}:
            if token == "g" and current != "g":
                bar_cells[event.bar][column] = "g"
            elif current in {"-", "."}:
                bar_cells[event.bar][column] = token
            elif current == "g" and token == "o":
                pass

    if not lanes:
        # Preserve bar count for an event-less chart via one silent lane.
        lanes["HH"] = [["-"] * columns for _ in range(int(chart.bars))]

    lines: list[str] = [f"NAME: {chart.name}", f"M: {chart.time_sig_num}/{chart.time_sig_den}"]
    if chart.tempo_bpm is not None:
        lines.append(f"BPM: {_format_number(chart.tempo_bpm)}")
    lines.append(f"SUB: {int(chart.subdivisions_per_beat)}")
    if chart.book:
        lines.append(f"BOOK: {chart.book}")
    if chart.page is not None:
        lines.append(f"PAGE: {int(chart.page)}")
    if chart.tags:
        lines.append(f"TAGS: {', '.join(chart.tags)}")
    if chart.notes:
        for note_line in chart.notes.splitlines():
            lines.append(f"# {note_line}" if note_line else "#")
    lines.append("")

    ordered = [label for label in _LABEL_ORDER if label in lanes]
    ordered.extend(sorted(label for label in lanes if label not in _LABEL_ORDER))
    for label in ordered:
        bar_strings = ["".join(cells) for cells in lanes[label]]
        lines.append(f"{label}|" + "|".join(bar_strings) + "|")

    return "\n".join(lines) + "\n"


__all__ = [
    "emit_ascii_chart",
    "label_for_target",
    "parse_ascii_chart",
]
