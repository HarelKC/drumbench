"""Unified chart-file importer and common import result.

The individual format parsers live in sibling modules
(:mod:`~drum_bench.charts.musicxml`, :mod:`~drum_bench.charts.midi_chart`,
:mod:`~drum_bench.charts.abc`, :mod:`~drum_bench.charts.ascii_tab` and the
optional :mod:`~drum_bench.charts.guitarpro`).  This module dispatches by file
suffix, applies explicit metadata overrides, optionally slices a 1-based
inclusive bar range and wraps parse errors with the source path for clear CLI
messages.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from drum_bench.charts.ascii_tab import parse_ascii_chart
from drum_bench.charts.compile import slice_chart
from drum_bench.charts.model import Chart

if TYPE_CHECKING:
    from drum_bench.models import KitProfile

#: Suffixes accepted by :func:`import_chart_file`, in documentation order.
SUPPORTED_IMPORT_SUFFIXES: tuple[str, ...] = (
    ".musicxml",
    ".xml",
    ".mxl",
    ".mid",
    ".midi",
    ".abc",
    ".txt",
    ".tab",
    ".gp3",
    ".gp4",
    ".gp5",
)

_MUSICXML_SUFFIXES = frozenset({".musicxml", ".xml", ".mxl"})
_MIDI_SUFFIXES = frozenset({".mid", ".midi"})
_ABC_SUFFIXES = frozenset({".abc"})
_ASCII_SUFFIXES = frozenset({".txt", ".tab"})
_GUITARPRO_SUFFIXES = frozenset({".gp3", ".gp4", ".gp5"})


@dataclass(frozen=True)
class ImportResult:
    """Parsed chart plus any non-fatal warnings and the detected format."""

    chart: Chart
    warnings: tuple[str, ...] = ()
    source_format: str = ""


def import_chart_file(
    path: Path | str,
    profile: KitProfile,
    *,
    name: str | None = None,
    book: str = "",
    page: int | None = None,
    description: str = "",
    tags: tuple[str, ...] = (),
    notes: str = "",
    part: str | None = None,
    start_bar: int | None = None,
    end_bar: int | None = None,
) -> ImportResult:
    """Import a chart file, detecting the format from its suffix.

    Args:
        path: Path to the chart file (``~`` is expanded).
        profile: Kit profile used to map MIDI notes to semantic pads.
        name: Optional chart name override (non-empty string wins).
        book: Optional source book title override.
        page: Optional source page number override.
        description: Optional description override.
        tags: Optional tag tuple override (non-empty wins).
        notes: Optional notes override.
        part: Optional MusicXML part selector (id, 1-based index or name
            substring).
        start_bar: Optional first bar to keep (1-based inclusive).
        end_bar: Optional last bar to keep (1-based inclusive; defaults to the
            chart's last bar when only *start_bar* is given).

    Raises:
        FileNotFoundError: if *path* does not exist.
        ValueError: for unsupported suffixes, parse failures or invalid bar
            ranges.  Messages include the file path.
    """

    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"chart file not found: {source}")
    if not source.is_file():
        raise ValueError(f"chart path is not a file: {source}")

    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_IMPORT_SUFFIXES:
        supported = ", ".join(SUPPORTED_IMPORT_SUFFIXES)
        raise ValueError(
            f"unsupported chart file suffix {suffix!r} for {source}; "
            f"supported suffixes: {supported}"
        )

    source_path = str(source)
    explicit_name = (name or "").strip()

    try:
        if suffix in _MUSICXML_SUFFIXES:
            from drum_bench.charts.musicxml import parse_musicxml_chart

            result = parse_musicxml_chart(
                source,
                profile,
                name=explicit_name,
                part=part,
                source_path=source_path,
            )
        elif suffix in _MIDI_SUFFIXES:
            from drum_bench.charts.midi_chart import parse_midi_chart

            result = parse_midi_chart(
                source,
                profile,
                name=explicit_name,
                default_name=source.stem,
                source_path=source_path,
            )
        elif suffix in _ABC_SUFFIXES:
            from drum_bench.charts.abc import parse_abc_chart

            text = source.read_text(encoding="utf-8")
            result = parse_abc_chart(
                text,
                profile,
                name=explicit_name,
                default_name=source.stem,
                source_path=source_path,
            )
        elif suffix in _ASCII_SUFFIXES:
            text = source.read_text(encoding="utf-8")
            chart = parse_ascii_chart(
                text,
                name=explicit_name or source.stem,
                source_path=source_path,
            )
            result = ImportResult(chart=chart, warnings=(), source_format="ascii")
        else:
            from drum_bench.charts.guitarpro import parse_guitarpro_chart

            result = parse_guitarpro_chart(
                source,
                profile,
                name=explicit_name,
                default_name=source.stem,
                source_path=source_path,
            )

        chart = result.chart
        changes: dict[str, object] = {"source_path": source_path}
        if explicit_name:
            changes["name"] = explicit_name
        if book:
            changes["book"] = book
        if page is not None:
            changes["page"] = page
        if description:
            changes["description"] = description
        if tags:
            changes["tags"] = tuple(tags)
        if notes:
            changes["notes"] = notes
        chart = replace(chart, **changes)

        if start_bar is not None or end_bar is not None:
            start = 1 if start_bar is None else start_bar
            chart = slice_chart(chart, start, end_bar)
    except ValueError as exc:
        if source_path in str(exc):
            raise
        raise ValueError(f"failed to import {source_path}: {exc}") from exc

    return ImportResult(
        chart=chart,
        warnings=tuple(result.warnings),
        source_format=result.source_format,
    )


__all__ = ["ImportResult", "SUPPORTED_IMPORT_SUFFIXES", "import_chart_file"]
