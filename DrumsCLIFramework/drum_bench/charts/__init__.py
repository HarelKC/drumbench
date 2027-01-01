"""Practice chart models, importers/exporters, ASCII tab I/O and compilation."""

from __future__ import annotations

from drum_bench.charts.abc import emit_abc_chart, parse_abc_chart
from drum_bench.charts.ascii_tab import emit_ascii_chart, parse_ascii_chart
from drum_bench.charts.compile import (
    compile_chart,
    infer_subdivisions,
    slice_chart,
    slice_pattern,
)
from drum_bench.charts.guitarpro import parse_guitarpro_chart
from drum_bench.charts.importers import (
    SUPPORTED_IMPORT_SUFFIXES,
    ImportResult,
    import_chart_file,
)
from drum_bench.charts.midi_chart import emit_midi_chart, parse_midi_chart
from drum_bench.charts.musicxml import (
    emit_musicxml,
    parse_musicxml_chart,
    parse_musicxml_text,
)
from drum_bench.charts.model import (
    Chart,
    ChartEvent,
    beats_per_bar,
    derive_event_velocity,
    slugify_chart_id,
)

__all__ = [
    "Chart",
    "ChartEvent",
    "ImportResult",
    "SUPPORTED_IMPORT_SUFFIXES",
    "beats_per_bar",
    "compile_chart",
    "derive_event_velocity",
    "emit_abc_chart",
    "emit_ascii_chart",
    "emit_midi_chart",
    "emit_musicxml",
    "import_chart_file",
    "infer_subdivisions",
    "parse_abc_chart",
    "parse_ascii_chart",
    "parse_guitarpro_chart",
    "parse_midi_chart",
    "parse_musicxml_chart",
    "parse_musicxml_text",
    "slice_chart",
    "slice_pattern",
    "slugify_chart_id",
]
