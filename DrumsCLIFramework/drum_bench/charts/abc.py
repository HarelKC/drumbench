"""ABC notation import and export for drum/percussion charts.

The importer supports a practical percussion subset of ABC:

* header fields ``X:``, ``T:``, ``M:`` (including ``C``/``C|``), ``L:``,
  ``Q:``, ``K:``, ``V:`` (voice headers are ignored; body lines are parsed
  sequentially and a warning is emitted when several voices are detected);
* ``%%MIDI drummap <pitch> <midi-note>`` directives (accidentals are stripped
  from the pitch token) plus a small default drum map documented below;
* comments starting with ``%`` and inline fields such as ``[M:3/4]`` (skipped
  with a warning);
* notes ``A-G``/``a-g`` with octave marks (``'``/``,``), rests ``z``/``x``,
  chords ``[...]``, length multipliers (``2``, ``/``, ``/2``, ``3/2`` ...),
  simple tuplets (``(2``, ``(3``, ...) and simple ``|: ... :|`` repeats;
* grace notes, ties, broken rhythms and unknown characters are ignored with
  warnings rather than aborting the import.

Default drum map when no ``%%MIDI drummap`` overrides a token::

    g  -> 42 (closed hi-hat)     g' -> 46 (open hi-hat)
    B  -> 44 (hi-hat pedal)      f  -> 51 (ride)
    A' -> 49 (crash 1)           F  -> 36 (kick)
    c  -> 38 (snare)             C  -> 37 (cross-stick)
    e  -> 48 (high tom)          d  -> 45 (mid tom)
    D  -> 43 (floor tom)

``emit_abc_chart`` writes a single voice on ``L:1/<4 * subdivisions>`` with a
``%%MIDI channel 10`` header and one explicit ``%%MIDI drummap`` line per MIDI
note used.  Export quantizes each event to the chart's subdivision grid and
uses unit-length note/rest tokens; sticking, accent, ghost, velocity and exact
note durations are not represented (use JSON or MusicXML for lossless export).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

from drum_bench.charts.compile import infer_subdivisions
from drum_bench.charts.importers import ImportResult
from drum_bench.charts.model import Chart, ChartEvent, beats_per_bar

if TYPE_CHECKING:
    from drum_bench.models import KitProfile

_DEFAULT_ABC_DRUMMAP: dict[str, int] = {
    "g": 42,
    "g'": 46,
    "B": 44,
    "f": 51,
    "A'": 49,
    "F": 36,
    "c": 38,
    "C": 37,
    "e": 48,
    "d": 45,
    "D": 43,
}

_TUPLET_FACTORS: dict[int, float] = {
    2: 3.0 / 2.0,
    3: 2.0 / 3.0,
    4: 3.0 / 4.0,
    5: 4.0 / 5.0,
    6: 2.0 / 6.0,
    7: 4.0 / 7.0,
    8: 3.0 / 8.0,
    9: 8.0 / 9.0,
}

_BARLINE_TOKENS: tuple[str, ...] = ("|]", "[|", "|:", ":|", "||", "::", "|")
_FIELD_RE = re.compile(r"^([A-Za-z]):\s*(.*)$")
_INLINE_FIELD_RE = re.compile(r"\[[A-Za-z]:[^\]]*\]")
_LENGTH_RE = re.compile(r"(\d*)(/*)(\d*)")
_TUPLET_RE = re.compile(r"\((\d+)(?::(\d+))?(?::(\d+))?")
_PITCH_LETTERS = frozenset("ABCDEFGabcdefg")

_PREFERRED_SYMBOLS: dict[int, str] = {
    42: "g",
    46: "g'",
    44: "B",
    51: "f",
    49: "A'",
    36: "F",
    38: "c",
    37: "C",
    48: "e",
    45: "d",
    43: "D",
}
_SYMBOL_POOL: tuple[str, ...] = (
    "g",
    "g'",
    "g''",
    "G",
    "G'",
    "B",
    "f",
    "f'",
    "f''",
    "F",
    "A'",
    "A''",
    "c",
    "c'",
    "c''",
    "C",
    "d",
    "d'",
    "D",
    "e",
    "e'",
    "E",
    "a",
    "a'",
    "A",
    "b",
    "b'",
    "B'",
)


def _normalize_pitch(raw: str) -> str:
    """Strip ABC accidentals from a pitch token while keeping letter/octave."""

    token = (raw or "").strip()
    token = token.lstrip("^_=")
    return token


def _match_barline(text: str, pos: int) -> tuple[str, int] | None:
    for token in _BARLINE_TOKENS:
        if text.startswith(token, pos):
            return token, len(token)
    return None


def _read_length(text: str, pos: int) -> tuple[float, int]:
    """Read an ABC duration multiplier following a note/rest/chord."""

    match = _LENGTH_RE.match(text, pos)
    if match is None:
        return 1.0, pos
    numerator_text, slashes, denominator_text = match.groups()
    if not numerator_text and not slashes and not denominator_text:
        return 1.0, pos
    numerator = int(numerator_text) if numerator_text else 1
    if slashes:
        if denominator_text:
            denominator = int(denominator_text) or 1
            multiplier = numerator / float(denominator)
        else:
            multiplier = numerator / float(2 ** len(slashes))
    else:
        multiplier = float(numerator)
    return multiplier, match.end()


def _parse_chord_pitches(inner: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    length = len(inner)
    while index < length:
        char = inner[index]
        if char.isspace() or char in "^_=-~":
            index += 1
            continue
        if char in _PITCH_LETTERS:
            end = index + 1
            while end < length and inner[end] in "',":
                end += 1
            tokens.append(inner[index:end])
            index = end
            while index < length and (inner[index].isdigit() or inner[index] == "/"):
                index += 1
            continue
        index += 1
    return tokens


def _parse_meter(value: str, lineno: int) -> tuple[int, int]:
    text = value.strip()
    if text in {"C", "c"}:
        return 4, 4
    if text in {"C|", "c|"}:
        return 2, 2
    match = re.fullmatch(r"(\d+)\s*/\s*(\d+)", text)
    if match is None:
        if text.lower() == "none":
            return 4, 4
        raise ValueError(f"line {lineno}: invalid ABC meter {value!r}")
    numerator, denominator = int(match.group(1)), int(match.group(2))
    if numerator < 1 or denominator < 1:
        raise ValueError(f"line {lineno}: invalid ABC meter {value!r}")
    return numerator, denominator


def _parse_unit_length(value: str, lineno: int) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value)
    if match is None:
        raise ValueError(f"line {lineno}: invalid ABC unit note length {value!r}")
    numerator, denominator = int(match.group(1)), int(match.group(2))
    if numerator < 1 or denominator < 1:
        raise ValueError(f"line {lineno}: invalid ABC unit note length {value!r}")
    return numerator, denominator


def _parse_tempo(value: str, lineno: int) -> float:
    text = re.sub(r'"[^"]*"', " ", value).strip()
    match = re.search(
        r"(\d+)\s*/\s*(\d+)\s*=\s*([0-9]+(?:\.[0-9]+)?)", text
    )
    if match is not None:
        unit_num = int(match.group(1))
        unit_den = int(match.group(2))
        bpm_value = float(match.group(3))
        if unit_num < 1 or unit_den < 1:
            raise ValueError(f"line {lineno}: invalid ABC tempo {value!r}")
        quarter_bpm = bpm_value * (4.0 * unit_num / unit_den)
    elif "=" in text:
        rhs = text.split("=", 1)[1].strip()
        number = re.search(r"([0-9]+(?:\.[0-9]+)?)", rhs)
        if number is None:
            raise ValueError(f"line {lineno}: invalid ABC tempo {value!r}")
        quarter_bpm = float(number.group(1))
    else:
        number = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
        if number is None:
            raise ValueError(f"line {lineno}: invalid ABC tempo {value!r}")
        quarter_bpm = float(number.group(1))
    if not math.isfinite(quarter_bpm) or quarter_bpm <= 0.0:
        raise ValueError(f"line {lineno}: ABC tempo must be positive, got {value!r}")
    return quarter_bpm


def parse_abc_chart(
    text: str,
    profile: KitProfile,
    *,
    name: str = "",
    default_name: str = "",
    source_path: str | None = None,
) -> ImportResult:
    """Parse ABC notation text into a validated drum chart."""

    if not isinstance(text, str):
        raise ValueError(f"ABC chart text must be a string, got {type(text).__name__}")

    warnings: list[str] = []
    drummap: dict[str, int] = {}
    title = ""
    time_sig = (4, 4)
    unit_num, unit_den = 1, 8
    tempo_bpm: float | None = None
    voices: set[str] = set()
    body_lines: list[str] = []
    pending_body = ""
    meter_change_ignored = False
    length_change_ignored = False

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("%%"):
            directive = stripped[2:].strip()
            parts = directive.split()
            if len(parts) >= 4 and parts[0].lower() == "midi" and parts[1].lower() == "drummap":
                raw_pitch = parts[2].strip('"')
                normalized = _normalize_pitch(raw_pitch)
                try:
                    midi_value = int(parts[3])
                except ValueError:
                    warnings.append(
                        f"line {lineno}: invalid drummap MIDI value {parts[3]!r} ignored"
                    )
                    continue
                if not 0 <= midi_value <= 127:
                    warnings.append(
                        f"line {lineno}: drummap MIDI note {midi_value} out of range "
                        "(0..127) ignored"
                    )
                    continue
                if normalized:
                    drummap[normalized] = midi_value
            continue

        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue

        field_match = _FIELD_RE.match(line)
        if field_match is not None:
            key = field_match.group(1)
            value = field_match.group(2).strip()
            upper_key = key.upper()
            if upper_key == "T":
                if not title and value:
                    title = value
            elif upper_key == "M":
                new_meter = _parse_meter(value, lineno)
                if body_lines and new_meter != time_sig:
                    meter_change_ignored = True
                else:
                    time_sig = new_meter
            elif upper_key == "L":
                new_unit = _parse_unit_length(value, lineno)
                if body_lines and new_unit != (unit_num, unit_den):
                    length_change_ignored = True
                else:
                    unit_num, unit_den = new_unit
            elif upper_key == "Q":
                parsed_tempo = _parse_tempo(value, lineno)
                if tempo_bpm is None:
                    tempo_bpm = parsed_tempo
            elif upper_key == "V":
                voice_id = value.split()[0] if value.split() else ""
                if body_lines and voice_id:
                    voices.add(voice_id)
                elif voice_id:
                    voices.add(voice_id)
            # X, K, R, S, N, O, W, w, C, P, Z, H, I, F, G, s ... are ignored.
            continue

        if line.endswith("\\"):
            pending_body += line[:-1]
            continue
        pending_body += line
        body_lines.append(pending_body)
        pending_body = ""
    if pending_body:
        body_lines.append(pending_body)

    if not body_lines:
        raise ValueError("ABC chart contains no music body")

    bar_beats = beats_per_bar(*time_sig)
    unit_beats = 4.0 * (unit_num / float(unit_den))

    bars_events: list[list[ChartEvent]] = []
    current_events: list[ChartEvent] = []
    cursor = 0.0
    bar_started = False
    repeat_start_index: int | None = None
    repeat_expansions = 0
    unclosed_repeat = False
    overfull_bars = 0
    inline_fields_ignored = 0
    grace_skipped = 0
    ties_ignored = 0
    broken_rhythms_ignored = 0
    unknown_chars = 0
    unresolved_pitches: Counter[str] = Counter()
    unmapped_notes: Counter[int] = Counter()
    tuplet_remaining = 0
    tuplet_factor = 1.0

    def finalize_bar() -> bool:
        nonlocal current_events, cursor, bar_started
        if not current_events and not bar_started:
            return False
        bars_events.append(current_events)
        current_events = []
        cursor = 0.0
        bar_started = False
        return True

    def ensure_bar_space() -> None:
        nonlocal current_events, cursor, bar_started, overfull_bars
        while cursor >= bar_beats - 1e-7:
            bars_events.append(current_events)
            current_events = []
            overfull_bars += 1
            cursor = max(0.0, cursor - bar_beats)
            bar_started = False

    def apply_tuplet(duration: float) -> float:
        nonlocal tuplet_remaining, tuplet_factor
        if tuplet_remaining > 0:
            duration *= tuplet_factor
            tuplet_remaining -= 1
            if tuplet_remaining <= 0:
                tuplet_remaining = 0
                tuplet_factor = 1.0
        return duration

    def record_pitch(raw_pitch: str, beat_offset: float, duration: float) -> None:
        normalized = _normalize_pitch(raw_pitch)
        if not normalized:
            return
        midi_value = drummap.get(normalized)
        if midi_value is None:
            midi_value = _DEFAULT_ABC_DRUMMAP.get(normalized)
        if midi_value is None:
            letter = normalized[:1]
            midi_value = drummap.get(letter)
            if midi_value is None:
                midi_value = _DEFAULT_ABC_DRUMMAP.get(letter)
        if midi_value is None:
            unresolved_pitches[normalized] += 1
            return
        spec = profile.lookup_note(int(midi_value))
        if spec.group == "unmapped":
            unmapped_notes[int(midi_value)] += 1
            return
        offset = float(beat_offset)
        if offset < 0.0:
            offset = 0.0
        if offset >= bar_beats - 1e-9:
            offset = max(0.0, bar_beats - 1e-6)
        offset = round(offset, 9)
        if offset >= bar_beats:
            offset = max(0.0, bar_beats - 1e-6)
        sticking = "F" if spec.group == "kick" or "pedal" in spec.pad.lower() else "R"
        try:
            current_events.append(
                ChartEvent(
                    bar=0,
                    beat_offset=offset,
                    target_group=spec.group,
                    target_pad=spec.pad,
                    sticking=sticking,
                    accent=False,
                    ghost=False,
                    midi_note=int(midi_value),
                    velocity=None,
                    duration_beats=max(0.0, float(duration)),
                )
            )
        except ValueError:
            pass

    def handle_barline(token: str) -> None:
        nonlocal current_events, cursor, bar_started, repeat_start_index, repeat_expansions, unclosed_repeat, overfull_bars
        if token == "|:":
            if current_events or bar_started:
                if cursor > bar_beats + 1e-6:
                    overfull_bars += 1
                finalize_bar()
            if repeat_start_index is not None:
                unclosed_repeat = True
            repeat_start_index = len(bars_events)
            return
        if token in {":|", "::"}:
            if current_events or bar_started:
                if cursor > bar_beats + 1e-6:
                    overfull_bars += 1
                finalize_bar()
            start = repeat_start_index if repeat_start_index is not None else 0
            if len(bars_events) > start:
                segment = [list(block) for block in bars_events[start:]]
                bars_events.extend(segment)
                repeat_expansions += 1
            repeat_start_index = None
            if token == "::":
                repeat_start_index = len(bars_events)
            return
        # Regular barline: |, ||, |], [|
        if current_events or bar_started:
            if cursor > bar_beats + 1e-6:
                overfull_bars += 1
            finalize_bar()

    for raw_body in body_lines:
        body = raw_body.strip()
        if not body:
            continue
        index = 0
        total = len(body)
        while index < total:
            char = body[index]
            if char.isspace() or char == "\\":
                index += 1
                continue
            if char == "%":
                break
            if char == "[":
                inline_match = _INLINE_FIELD_RE.match(body, index)
                if inline_match is not None:
                    inline_fields_ignored += 1
                    index = inline_match.end()
                    continue
            barline = _match_barline(body, index)
            if barline is not None:
                token, token_length = barline
                handle_barline(token)
                index += token_length
                continue
            if char == "(":
                tuplet_match = _TUPLET_RE.match(body, index)
                if tuplet_match is not None:
                    count = int(tuplet_match.group(1))
                    in_time_of = (
                        int(tuplet_match.group(2))
                        if tuplet_match.group(2) is not None
                        else None
                    )
                    if count > 0:
                        if in_time_of is not None and in_time_of > 0:
                            factor = in_time_of / float(count)
                        else:
                            factor = _TUPLET_FACTORS.get(count, 2.0 / count)
                        tuplet_remaining = count
                        tuplet_factor = factor
                    index = tuplet_match.end()
                    continue
                index += 1
                continue
            if char == "{":
                end = body.find("}", index + 1)
                grace_skipped += 1
                index = total if end == -1 else end + 1
                continue
            if char in {"!", "+"}:
                end = body.find(char, index + 1)
                index = total if end == -1 else end + 1
                continue
            if char in {">", "<"}:
                end = index
                while end < total and body[end] == char:
                    end += 1
                broken_rhythms_ignored += 1
                index = end
                continue
            if char == "-":
                ties_ignored += 1
                index += 1
                continue
            if char in {"z", "x", "Z"}:
                multiplier, next_index = _read_length(body, index + 1)
                duration = apply_tuplet(unit_beats * multiplier)
                ensure_bar_space()
                bar_started = True
                cursor += duration
                index = next_index
                continue
            if char == "[":
                close = body.find("]", index + 1)
                if close == -1:
                    raise ValueError("ABC chart has an unterminated chord bracket '['")
                inner = body[index + 1 : close]
                multiplier, next_index = _read_length(body, close + 1)
                duration = apply_tuplet(unit_beats * multiplier)
                chord_pitches = _parse_chord_pitches(inner)
                ensure_bar_space()
                bar_started = True
                onset = cursor
                for raw_pitch in chord_pitches:
                    record_pitch(raw_pitch, onset, duration)
                cursor += duration
                index = next_index
                continue
            if char in _PITCH_LETTERS:
                end = index + 1
                while end < total and body[end] in "',":
                    end += 1
                raw_pitch = body[index:end]
                multiplier, next_index = _read_length(body, end)
                duration = apply_tuplet(unit_beats * multiplier)
                ensure_bar_space()
                bar_started = True
                record_pitch(raw_pitch, cursor, duration)
                cursor += duration
                index = next_index
                continue
            if char in "^_=":
                end = index
                while end < total and body[end] in "^_=":
                    end += 1
                if end < total and body[end] in _PITCH_LETTERS:
                    pitch_start = end
                    end += 1
                    while end < total and body[end] in "',":
                        end += 1
                    raw_pitch = body[pitch_start:end]
                    multiplier, next_index = _read_length(body, end)
                    duration = apply_tuplet(unit_beats * multiplier)
                    ensure_bar_space()
                    bar_started = True
                    record_pitch(raw_pitch, cursor, duration)
                    cursor += duration
                    index = next_index
                else:
                    index = end
                continue
            if char.isdigit() or char == "/":
                end = index
                while end < total and (body[end].isdigit() or body[end] == "/"):
                    end += 1
                index = end
                continue
            unknown_chars += 1
            index += 1

    if current_events or bar_started:
        if cursor > bar_beats + 1e-6:
            overfull_bars += 1
        finalize_bar()
    if repeat_start_index is not None:
        unclosed_repeat = True
    if not bars_events:
        # A non-empty body made only of barlines still represents one bar.
        bars_events = [[]]

    events: list[ChartEvent] = []
    for bar_index, block in enumerate(bars_events):
        for event in block:
            events.append(replace(event, bar=bar_index))

    if len(voices) > 1:
        warnings.append(
            f"multiple voices ({', '.join(sorted(voices))}) merged sequentially"
        )
    if inline_fields_ignored:
        warnings.append(f"ignored {inline_fields_ignored} inline field(s)")
    if grace_skipped:
        warnings.append(f"skipped {grace_skipped} grace note(s)")
    if ties_ignored:
        warnings.append(f"ignored {ties_ignored} tie(s)")
    if broken_rhythms_ignored:
        warnings.append(
            f"ignored {broken_rhythms_ignored} broken-rhythm marker(s)"
        )
    if unknown_chars:
        warnings.append(f"ignored {unknown_chars} unrecognized character(s)")
    if unresolved_pitches:
        total_unresolved = sum(unresolved_pitches.values())
        breakdown = ", ".join(
            f"{pitch!r} x{count}"
            for pitch, count in sorted(unresolved_pitches.items())
        )
        warnings.append(
            f"skipped {total_unresolved} unmapped pitch token(s): {breakdown}"
        )
    if unmapped_notes:
        total_unmapped = sum(unmapped_notes.values())
        breakdown = ", ".join(
            f"{note} x{count}" for note, count in sorted(unmapped_notes.items())
        )
        warnings.append(
            f"skipped {total_unmapped} unmapped note(s): {breakdown}"
        )
    if meter_change_ignored:
        warnings.append(
            f"meter change after body ignored (keeping {time_sig[0]}/{time_sig[1]})"
        )
    if length_change_ignored:
        warnings.append("unit note length change after body ignored")
    if repeat_expansions:
        warnings.append(f"expanded {repeat_expansions} repeat(s)")
    if unclosed_repeat:
        warnings.append("unclosed repeat marker ignored")
    if overfull_bars:
        warnings.append(f"auto-split {overfull_bars} overfull bar(s)")

    offset_values = [float(event.beat_offset) for event in events]
    subdivisions = infer_subdivisions(offset_values, default=4)

    explicit_name = (name or "").strip()
    resolved_name = (
        explicit_name
        or title
        or ((default_name or "").strip())
        or "abc chart"
    )

    chart = Chart(
        name=resolved_name,
        description="",
        time_sig_num=int(time_sig[0]),
        time_sig_den=int(time_sig[1]),
        bars=max(1, len(bars_events)),
        subdivisions_per_beat=int(subdivisions),
        events=tuple(events),
        tempo_bpm=tempo_bpm,
        book="",
        page=None,
        source="abc",
        source_path=source_path,
        tags=(),
        notes="",
    )
    return ImportResult(
        chart=chart,
        warnings=tuple(warnings),
        source_format="abc",
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _format_number(value: float) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def _pitch_symbols_for_notes(midi_notes: list[int]) -> dict[int, str]:
    used: set[str] = set()
    mapping: dict[int, str] = {}
    for midi in sorted(set(midi_notes)):
        preferred = _PREFERRED_SYMBOLS.get(midi)
        if preferred is not None and preferred not in used:
            mapping[midi] = preferred
            used.add(preferred)
    remaining = [midi for midi in sorted(set(midi_notes)) if midi not in mapping]
    if remaining:
        pool: list[str] = list(_SYMBOL_POOL)
        for marks in range(0, 16):
            for letter in "CDEFGABcdefgab":
                pool.append(letter + ("'" * marks))
        for midi in remaining:
            for candidate in pool:
                if candidate not in used:
                    mapping[midi] = candidate
                    used.add(candidate)
                    break
    return mapping


def emit_abc_chart(chart: Chart) -> str:
    """Serialize *chart* to a single-voice ABC percussion chart.

    The unit note length is chosen as ``L:1/(4 * subdivisions_per_beat)`` so
    one grid slot equals one ABC length unit.  Simultaneous events become
    bracketed chords; every MIDI note used gets an explicit
    ``%%MIDI drummap`` directive.
    """

    chart.validate()
    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    subdivisions = max(1, int(chart.subdivisions_per_beat))
    slots_float = bar_beats * subdivisions
    slots = int(round(slots_float))
    if abs(slots_float - slots) > 1e-6 or slots < 1:
        raise ValueError(
            f"cannot emit ABC: {chart.time_sig_num}/{chart.time_sig_den} with "
            f"{subdivisions} subdivisions per beat does not produce an integer "
            f"number of grid slots ({slots_float:g})"
        )

    midi_notes = [int(event.midi_note) for event in chart.events]
    symbols = _pitch_symbols_for_notes(midi_notes)
    unit_denominator = 4 * subdivisions

    header: list[str] = [
        "X:1",
        f"T:{' '.join(chart.name.split())}",
        f"M:{int(chart.time_sig_num)}/{int(chart.time_sig_den)}",
        f"L:1/{unit_denominator}",
    ]
    if chart.tempo_bpm is not None:
        header.append(f"Q:1/4={_format_number(float(chart.tempo_bpm))}")
    header.append("%%MIDI channel 10")
    for midi in sorted(symbols):
        header.append(f"%%MIDI drummap {symbols[midi]} {midi}")

    bar_tokens: list[str] = []
    for bar in range(int(chart.bars)):
        slots_map: dict[int, list[str]] = {}
        for event in chart.events:
            if event.bar != bar:
                continue
            slot = int(round(float(event.beat_offset) * subdivisions))
            if slot < 0 or slot >= slots:
                raise ValueError(
                    f"cannot emit ABC: event beat_offset {event.beat_offset!r} "
                    f"maps to slot {slot}, outside 0..{slots - 1}"
                )
            symbol = symbols[int(event.midi_note)]
            slots_map.setdefault(slot, []).append(symbol)
        tokens: list[str] = []
        slot = 0
        while slot < slots:
            if slot not in slots_map:
                run = 1
                while slot + run < slots and (slot + run) not in slots_map:
                    run += 1
                tokens.append("z" if run == 1 else f"z{run}")
                slot += run
                continue
            symbols_at_slot = sorted(set(slots_map[slot]))
            if len(symbols_at_slot) == 1:
                tokens.append(symbols_at_slot[0])
            else:
                tokens.append("[" + "".join(symbols_at_slot) + "]")
            slot += 1
        bar_tokens.append(" ".join(tokens) if tokens else "z")

    body_lines: list[str] = []
    bars_per_line = 4
    for start in range(0, len(bar_tokens), bars_per_line):
        chunk = bar_tokens[start : start + bars_per_line]
        is_last = start + bars_per_line >= len(bar_tokens)
        suffix = " |]" if is_last else " |"
        body_lines.append(" | ".join(chunk) + suffix)

    return "\n".join(header + [""] + body_lines) + "\n"


__all__ = ["emit_abc_chart", "parse_abc_chart"]
