"""MusicXML / compressed MXL import and export for drum charts.

The importer reads ``score-partwise`` files (``score-timewise`` is rejected
with a clear error), selects the drum/percussion part, maps unpitched notes
through each part's ``<midi-instrument>`` definitions (or an
instrument-name/display-position fallback) and the active
:class:`~drum_bench.models.KitProfile`, and expands simple
forward/backward repeats once.  Grace notes are skipped with a warning,
unsupported/complex constructs are counted in the returned warnings rather
than aborting the import, and unpitched notes outside the profile are skipped
with a summary warning.

``emit_musicxml`` produces a compact ``score-partwise`` document that
round-trips through the importer: each unique target becomes one
``<score-instrument>`` with ``<midi-channel>10</midi-channel>`` and
``<midi-unpitched>`` set to ``midi_note + 1``, and each bar emits one voice
per instrument so simultaneous hits remain aligned.
"""

from __future__ import annotations

import io
import math
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from drum_bench.charts.compile import infer_subdivisions
from drum_bench.charts.importers import ImportResult
from drum_bench.charts.model import Chart, ChartEvent, beats_per_bar

if TYPE_CHECKING:
    from drum_bench.models import KitProfile

_XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8"?>'
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06")
_CYMBAL_GROUPS = ("crash",)
_ACCENT_TAGS = frozenset({"accent", "strong-accent", "marcato"})

#: Common MuseScore-style unpitched display positions as a last resort.
_DISPLAY_NOTE_HINTS: dict[tuple[str, int], int] = {
    ("F", 4): 36,
    ("C", 5): 38,
    ("G", 5): 42,
    ("F", 5): 51,
    ("A", 5): 49,
    ("D", 5): 48,
    ("E", 5): 45,
    ("B", 4): 43,
}

_PITCH_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

#: Standard note type names keyed by duration in quarter-note beats.
_NOTE_TYPES: tuple[tuple[float, str], ...] = (
    (4.0, "whole"),
    (2.0, "half"),
    (1.0, "quarter"),
    (0.5, "eighth"),
    (0.25, "16th"),
    (0.125, "32nd"),
    (0.0625, "64th"),
)


def _local(tag: Any) -> str:
    """Return the namespace-stripped XML tag name."""

    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in list(elem):
        if _local(child.tag) == name:
            return child
    return None


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    child = _child(elem, name)
    if child is None or child.text is None:
        return default
    return child.text.strip()


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            value = float(text)
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        return int(value)


def _parse_beats_text(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    if "+" in text:
        parts = [part.strip() for part in text.split("+")]
        if all(part.isdigit() for part in parts):
            total = sum(int(part) for part in parts)
            return total if total >= 1 else None
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 1 else None


def _midi_note_from_name(name: str, notehead: str = "") -> int | None:
    """Best-effort GM drum-note guess from an instrument/part name."""

    del notehead  # Notehead shapes do not disambiguate GM numbers reliably.
    lowered = (name or "").strip().lower()
    if not lowered:
        return None
    # Check more specific keywords first (rim/side stick before snare,
    # open/pedal hi-hat before generic hi-hat, etc.).
    if any(
        keyword in lowered
        for keyword in ("cross stick", "cross-stick", "xstick", "x-stick", "side stick", "sidestick", "rim")
    ):
        return 37
    if any(keyword in lowered for keyword in ("snare", "snr")):
        return 38
    if "pedal" in lowered and ("hat" in lowered or "hh" in lowered):
        return 44
    if any(keyword in lowered for keyword in ("open hat", "open hi-hat", "open hihat", "open_hh", "oh ")):
        return 46
    if any(keyword in lowered for keyword in ("closed hat", "closed hi-hat", "closed hihat", "hi-hat", "hihat", "hi hat", "hh", "hat")):
        return 42
    if any(keyword in lowered for keyword in ("ride", "rd")):
        return 51
    if any(keyword in lowered for keyword in ("crash", "cr ")):
        return 49
    if any(keyword in lowered for keyword in ("kick", "bass drum", "bassdrum", "bd")):
        return 36
    if any(keyword in lowered for keyword in ("floor tom", "floor", "low tom", "tom 3", "tom3")):
        return 43
    if any(keyword in lowered for keyword in ("mid tom", "middle tom", "mid tom", "tom 2", "tom2")):
        return 45
    if any(keyword in lowered for keyword in ("high tom", "hi tom", "high tom", "tom 1", "tom1")):
        return 48
    if "tom" in lowered:
        return 45
    if "clap" in lowered:
        return 39
    return None


def _midi_note_from_display(step: str, octave_text: str) -> int | None:
    octave = _parse_int(octave_text)
    if octave is None:
        return None
    return _DISPLAY_NOTE_HINTS.get((step.strip().upper(), octave))


def _midi_from_pitch(pitch_elem: ET.Element) -> int | None:
    step = _child_text(pitch_elem, "step").upper()
    if step not in _PITCH_STEPS:
        return None
    octave = _parse_int(_child_text(pitch_elem, "octave"))
    if octave is None:
        return None
    alter_text = _child_text(pitch_elem, "alter")
    alter = _parse_int(alter_text) if alter_text else 0
    if alter is None:
        alter = 0
    return 12 * (octave + 1) + _PITCH_STEPS[step] + alter


def _sticking_from_lyrics(lyrics: list[str]) -> str:
    for raw in lyrics:
        cleaned = raw.strip().upper()
        if not cleaned:
            continue
        core = cleaned.strip("()[]{}.")
        if core in {"R", "L", "F"}:
            return core
        if len(cleaned) <= 3 and cleaned[0] in {"R", "L"}:
            if all(char in "RL." for char in cleaned):
                return cleaned[0]
    return ""


def _extract_mxl(data: bytes) -> bytes:
    """Return the root MusicXML document bytes from an MXL archive."""

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            lowered = {name.lower(): name for name in names}
            target: str | None = None
            container_name = lowered.get("meta-inf/container.xml")
            if container_name is not None:
                try:
                    container_root = ET.fromstring(archive.read(container_name))
                    for elem in container_root.iter():
                        if _local(elem.tag) != "rootfile":
                            continue
                        full_path = (elem.attrib.get("full-path") or "").strip()
                        if full_path and full_path in names:
                            target = full_path
                            break
                        if full_path:
                            matched = lowered.get(full_path.lower())
                            if matched is not None:
                                target = matched
                                break
                except ET.ParseError:
                    target = None
            if target is None:
                for name in names:
                    low = name.lower()
                    if low.startswith("meta-inf/"):
                        continue
                    if low.endswith(".musicxml") or low.endswith(".xml"):
                        target = name
                        break
            if target is None:
                raise ValueError("MXL archive contains no MusicXML document")
            try:
                return archive.read(target)
            except KeyError as exc:
                raise ValueError(
                    f"MXL container references missing file {target!r}"
                ) from exc
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid MXL archive: {exc}") from exc


def _load_xml_root(
    data_or_path: bytes | str | Path,
) -> tuple[ET.Element, str | None]:
    """Load an XML root and return ``(root, path_string_if_any)``."""

    source_path: str | None = None
    if isinstance(data_or_path, (bytes, bytearray)):
        raw = bytes(data_or_path)
        if raw.startswith(_ZIP_MAGIC):
            raw = _extract_mxl(raw)
    elif isinstance(data_or_path, Path):
        path = data_or_path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"MusicXML file not found: {path}")
        source_path = str(path)
        raw = path.read_bytes()
        if path.suffix.lower() == ".mxl" or raw.startswith(_ZIP_MAGIC):
            raw = _extract_mxl(raw)
    elif isinstance(data_or_path, str):
        stripped = data_or_path.lstrip("\ufeff \t\r\n")
        if stripped.startswith("<"):
            raw = data_or_path.lstrip("\ufeff").encode("utf-8")
        else:
            # Guard against an XML-with-BOM string or accidental bytes text.
            path = Path(data_or_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"MusicXML file not found: {path}")
            source_path = str(path)
            raw = path.read_bytes()
            if path.suffix.lower() == ".mxl" or raw.startswith(_ZIP_MAGIC):
                raw = _extract_mxl(raw)
    else:
        raise ValueError(
            f"MusicXML input must be XML text, bytes or a path, got "
            f"{type(data_or_path).__name__}"
        )

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"invalid MusicXML: {exc}") from exc
    root_tag = _local(root.tag)
    if root_tag == "score-timewise":
        raise ValueError(
            "score-timewise MusicXML is not supported; convert it to "
            "score-partwise first"
        )
    if root_tag != "score-partwise":
        raise ValueError(f"unsupported MusicXML root element {root_tag!r}")
    return root, source_path


@dataclass
class _InstrumentInfo:
    name: str
    midi_note: int | None


@dataclass
class _PartInfo:
    id: str
    name: str
    instruments: dict[str, _InstrumentInfo]
    channels: set[int]


@dataclass
class _ParsedMeasure:
    events: list[ChartEvent]
    repeat_start: bool = False
    repeat_end: int | None = None
    measure_repeat: str | None = None


def _instrument_names(info: _PartInfo) -> str:
    names = [inst.name for inst in info.instruments.values() if inst.name]
    names.append(info.name)
    return " ".join(names).lower()


def _count_unpitched(part_elem: ET.Element | None) -> int:
    if part_elem is None:
        return 0
    count = 0
    for elem in part_elem.iter():
        if _local(elem.tag) == "note" and _child(elem, "unpitched") is not None:
            count += 1
    return count


def _parse_part_list(
    root: ET.Element,
) -> tuple[dict[str, _PartInfo], list[str], list[str], list[str]]:
    """Parse ``<part-list>`` and return infos, order, warnings, names."""

    infos: dict[str, _PartInfo] = {}
    order: list[str] = []
    warnings: list[str] = []
    part_names: list[str] = []

    part_list = _child(root, "part-list")
    if part_list is None:
        return infos, order, warnings, part_names

    for score_part in list(part_list):
        if _local(score_part.tag) != "score-part":
            continue
        part_id = (score_part.attrib.get("id") or "").strip()
        if not part_id:
            continue
        part_name = _child_text(score_part, "part-name")
        part_names.append(part_name)
        instruments: dict[str, _InstrumentInfo] = {}
        channels: set[int] = set()
        for score_inst in list(score_part):
            if _local(score_inst.tag) != "score-instrument":
                continue
            inst_id = (score_inst.attrib.get("id") or "").strip()
            if not inst_id:
                continue
            inst_name = _child_text(score_inst, "instrument-name")
            instruments[inst_id] = _InstrumentInfo(inst_name, None)
        for midi_inst in list(score_part):
            if _local(midi_inst.tag) != "midi-instrument":
                continue
            inst_id = (midi_inst.attrib.get("id") or "").strip()
            channel_text = _child_text(midi_inst, "midi-channel")
            channel = _parse_int(channel_text) if channel_text else None
            if channel is not None:
                channels.add(channel)
            midi_note: int | None = None
            unpitched_text = _child_text(midi_inst, "midi-unpitched")
            if unpitched_text:
                value = _parse_int(unpitched_text)
                if value is None or not 1 <= value <= 128:
                    warnings.append(
                        f"ignored invalid midi-unpitched value "
                        f"{unpitched_text!r} for part {part_id!r} instrument "
                        f"{inst_id!r} (expected 1..128)"
                    )
                else:
                    midi_note = value - 1
            existing = instruments.get(inst_id)
            if existing is None:
                instruments[inst_id] = _InstrumentInfo("", midi_note)
            else:
                instruments[inst_id] = _InstrumentInfo(existing.name, midi_note)
        infos[part_id] = _PartInfo(
            id=part_id,
            name=part_name,
            instruments=instruments,
            channels=channels,
        )
        order.append(part_id)

    return infos, order, warnings, part_names


def _select_part(
    part_infos: dict[str, _PartInfo],
    part_order: list[str],
    part_elems: dict[str, list[ET.Element]],
    part: str | None,
    unpitched_counts: dict[str, int],
) -> tuple[str, _PartInfo]:
    available = ", ".join(
        f"{pid} ({part_infos[pid].name or pid})" for pid in part_order
    ) or "<none>"

    if part is not None and str(part).strip():
        requested = str(part).strip()
        chosen: str | None = None
        # 1. Exact id (case-insensitive).
        for pid in part_order:
            if pid.lower() == requested.lower():
                chosen = pid
                break
        # 2. 1-based numeric index.
        if chosen is None and requested.isdigit():
            index = int(requested)
            if 1 <= index <= len(part_order):
                chosen = part_order[index - 1]
        # 3. Substring of part id or part name (case-insensitive).
        if chosen is None:
            needle = requested.lower()
            for pid in part_order:
                info = part_infos[pid]
                if needle in pid.lower() or needle in info.name.lower():
                    chosen = pid
                    break
        if chosen is None:
            raise ValueError(
                f"part {requested!r} not found in MusicXML; available parts: "
                f"{available}"
            )
        if unpitched_counts.get(chosen, 0) == 0:
            info = part_infos[chosen]
            raise ValueError(
                f"no unpitched percussion/drum part found in part {chosen!r} "
                f"({info.name or 'unnamed'})"
            )
        return chosen, part_infos[chosen]

    candidates = [pid for pid in part_order if unpitched_counts.get(pid, 0) > 0]
    if not candidates:
        raise ValueError(
            f"no unpitched percussion/drum part found in MusicXML; "
            f"available parts: {available}"
        )

    def score(pid: str) -> tuple[int, int, int]:
        info = part_infos[pid]
        names = _instrument_names(info)
        looks_like_drums = any(
            keyword in names for keyword in ("drum", "perc", "kit")
        )
        channel_10 = 10 in info.channels
        return (1 if channel_10 else 0, 1 if looks_like_drums else 0, unpitched_counts[pid])

    best = candidates[0]
    best_score = score(best)
    for pid in candidates[1:]:
        current = score(pid)
        if current > best_score:
            best = pid
            best_score = current
    return best, part_infos[best]


def _parse_musicxml_root(
    root: ET.Element,
    profile: KitProfile,
    *,
    name: str,
    part: str | None,
    source_path: str | None,
) -> ImportResult:
    part_infos, part_order, initial_warnings, part_list_names = _parse_part_list(root)

    part_elems: dict[str, list[ET.Element]] = {}
    for elem in list(root):
        if _local(elem.tag) != "part":
            continue
        part_id = (elem.attrib.get("id") or "").strip()
        if not part_id:
            continue
        part_elems.setdefault(part_id, []).append(elem)
        if part_id not in part_infos:
            part_infos[part_id] = _PartInfo(
                id=part_id,
                name="",
                instruments={},
                channels=set(),
            )
            part_order.append(part_id)

    flattened_elems: dict[str, ET.Element] = {}
    for pid in part_order:
        elems = part_elems.get(pid, [])
        if elems:
            flattened_elems[pid] = elems[0]

    unpitched_counts = {
        pid: sum(_count_unpitched(elem) for elem in part_elems.get(pid, []))
        for pid in part_order
    }
    selected_id, selected_info = _select_part(
        part_infos, part_order, part_elems, part, unpitched_counts
    )
    selected_part = flattened_elems.get(selected_id)
    if selected_part is None:
        raise ValueError(f"MusicXML has no measure data for part {selected_id!r}")
    measure_elements = [child for child in list(selected_part) if _local(child.tag) == "measure"]
    if not measure_elements:
        raise ValueError(f"MusicXML part {selected_id!r} contains no measures")

    warnings: list[str] = list(initial_warnings)
    unmapped: Counter[int] = Counter()
    unresolved_unpitched = 0
    unresolved_chords = 0
    fallback_used = 0
    grace_skipped = 0
    out_of_bar = 0
    negative_onsets = 0
    invalid_tempo = 0
    time_sig_changes: list[int] = []
    duration_mismatches: list[str] = []
    invalid_duration_notes = 0

    divisions = 1
    time_sig: tuple[int, int] | None = None
    bar_beats = 4.0
    tempo_bpm: float | None = None

    parsed_measures: list[_ParsedMeasure] = []

    for measure_index, measure_elem in enumerate(measure_elements):
        measure_no = measure_index + 1
        raw_events: list[ChartEvent] = []
        cursor = 0.0
        max_pos = 0.0
        last_note_onset: float | None = None
        repeat_start = False
        repeat_end: int | None = None
        measure_repeat: str | None = None

        for child in list(measure_elem):
            tag = _local(child.tag)
            if tag == "attributes":
                divisions_elem = _child(child, "divisions")
                if divisions_elem is not None and divisions_elem.text:
                    parsed_divisions = _parse_int(divisions_elem.text)
                    if parsed_divisions is not None and parsed_divisions > 0:
                        divisions = parsed_divisions
                time_elem = _child(child, "time")
                if time_elem is not None:
                    beats_text = _child_text(time_elem, "beats")
                    beat_type_text = _child_text(time_elem, "beat-type")
                    beats = _parse_beats_text(beats_text)
                    beat_type = _parse_int(beat_type_text)
                    if beats is not None and beat_type is not None and beat_type >= 1:
                        candidate = (beats, beat_type)
                        if time_sig is None:
                            time_sig = candidate
                            bar_beats = beats_per_bar(*candidate)
                        elif candidate != time_sig:
                            time_sig_changes.append(measure_no)
                    elif beats_text or beat_type_text:
                        duration_mismatches.append(
                            f"measure {measure_no} has invalid time signature "
                            f"{beats_text!r}/{beat_type_text!r} (ignored)"
                        )
            elif tag == "sound":
                tempo_text = child.attrib.get("tempo")
                if tempo_bpm is None and tempo_text is not None:
                    try:
                        candidate_tempo = float(tempo_text.strip())
                    except ValueError:
                        invalid_tempo += 1
                    else:
                        if math.isfinite(candidate_tempo) and candidate_tempo > 0:
                            tempo_bpm = candidate_tempo
                        else:
                            invalid_tempo += 1
            elif tag == "direction":
                if tempo_bpm is None:
                    for sub in child.iter():
                        if _local(sub.tag) != "sound":
                            continue
                        tempo_text = sub.attrib.get("tempo")
                        if tempo_text is None:
                            continue
                        try:
                            candidate_tempo = float(tempo_text.strip())
                        except ValueError:
                            invalid_tempo += 1
                        else:
                            if math.isfinite(candidate_tempo) and candidate_tempo > 0:
                                tempo_bpm = candidate_tempo
                            else:
                                invalid_tempo += 1
                        if tempo_bpm is not None:
                            break
            elif tag == "backup":
                duration_elem = _child(child, "duration")
                duration_div = _parse_int(duration_elem.text) if duration_elem is not None else None
                if duration_div is None:
                    duration_div = 0
                cursor -= float(duration_div)
            elif tag == "forward":
                duration_elem = _child(child, "duration")
                duration_div = _parse_int(duration_elem.text) if duration_elem is not None else None
                if duration_div is None:
                    duration_div = 0
                cursor += float(duration_div)
                if cursor > max_pos:
                    max_pos = cursor
            elif tag == "barline":
                for rep in list(child):
                    if _local(rep.tag) != "repeat":
                        continue
                    direction = (rep.attrib.get("direction") or "").strip().lower()
                    if direction == "forward":
                        repeat_start = True
                    elif direction == "backward":
                        times_text = (rep.attrib.get("times") or "").strip()
                        times = _parse_int(times_text) if times_text else 2
                        if times is None or times < 1:
                            times = 2
                        if repeat_end is None or times > repeat_end:
                            repeat_end = times
            elif tag == "measure-repeat":
                repeat_type = (child.attrib.get("type") or "").strip().lower()
                if repeat_type != "stop":
                    measure_repeat = (child.text or "").strip() or "1"
            elif tag == "note":
                is_chord = _child(child, "chord") is not None
                is_grace = _child(child, "grace") is not None
                if is_grace:
                    grace_skipped += 1
                    continue

                duration_elem = _child(child, "duration")
                duration_div = (
                    _parse_int(duration_elem.text)
                    if duration_elem is not None and duration_elem.text
                    else None
                )
                rest_elem = _child(child, "rest")
                if rest_elem is not None:
                    if duration_div is None:
                        if (rest_elem.attrib.get("measure") or "").strip().lower() in {
                            "yes",
                            "true",
                            "1",
                        }:
                            bar_div = max(0.0, bar_beats * divisions)
                            remaining = bar_div - cursor
                            duration_div = int(round(max(0.0, remaining)))
                        else:
                            duration_div = 0
                    if not is_chord:
                        cursor += float(duration_div)
                        if cursor > max_pos:
                            max_pos = cursor
                    continue

                if duration_div is None:
                    invalid_duration_notes += 1
                    duration_div = 0

                if is_chord:
                    if last_note_onset is None:
                        unresolved_chords += 1
                        onset_div = cursor
                    else:
                        onset_div = last_note_onset
                else:
                    onset_div = cursor
                    last_note_onset = cursor
                    cursor += float(duration_div)
                    if cursor > max_pos:
                        max_pos = cursor

                instrument_id = ""
                instrument_elem = _child(child, "instrument")
                if instrument_elem is not None:
                    instrument_id = (instrument_elem.attrib.get("id") or "").strip()
                instrument_info = (
                    selected_info.instruments.get(instrument_id)
                    if instrument_id
                    else None
                )
                instrument_name = instrument_info.name if instrument_info else ""
                if not instrument_name:
                    names = [
                        inst.name
                        for inst in selected_info.instruments.values()
                        if inst.name
                    ]
                    if len(names) == 1:
                        instrument_name = names[0]

                midi_note: int | None = None
                used_fallback = False
                if instrument_info is not None and instrument_info.midi_note is not None:
                    midi_note = instrument_info.midi_note
                else:
                    unpitched_elem = _child(child, "unpitched")
                    pitch_elem = _child(child, "pitch")
                    notehead_elem = _child(child, "notehead")
                    notehead_text = (
                        (notehead_elem.text or "").strip().lower()
                        if notehead_elem is not None
                        else ""
                    )
                    if unpitched_elem is not None:
                        midi_note = _midi_note_from_name(
                            instrument_name or selected_info.name, notehead_text
                        )
                        if midi_note is None:
                            midi_note = _midi_note_from_display(
                                _child_text(unpitched_elem, "display-step"),
                                _child_text(unpitched_elem, "display-octave"),
                            )
                        if midi_note is not None:
                            used_fallback = True
                    elif pitch_elem is not None:
                        midi_note = _midi_from_pitch(pitch_elem)
                    else:
                        midi_note = None

                if midi_note is None:
                    unresolved_unpitched += 1
                    continue
                if not 0 <= midi_note <= 127:
                    unresolved_unpitched += 1
                    continue
                spec = profile.lookup_note(int(midi_note))
                if spec.group == "unmapped":
                    unmapped[int(midi_note)] += 1
                    continue
                if used_fallback:
                    fallback_used += 1

                beat_offset = round(onset_div / float(divisions), 9)
                if onset_div < 0.0 or beat_offset < 0.0:
                    negative_onsets += 1
                    beat_offset = 0.0
                if beat_offset >= bar_beats - 1e-6:
                    out_of_bar += 1
                    continue

                lyrics: list[str] = []
                for lyric in list(child):
                    if _local(lyric.tag) != "lyric":
                        continue
                    lyric_text = _child_text(lyric, "text")
                    if lyric_text:
                        lyrics.append(lyric_text)
                sticking = _sticking_from_lyrics(lyrics)
                if not sticking:
                    sticking = (
                        "F"
                        if spec.group == "kick" or "pedal" in spec.pad.lower()
                        else "R"
                    )

                accent = False
                notations = _child(child, "notations")
                if notations is not None:
                    for elem in notations.iter():
                        if _local(elem.tag) != "articulations":
                            continue
                        for articulation in list(elem):
                            if _local(articulation.tag) in _ACCENT_TAGS:
                                accent = True

                ghost = False
                notehead_elem = _child(child, "notehead")
                if notehead_elem is not None:
                    parentheses = (
                        (notehead_elem.attrib.get("parentheses") or "")
                        .strip()
                        .lower()
                    )
                    if parentheses in {"yes", "true", "1"}:
                        ghost = True

                duration_beats = max(0.0, float(duration_div) / float(divisions))
                try:
                    raw_events.append(
                        ChartEvent(
                            bar=0,
                            beat_offset=float(beat_offset),
                            target_group=spec.group,
                            target_pad=spec.pad,
                            sticking=sticking,
                            accent=accent,
                            ghost=ghost,
                            midi_note=int(midi_note),
                            velocity=None,
                            duration_beats=round(duration_beats, 9),
                        )
                    )
                except ValueError:
                    unresolved_unpitched += 1

        expected_beats = bar_beats
        actual_beats = max_pos / float(divisions)
        if abs(actual_beats - expected_beats) > 1e-3:
            duration_mismatches.append(
                f"measure {measure_no} lasts {actual_beats:g} beat(s), expected "
                f"{expected_beats:g}"
            )

        parsed_measures.append(
            _ParsedMeasure(
                events=raw_events,
                repeat_start=repeat_start,
                repeat_end=repeat_end,
                measure_repeat=measure_repeat,
            )
        )

    # Approximate <measure-repeat> by copying the previous measure.
    measure_repeat_notes: list[int] = []
    for index, parsed in enumerate(parsed_measures):
        if parsed.measure_repeat is None:
            continue
        if index == 0:
            warnings.append(
                "measure-repeat at measure 1 ignored (no previous measure)"
            )
            parsed.measure_repeat = None
            continue
        parsed.events = list(parsed_measures[index - 1].events)
        measure_repeat_notes.append(index + 1)
        parsed.measure_repeat = None

    # Expand simple (non-nested) repeats.
    expanded: list[list[ChartEvent]] = []
    repeat_expansions: list[tuple[int, int]] = []
    nested_repeat_measures: list[int] = []
    open_start: int | None = None
    for index, parsed in enumerate(parsed_measures):
        measure_no = index + 1
        if parsed.repeat_start:
            if open_start is not None:
                nested_repeat_measures.append(measure_no)
            open_start = len(expanded)
        expanded.append(list(parsed.events))
        if parsed.repeat_end is not None:
            times = max(1, int(parsed.repeat_end))
            start = open_start if open_start is not None else 0
            segment = expanded[start:]
            extra = times - 1
            if extra > 0 and segment:
                for _ in range(extra):
                    expanded.extend([list(block) for block in segment])
                repeat_expansions.append((measure_no, times))
            open_start = None
        parsed.repeat_end = None

    events: list[ChartEvent] = []
    for bar_index, block in enumerate(expanded):
        for event in block:
            events.append(replace(event, bar=bar_index))
    events.sort(
        key=lambda event: (
            event.bar,
            float(event.beat_offset),
            event.midi_note,
            event.target_group,
            event.target_pad,
        )
    )
    bars = max(1, len(expanded))

    # Resolve default time signature after parsing (first seen wins).
    if time_sig is None:
        time_sig = (4, 4)
    time_sig_num, time_sig_den = time_sig

    # Warnings summary.
    if unmapped:
        total = sum(unmapped.values())
        breakdown = ", ".join(
            f"{note} x{count}" for note, count in sorted(unmapped.items())
        )
        warnings.append(f"skipped {total} unmapped note(s): {breakdown}")
    if unresolved_unpitched:
        warnings.append(
            f"skipped {unresolved_unpitched} unpitched note(s) without a "
            "usable instrument mapping"
        )
    if unresolved_chords:
        warnings.append(
            f"skipped chord onset(s) without a preceding note x{unresolved_chords}"
        )
    if fallback_used:
        warnings.append(
            f"used instrument-name/position fallback for {fallback_used} "
            "note(s) without midi-unpitched"
        )
    if grace_skipped:
        warnings.append(f"skipped {grace_skipped} grace note(s)")
    if invalid_duration_notes:
        warnings.append(
            f"treated {invalid_duration_notes} note(s) without duration as zero-length"
        )
    if out_of_bar:
        warnings.append(
            f"skipped {out_of_bar} note(s) starting at or beyond the end of a bar"
        )
    if negative_onsets:
        warnings.append(
            f"clamped {negative_onsets} negative note onset(s) to beat 0"
        )
    if invalid_tempo:
        warnings.append(f"ignored {invalid_tempo} invalid tempo value(s)")
    if time_sig_changes:
        nums = ", ".join(str(no) for no in time_sig_changes[:8])
        suffix_text = (
            f" (and {len(time_sig_changes) - 8} more)"
            if len(time_sig_changes) > 8
            else ""
        )
        warnings.append(
            f"time signature change at measure {nums}{suffix_text} ignored "
            f"(keeping {time_sig_num}/{time_sig_den})"
        )
    if duration_mismatches:
        warnings.extend(duration_mismatches[:8])
        if len(duration_mismatches) > 8:
            warnings.append(
                f"and {len(duration_mismatches) - 8} more measure duration warnings"
            )
    if measure_repeat_notes:
        nums = ", ".join(str(no) for no in measure_repeat_notes[:8])
        warnings.append(
            f"measure-repeat at measure {nums} approximated by copying the "
            "previous measure"
        )
    if repeat_expansions:
        detail = ", ".join(
            f"measure {no} x{times}" for no, times in repeat_expansions[:8]
        )
        warnings.append(f"expanded repeat ending at {detail}")
    if nested_repeat_measures:
        nums = ", ".join(str(no) for no in nested_repeat_measures[:8])
        warnings.append(
            f"nested repeats flattened at measure {nums} (not fully supported)"
        )

    offsets = [float(event.beat_offset) for event in events]
    subdivisions = infer_subdivisions(offsets, default=4)

    explicit_name = (name or "").strip()
    work_title = ""
    work_elem = _child(root, "work")
    if work_elem is not None:
        work_title = _child_text(work_elem, "work-title")
    movement_title = _child_text(root, "movement-title")
    first_part_name = next((pname for pname in part_list_names if pname), "")
    fallback_name = ""
    if source_path:
        fallback_name = Path(source_path).stem

    resolved_name = (
        explicit_name
        or work_title
        or movement_title
        or selected_info.name
        or first_part_name
        or fallback_name
        or "musicxml chart"
    )

    chart = Chart(
        name=resolved_name,
        description="",
        time_sig_num=int(time_sig_num),
        time_sig_den=int(time_sig_den),
        bars=bars,
        subdivisions_per_beat=int(subdivisions),
        events=tuple(events),
        tempo_bpm=tempo_bpm,
        book="",
        page=None,
        source="musicxml",
        source_path=source_path,
        tags=(),
        notes="",
    )
    return ImportResult(
        chart=chart,
        warnings=tuple(warnings),
        source_format="musicxml",
    )


def parse_musicxml_chart(
    data_or_path: bytes | str | Path,
    profile: KitProfile,
    *,
    name: str = "",
    part: str | None = None,
    source_path: str | None = None,
) -> ImportResult:
    """Parse MusicXML text/bytes, an ``.xml``/``.musicxml`` path or an MXL.

    ``source_path`` is used for naming fallback and for the resulting chart's
    ``source_path``.  When *data_or_path* is a path and ``source_path`` is
    omitted, the path string is used instead.
    """

    root, detected_path = _load_xml_root(data_or_path)
    effective_source = source_path if source_path is not None else detected_path
    return _parse_musicxml_root(
        root,
        profile,
        name=name,
        part=part,
        source_path=effective_source,
    )


def parse_musicxml_text(
    text: str,
    profile: KitProfile,
    *,
    name: str = "",
    part: str | None = None,
    source_path: str | None = None,
) -> ImportResult:
    """Parse a MusicXML document passed as a string."""

    if not isinstance(text, str):
        raise ValueError(
            f"MusicXML text must be a string, got {type(text).__name__}"
        )
    return parse_musicxml_chart(
        text,
        profile,
        name=name,
        part=part,
        source_path=source_path,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _is_cymbal_group(group: str) -> bool:
    lowered = (group or "").strip().lower()
    return (
        lowered in {"hihat", "ride"}
        or any(lowered.startswith(prefix) for prefix in _CYMBAL_GROUPS)
        or "cymbal" in lowered
    )


def _display_position(group: str) -> tuple[str, str]:
    lowered = (group or "").strip().lower()
    if lowered == "kick":
        return "F", "4"
    if lowered == "snare":
        return "C", "5"
    if lowered == "hihat":
        return "G", "5"
    if lowered == "ride":
        return "F", "5"
    if lowered.startswith("crash"):
        return "A", "5"
    if lowered == "tom1":
        return "D", "5"
    if lowered == "tom2":
        return "E", "5"
    if lowered == "tom3":
        return "B", "4"
    return "C", "5"


def _instrument_label(group: str, pad: str) -> str:
    label = (pad or group or "Percussion").replace("_", " ").strip()
    return label.title() if label else "Percussion"


def _musicxml_type(duration_beats: float) -> str | None:
    for beats, type_name in _NOTE_TYPES:
        if abs(float(duration_beats) - beats) <= 1e-6:
            return type_name
    return None


def _sub(parent: ET.Element, tag: str, text: str | None = None, attrib: dict[str, str] | None = None) -> ET.Element:
    elem = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        elem.text = text
    return elem


def emit_musicxml(chart: Chart, *, profile: KitProfile | None = None) -> str:
    """Serialize *chart* to a ``score-partwise`` MusicXML 4.0 document.

    The emitted document is intentionally simple: ``P1`` is a single drum part
    with one ``P1-I<n>`` score/midi instrument per unique
    ``(target_group, target_pad, midi_note)`` target.  Each bar puts every
    instrument in its own voice separated by ``<backup>`` elements so
    simultaneous hits round-trip through the importer.  Sticking is written as
    a ``<lyric>``, accents as ``<accent/>`` articulations and ghost notes via
    ``<notehead parentheses="yes">``.  *profile* is accepted for API symmetry
    and future instrument naming; it is not required for emission.
    """

    del profile  # Currently no profile-dependent formatting is needed.
    chart.validate()
    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)

    offsets = [float(event.beat_offset) for event in chart.events]
    divisions = int(chart.subdivisions_per_beat)
    if offsets and any(
        abs(offset * divisions - round(offset * divisions)) > 1e-4
        for offset in offsets
    ):
        divisions = infer_subdivisions(
            offsets, default=divisions, max_value=96
        )
    bar_div = max(1, int(round(bar_beats * divisions)))

    instruments: dict[tuple[str, str, int], str] = {}
    unique_targets = sorted(
        {
            (event.target_group, event.target_pad, int(event.midi_note))
            for event in chart.events
        },
        key=lambda key: (key[2], key[0], key[1]),
    )
    for index, target in enumerate(unique_targets, start=1):
        instruments[target] = f"P1-I{index}"

    root = ET.Element("score-partwise", {"version": "4.0"})
    if chart.name:
        work = _sub(root, "work")
        _sub(work, "work-title", chart.name)

    part_list = _sub(root, "part-list")
    score_part = _sub(part_list, "score-part", attrib={"id": "P1"})
    _sub(score_part, "part-name", "Drums")
    for (group, pad, midi_note), inst_id in instruments.items():
        score_inst = _sub(score_part, "score-instrument", attrib={"id": inst_id})
        _sub(score_inst, "instrument-name", _instrument_label(group, pad))
    for (group, pad, _midi_note), inst_id in instruments.items():
        midi_inst = _sub(score_part, "midi-instrument", attrib={"id": inst_id})
        _sub(midi_inst, "midi-channel", "10")
        _sub(midi_inst, "midi-program", "1")
        _sub(midi_inst, "midi-unpitched", str(_midi_note + 1))

    part = _sub(root, "part", attrib={"id": "P1"})
    voice_by_inst = {
        inst_id: index for index, inst_id in enumerate(instruments.values(), start=1)
    }

    for bar in range(int(chart.bars)):
        measure = _sub(part, "measure", attrib={"number": str(bar + 1)})
        if bar == 0:
            attributes = _sub(measure, "attributes")
            _sub(attributes, "divisions", str(divisions))
            time_elem = _sub(attributes, "time")
            _sub(time_elem, "beats", str(int(chart.time_sig_num)))
            _sub(time_elem, "beat-type", str(int(chart.time_sig_den)))
            clef = _sub(attributes, "clef")
            _sub(clef, "sign", "percussion")
            if chart.tempo_bpm is not None:
                _sub(
                    measure,
                    "sound",
                    attrib={"tempo": f"{float(chart.tempo_bpm):g}"},
                )

        bar_events = sorted(
            (event for event in chart.events if event.bar == bar),
            key=lambda event: (
                int(round(float(event.beat_offset) * divisions)),
                instruments[
                    (event.target_group, event.target_pad, int(event.midi_note))
                ],
                float(event.duration_beats),
            ),
        )

        if not bar_events:
            rest_note = _sub(measure, "note")
            _sub(rest_note, "rest", attrib={"measure": "yes"})
            _sub(rest_note, "duration", str(bar_div))
            _sub(rest_note, "voice", "1")
            continue

        by_instrument: dict[str, list[ChartEvent]] = {}
        for event in bar_events:
            inst_id = instruments[
                (event.target_group, event.target_pad, int(event.midi_note))
            ]
            by_instrument.setdefault(inst_id, []).append(event)
        voice_keys = sorted(by_instrument, key=lambda inst_id: voice_by_inst[inst_id])

        for voice_pos, inst_id in enumerate(voice_keys):
            voice = voice_by_inst[inst_id]
            cursor_div = 0
            for event in by_instrument[inst_id]:
                onset = int(round(float(event.beat_offset) * divisions))
                onset = max(0, min(bar_div - 1, onset))
                duration_div = max(
                    1, int(round(float(event.duration_beats) * divisions))
                )
                duration_div = min(duration_div, bar_div - onset)
                if onset > cursor_div:
                    forward = _sub(measure, "forward")
                    _sub(forward, "duration", str(onset - cursor_div))
                elif onset < cursor_div:
                    backup = _sub(measure, "backup")
                    _sub(backup, "duration", str(cursor_div - onset))
                note = _sub(measure, "note")
                unpitched = _sub(note, "unpitched")
                step, octave = _display_position(event.target_group)
                _sub(unpitched, "display-step", step)
                _sub(unpitched, "display-octave", octave)
                _sub(note, "duration", str(duration_div))
                _sub(note, "instrument", attrib={"id": inst_id})
                _sub(note, "voice", str(voice))
                type_name = _musicxml_type(float(event.duration_beats))
                if type_name is not None:
                    _sub(note, "type", type_name)
                notehead_attrs: dict[str, str] = {}
                if event.ghost:
                    notehead_attrs["parentheses"] = "yes"
                notehead = _sub(
                    note,
                    "notehead",
                    "x" if _is_cymbal_group(event.target_group) else "normal",
                    attrib=notehead_attrs,
                )
                if event.accent:
                    notations = _sub(note, "notations")
                    articulations = _sub(notations, "articulations")
                    _sub(articulations, "accent")
                if event.sticking:
                    lyric = _sub(note, "lyric", attrib={"number": "1"})
                    _sub(lyric, "syllabic", "single")
                    _sub(lyric, "text", event.sticking)
                cursor_div = onset + duration_div
            if cursor_div < bar_div:
                forward = _sub(measure, "forward")
                _sub(forward, "duration", str(bar_div - cursor_div))
            if voice_pos < len(voice_keys) - 1:
                backup = _sub(measure, "backup")
                _sub(backup, "duration", str(bar_div))

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode").replace(" />", "/>")
    return f"{_XML_DECLARATION}\n{xml_body}\n"


__all__ = [
    "emit_musicxml",
    "parse_musicxml_chart",
    "parse_musicxml_text",
]
