"""MIDI drum-chart import and export.

``parse_midi_chart`` keeps note-on events on MIDI channel 10 (mido channel
``9``), falling back to all channels with a warning when channel 10 contains no
notes mapped by the kit profile.  Leading whole bars before the first mapped
hit are trimmed, hits are quantized to a 1/48-beat grid, and velocities map to
accent (>= 100) / ghost (<= 40) flags while being preserved on the event.
Timing is computed in beats (``set_tempo`` is only captured as chart metadata,
never used for beat math).

``emit_midi_chart`` writes a single-track type-0-friendly MIDI file on channel
10 with note duration and velocity derived from each event.
"""

from __future__ import annotations

import io
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import mido

from drum_bench.charts.compile import infer_subdivisions
from drum_bench.charts.importers import ImportResult
from drum_bench.charts.model import (
    Chart,
    ChartEvent,
    beats_per_bar,
    derive_event_velocity,
)

if TYPE_CHECKING:
    from drum_bench.models import KitProfile

_DRUM_CHANNEL = 9  # mido channel 9 == MIDI channel 10
_QUANTUM = 1.0 / 48.0


def _is_foot(group: str, pad: str) -> bool:
    return group == "kick" or "pedal" in pad.lower()


def parse_midi_chart(
    path_or_bytes: bytes | str | Path,
    profile: KitProfile,
    *,
    name: str = "",
    default_name: str = "",
    source_path: str | None = None,
) -> ImportResult:
    """Parse a MIDI file (path or raw bytes) into a drum chart.

    Raises:
        FileNotFoundError: if a path was given and does not exist.
        ValueError: if the MIDI data is invalid, contains no mapped drum notes
            for *profile*, or has an invalid ticks-per-beat value.
    """

    path_obj: Path | None = None
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data = bytes(path_or_bytes)
        context = source_path or "<bytes>"
        try:
            midi = mido.MidiFile(file=io.BytesIO(data))
        except Exception as exc:  # noqa: BLE001 - mido raises several types
            raise ValueError(f"invalid MIDI file {context}: {exc}") from exc
    else:
        path_obj = Path(path_or_bytes).expanduser()
        if not path_obj.exists():
            raise FileNotFoundError(f"MIDI file not found: {path_obj}")
        context = source_path or str(path_obj)
        try:
            midi = mido.MidiFile(str(path_obj))
        except Exception as exc:  # noqa: BLE001 - mido raises several types
            raise ValueError(f"invalid MIDI file {path_obj}: {exc}") from exc

    effective_source = (
        source_path
        if source_path is not None
        else (str(path_obj) if path_obj is not None else None)
    )

    try:
        ticks_per_beat = int(midi.ticks_per_beat)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"invalid MIDI ticks_per_beat: {midi.ticks_per_beat!r}") from exc
    if ticks_per_beat <= 0:
        raise ValueError(
            f"invalid MIDI ticks_per_beat: {ticks_per_beat} (must be > 0)"
        )

    all_hits: list[tuple[int, int, int, int]] = []  # tick, note, velocity, channel
    first_time_sig: tuple[int, int] | None = None
    time_sig_changes = 0
    tempo_bpm: float | None = None
    track_name = ""

    for track in midi.tracks:
        abs_tick = 0
        for message in track:
            abs_tick += int(message.time)
            msg_type = getattr(message, "type", "")
            if msg_type == "time_signature":
                numerator = int(getattr(message, "numerator", 4))
                denominator = int(getattr(message, "denominator", 4))
                if numerator < 1 or denominator < 1:
                    continue
                signature = (numerator, denominator)
                if first_time_sig is None:
                    first_time_sig = signature
                elif signature != first_time_sig:
                    time_sig_changes += 1
            elif msg_type == "track_name":
                candidate_name = str(getattr(message, "name", "") or "").strip()
                if not track_name and candidate_name:
                    track_name = candidate_name
            elif msg_type == "set_tempo":
                if tempo_bpm is None:
                    tempo_value = int(getattr(message, "tempo", 0) or 0)
                    if tempo_value > 0:
                        bpm = 60_000_000.0 / float(tempo_value)
                        if math.isfinite(bpm) and bpm > 0:
                            tempo_bpm = round(bpm, 3)
            elif msg_type == "note_on":
                velocity = int(getattr(message, "velocity", 0))
                if velocity > 0:
                    all_hits.append(
                        (
                            abs_tick,
                            int(getattr(message, "note", 0)),
                            velocity,
                            int(getattr(message, "channel", 0)),
                        )
                    )

    def is_mapped(hit: tuple[int, int, int, int]) -> bool:
        return profile.lookup_note(hit[1]).group != "unmapped"

    warnings: list[str] = []
    drum_hits = [hit for hit in all_hits if hit[3] == _DRUM_CHANNEL]
    candidates: list[tuple[int, int, int, int]]
    selected: list[tuple[int, int, int, int]]

    if drum_hits:
        mapped_drum = [hit for hit in drum_hits if is_mapped(hit)]
        if mapped_drum:
            selected = mapped_drum
            candidates = drum_hits
        else:
            mapped_all = [hit for hit in all_hits if is_mapped(hit)]
            if not mapped_all:
                raise ValueError(
                    f"no drum notes recognised in MIDI file {context} with "
                    f"profile {profile.name!r}"
                )
            warnings.append(
                "no mapped drum notes on MIDI channel 10; using mapped notes "
                "from other channels"
            )
            selected = mapped_all
            candidates = all_hits
    else:
        mapped_all = [hit for hit in all_hits if is_mapped(hit)]
        if not mapped_all:
            raise ValueError(
                f"no drum notes recognised in MIDI file {context} with "
                f"profile {profile.name!r}"
            )
        warnings.append(
            "no notes on MIDI channel 10; using mapped notes from all channels"
        )
        selected = mapped_all
        candidates = all_hits

    unmapped = Counter(
        hit[1] for hit in candidates if profile.lookup_note(hit[1]).group == "unmapped"
    )
    if unmapped:
        total = sum(unmapped.values())
        breakdown = ", ".join(
            f"{note} x{count}" for note, count in sorted(unmapped.items())
        )
        warnings.append(f"skipped {total} unmapped note(s): {breakdown}")

    if first_time_sig is None:
        first_time_sig = (4, 4)
    time_sig_num, time_sig_den = first_time_sig
    if time_sig_changes:
        warnings.append(
            f"time signature changes ignored (keeping {time_sig_num}/{time_sig_den})"
        )

    bar_beats = beats_per_bar(time_sig_num, time_sig_den)

    first_beat = min(hit[0] for hit in selected) / float(ticks_per_beat)
    origin_bars = int(math.floor((first_beat + 1e-9) / bar_beats))
    origin_beats = origin_bars * bar_beats

    events: list[ChartEvent] = []
    for tick, note, velocity, _channel in selected:
        spec = profile.lookup_note(note)
        beat = tick / float(ticks_per_beat)
        relative = beat - origin_beats
        quantized = round(relative / _QUANTUM) * _QUANTUM
        if quantized < 0.0:
            quantized = 0.0
        bar = int(math.floor((quantized + 1e-9) / bar_beats))
        offset = quantized - (bar * bar_beats)
        if offset >= bar_beats - 1e-9:
            bar += 1
            offset = 0.0
        if offset < 0.0:
            offset = 0.0
        offset = round(offset, 9)
        if offset >= bar_beats:
            bar += 1
            offset = 0.0
        clamped_velocity = max(1, min(127, int(velocity)))
        sticking = "F" if _is_foot(spec.group, spec.pad) else "R"
        events.append(
            ChartEvent(
                bar=bar,
                beat_offset=offset,
                target_group=spec.group,
                target_pad=spec.pad,
                sticking=sticking,
                accent=clamped_velocity >= 100,
                ghost=clamped_velocity <= 40,
                midi_note=int(note),
                velocity=clamped_velocity,
                duration_beats=0.25,
            )
        )

    if not events:
        raise ValueError(
            f"no drum notes recognised in MIDI file {context} with "
            f"profile {profile.name!r}"
        )

    events.sort(
        key=lambda event: (
            event.bar,
            float(event.beat_offset),
            event.midi_note,
            event.target_group,
        )
    )
    bars = max(1, max(event.bar for event in events) + 1)
    subdivisions = infer_subdivisions(
        [float(event.beat_offset) for event in events], default=4
    )

    explicit_name = (name or "").strip()
    resolved_name = (
        explicit_name
        or track_name
        or ((default_name or "").strip())
        or "midi chart"
    )

    chart = Chart(
        name=resolved_name,
        description="",
        time_sig_num=int(time_sig_num),
        time_sig_den=int(time_sig_den),
        bars=int(bars),
        subdivisions_per_beat=int(subdivisions),
        events=tuple(events),
        tempo_bpm=tempo_bpm,
        book="",
        page=None,
        source="midi",
        source_path=effective_source,
        tags=(),
        notes="",
    )
    return ImportResult(
        chart=chart,
        warnings=tuple(warnings),
        source_format="midi",
    )


def emit_midi_chart(chart: Chart, *, ticks_per_beat: int = 480) -> bytes:
    """Serialize *chart* to a standard MIDI file on MIDI channel 10."""

    chart.validate()
    if (
        isinstance(ticks_per_beat, bool)
        or not isinstance(ticks_per_beat, int)
        or ticks_per_beat <= 0
    ):
        raise ValueError(
            f"ticks_per_beat must be a positive integer, got {ticks_per_beat!r}"
        )

    midi = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi.tracks.append(track)

    if chart.name:
        track.append(mido.MetaMessage("track_name", name=chart.name, time=0))
    if chart.tempo_bpm is not None:
        track.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=int(round(mido.bpm2tempo(float(chart.tempo_bpm)))),
                time=0,
            )
        )
    track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=int(chart.time_sig_num),
            denominator=int(chart.time_sig_den),
            time=0,
        )
    )

    bar_beats = beats_per_bar(chart.time_sig_num, chart.time_sig_den)
    pending: list[tuple[int, int, int, int, mido.Message]] = []
    for order, event in enumerate(chart.events):
        abs_beat = float(event.bar) * bar_beats + float(event.beat_offset)
        tick_on = int(round(abs_beat * ticks_per_beat))
        duration_ticks = max(
            1, int(round(float(event.duration_beats) * ticks_per_beat))
        )
        tick_off = tick_on + duration_ticks
        velocity = max(1, min(127, int(derive_event_velocity(event))))
        note = max(0, min(127, int(event.midi_note)))
        pending.append(
            (
                tick_on,
                1,
                note,
                order,
                mido.Message(
                    "note_on",
                    note=note,
                    velocity=velocity,
                    channel=_DRUM_CHANNEL,
                    time=0,
                ),
            )
        )
        pending.append(
            (
                tick_off,
                0,
                note,
                order,
                mido.Message(
                    "note_off",
                    note=note,
                    velocity=0,
                    channel=_DRUM_CHANNEL,
                    time=0,
                ),
            )
        )

    pending.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    last_tick = 0
    for tick, _priority, _note, _order, message in pending:
        message.time = tick - last_tick
        track.append(message)
        last_tick = tick

    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


__all__ = ["emit_midi_chart", "parse_midi_chart"]
