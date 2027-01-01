"""Optional Guitar Pro (``.gp3``/``.gp4``/``.gp5``) drum chart import.

This is an intentionally small, best-effort adapter around the optional
``PyGuitarPro`` package (``pip install 'drum-bench[gp]'``).  When the package
is not installed a clear :class:`ValueError` explains how to enable it.
Because PyGuitarPro's model attributes differ between versions, attribute
access is defensive; anything that cannot be interpreted raises a descriptive
``ValueError`` instead of crashing the process.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from drum_bench.charts.compile import infer_subdivisions
from drum_bench.charts.importers import ImportResult
from drum_bench.charts.model import Chart, ChartEvent, beats_per_bar

if TYPE_CHECKING:
    from drum_bench.models import KitProfile

_INSTALL_HINT = (
    "Guitar Pro import requires the optional 'PyGuitarPro' package: "
    "pip install 'drum-bench[gp]'"
)


def _looks_like_percussion(track: Any) -> bool:
    flag = getattr(track, "isPercussionTrack", None)
    if callable(flag):
        try:
            flag = flag()
        except Exception:  # noqa: BLE001 - defensive against optional deps
            flag = None
    if flag:
        return True
    name = str(getattr(track, "name", "") or "").lower()
    return any(keyword in name for keyword in ("drum", "perc", "kit"))


def _ticks_per_beat(song: Any, module: Any) -> int:
    for value in (
        getattr(song, "tickResolution", None),
        getattr(song, "ticks_per_beat", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    models = getattr(module, "models", None)
    duration = getattr(models, "Duration", None) if models is not None else None
    quarter_time = getattr(duration, "quarterTime", None)
    if isinstance(quarter_time, int) and quarter_time > 0:
        return quarter_time
    return 960


def _measure_time_signature(song: Any, measure_index: int) -> tuple[int, int] | None:
    headers = getattr(song, "measureHeaders", None) or []
    if measure_index >= len(headers):
        return None
    header = headers[measure_index]
    signature = getattr(header, "timeSignature", None)
    if signature is None:
        return None
    numerator = getattr(signature, "numerator", None)
    denominator = getattr(signature, "denominator", None)
    if isinstance(denominator, int) and not isinstance(denominator, bool):
        den_value = denominator
    else:
        den_value = getattr(denominator, "value", None)
    if (
        isinstance(numerator, int)
        and isinstance(den_value, int)
        and 1 <= numerator <= 32
        and den_value in {1, 2, 4, 8, 16, 32, 64}
    ):
        return numerator, den_value
    return None


def parse_guitarpro_chart(
    path: Path | str,
    profile: KitProfile,
    *,
    name: str = "",
    default_name: str = "",
    source_path: str | None = None,
) -> ImportResult:
    """Import a Guitar Pro drum track using the optional PyGuitarPro package."""

    try:
        import guitarpro  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(_INSTALL_HINT) from exc

    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"Guitar Pro file not found: {file_path}")
    context = source_path or str(file_path)
    try:
        song = guitarpro.parse(str(file_path))
    except Exception as exc:  # noqa: BLE001 - optional dependency may raise anything
        raise ValueError(
            f"failed to parse Guitar Pro file {file_path}: {exc}"
        ) from exc

    tracks = list(getattr(song, "tracks", None) or [])
    percussion_tracks = [track for track in tracks if _looks_like_percussion(track)]
    if not percussion_tracks:
        # Some files mark the drum kit only by track index/name; if there is a
        # single track with notes we still refuse to guess silently.
        raise ValueError(
            f"no percussion/drum track found in Guitar Pro file {file_path}"
        )
    track = percussion_tracks[0]

    warnings: list[str] = []
    ticks_per_beat = _ticks_per_beat(song, guitarpro)
    measures = list(getattr(track, "measures", None) or [])
    if not measures:
        raise ValueError(f"Guitar Pro track has no measures in {file_path}")

    header_sigs = [
        _measure_time_signature(song, index) for index in range(len(measures))
    ]
    valid_sigs = [sig for sig in header_sigs if sig is not None]
    time_sig = valid_sigs[0] if valid_sigs else (4, 4)
    if any(sig != time_sig for sig in valid_sigs):
        warnings.append(
            f"time signature changes ignored (keeping {time_sig[0]}/{time_sig[1]})"
        )
    bar_beats = beats_per_bar(*time_sig)

    tempo_value = getattr(song, "tempo", None)
    tempo_bpm: float | None = None
    if isinstance(tempo_value, (int, float)) and not isinstance(tempo_value, bool):
        if math.isfinite(float(tempo_value)) and float(tempo_value) > 0:
            tempo_bpm = float(tempo_value)

    events: list[ChartEvent] = []
    unmapped: Counter[int] = Counter()
    skipped_notes = 0

    for measure_index, measure in enumerate(measures):
        measure_start = getattr(measure, "start", 0) or 0
        voices = list(getattr(measure, "voices", None) or [])
        for voice in voices:
            beats = list(getattr(voice, "beats", None) or [])
            for beat in beats:
                beat_start = getattr(beat, "start", 0) or 0
                if measure_start and beat_start >= measure_start:
                    relative_ticks = beat_start - measure_start
                else:
                    relative_ticks = beat_start
                beat_offset = round(
                    float(relative_ticks) / float(ticks_per_beat), 9
                )
                if beat_offset < 0.0:
                    beat_offset = 0.0
                if beat_offset >= bar_beats - 1e-6:
                    skipped_notes += 1
                    continue
                for note in list(getattr(beat, "notes", None) or []):
                    value = getattr(note, "value", None)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or not 0 <= value <= 127
                    ):
                        skipped_notes += 1
                        continue
                    midi_note = int(value)
                    spec = profile.lookup_note(midi_note)
                    if spec.group == "unmapped":
                        unmapped[midi_note] += 1
                        continue
                    sticking = (
                        "F"
                        if spec.group == "kick" or "pedal" in spec.pad.lower()
                        else "R"
                    )
                    try:
                        events.append(
                            ChartEvent(
                                bar=measure_index,
                                beat_offset=float(beat_offset),
                                target_group=spec.group,
                                target_pad=spec.pad,
                                sticking=sticking,
                                accent=False,
                                ghost=False,
                                midi_note=midi_note,
                                velocity=None,
                                duration_beats=0.25,
                            )
                        )
                    except ValueError:
                        skipped_notes += 1

    if unmapped:
        total = sum(unmapped.values())
        breakdown = ", ".join(
            f"{note} x{count}" for note, count in sorted(unmapped.items())
        )
        warnings.append(f"skipped {total} unmapped note(s): {breakdown}")
    if skipped_notes:
        warnings.append(
            f"skipped {skipped_notes} Guitar Pro note(s) with unsupported "
            "timing or pitch data"
        )
    warnings.append(
        "Guitar Pro import is best-effort; timing, velocity and articulations "
        "may be approximated"
    )

    events.sort(
        key=lambda event: (
            event.bar,
            float(event.beat_offset),
            event.midi_note,
            event.target_group,
        )
    )
    bars = max(1, len(measures))
    subdivisions = infer_subdivisions(
        [float(event.beat_offset) for event in events], default=4
    )

    explicit_name = (name or "").strip()
    song_title = str(getattr(song, "title", "") or "").strip()
    resolved_name = (
        explicit_name
        or song_title
        or ((default_name or "").strip())
        or file_path.stem
        or "guitarpro chart"
    )
    effective_source = source_path if source_path is not None else context

    chart = Chart(
        name=resolved_name,
        description="",
        time_sig_num=int(time_sig[0]),
        time_sig_den=int(time_sig[1]),
        bars=int(bars),
        subdivisions_per_beat=int(subdivisions),
        events=tuple(events),
        tempo_bpm=tempo_bpm,
        book="",
        page=None,
        source="guitarpro",
        source_path=effective_source,
        tags=(),
        notes="",
    )
    return ImportResult(
        chart=chart,
        warnings=tuple(warnings),
        source_format="guitarpro",
    )


__all__ = ["parse_guitarpro_chart"]
