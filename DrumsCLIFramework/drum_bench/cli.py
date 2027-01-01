"""Command line entry point for drum-bench.

The Typer surface is intentionally small and explicit: every command either
prints a Rich renderable, launches a Textual app, or persists a session through
:class:`~drum_bench.db.storage.SessionStore`.  Textual TUI apps are imported
lazily inside ``monitor`` and ``drill`` so headless commands and ``--help``
never require a terminal UI import.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from drum_bench.analysis.calibration import estimate_latency_offset
from drum_bench.analysis.compare import compare_take_to_reference, load_reference_midi
from drum_bench.analysis.diagnostics import analyze_session_health
from drum_bench.analysis.dynamics import (
    compute_accent_tap_by_pad,
    compute_dynamic_metrics,
)
from drum_bench.analysis.practice import build_practice_plan
from drum_bench.analysis.profile_learn import (
    learn_profile as infer_profile_from_events,
)
from drum_bench.analysis.profile_learn import learned_profile_to_dict
from drum_bench.analysis.records import build_records
from drum_bench.analysis.report import build_drill_report
from drum_bench.analysis.sticking import (
    StickingModel,
    infer_sticking,
    summarize_by_pad,
)
from drum_bench.analysis.sticking_fit import fit_sticking_model
from drum_bench.charts import (
    Chart,
    compile_chart,
    emit_abc_chart,
    emit_ascii_chart,
    emit_midi_chart,
    emit_musicxml,
    import_chart_file,
    parse_ascii_chart,
    slice_chart,
)
from drum_bench.config import (
    get_latency_offset_ms,
    get_user_profiles_dir,
    set_latency_offset_ms,
)
from drum_bench.db import SessionStore, parse_duration_window
from drum_bench.engine import (
    DrillConfig,
    DrillEngine,
    MonitorEngine,
    next_bpm,
    summarize_ladder,
)
from drum_bench.midi import (
    CLICK_NOTE,
    HybridCueScheduler,
    MidiListener,
    MidiOutputSender,
    MockDrummerConfig,
    MockMidiSource,
    build_cycle_cues,
    detect_port,
    generate_drill_response,
    generate_pattern,
    list_input_ports,
    list_output_ports,
    list_patterns,
)
from drum_bench.models import ClickPattern, DrillBarResult, HitEvent
from drum_bench.profiles import (
    DEFAULT_PROFILE,
    SUPPORTED_SUFFIXES,
    list_profiles,
    load_profile,
    parse_profile_dict,
    write_profile,
)
from drum_bench.ui.render import (
    render_calibration_report,
    render_chart,
    render_chart_import,
    render_comparison,
    render_devices_table,
    render_drill_report,
    render_dynamics_report,
    render_health_report,
    render_ladder_report,
    render_learned_profile,
    render_practice_plan,
    render_probe_event,
    render_records_report,
    render_session_summary,
    render_stats_report,
    render_sticking_report,
)

console = Console()

app = typer.Typer(
    name="drum-bench",
    help="Terminal-first drumming telemetry and adaptive practice suite.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

profile_app = typer.Typer(
    help="Learn and manage kit profiles.",
    no_args_is_help=True,
)
app.add_typer(profile_app, name="profile")

chart_app = typer.Typer(
    help="Import, create and manage practice charts.",
    no_args_is_help=True,
)
app.add_typer(chart_app, name="chart")

VALID_MODES = ("monitor", "drill")

#: Legal learned-profile names: no path separators, dots or whitespace.
PROFILE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

#: Message shown when a real MIDI input cannot be found.
_NO_PORT_HINT = (
    "no MIDI input ports were found. Connect your drum module and make sure it "
    "is in [bold]USB Driver = GENERIC[/bold] mode (Roland TD series), or run "
    "with [bold]--mock[/bold] to use the simulated drummer."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fail(message: str, code: int = 1) -> NoReturn:
    console.print(f"[bold red]error:[/bold red] {message}")
    raise typer.Exit(code=code)


def _load_profile_or_exit(name: str):
    try:
        return load_profile(name)
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))


def _validate_bpm(bpm: float) -> float:
    """Reject non-positive or non-finite tempos with a clean CLI error."""
    value = float(bpm)
    if not math.isfinite(value) or value <= 0.0:
        _fail(f"bpm must be a positive number, got {bpm!r}")
    return value


def _validate_seconds(value: float, option: str) -> float:
    """Reject negative/NaN/inf durations so headless loops cannot spin forever."""
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0.0:
        _fail(f"{option} must be a non-negative number of seconds, got {value!r}")
    return seconds


def _resolve_latency_offset(value: float | None) -> float:
    """Resolve an explicit latency offset, falling back to the stored setting.

    An explicit CLI value always wins, even when it is ``0.0``.
    """

    if value is None:
        return get_latency_offset_ms()
    offset = float(value)
    if not math.isfinite(offset):
        _fail(f"--latency-offset-ms must be finite, got {value!r}")
    return offset


def _hit_matches_pad(hit: HitEvent, pad: str) -> bool:
    """Match a calibration pad against a hit's group or pad name."""

    wanted = pad.strip()
    return (
        hit.group == wanted
        or hit.pad == wanted
        or hit.pad.startswith(f"{wanted}_")
    )


def _parse_click_beats(spec: str, beats_per_bar: int) -> tuple[int, ...]:
    """Parse a 1-based click-beat selection into sorted, zero-based beats.

    ``"all"`` selects every beat.  Otherwise the spec accepts comma- or
    space-separated beats and inclusive ranges, for example ``"1,3"`` or
    ``"1-3 4"``.  Out-of-range, empty, reversed and non-numeric tokens raise
    :class:`ValueError` so the CLI can report one clean error.
    """

    count = int(beats_per_bar)
    if count < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar!r}")

    text = (spec or "").strip().lower()
    if not text:
        raise ValueError("--click-beats must not be empty; use 'all' or e.g. '1,3'")
    if text == "all":
        return tuple(range(count))

    selected: set[int] = set()
    tokens = text.replace(",", " ").split()
    if not tokens:
        raise ValueError("--click-beats must not be empty; use 'all' or e.g. '1,3'")

    for token in tokens:
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2 or not all(part.isdigit() for part in parts):
                raise ValueError(f"invalid --click-beats token {token!r}")
            low, high = int(parts[0]), int(parts[1])
            if low > high:
                raise ValueError(f"invalid --click-beats range {token!r}")
            numbers = range(low, high + 1)
        else:
            if not token.isdigit():
                raise ValueError(f"invalid --click-beats token {token!r}")
            numbers = (int(token),)

        for beat in numbers:
            if not 1 <= beat <= count:
                raise ValueError(
                    f"click beat {beat} is out of range 1..{count}"
                )
            selected.add(beat - 1)

    return tuple(sorted(selected))


def _open_store(db: Path | None) -> SessionStore:
    try:
        return SessionStore(db)
    except Exception as exc:  # noqa: BLE001 - report bad paths cleanly
        _fail(f"cannot open session database {db!r}: {exc}")


def _parse_tags(spec: str | None) -> tuple[str, ...]:
    """Parse a comma-separated tag list into a tuple of non-empty strings."""

    if not spec:
        return ()
    return tuple(tag.strip() for tag in spec.split(",") if tag.strip())


def _parse_section(spec: str | None, total_bars: int) -> tuple[int, int] | None:
    """Parse a 1-based inclusive bar section such as ``"1-2"`` or ``"3"``.

    Returns ``None`` when *spec* is empty and raises :class:`ValueError` for
    malformed or out-of-range ranges.
    """

    if spec is None:
        return None
    text = spec.strip().lower()
    if not text:
        return None
    match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", text)
    if match is None:
        raise ValueError(
            f"invalid section {spec!r}; expected a bar or inclusive range like '1-2' or '3'"
        )
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) is not None else start
    total = int(total_bars)
    if start < 1 or end < start or end > total:
        raise ValueError(
            f"invalid section {spec!r}: bars must satisfy 1 <= start <= end <= {total}"
        )
    return start, end


def _get_chart_or_fail(store: SessionStore, identifier: str) -> Chart:
    try:
        chart = store.get_chart(identifier)
    except ValueError as exc:
        _fail(str(exc))
    if chart is None:
        _fail(f"chart not found: {identifier}")
    return chart


def _load_chart_or_fail(db: Path | None, identifier: str) -> Chart:
    store = _open_store(db)
    try:
        return _get_chart_or_fail(store, identifier)
    finally:
        store.close()


def _read_editor_text(initial: str, *, suffix: str) -> str:
    """Open ``$EDITOR`` on a temporary file pre-filled with *initial*."""

    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
    try:
        command = shlex.split(editor)
    except ValueError as exc:
        _fail(f"invalid $EDITOR setting {editor!r}: {exc}")
    if not command:
        _fail("$EDITOR is empty; pass --from-file PATH instead")

    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=suffix, delete=False
        ) as handle:
            handle.write(initial)
            path = Path(handle.name)
        try:
            completed = subprocess.run([*command, str(path)], check=False)
        except OSError as exc:
            _fail(
                f"cannot launch editor {editor!r}: {exc}; pass --from-file PATH instead"
            )
        if completed.returncode != 0:
            _fail(
                f"editor exited with status {completed.returncode}; "
                "pass --from-file PATH instead"
            )
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            _fail(f"cannot read edited file: {exc}")
    finally:
        if path is not None:
            try:
                path.unlink()
            except OSError:
                pass
    if not text.strip():
        _fail("editor returned an empty chart; pass --from-file PATH with the content")
    return text


def _read_text_input(
    from_file: Path | None,
    initial: str,
    *,
    suffix: str,
    empty_message: str,
) -> str:
    """Read chart text from *from_file* (or stdin / ``$EDITOR``)."""

    if from_file is not None:
        if str(from_file) == "-":
            text = sys.stdin.read()
        else:
            path = Path(from_file).expanduser()
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                _fail(f"cannot read {from_file}: {exc}")
        if not text.strip():
            _fail(empty_message)
        return text
    return _read_editor_text(initial, suffix=suffix)


def _load_session_record(store: SessionStore, spec: str):
    """Resolve a session id (or ``latest``) into a full stored record."""

    wanted = (spec or "").strip() or "latest"
    if wanted.lower() == "latest":
        sessions = store.list_sessions(limit=1)
        if not sessions:
            _fail("no sessions recorded yet")
        session_id = sessions[0].session_id
    else:
        session_id = wanted
    try:
        record = store.get_session(session_id)
    except Exception as exc:  # noqa: BLE001 - report lookup failures cleanly
        _fail(f"cannot read session {session_id!r}: {exc}")
    if record is None:
        _fail(f"session not found: {session_id}")
    return record


def _resolve_output_port(profile, preferred: str | None) -> str | None:
    ports = list_output_ports()
    if not ports:
        return None
    try:
        return detect_port(ports, profile, preferred=preferred)
    except ValueError as exc:
        console.print(f"[yellow]warning:[/yellow] {exc}")
        return None


def _make_input_source(
    profile,
    *,
    port: str | None,
    mock: bool,
    debounce_ms: float = 0.0,
    latency_offset_ms: float = 0.0,
    bpm: float = 110.0,
) -> MidiListener | MockMidiSource:
    if mock:
        return MockMidiSource(
            profile,
            MockDrummerConfig(bpm=bpm, jitter_ms=6.0, realtime=True),
        )
    return MidiListener(
        profile,
        port_name=port,
        debounce_ms=debounce_ms,
        latency_offset_ms=latency_offset_ms,
    )


def _start_source_or_exit(source: MidiListener | MockMidiSource) -> None:
    try:
        source.start()
    except RuntimeError as exc:
        _fail(f"{exc}\n{_NO_PORT_HINT}")
    except Exception as exc:  # noqa: BLE001 - usually a missing backend
        _fail(f"failed to start MIDI input: {exc}\n{_NO_PORT_HINT}")


def _bar_lengths(engine: DrillEngine) -> tuple[float, int, float]:
    """Return ``(beats_per_bar, bar_ns, beat_ns)`` at the engine's tempo."""

    pattern = engine.pattern
    denominator = pattern.time_sig_den if pattern.time_sig_den > 0 else 4
    beats_per_bar = pattern.time_sig_num * (4.0 / denominator)
    beat_ns = 60_000_000_000.0 / engine.bpm
    return beats_per_bar, int(round(beat_ns * beats_per_bar)), beat_ns


def _print_bar_results(results, cycle: int, progression=None) -> None:
    if not results:
        console.print("[dim]no bars were scored for this cycle[/dim]")
        return

    table = Table(
        title=f"Cycle {cycle} · Bar Results",
        box=box.SIMPLE_HEAD,
        expand=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Bar", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Hits", justify="right")
    table.add_column("Mean Δ", justify="right")
    table.add_column("Jitter", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("L/R", justify="right")

    for bar in results:
        style = (
            "green"
            if bar.accuracy_pct >= 90
            else "yellow"
            if bar.accuracy_pct >= 65
            else "red"
        )
        table.add_row(
            str(bar.bar_index + 1),
            Text(f"{bar.accuracy_pct:5.1f}%", style=style),
            f"{bar.matched_count}/{bar.expected_count}",
            f"{bar.mean_offset_ms:+.1f} ms",
            f"{bar.jitter_ms:.1f} ms",
            f"{bar.rmse_ms:.1f} ms",
            "—" if bar.hand_balance_ratio is None else f"{bar.hand_balance_ratio:.2f}",
        )
    console.print(table)

    if progression is not None:
        arrow = "▲" if progression.new_bpm >= progression.old_bpm else "▼"
        style = "bold green" if progression.new_bpm >= progression.old_bpm else "bold red"
        console.print(Text(f"{arrow} {progression.message}", style=style))


def _run_drill_cycles(
    engine: DrillEngine,
    cycles: int,
    *,
    mock: bool,
    mock_config: MockDrummerConfig,
    source: MidiListener | MockMidiSource | None,
    sender: MidiOutputSender | None = None,
) -> None:
    """Run a fixed number of drill cycles deterministically (or live)."""

    cursor_ns = time.perf_counter_ns()
    count = max(1, int(cycles))
    cue_scheduler = (
        HybridCueScheduler(sender, muted_fn=lambda: engine.click_muted)
        if not mock and sender is not None
        else None
    )

    try:
        for cycle_index in range(1, count + 1):
            engine.start_cycle(cursor_ns)
            beats_per_bar, bar_ns, beat_ns = _bar_lengths(engine)
            bars = max(1, int(engine.pattern.bars))
            call_start = cursor_ns + 1 * bar_ns  # COUNT_IN_BARS == 1
            if engine.config.play_along:
                response_start = call_start
            else:
                response_start = call_start + bars * bar_ns
            response_end = response_start + bars * bar_ns

            if mock:
                hits = generate_drill_response(
                    list(engine.response_slots), engine.profile, mock_config
                )
                for hit in hits:
                    engine.ingest(hit)
            else:
                assert source is not None, "live drill requires an input source"
                if cue_scheduler is not None:
                    cues = build_cycle_cues(
                        start_ns=cursor_ns,
                        beat_ns=beat_ns,
                        bars=bars,
                        beats_per_bar=beats_per_bar,
                        call_slots=engine.call_slots,
                        response_start_ns=response_start,
                        count_in_bars=1,
                        click=engine.config.click,
                    )
                    cue_scheduler.schedule(cues)
                while True:
                    now_ns = time.perf_counter_ns()
                    engine.advance_phase(now_ns)
                    for event in source.drain():
                        engine.ingest(event)
                    if now_ns >= response_end:
                        break
                    time.sleep(0.005)

            engine.advance_phase(response_end)
            results, progression = engine.evaluate_response()
            _print_bar_results(list(results), cycle_index, progression)
            cursor_ns = response_end
    finally:
        if cue_scheduler is not None:
            cue_scheduler.stop()


def _cycle_response_end_ns(engine: DrillEngine, start_ns: int) -> int:
    """Absolute end of the response phase for a one-bar count-in cycle."""

    _, bar_ns, _ = _bar_lengths(engine)
    bars = max(1, int(engine.pattern.bars))
    call_start = int(start_ns) + bar_ns  # one-bar count-in
    response_start = (
        call_start if engine.config.play_along else call_start + bars * bar_ns
    )
    return response_start + bars * bar_ns


def _run_ladder_rung_mock(
    engine: DrillEngine,
    mock_config: MockDrummerConfig,
) -> list[DrillBarResult]:
    """Score one offline ladder rung with the simulated drummer."""

    start_ns = time.perf_counter_ns()
    engine.start_cycle(start_ns)
    response_end = _cycle_response_end_ns(engine, start_ns)
    hits = generate_drill_response(
        list(engine.response_slots), engine.profile, mock_config
    )
    for hit in hits:
        engine.ingest(hit)
    engine.advance_phase(response_end)
    engine.evaluate_response()
    return list(engine.bar_results)


def _run_ladder_rung_live(
    engine: DrillEngine,
    source: MidiListener | MockMidiSource,
    cue_scheduler: HybridCueScheduler | None,
) -> list[DrillBarResult]:
    """Play and score one live ladder rung against the metronome."""

    start_ns = time.perf_counter_ns()
    engine.start_cycle(start_ns)
    beats_per_bar, bar_ns, beat_ns = _bar_lengths(engine)
    bars = max(1, int(engine.pattern.bars))
    call_start = start_ns + bar_ns  # one-bar count-in
    response_start = (
        call_start if engine.config.play_along else call_start + bars * bar_ns
    )
    response_end = response_start + bars * bar_ns

    if cue_scheduler is not None:
        cue_scheduler.schedule(
            build_cycle_cues(
                start_ns=start_ns,
                beat_ns=beat_ns,
                bars=bars,
                beats_per_bar=beats_per_bar,
                call_slots=engine.call_slots,
                response_start_ns=response_start,
                count_in_bars=1,
                click=engine.config.click,
            )
        )

    while True:
        now_ns = time.perf_counter_ns()
        engine.advance_phase(now_ns)
        for event in source.drain():
            engine.ingest(event)
        if now_ns >= response_end:
            break
        time.sleep(0.005)

    engine.advance_phase(response_end)
    engine.evaluate_response()
    return list(engine.bar_results)


# ---------------------------------------------------------------------------
# Inspection commands
# ---------------------------------------------------------------------------
@app.command()
def version() -> None:
    """Print the installed drum-bench version."""

    from drum_bench import __version__

    console.print(__version__)


@app.command()
def profiles() -> None:
    """List the available kit profiles."""

    names = list_profiles()
    if not names:
        console.print("[dim]no kit profiles found[/dim]")
        raise typer.Exit(code=0)

    table = Table(
        title="Kit Profiles",
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Profile", style="bold")
    table.add_column("Status", style="green")
    for name in names:
        table.add_row(name, "default" if name == DEFAULT_PROFILE else "")
    console.print(table)


@profile_app.command("learn")
def profile_learn(
    session: str = typer.Option(
        "latest", "--session", help="Session id to learn from, or 'latest'."
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Profile name (default: learned_<session prefix>).",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Output .yaml/.yml/.json path (default: the user profiles dir).",
    ),
    base_profile: str = typer.Option(
        DEFAULT_PROFILE,
        "--base-profile",
        help="Existing profile used for known pad names and controller settings.",
    ),
    min_hits: int = typer.Option(
        1, "--min-hits", min=1, help="Drop notes played fewer than this many times."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite an existing profile file.",
        metavar="",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Infer a kit profile from a recorded raw session."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]

        if name is None:
            name = f"learned_{summary.session_id[:8]}"
        else:
            name = name.strip()
            if not name:
                _fail("--name must not be blank")
        if not PROFILE_NAME_PATTERN.fullmatch(name):
            _fail(
                f"invalid profile name {name!r}; use letters, digits, '_' and '-' "
                "with an alphanumeric first character (no path separators or dots)"
            )

        base = _load_profile_or_exit(base_profile)
        events = store.load_raw_events(summary.session_id, base)
        hits = [event for event in events if isinstance(event, HitEvent)]
        if not hits:
            _fail(
                "this session has no raw hits; re-record with "
                "[bold]--record-raw[/bold] to learn a profile"
            )

        try:
            learned = infer_profile_from_events(
                events,
                name=name,
                base_profile=base,
                min_hits=int(min_hits),
            )
        except ValueError as exc:
            _fail(str(exc))

        target = (
            Path(out).expanduser()
            if out is not None
            else get_user_profiles_dir(ensure=True) / f"{name}.yaml"
        )
        if target.suffix.lower() not in SUPPORTED_SUFFIXES:
            _fail(
                f"unsupported profile format {target.suffix!r}; expected one of "
                f"{', '.join(SUPPORTED_SUFFIXES)}"
            )
        if target.is_dir():
            _fail(f"profile path {target} is a directory")
        if target.exists() and not force:
            _fail(f"{target} already exists; pass [bold]--force[/bold] to overwrite")

        try:
            parsed = parse_profile_dict(learned_profile_to_dict(learned))
        except ValueError as exc:
            _fail(f"learned profile is invalid: {exc}")

        try:
            path = write_profile(parsed, target)
        except (OSError, ValueError) as exc:
            _fail(f"cannot write profile: {exc}")

        try:
            loaded = load_profile(str(path))
        except (FileNotFoundError, ValueError) as exc:
            _fail(f"cannot verify written profile: {exc}")

        console.print(
            render_learned_profile(
                loaded,
                source_session=summary.session_id,
                path=path,
                learned=learned,
            )
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Chart commands
# ---------------------------------------------------------------------------
@chart_app.command("new")
def chart_new(
    name: str = typer.Argument(..., help="Chart name."),
    from_file: Path | None = typer.Option(
        None,
        "--from-file",
        help="Read ASCII drum tab from a file ('-' for stdin).",
    ),
    description: str = typer.Option("", "--description", help="Chart description."),
    book: str = typer.Option("", "--book", help="Source book title."),
    page: int | None = typer.Option(None, "--page", help="Source page number."),
    tags: str = typer.Option("", "--tags", help="Comma-separated tags."),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Replace an existing chart with the same id.",
        metavar="",
    ),
) -> None:
    """Create a chart from ASCII drum tab (file, stdin or $EDITOR)."""

    if not name.strip():
        _fail("chart name must not be blank")
    template = (
        f"NAME: {name}\n"
        "M: 4/4\n"
        "SUB: 4\n"
        "# Enter ASCII drum tab lanes, e.g.:\n"
        "# HH|x-x-x-x-x-x-x-x-|\n"
        "# SD|----o-------o---|\n"
        "# BD|o-------o-------|\n"
    )
    text = _read_text_input(
        from_file,
        template,
        suffix=".txt",
        empty_message="ASCII chart input is empty",
    )
    try:
        parsed = parse_ascii_chart(
            text,
            name=name,
            description=description,
            book=book,
            page=page,
            tags=_parse_tags(tags),
        )
    except ValueError as exc:
        _fail(str(exc))

    store = _open_store(db)
    try:
        try:
            saved = store.save_chart(parsed, overwrite=bool(force))
        except ValueError as exc:
            _fail(str(exc))
        console.print(f"[green]saved[/green] chart {saved.id}")
        console.print(render_chart(saved))
    finally:
        store.close()


@chart_app.command("import")
def chart_import(
    path: Path = typer.Argument(
        ...,
        help=(
            "Chart file to import (.musicxml/.xml/.mxl, .mid/.midi, .abc, "
            ".txt/.tab or optional .gp3/.gp4/.gp5)."
        ),
    ),
    name: str = typer.Option("", "--name", help="Override the imported chart name."),
    description: str = typer.Option("", "--description", help="Chart description."),
    book: str = typer.Option("", "--book", help="Source book title."),
    page: int | None = typer.Option(None, "--page", help="Source page number."),
    tags: str = typer.Option("", "--tags", help="Comma-separated tags."),
    notes: str = typer.Option("", "--notes", help="Free-form chart notes."),
    part: str | None = typer.Option(
        None,
        "--part",
        help="MusicXML part id, 1-based index or name substring.",
    ),
    start_bar: int | None = typer.Option(
        None, "--start-bar", help="Keep bars from this 1-based bar onward."
    ),
    end_bar: int | None = typer.Option(
        None, "--end-bar", help="Keep bars up to this 1-based bar (inclusive)."
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile used to map drum notes."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Replace an existing chart with the same id.",
        metavar="",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Parse and display the chart without saving it.",
        metavar="",
    ),
) -> None:
    """Import a MusicXML/MXL, MIDI, ABC, ASCII tab or Guitar Pro chart file."""

    if page is not None and int(page) < 0:
        _fail(f"page must be >= 0, got {page!r}")
    kit = _load_profile_or_exit(profile)
    try:
        result = import_chart_file(
            path,
            kit,
            name=name,
            book=book,
            page=page,
            description=description,
            tags=_parse_tags(tags),
            notes=notes,
            part=part,
            start_bar=start_bar,
            end_bar=end_bar,
        )
    except (OSError, ValueError) as exc:
        _fail(str(exc))

    if dry_run:
        console.print("[cyan]dry run[/cyan]: chart not saved")
        console.print(render_chart_import(result.chart, result.warnings))
        return

    store = _open_store(db)
    try:
        try:
            saved = store.save_chart(result.chart, overwrite=bool(force))
        except ValueError as exc:
            _fail(str(exc))
        console.print(f"[green]saved[/green] chart {saved.id}")
        console.print(
            render_chart_import(
                saved,
                result.warnings,
                saved=True,
                saved_id=saved.id,
            )
        )
    finally:
        store.close()


@chart_app.command("list")
def chart_list(
    as_json: bool = typer.Option(
        False, "--json", help="Print the chart list as JSON.", metavar=""
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """List stored practice charts."""

    store = _open_store(db)
    try:
        charts = store.list_charts()
    finally:
        store.close()

    if as_json:
        typer.echo(json.dumps([chart.to_dict() for chart in charts], indent=2))
        return

    table = Table(
        title="Practice Charts",
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        padding=(0, 0),
    )
    table.add_column("ID", style="bold", no_wrap=True)
    table.add_column("Name", no_wrap=True)
    table.add_column("Bars", justify="right", no_wrap=True)
    table.add_column("Time", no_wrap=True)
    table.add_column("Events", justify="right", no_wrap=True)
    table.add_column("Source", style="dim", no_wrap=True)
    table.add_column("Book/Page", no_wrap=True)
    table.add_column("Tags", style="dim", no_wrap=True)
    for chart in charts:
        book_page = "—"
        if chart.book and chart.page is not None:
            book_page = f"{chart.book} p.{chart.page}"
        elif chart.book:
            book_page = chart.book
        elif chart.page is not None:
            book_page = f"p.{chart.page}"
        table.add_row(
            chart.id,
            chart.name,
            str(chart.bars),
            f"{chart.time_sig_num}/{chart.time_sig_den}",
            str(len(chart.events)),
            chart.source or "—",
            book_page,
            ", ".join(chart.tags),
        )
    if not charts:
        table.caption = "No charts stored"
    console.print(table)


@chart_app.command("show")
def chart_show(
    identifier: str = typer.Argument(..., help="Chart id or name."),
    fmt: str = typer.Option(
        "grid", "--format", help="Display format: 'grid', 'ascii' or 'json'."
    ),
    bar: int | None = typer.Option(
        None, "--bar", help="Show only one 1-based bar."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Show a stored chart as a Rich grid, ASCII tab or JSON."""

    fmt = (fmt or "").strip().lower()
    if fmt not in {"grid", "ascii", "json"}:
        _fail(f"unsupported show format {fmt!r}; expected 'grid', 'ascii' or 'json'")

    store = _open_store(db)
    try:
        chart = _get_chart_or_fail(store, identifier)
    finally:
        store.close()

    if bar is not None:
        try:
            chart = slice_chart(chart, int(bar))
        except ValueError as exc:
            _fail(str(exc))

    if fmt == "json":
        typer.echo(json.dumps(chart.to_dict(), indent=2))
        return
    if fmt == "ascii":
        try:
            typer.echo(emit_ascii_chart(chart), nl=False)
        except ValueError as exc:
            _fail(str(exc))
        return
    console.print(render_chart(chart))


@chart_app.command("edit")
def chart_edit(
    identifier: str = typer.Argument(..., help="Chart id or name."),
    from_file: Path | None = typer.Option(
        None,
        "--from-file",
        help="Read canonical JSON chart from a file ('-' for stdin).",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Edit a stored chart as canonical JSON (file, stdin or $EDITOR)."""

    store = _open_store(db)
    try:
        existing = _get_chart_or_fail(store, identifier)
        initial = json.dumps(existing.to_dict(), indent=2) + "\n"
        text = _read_text_input(
            from_file,
            initial,
            suffix=".json",
            empty_message="chart JSON input is empty",
        )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            _fail(f"invalid chart JSON: {exc}")
        if not isinstance(data, dict):
            _fail(f"chart JSON must be an object, got {type(data).__name__}")
        try:
            parsed = Chart.from_dict(data)
        except (TypeError, ValueError) as exc:
            _fail(f"invalid chart: {exc}")
        updated = replace(parsed, id=existing.id)
        try:
            saved = store.save_chart(updated, overwrite=True)
        except ValueError as exc:
            _fail(str(exc))
        console.print(f"[green]saved[/green] chart {saved.id}")
        console.print(render_chart(saved))
    finally:
        store.close()


@chart_app.command("delete")
def chart_delete(
    identifier: str = typer.Argument(..., help="Chart id or name."),
    yes: bool = typer.Option(
        False,
        "--yes",
        help="Confirm deletion without prompting.",
        metavar="",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Delete a stored chart."""

    if not yes:
        _fail("refusing to delete without --yes (pass --yes to confirm)")
    store = _open_store(db)
    try:
        try:
            deleted = store.delete_chart(identifier)
        except ValueError as exc:
            _fail(str(exc))
        if not deleted:
            _fail(f"chart not found: {identifier}")
        console.print(f"[green]deleted[/green] chart {identifier}")
    finally:
        store.close()


@chart_app.command("export")
def chart_export(
    identifier: str = typer.Argument(..., help="Chart id or name."),
    fmt: str = typer.Option(
        "ascii",
        "--format",
        help=(
            "Export format: 'ascii'/'txt', 'json', 'musicxml', 'midi' or 'abc'."
        ),
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Write the export to a file instead of stdout."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Export a stored chart as ASCII tab, JSON, MusicXML, MIDI or ABC."""

    fmt = (fmt or "").strip().lower()
    if fmt not in {"ascii", "txt", "text", "json", "musicxml", "midi", "abc"}:
        _fail(
            f"unsupported export format {fmt!r}; expected 'ascii', 'json', "
            "'musicxml', 'midi' or 'abc'"
        )

    if fmt == "midi" and out is None:
        _fail("midi export requires --out PATH")

    store = _open_store(db)
    try:
        chart = _get_chart_or_fail(store, identifier)
    finally:
        store.close()

    raw_bytes: bytes | None = None
    if fmt in {"ascii", "txt", "text"}:
        try:
            text = emit_ascii_chart(chart)
        except ValueError as exc:
            _fail(str(exc))
    elif fmt == "json":
        text = json.dumps(chart.to_dict(), indent=2) + "\n"
    elif fmt == "musicxml":
        try:
            text = emit_musicxml(chart)
        except ValueError as exc:
            _fail(str(exc))
        if not text.endswith("\n"):
            text += "\n"
    elif fmt == "abc":
        try:
            text = emit_abc_chart(chart)
        except ValueError as exc:
            _fail(str(exc))
        if not text.endswith("\n"):
            text += "\n"
    else:
        try:
            raw_bytes = emit_midi_chart(chart)
        except ValueError as exc:
            _fail(str(exc))
        text = ""

    if out is None:
        typer.echo(text, nl=False)
        return
    target = Path(out).expanduser()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if raw_bytes is not None:
            target.write_bytes(raw_bytes)
        else:
            target.write_text(
                text if text.endswith("\n") else text + "\n", encoding="utf-8"
            )
    except OSError as exc:
        _fail(f"cannot write export file: {exc}")
    console.print(f"[green]wrote[/green] {target}")


@app.command()
def devices(
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile used for port auto-detection."
    ),
) -> None:
    """List MIDI input/output ports and highlight the detected kit."""

    kit = _load_profile_or_exit(profile)
    inputs = list_input_ports()
    outputs = list_output_ports()

    try:
        detected_input = detect_port(inputs, kit) if inputs else None
    except ValueError:  # pragma: no cover - detect_port without preferred is safe
        detected_input = None
    try:
        detected_output = detect_port(outputs, kit) if outputs else None
    except ValueError:  # pragma: no cover - detect_port without preferred is safe
        detected_output = None

    console.print(
        render_devices_table(inputs, outputs, detected_input, detected_output)
    )
    if not inputs:
        console.print(f"[yellow]{_NO_PORT_HINT}[/yellow]")


@app.command()
def probe(
    port: str | None = typer.Option(
        None, "--port", help="MIDI input port name (auto-detected when omitted)."
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile mapping notes to pads."
    ),
    debounce_ms: float = typer.Option(
        0.0, "--debounce-ms", help="Suppress retriggers within this window."
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Stream a simulated drummer instead of hardware.",
        metavar="",
    ),
    count: int = typer.Option(
        0, "--count", min=0, help="Stop after this many events (0 = unlimited)."
    ),
    duration: float = typer.Option(
        0.0, "--duration", help="Stop after this many seconds (0 = unlimited)."
    ),
) -> None:
    """Stream raw MIDI events as they arrive (Ctrl+C to stop)."""

    duration = _validate_seconds(duration, "--duration")
    kit = _load_profile_or_exit(profile)
    source = _make_input_source(
        kit, port=port, mock=mock, debounce_ms=debounce_ms
    )
    _start_source_or_exit(source)

    started = time.monotonic()
    seen = 0
    console.print(
        Text(
            f"Listening on {source.port_name} "
            f"({kit.name}) — press Ctrl+C to stop",
            style="dim",
        )
    )
    try:
        while True:
            event = source.poll(timeout=0.05)
            if event is not None:
                console.print(render_probe_event(event))
                seen += 1
                if count and seen >= count:
                    break
            if duration > 0 and time.monotonic() - started >= duration:
                break
    except KeyboardInterrupt:
        console.print("[dim]stopped[/dim]")
    finally:
        source.stop()

    if count and seen < count:
        console.print(
            f"[yellow]only {seen} event(s) arrived before the stream ended[/yellow]"
        )


@app.command()
def calibrate(
    bpm: float = typer.Option(100.0, "--bpm", help="Metronome tempo in BPM."),
    clicks: int = typer.Option(
        8, "--clicks", min=1, help="Number of metronome clicks to play."
    ),
    pad: str = typer.Option(
        "snare",
        "--pad",
        help="Pad group or pad name to listen to (e.g. 'snare' or 'snare_head').",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Run a hardware-free check with simulated hits.",
        metavar="",
    ),
    mock_latency_ms: float = typer.Option(
        25.0, "--mock-latency-ms", help="Simulated input latency for --mock."
    ),
    mock_jitter_ms: float = typer.Option(
        2.0, "--mock-jitter-ms", help="Simulated timing jitter for --mock."
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic mock RNG seed."),
    port: str | None = typer.Option(
        None, "--port", help="MIDI input port name (auto-detected when omitted)."
    ),
    midi_out: str | None = typer.Option(
        None, "--midi-out", help="MIDI output port for the metronome click."
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile mapping notes to pads."
    ),
    save: bool = typer.Option(
        False,
        "--save",
        help="Store the recommended offset as the default for monitor/drill.",
        metavar="",
    ),
) -> None:
    """Measure raw input latency by playing along with metronome clicks."""

    bpm = _validate_bpm(bpm)
    if clicks < 1:
        _fail(f"--clicks must be >= 1, got {clicks!r}")
    if not math.isfinite(mock_latency_ms):
        _fail(f"--mock-latency-ms must be finite, got {mock_latency_ms!r}")
    if not math.isfinite(mock_jitter_ms) or mock_jitter_ms < 0.0:
        _fail(f"--mock-jitter-ms must be non-negative, got {mock_jitter_ms!r}")

    kit = _load_profile_or_exit(profile)
    beat_ms = 60_000.0 / bpm
    # Never accept a hit from a neighbouring click at fast tempos.
    tolerance_ms = min(80.0, 0.45 * beat_ms)

    if mock:
        origin_ns = 1_000_000_000
        click_ns = [
            origin_ns + int(round(index * 60_000_000_000.0 / bpm))
            for index in range(int(clicks))
        ]
        rng = random.Random(seed)
        hit_ns = [
            click
            + int(
                round(
                    (
                        mock_latency_ms
                        + rng.gauss(0.0, float(mock_jitter_ms))
                    )
                    * 1_000_000.0
                )
            )
            for click in click_ns
        ]
        result = estimate_latency_offset(
            click_ns, hit_ns, tolerance_ms=tolerance_ms
        )
    else:
        resolved = _resolve_output_port(kit, midi_out)
        if resolved is None:
            _fail(
                "calibration needs the metronome output. Connect a MIDI output "
                "port (or pass [bold]--midi-out[/bold]); for a hardware-free "
                "check run [bold]drum-bench calibrate --mock[/bold]."
            )

        sender = MidiOutputSender(port_name=resolved, enabled=True)
        try:
            if not sender.available:
                _fail(
                    f"cannot open MIDI output {resolved!r}"
                    + (f": {sender.last_error}" if sender.last_error else "")
                    + ". For a hardware-free check run "
                    "[bold]drum-bench calibrate --mock[/bold]."
                )

            source = MidiListener(kit, port_name=port, latency_offset_ms=0.0)
            _start_source_or_exit(source)
            scheduler = HybridCueScheduler(sender)
            try:
                origin_ns = time.perf_counter_ns() + 200_000_000
                beat_ns = 60_000_000_000.0 / bpm
                click_ns = [
                    origin_ns + int(round(index * beat_ns))
                    for index in range(int(clicks))
                ]
                scheduler.schedule(
                    [(click, CLICK_NOTE, 108) for click in click_ns]
                )
                last_click_ns = click_ns[-1]
                deadline_ns = last_click_ns + 300_000_000

                hit_ns = []
                try:
                    while True:
                        now_ns = time.perf_counter_ns()
                        for event in source.drain():
                            if (
                                isinstance(event, HitEvent)
                                and _hit_matches_pad(event, pad)
                                and event.timestamp_ns <= deadline_ns
                            ):
                                hit_ns.append(event.timestamp_ns)
                        if now_ns >= deadline_ns:
                            break
                        time.sleep(0.005)
                except KeyboardInterrupt:
                    console.print("[dim]calibration stopped early[/dim]")

                result = estimate_latency_offset(
                    click_ns, hit_ns, tolerance_ms=tolerance_ms
                )
            finally:
                scheduler.stop()
                source.stop()
        finally:
            sender.close()

    console.print(render_calibration_report(result, kit.name, pad))

    if save:
        if result.recommended_offset_ms is None:
            console.print(
                "[yellow]nothing saved:[/yellow] no latency recommendation yet"
            )
        else:
            try:
                settings_path = set_latency_offset_ms(result.recommended_offset_ms)
            except (OSError, ValueError) as exc:
                _fail(f"cannot save latency offset: {exc}")
            console.print(
                f"[green]saved[/green] latency offset "
                f"{result.recommended_offset_ms:+.1f} ms → {settings_path}"
            )


# ---------------------------------------------------------------------------
# Session commands
# ---------------------------------------------------------------------------
@app.command()
def monitor(
    port: str | None = typer.Option(
        None, "--port", help="MIDI input port name (auto-detected when omitted)."
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile mapping notes to pads."
    ),
    record_raw: bool = typer.Option(
        False,
        "--record-raw",
        help="Persist every raw MIDI event with the session.",
        metavar="",
    ),
    raw_cc_deadband: int = typer.Option(
        2,
        "--raw-cc-deadband",
        min=0,
        help="Ignore recorded CC moves smaller than this (0 stores every CC).",
    ),
    debounce_ms: float = typer.Option(
        0.0, "--debounce-ms", help="Suppress retriggers within this window."
    ),
    latency_offset_ms: float | None = typer.Option(
        None,
        "--latency-offset-ms",
        help="Shift input timestamps for pad latency "
        "(default: the stored calibration offset).",
    ),
    fatigue_window_s: float = typer.Option(
        60.0, "--fatigue-window-s", help="Rolling fatigue-analysis window in seconds."
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Use the simulated drummer instead of hardware.",
        metavar="",
    ),
    bpm: float = typer.Option(
        110.0, "--bpm", help="Simulated drummer tempo in BPM (used with --mock)."
    ),
    no_tui: bool = typer.Option(
        False,
        "--no-tui",
        help="Run headless and print progress instead of the TUI.",
        metavar="",
    ),
    stage: bool = typer.Option(
        False,
        "--stage",
        help="Start in distraction-free stage mode (toggle with 's').",
        metavar="",
    ),
    gestures: bool = typer.Option(
        False,
        "--gestures/--no-gestures",
        help="Enable hands-free pad gesture controls.",
        metavar="",
    ),
    duration: float = typer.Option(
        0.0, "--duration", help="Headless run length in seconds (0 = until Ctrl+C)."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Live free-play telemetry: pad heatmap, dynamics, tempo and fatigue."""

    duration = _validate_seconds(duration, "--duration")
    bpm = _validate_bpm(bpm)
    latency_offset = _resolve_latency_offset(latency_offset_ms)
    kit = _load_profile_or_exit(profile)
    engine = MonitorEngine(
        kit,
        record_raw=record_raw,
        fatigue_window_s=max(1.0, float(fatigue_window_s)),
        raw_cc_deadband=raw_cc_deadband,
    )
    source = _make_input_source(
        kit,
        port=port,
        mock=mock,
        debounce_ms=debounce_ms,
        latency_offset_ms=latency_offset,
        bpm=bpm,
    )
    store = _open_store(db)

    try:
        if not no_tui:
            from drum_bench.ui.tui import MonitorApp

            monitor_app = MonitorApp(
                engine,
                source,
                store=store,
                stage=bool(stage),
                gestures=bool(gestures),
            )
            monitor_app.run()
            if monitor_app.final_summary is not None:
                console.print(
                    render_session_summary(
                        monitor_app.final_summary,
                        monitor_app.final_pad_stats or (),
                    )
                )
            return

        _start_source_or_exit(source)
        deadline = time.monotonic() + duration if duration > 0 else None
        next_report = time.monotonic() + 1.0
        console.print(
            Text(
                f"Monitoring {source.port_name} ({kit.name}) — "
                f"{'headless' if no_tui else 'TUI'}",
                style="dim",
            )
        )
        try:
            while True:
                events = source.drain()
                for event in events:
                    engine.ingest(event)
                    console.print(render_probe_event(event))

                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    break
                if now >= next_report:
                    snapshot = engine.snapshot()
                    console.print(
                        Text(
                            f"{snapshot.elapsed_s:6.1f}s · hits {snapshot.total_hits} · "
                            f"bpm {snapshot.estimated_bpm or '—'} · "
                            f"chokes {snapshot.choke_count}",
                            style="dim",
                        )
                    )
                    next_report = now + 1.0
                time.sleep(0.01)
        except KeyboardInterrupt:
            console.print("[dim]stopped[/dim]")
        finally:
            source.stop()

        summary, pad_stats = engine.finalize(store=store)
        console.print(render_session_summary(summary, pad_stats))
    finally:
        store.close()


@app.command()
def drill(
    pattern: str = typer.Option(
        "paradiddle", "--pattern", help="Built-in drill pattern name."
    ),
    chart: str | None = typer.Option(
        None,
        "--chart",
        help="Stored practice chart name or id (overrides --pattern).",
    ),
    section: str | None = typer.Option(
        None,
        "--section",
        help="Bar section to drill, e.g. '1-2' or '3' (1-based inclusive).",
    ),
    bpm: float = typer.Option(100.0, "--bpm", help="Starting tempo in BPM."),
    bars: int = typer.Option(4, "--bars", min=1, help="Bars per cycle."),
    level: int = typer.Option(1, "--level", min=1, help="Starting difficulty level."),
    click_beats: str = typer.Option(
        "all",
        "--click-beats",
        help="Click beats: 'all', a list ('1,3') or an inclusive range ('1-3').",
    ),
    click_subdivisions: int = typer.Option(
        1, "--click-subdivisions", min=1, max=8, help="Clicks per beat (1-8)."
    ),
    gap_click: bool = typer.Option(
        False,
        "--gap-click/--no-gap-click",
        help="Click one bar, stay silent for the next (gap-click practice).",
        metavar="",
    ),
    adaptive: bool = typer.Option(
        True,
        "--adaptive/--no-adaptive",
        help="Let tight bars raise the tempo/level automatically.",
        metavar="",
    ),
    play_along: bool = typer.Option(
        False,
        "--play-along",
        help="Skip the call phase and play with the click.",
        metavar="",
    ),
    port: str | None = typer.Option(
        None, "--port", help="MIDI input port name (auto-detected when omitted)."
    ),
    midi_out: str | None = typer.Option(
        None, "--midi-out", help="MIDI output port for cue/click notes."
    ),
    no_midi_out: bool = typer.Option(
        False,
        "--no-midi-out",
        help="Never send cue/click notes.",
        metavar="",
    ),
    latency_offset_ms: float | None = typer.Option(
        None,
        "--latency-offset-ms",
        help="Shift input timestamps for pad latency "
        "(default: the stored calibration offset).",
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile mapping notes to pads."
    ),
    record_raw: bool = typer.Option(
        False,
        "--record-raw",
        help="Persist every raw MIDI event with the session.",
        metavar="",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Use a simulated drummer for call/response.",
        metavar="",
    ),
    no_tui: bool = typer.Option(
        False,
        "--no-tui",
        help="Run headless cycles and print results.",
        metavar="",
    ),
    stage: bool = typer.Option(
        False,
        "--stage",
        help="Start in distraction-free stage mode (toggle with 's').",
        metavar="",
    ),
    gestures: bool = typer.Option(
        False,
        "--gestures/--no-gestures",
        help="Enable hands-free pad gesture controls.",
        metavar="",
    ),
    cycles: int = typer.Option(
        1, "--cycles", min=1, help="Headless cycle count (ignored with the TUI)."
    ),
    seed: int | None = typer.Option(
        None, "--seed", help="Optional RNG seed for procedural patterns and --mock."
    ),
    note: str = typer.Option("", "--note", help="Session note stored with the session."),
    next_step: str = typer.Option(
        "", "--next", help="Practice handoff note for the next session."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Adaptive call/response drill with live timing and progression scores."""

    loaded_chart: Chart | None = None
    if chart is not None:
        loaded_chart = _load_chart_or_fail(db, chart)
        try:
            probe = compile_chart(loaded_chart, level=int(level))
        except ValueError as exc:
            _fail(str(exc))
    else:
        valid = list_patterns()
        if pattern not in valid:
            _fail(
                f"unknown pattern {pattern!r}. Valid patterns: {', '.join(valid)}"
            )
        try:
            probe = generate_pattern(pattern, bars=1, level=int(level))
        except ValueError as exc:
            _fail(str(exc))

    bpm = _validate_bpm(bpm)
    kit = _load_profile_or_exit(profile)
    latency_offset = _resolve_latency_offset(latency_offset_ms)

    total_bars = loaded_chart.bars if loaded_chart is not None else max(1, int(bars))
    try:
        section_range = _parse_section(section, total_bars)
    except ValueError as exc:
        _fail(str(exc))

    try:
        denominator = probe.time_sig_den if probe.time_sig_den > 0 else 4
        beats_per_bar = max(
            1, int(round(probe.time_sig_num * (4.0 / denominator)))
        )
        click_pattern = ClickPattern(
            beats=_parse_click_beats(click_beats, beats_per_bar),
            subdivisions_per_beat=int(click_subdivisions),
            click_bars=1,
            gap_bars=1 if gap_click else 0,
        )
    except ValueError as exc:
        _fail(str(exc))

    config = DrillConfig(
        pattern_name=loaded_chart.name if loaded_chart is not None else pattern,
        bpm=float(bpm),
        bars=int(bars),
        level=int(level),
        adaptive=bool(adaptive),
        play_along=bool(play_along),
        record_raw=bool(record_raw),
        seed=seed,
        click=click_pattern,
        chart=loaded_chart,
        chart_id=(
            (loaded_chart.id or None) if loaded_chart is not None else None
        ),
        section_start_bar=section_range[0] if section_range is not None else None,
        section_end_bar=section_range[1] if section_range is not None else None,
    )
    try:
        engine = DrillEngine(kit, config=config, notes=note, next_step=next_step)
    except ValueError as exc:
        _fail(str(exc))

    mock_config = MockDrummerConfig(
        bpm=float(bpm),
        jitter_ms=6.0,
        realtime=True,
        seed=seed if seed is not None else 42,
    )

    if mock or no_midi_out:
        sender = MidiOutputSender(port_name=None, enabled=False)
    else:
        resolved = _resolve_output_port(kit, midi_out)
        sender = MidiOutputSender(port_name=resolved, enabled=resolved is not None)
        if resolved is None and not no_midi_out:
            console.print(
                "[yellow]warning:[/yellow] no MIDI output port found; "
                "cue/click playback disabled"
            )

    store = _open_store(db)
    source: MidiListener | MockMidiSource | None = None

    try:
        if not no_tui:
            from drum_bench.ui.tui import DrillApp

            if not mock:
                source = _make_input_source(
                    kit,
                    port=port,
                    mock=False,
                    latency_offset_ms=latency_offset,
                )
            drill_app = DrillApp(
                engine,
                source=source,
                midi_out=sender,
                store=store,
                mock_mode=bool(mock),
                mock_config=mock_config,
                stage=bool(stage),
                gestures=bool(gestures),
            )
            drill_app.run()
            if drill_app.final_summary is not None:
                console.print(
                    render_session_summary(
                        drill_app.final_summary,
                        drill_app.final_pad_stats or (),
                        drill_app.final_drill_bars or (),
                    )
                )
            return

        if not mock:
            source = _make_input_source(
                kit,
                port=port,
                mock=False,
                latency_offset_ms=latency_offset,
            )
            _start_source_or_exit(source)

        try:
            _run_drill_cycles(
                engine,
                int(cycles),
                mock=bool(mock),
                mock_config=mock_config,
                source=source,
                sender=sender,
            )
        except KeyboardInterrupt:
            console.print("[dim]stopped early[/dim]")
        finally:
            if source is not None:
                source.stop()
            sender.close()

        summary, pad_stats, drill_bars = engine.finalize(store=store)
        console.print(render_session_summary(summary, pad_stats, drill_bars))
    finally:
        store.close()


@app.command()
def ladder(
    pattern: str = typer.Option(
        "paradiddle", "--pattern", help="Built-in drill pattern name."
    ),
    chart: str | None = typer.Option(
        None,
        "--chart",
        help="Stored practice chart name or id (overrides --pattern).",
    ),
    section: str | None = typer.Option(
        None,
        "--section",
        help="Bar section to drill, e.g. '1-2' or '3' (1-based inclusive).",
    ),
    start_bpm: float = typer.Option(
        60.0, "--start-bpm", help="First ladder tempo in BPM."
    ),
    step: float = typer.Option(
        5.0, "--step", help="Tempo increase between rungs in BPM."
    ),
    max_bpm: float = typer.Option(
        240.0, "--max-bpm", help="Highest tempo the ladder may try."
    ),
    bars: int = typer.Option(2, "--bars", min=1, help="Bars per rung."),
    level: int = typer.Option(1, "--level", min=1, help="Difficulty level."),
    clean_accuracy: float = typer.Option(
        90.0,
        "--clean-accuracy",
        min=0.0,
        max=100.0,
        help="Minimum accuracy percentage for a clean rung.",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Use a simulated drummer instead of hardware.",
        metavar="",
    ),
    port: str | None = typer.Option(
        None, "--port", help="MIDI input port name (auto-detected when omitted)."
    ),
    midi_out: str | None = typer.Option(
        None, "--midi-out", help="MIDI output port for cue/click notes."
    ),
    no_midi_out: bool = typer.Option(
        False,
        "--no-midi-out",
        help="Never send cue/click notes.",
        metavar="",
    ),
    latency_offset_ms: float = typer.Option(
        0.0, "--latency-offset-ms", help="Shift input timestamps for pad latency."
    ),
    profile: str = typer.Option(
        DEFAULT_PROFILE, "--profile", help="Kit profile mapping notes to pads."
    ),
    seed: int | None = typer.Option(
        None, "--seed", help="Optional RNG seed for procedural patterns and --mock."
    ),
    mock_jitter_ms: float = typer.Option(
        10.0,
        "--mock-jitter-ms",
        help="Base mock timing jitter; scaled by rung BPM so the ladder terminates.",
    ),
    max_rungs: int = typer.Option(
        64, "--max-rungs", min=1, help="Safety cap on the number of tempos tried."
    ),
    play_along: bool = typer.Option(
        True,
        "--play-along/--no-play-along",
        help="Play with the click; --no-play-along inserts the call phase.",
        metavar="",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Find the fastest tempo where a pattern stays clean.

    Each rung plays a fresh drill cycle at an increasing tempo and is scored
    with the same tight/good/miss rules as the drill command.  The ladder stops
    at the first rung below --clean-accuracy (or when --max-bpm / --max-rungs
    is reached).  Results are printed but never persisted.

    Mock jitter scales with the rung tempo (jitter * rung / start), which keeps
    the simulated ladder deterministic and makes it terminate at a musically
    plausible tempo instead of running to --max-rungs.
    """

    loaded_chart: Chart | None = None
    if chart is not None:
        loaded_chart = _load_chart_or_fail(db, chart)
    else:
        valid = list_patterns()
        if pattern not in valid:
            _fail(
                f"unknown pattern {pattern!r}. Valid patterns: {', '.join(valid)}"
            )

    start_bpm = _validate_bpm(start_bpm)
    step = _validate_bpm(step)
    max_bpm = _validate_bpm(max_bpm)
    if max_bpm < start_bpm:
        _fail(
            f"--max-bpm must be >= --start-bpm, got {max_bpm:.0f} < {start_bpm:.0f}"
        )
    if not math.isfinite(clean_accuracy) or not 0.0 <= clean_accuracy <= 100.0:
        _fail(
            "--clean-accuracy must be between 0 and 100, "
            f"got {clean_accuracy!r}"
        )
    if not math.isfinite(mock_jitter_ms) or mock_jitter_ms < 0.0:
        _fail(
            f"--mock-jitter-ms must be non-negative, got {mock_jitter_ms!r}"
        )

    total_bars = loaded_chart.bars if loaded_chart is not None else max(1, int(bars))
    try:
        section_range = _parse_section(section, total_bars)
    except ValueError as exc:
        _fail(str(exc))
    display_name = loaded_chart.name if loaded_chart is not None else pattern

    kit = _load_profile_or_exit(profile)

    if mock or no_midi_out:
        sender = MidiOutputSender(port_name=None, enabled=False)
    else:
        resolved = _resolve_output_port(kit, midi_out)
        sender = MidiOutputSender(port_name=resolved, enabled=resolved is not None)
        if resolved is None:
            console.print(
                "[yellow]warning:[/yellow] no MIDI output port found; "
                "cue/click playback disabled"
            )

    source: MidiListener | MockMidiSource | None = None
    cue_scheduler: HybridCueScheduler | None = None
    rung_bars: list[tuple[float, list[DrillBarResult]]] = []
    safety_limit = False
    current_bpm = start_bpm

    try:
        if not mock:
            source = _make_input_source(
                kit,
                port=port,
                mock=False,
                latency_offset_ms=latency_offset_ms,
            )
            _start_source_or_exit(source)
            cue_scheduler = HybridCueScheduler(sender)

        while True:
            config = DrillConfig(
                pattern_name=display_name,
                bpm=current_bpm,
                min_bpm=current_bpm,
                max_bpm=current_bpm,
                bars=int(bars),
                level=int(level),
                adaptive=False,
                play_along=bool(play_along),
                seed=seed,
                click=ClickPattern(),
                chart=loaded_chart,
                chart_id=(
                    (loaded_chart.id or None)
                    if loaded_chart is not None
                    else None
                ),
                section_start_bar=(
                    section_range[0] if section_range is not None else None
                ),
                section_end_bar=(
                    section_range[1] if section_range is not None else None
                ),
            )
            try:
                engine = DrillEngine(kit, config=config)
            except ValueError as exc:
                _fail(str(exc))

            if mock:
                rung_config = MockDrummerConfig(
                    bpm=current_bpm,
                    jitter_ms=float(mock_jitter_ms)
                    * (current_bpm / float(start_bpm)),
                    realtime=True,
                    seed=seed if seed is not None else 42,
                )
                rung_result = _run_ladder_rung_mock(engine, rung_config)
            else:
                assert source is not None, "live ladder requires an input source"
                rung_result = _run_ladder_rung_live(engine, source, cue_scheduler)

            rung_bars.append((current_bpm, rung_result))
            interim = summarize_ladder(
                display_name,
                start_bpm,
                step,
                max_bpm,
                rung_bars,
                clean_accuracy=clean_accuracy,
            )
            if not interim.rungs[-1].clean:
                break

            following = next_bpm(current_bpm, step, max_bpm)
            if following is None:
                break
            if len(rung_bars) >= int(max_rungs):
                safety_limit = True
                break
            current_bpm = following
    except KeyboardInterrupt:
        console.print("[dim]stopped early[/dim]")
    finally:
        if source is not None:
            source.stop()
        if cue_scheduler is not None:
            cue_scheduler.stop()
        sender.close()

    if not rung_bars:
        return

    result = summarize_ladder(
        display_name,
        start_bpm,
        step,
        max_bpm,
        rung_bars,
        clean_accuracy=clean_accuracy,
    )
    if safety_limit:
        result = replace(result, stopped_reason="safety_limit")
    console.print(render_ladder_report(result))


@app.command()
def compare(
    reference: Path = typer.Option(
        ...,
        "--reference",
        help="Reference drum MIDI file (song stem, Guitar Pro export, ADTOF output).",
    ),
    session: str = typer.Option(
        "latest", "--session", help="Session id to compare, or 'latest'."
    ),
    tolerance_ms: float = typer.Option(
        120.0, "--tolerance-ms", help="Maximum deviation that still matches a stroke."
    ),
    offset_ms: float | None = typer.Option(
        None,
        "--offset-ms",
        help="Shift the take if recording started before the reference part "
        "(default: estimate the offset from the onsets).",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Score a recorded take against a reference drum part."""

    if not math.isfinite(tolerance_ms) or tolerance_ms <= 0.0:
        _fail(f"--tolerance-ms must be positive, got {tolerance_ms!r}")

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        try:
            profile = load_profile(summary.profile)
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc))

        events = store.load_raw_events(summary.session_id, profile)
        hits = [event for event in events if isinstance(event, HitEvent)]
        if not hits:
            _fail(
                "this session has no raw events; re-record with "
                "[bold]--record-raw[/bold] to compare a take"
            )

        try:
            ref_hits = load_reference_midi(reference, profile)
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc))
        if not ref_hits:
            _fail(f"no drum notes recognised in {reference} with profile {profile.name!r}")

        report = compare_take_to_reference(
            ref_hits,
            hits,
            tolerance_ms=tolerance_ms,
            start_offset_s=None if offset_ms is None else offset_ms / 1000.0,
        )
        console.print(render_comparison(report, summary, reference.name))
    finally:
        store.close()


@app.command()
def sticking(
    session: str = typer.Option(
        "latest", "--session", help="Session id to analyse, or 'latest'."
    ),
    left_handed: bool = typer.Option(
        False, "--left-handed", help="Mirror the anatomical priors for a left-handed player."
    ),
    fit: bool = typer.Option(
        True,
        "--fit/--no-fit",
        help="Fit hand priors from stored drill sessions instead of using defaults.",
        metavar="",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Infer which hand played each stroke and show per-pad hand usage."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        profile = None
        try:
            profile = load_profile(summary.profile)
        except (FileNotFoundError, ValueError):
            profile = None

        events = store.load_raw_events(summary.session_id, profile)
        hits = [event for event in events if isinstance(event, HitEvent)]
        if not hits:
            _fail(
                "this session has no raw events; re-record with "
                "[bold]--record-raw[/bold] to infer sticking"
            )

        model = StickingModel.for_left_handed() if left_handed else StickingModel()
        fitted = None
        if fit:
            samples = store.load_sticking_samples()
            if samples:
                fitted = fit_sticking_model(samples, base=model)
                model = fitted.model

        inference = infer_sticking(hits, model)
        by_pad = summarize_by_pad(hits, inference)
        console.print(
            render_sticking_report(
                summary,
                inference,
                by_pad,
                left_handed=left_handed,
                fitted=fitted,
            )
        )
    finally:
        store.close()


@app.command()
def doctor(
    session: str = typer.Option(
        "latest",
        "--session",
        help="Session id to inspect, or 'latest' for the most recent one.",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Diagnose kit health: retriggers, bleed pads and hi-hat pedal travel."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        profile = None
        try:
            profile = load_profile(summary.profile)
        except (FileNotFoundError, ValueError):
            profile = None

        events = store.load_raw_events(summary.session_id, profile)
        hits = [event for event in events if isinstance(event, HitEvent)]
        report = analyze_session_health(
            hits,
            events,
            record["pad_stats"],
            hihat_cc=profile.hihat_cc if profile is not None else 4,
            positional_cc=(
                profile.positional_cc
                if profile is not None and profile.positional_cc is not None
                else 16
            ),
            hihat_cc_max=profile.hihat_cc_max if profile is not None else 127,
        )
        console.print(render_health_report(summary, report))
    finally:
        store.close()


@app.command()
def prescribe(
    session: str = typer.Option(
        "latest",
        "--session",
        help="Session id to base the plan on, or 'latest'.",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Turn a recorded session into a concrete practice plan."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        profile = None
        try:
            profile = load_profile(summary.profile)
        except (FileNotFoundError, ValueError):
            profile = None

        events = store.load_raw_events(summary.session_id, profile)
        hits = [event for event in events if isinstance(event, HitEvent)]
        report = analyze_session_health(
            hits,
            events,
            record["pad_stats"],
            hihat_cc=profile.hihat_cc if profile is not None else 4,
            positional_cc=(
                profile.positional_cc
                if profile is not None and profile.positional_cc is not None
                else 16
            ),
            hihat_cc_max=profile.hihat_cc_max if profile is not None else 127,
        )
        if hits:
            dynamics = compute_dynamic_metrics(hits)
        else:
            dynamics = None
        plan = build_practice_plan(summary, report, dynamics)
        console.print(render_practice_plan(plan))
    finally:
        store.close()


@app.command()
def report(
    session: str = typer.Option(
        "latest", "--session", help="Session id to analyse, or 'latest'."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Show per-bar timing errors and recurring mistakes for a drill session."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        bars = record["drill_bars"]
        hits = store.load_drill_hits(summary.session_id)
        if not bars and not hits:
            console.print(
                "[dim]session has no drill data (record a drill session first)[/dim]"
            )
            return

        drill_report = build_drill_report(summary.session_id, bars, hits)
        console.print(render_drill_report(drill_report, summary))
    finally:
        store.close()


@app.command()
def dynamics(
    session: str = typer.Option(
        "latest", "--session", help="Session id to analyse, or 'latest'."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Show accent/tap velocity separation per pad for a recorded session."""

    store = _open_store(db)
    try:
        record = _load_session_record(store, session)
        summary = record["summary"]
        profile = None
        try:
            profile = load_profile(summary.profile)
        except (FileNotFoundError, ValueError):
            profile = None

        events = store.load_raw_events(summary.session_id, profile)
        hits = [event for event in events if isinstance(event, HitEvent)]
        if not hits:
            _fail(
                "this session has no raw hits; re-record with "
                "[bold]--record-raw[/bold] to analyse dynamics"
            )

        metrics = compute_dynamic_metrics(hits)
        splits = compute_accent_tap_by_pad(hits)
        console.print(render_dynamics_report(summary, metrics, splits))
    finally:
        store.close()


@app.command()
def bests(
    last: str = typer.Option(
        "all", "--last", help="Time window such as 7d, 24h, 90m, 2w, or 'all'."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Show personal bests, clean-bar streaks and practice-day streaks."""

    window: str | None
    if last.strip().lower() == "all":
        window = None
    else:
        try:
            parse_duration_window(last)
        except ValueError as exc:
            _fail(str(exc))
        window = last

    store = _open_store(db)
    try:
        sessions = store.list_sessions(last=window, limit=None)
        if not sessions:
            console.print("[dim]no sessions recorded yet[/dim]")
            return

        history = []
        for summary in reversed(sessions):
            record = store.get_session(summary.session_id)
            bars = tuple(record["drill_bars"]) if record is not None else ()
            history.append((summary, bars))

        records = build_records(history)
        window_label = "all time" if window is None else f"last {last}"
        console.print(render_records_report(records, window_label=window_label))
    finally:
        store.close()


@app.command()
def stats(
    last: str = typer.Option(
        "7d", "--last", help="Time window such as 7d, 24h, 90m, 2w, or 'all'."
    ),
    mode: str | None = typer.Option(
        None, "--mode", help="Restrict to 'monitor' or 'drill' sessions."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Aggregate KPIs and trends across recorded sessions."""

    window: str | None
    if last.strip().lower() == "all":
        window = None
    else:
        try:
            parse_duration_window(last)
        except ValueError as exc:
            _fail(str(exc))
        window = last
    if mode is not None and mode not in VALID_MODES:
        _fail(f"invalid mode {mode!r}; expected one of: {', '.join(VALID_MODES)}")

    store = _open_store(db)
    try:
        try:
            report = store.aggregate_stats(last=window, mode=mode)
        except ValueError as exc:
            _fail(str(exc))

        if int(report.get("session_count") or 0) == 0:
            scope = f"mode {mode!r}" if mode else "any mode"
            window_desc = "all time" if window is None else f"the last {last}"
            console.print(
                f"[dim]no sessions recorded in {window_desc} ({scope})[/dim]"
            )
            return
        console.print(render_stats_report(report, window_label=last))
    finally:
        store.close()


@app.command()
def export(
    session_id: str = typer.Argument(..., help="Session id to export."),
    fmt: str = typer.Option(
        "json", "--format", help="Export format: 'json' or 'jsonl'."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Output path (required for jsonl, optional for json)."
    ),
    raw: bool = typer.Option(
        True,
        "--raw/--no-raw",
        help="Include raw MIDI events in JSON exports.",
        metavar="",
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Session database path (defaults to the XDG data dir)."
    ),
) -> None:
    """Export one recorded session as JSON or JSON lines."""

    fmt = (fmt or "").strip().lower()
    if fmt not in {"json", "jsonl"}:
        _fail(f"unsupported export format {fmt!r}; expected 'json' or 'jsonl'")
    if fmt == "jsonl" and out is None:
        _fail("jsonl export requires --out PATH")

    store = _open_store(db)
    try:
        if fmt == "json":
            try:
                text = store.export_session_json(
                    session_id, out_path=out, include_raw=bool(raw)
                )
            except KeyError:
                _fail(f"session not found: {session_id}")
            except OSError as exc:
                _fail(f"cannot write export file: {exc}")
            if out is None:
                typer.echo(text)
            else:
                console.print(f"[green]wrote[/green] {Path(out).expanduser()}")
            return

        assert out is not None
        try:
            count = store.export_session_jsonl(session_id, out_path=out)
        except KeyError:
            _fail(f"session not found: {session_id}")
        except OSError as exc:
            _fail(f"cannot write export file: {exc}")
        console.print(
            f"[green]wrote[/green] {Path(out).expanduser()} ({count} line(s))"
        )
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover - manual invocation only
    app()
