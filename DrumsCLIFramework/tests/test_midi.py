"""Tests for MIDI parsing, clocks, pattern generation and the mock drummer."""

from __future__ import annotations

import time
from types import SimpleNamespace

import mido
import pytest

import drum_bench.midi.clock as clock_module
import drum_bench.midi.listener as listener_module
from drum_bench.midi import (
    HybridClock,
    MidiListener,
    MidiOutputSender,
    MidiParser,
    MockDrummerConfig,
    MockMidiSource,
    build_grid_slots,
    compute_step_timestamps_ns,
    detect_port,
    generate_drill_response,
    generate_monitor_stream,
    generate_pattern,
    list_input_ports,
    list_output_ports,
    list_patterns,
    mido_msg_to_frame,
)
from drum_bench.models import (
    ChokeEvent,
    DrillPattern,
    HitEvent,
    KitProfile,
    PedalEvent,
    RawMidiFrame,
)
from drum_bench.profiles import load_profile, parse_profile_dict

INVERTED_PROFILE = parse_profile_dict(
    {
        "name": "inverted_kit",
        "description": "test kit with inverted hi-hat",
        "device_match": ["Inverted"],
        "hihat_cc": 4,
        "hihat_invert": True,
        "positional_cc": 16,
        "choke_aftertouch": True,
        "notes": {
            38: {"pad": "snare_head", "group": "snare", "zone": "head"},
            42: {"pad": "hihat_closed", "group": "hihat", "zone": "closed"},
            49: {"pad": "crash1_bow", "group": "crash1", "zone": "bow"},
        },
    }
)

PATTERN_NAMES = (
    "single_stroke",
    "double_stroke",
    "paradiddle",
    "paradiddle_diddle",
    "polyrhythm_3_2",
    "polyrhythm_5_4",
    "syncopated_groove",
)


@pytest.fixture(scope="module")
def roland() -> KitProfile:
    return load_profile("roland_default")


@pytest.fixture(scope="module")
def alesis() -> KitProfile:
    return load_profile("alesis_nitro")


def frame(
    timestamp_ns: int,
    msg_type: str,
    *,
    note: int | None = None,
    velocity: int | None = None,
    control: int | None = None,
    value: int | None = None,
    channel: int = 9,
) -> RawMidiFrame:
    return RawMidiFrame(
        timestamp_ns=timestamp_ns,
        msg_type=msg_type,
        note=note,
        velocity=velocity,
        control=control,
        value=value,
        channel=channel,
    )


# ---------------------------------------------------------------------------
# mido.Message conversion
# ---------------------------------------------------------------------------


def test_mido_msg_to_frame_note_on() -> None:
    msg = mido.Message("note_on", note=38, velocity=101, channel=9)
    converted = mido_msg_to_frame(msg, 123_456)
    assert converted == RawMidiFrame(
        timestamp_ns=123_456,
        msg_type="note_on",
        note=38,
        velocity=101,
        channel=9,
    )


def test_mido_msg_to_frame_note_off_and_control_change() -> None:
    note_off = mido_msg_to_frame(
        mido.Message("note_off", note=42, velocity=0, channel=9), 10
    )
    assert note_off is not None
    assert note_off.msg_type == "note_off"
    assert note_off.note == 42
    assert note_off.velocity == 0

    cc = mido_msg_to_frame(
        mido.Message("control_change", control=4, value=97, channel=9), 11
    )
    assert cc == RawMidiFrame(
        timestamp_ns=11,
        msg_type="control_change",
        control=4,
        value=97,
        channel=9,
    )


def test_mido_msg_to_frame_polytouch() -> None:
    converted = mido_msg_to_frame(
        mido.Message("polytouch", note=49, value=80, channel=9), 5
    )
    assert converted is not None
    assert converted.msg_type == "polytouch"
    assert converted.note == 49
    assert converted.value == 80


def test_mido_msg_to_frame_ignores_other_messages() -> None:
    for message in (
        mido.Message("program_change", program=1, channel=9),
        mido.Message("clock"),
        mido.Message("sysex", data=(1, 2, 3)),
    ):
        assert mido_msg_to_frame(message, 0) is None


# ---------------------------------------------------------------------------
# MidiParser
# ---------------------------------------------------------------------------


def test_parser_note_on_becomes_hit(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=1_000_000_000)
    event = parser.parse(frame(1_100_000_000, "note_on", note=38, velocity=99))

    assert isinstance(event, HitEvent)
    assert event.timestamp_ns == 1_100_000_000
    assert event.session_time_s == pytest.approx(0.1)
    assert (event.note, event.velocity) == (38, 99)
    assert (event.pad, event.group, event.zone) == ("snare_head", "snare", "head")
    assert event.hihat_cc4 is None
    assert event.position_cc is None


def test_parser_ignores_velocity_zero_and_note_off(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    assert parser.parse(frame(0, "note_on", note=38, velocity=0)) is None
    assert parser.parse(frame(1, "note_off", note=38, velocity=64)) is None


def test_parser_debounce_suppresses_retriggers(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0, debounce_ms=50.0)

    assert parser.parse(frame(0, "note_on", note=38, velocity=100)) is not None
    # Same note 10 ms later: crosstalk/retrigger, suppressed.
    assert parser.parse(frame(10_000_000, "note_on", note=38, velocity=90)) is None
    # A different note is unaffected.
    assert parser.parse(frame(20_000_000, "note_on", note=40, velocity=90)) is not None
    # Once the window has elapsed the same note is accepted again.
    assert parser.parse(frame(60_000_000, "note_on", note=38, velocity=90)) is not None


def test_parser_hihat_cc_normalization_and_pedal_event(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    event = parser.parse(frame(5_000_000, "control_change", control=4, value=97))

    assert isinstance(event, PedalEvent)
    assert event.control == 4
    assert event.value == 97
    assert event.session_time_s == pytest.approx(0.005)
    assert parser.hihat_cc4 == 97

    # Out-of-range values are clamped by the profile normalizer.
    clamped = parser.parse(frame(6_000_000, "control_change", control=4, value=200))
    assert isinstance(clamped, PedalEvent)
    assert clamped.value == 127
    assert parser.hihat_cc4 == 127


def test_parser_hihat_cc_inversion() -> None:
    parser = MidiParser(INVERTED_PROFILE, start_ns=0)
    event = parser.parse(frame(0, "control_change", control=4, value=30))
    assert isinstance(event, PedalEvent)
    assert event.value == 97  # 127 - 30
    assert parser.hihat_cc4 == 97


def test_parser_fuses_hihat_cc_into_hit(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    parser.parse(frame(0, "control_change", control=4, value=40))
    hit = parser.parse(frame(10_000_000, "note_on", note=42, velocity=90))

    assert isinstance(hit, HitEvent)
    assert hit.group == "hihat"
    assert hit.pad == "hihat_closed_bow"
    assert hit.hihat_cc4 == 40
    assert hit.position_cc is None


def test_parser_fuses_positional_cc_into_hit(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    event = parser.parse(frame(0, "control_change", control=16, value=77))
    assert isinstance(event, PedalEvent)
    assert event.control == 16
    assert parser.position_cc == 77

    hit = parser.parse(frame(10_000_000, "note_on", note=38, velocity=100))
    assert isinstance(hit, HitEvent)
    assert hit.position_cc == 77

    ride = parser.parse(frame(20_000_000, "note_on", note=51, velocity=100))
    assert isinstance(ride, HitEvent)
    assert ride.position_cc == 77


def test_parser_ignores_unmapped_control_change(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    assert parser.parse(frame(0, "control_change", control=7, value=100)) is None
    assert parser.hihat_cc4 is None
    assert parser.position_cc is None


def test_parser_polytouch_choke(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    event = parser.parse(frame(4_000_000, "polytouch", note=49, value=80))

    assert isinstance(event, ChokeEvent)
    assert event.note == 49
    assert event.pad == "crash1_bow"
    assert event.pressure == 80
    assert event.session_time_s == pytest.approx(0.004)

    # Zero pressure is not a choke.
    assert parser.parse(frame(5_000_000, "polytouch", note=49, value=0)) is None


def test_parser_polytouch_respects_profile(alesis: KitProfile) -> None:
    assert alesis.choke_aftertouch is False
    parser = MidiParser(alesis, start_ns=0)
    assert parser.parse(frame(0, "polytouch", note=49, value=90)) is None


def test_parser_unmapped_note(roland: KitProfile) -> None:
    parser = MidiParser(roland, start_ns=0)
    event = parser.parse(frame(0, "note_on", note=99, velocity=80))

    assert isinstance(event, HitEvent)
    assert event.pad == "note_99"
    assert event.group == "unmapped"
    assert event.zone == "unknown"


# ---------------------------------------------------------------------------
# Port discovery
# ---------------------------------------------------------------------------


def test_detect_port_prefers_exact_then_substring(roland: KitProfile) -> None:
    ports = ["Yamaha DTX-PRO", "Roland TD-25"]
    assert detect_port(ports, roland, preferred="Yamaha DTX-PRO") == "Yamaha DTX-PRO"
    assert detect_port(ports, roland, preferred="td-25") == "Roland TD-25"
    with pytest.raises(ValueError, match="not found"):
        detect_port(ports, roland, preferred="Nope")


def test_detect_port_matches_device_fingerprints_in_order(roland: KitProfile) -> None:
    assert detect_port(["Yamaha DTX-PRO", "Roland TD-25"], roland) == "Roland TD-25"
    assert detect_port(["Yamaha DTX-PRO"], roland, preferred=None) == "Yamaha DTX-PRO"


def test_detect_port_falls_back_to_first_or_none(roland: KitProfile) -> None:
    assert detect_port(["Unknown Device"], roland) == "Unknown Device"
    assert detect_port([], roland) is None


def test_port_listing_is_safe_when_backend_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(listener_module, "mido", None)
    assert list_input_ports() == []
    assert list_output_ports() == []

    class BrokenBackend:
        def get_input_names(self) -> list[str]:
            raise RuntimeError("backend failed")

        def get_output_names(self) -> list[str]:
            raise RuntimeError("backend failed")

    monkeypatch.setattr(listener_module, "mido", BrokenBackend())
    assert list_input_ports() == []
    assert list_output_ports() == []


# ---------------------------------------------------------------------------
# MidiListener plumbing
# ---------------------------------------------------------------------------


class FakeInputPort:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeMidoBackend:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.callback = None
        self.opened_name: str | None = None
        self.port = FakeInputPort()

    def get_input_names(self) -> list[str]:
        return self.names

    def get_output_names(self) -> list[str]:
        return []

    def open_input(self, name: str, callback=None) -> FakeInputPort:
        self.opened_name = name
        self.callback = callback
        return self.port


def test_listener_lifecycle_pushes_and_parses(
    monkeypatch: pytest.MonkeyPatch, roland: KitProfile
) -> None:
    backend = FakeMidoBackend(["Roland TD-25"])
    monkeypatch.setattr(listener_module, "mido", backend)

    listener = MidiListener(roland)
    with listener:
        assert listener.running is True
        assert listener.port_name == "Roland TD-25"
        assert backend.opened_name == "Roland TD-25"

        backend.callback(SimpleNamespace(type="note_on", note=38, velocity=100, channel=9))
        backend.callback(SimpleNamespace(type="note_off", note=38, velocity=0, channel=9))

        event = listener.poll(timeout=0.5)
        assert isinstance(event, HitEvent)
        assert event.note == 38

    assert listener.running is False
    assert backend.port.closed is True


def test_listener_reports_dropped_frames(
    monkeypatch: pytest.MonkeyPatch, roland: KitProfile
) -> None:
    backend = FakeMidoBackend(["Roland TD-25"])
    monkeypatch.setattr(listener_module, "mido", backend)

    with MidiListener(roland, queue_maxsize=1) as listener:
        for note in (38, 40, 45):
            backend.callback(
                SimpleNamespace(type="note_on", note=note, velocity=100, channel=9)
            )
        assert listener.dropped_frames == 2
        events = listener.drain()
        assert len(events) == 1
        assert isinstance(events[0], HitEvent)


# ---------------------------------------------------------------------------
# Clock helpers
# ---------------------------------------------------------------------------


def test_compute_step_timestamps_ns() -> None:
    timestamps = compute_step_timestamps_ns(1_000, 120.0, 4, 5)
    assert timestamps == [1_000 + index * 125_000_000 for index in range(5)]

    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    assert deltas == [125_000_000] * 4

    assert compute_step_timestamps_ns(0, 60.0, 1, 3) == [0, 1_000_000_000, 2_000_000_000]
    assert compute_step_timestamps_ns(0, 120.0, 4, 0) == []


@pytest.mark.parametrize(
    ("bpm", "subdivisions", "total"),
    [(0.0, 4, 4), (-10.0, 4, 4), (120.0, 0, 4), (120.0, 4, -1)],
)
def test_compute_step_timestamps_ns_rejects_invalid(
    bpm: float, subdivisions: int, total: int
) -> None:
    with pytest.raises(ValueError):
        compute_step_timestamps_ns(0, bpm, subdivisions, total)


def test_hybrid_clock_non_realtime_grid() -> None:
    observed: list[tuple[int, int, bool, bool]] = []
    clock = HybridClock(
        bpm=120.0,
        subdivisions_per_beat=4,
        on_step=lambda step, scheduled, downbeat, beat: observed.append(
            (step, scheduled, downbeat, beat)
        ),
        realtime=False,
    )
    clock.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(observed) < 5 and time.monotonic() < deadline:
            time.sleep(0.002)
    finally:
        clock.stop()

    assert len(observed) >= 5
    scheduled = [entry[1] for entry in observed[:5]]
    deltas = [b - a for a, b in zip(scheduled, scheduled[1:])]
    assert deltas == [125_000_000] * 4

    assert observed[0][2] is True  # downbeat
    assert observed[0][3] is True  # beat
    assert observed[1][2] is False
    assert observed[1][3] is False
    assert observed[4][2] is False
    assert observed[4][3] is True


def test_hybrid_clock_realtime_applies_bpm_at_bar_boundary() -> None:
    scheduled: list[int] = []
    clock: HybridClock

    def on_step(step: int, at_ns: int, downbeat: bool, beat: bool) -> None:
        scheduled.append(at_ns)
        if step == 0:
            clock.bpm = 300.0

    clock = HybridClock(
        bpm=600.0,
        subdivisions_per_beat=1,
        beats_per_bar=2,
        on_step=on_step,
        realtime=True,
    )
    clock.start()
    try:
        deadline = time.monotonic() + 3.0
        while len(scheduled) < 6 and time.monotonic() < deadline:
            time.sleep(0.002)
    finally:
        clock.stop()

    assert len(scheduled) >= 6
    deltas = [b - a for a, b in zip(scheduled[:6], scheduled[1:6])]
    assert deltas == [100_000_000, 100_000_000, 200_000_000, 200_000_000, 200_000_000]


def test_midi_output_sender_is_safe_without_port() -> None:
    sender = MidiOutputSender(None)
    assert sender.available is False
    assert sender.send_note(38, 100) is False
    sender.close()

    disabled = MidiOutputSender("Unused", enabled=False)
    assert disabled.available is False
    assert disabled.send_note(38, 100) is False
    disabled.close()


class FakeOutputPort:
    def __init__(self) -> None:
        self.sent: list[object] = []
        self.closed = False

    def send(self, message: object) -> None:
        self.sent.append(message)

    def close(self) -> None:
        self.closed = True


def test_midi_output_sender_sends_note_on_and_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = FakeOutputPort()
    backend = SimpleNamespace(
        open_output=lambda name: port,
        Message=mido.Message,
    )
    monkeypatch.setattr(clock_module, "mido", backend)

    sender = MidiOutputSender("Virtual Out")
    assert sender.available is True
    assert sender.send_note(38, 110, duration_s=0.01) is True

    deadline = time.monotonic() + 1.0
    while len(port.sent) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)

    types = [getattr(message, "type", None) for message in port.sent]
    assert types[0] == "note_on"
    assert "note_off" in types
    note_off = next(message for message in port.sent if getattr(message, "type", "") == "note_off")
    assert note_off.note == 38
    assert note_off.velocity == 0

    sender.close()
    assert port.closed is True


# ---------------------------------------------------------------------------
# Pattern generation
# ---------------------------------------------------------------------------


def test_list_patterns_contains_all_presets() -> None:
    names = list_patterns()
    assert tuple(names) == PATTERN_NAMES
    assert len(names) == 7


@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_every_pattern_is_structurally_valid(name: str) -> None:
    pattern = generate_pattern(name, bars=3, level=2, seed=7)
    assert isinstance(pattern, DrillPattern)
    assert pattern.name == name
    assert pattern.bars == 3
    assert pattern.level == 2
    assert pattern.time_sig_num == 4
    assert pattern.time_sig_den == 4
    assert pattern.subdivisions_per_beat > 0
    assert pattern.steps
    single_bar = generate_pattern(name, bars=1, level=2, seed=7)
    assert len(pattern.steps) == len(single_bar.steps) * 3

    for step in pattern.steps:
        assert 0.0 <= step.bar_offset_beats < 4.0 * pattern.bars
        assert step.subdivision_index >= 0
        assert step.target_group
        assert step.target_pad
        assert step.sticking
        assert 0 <= step.midi_note <= 127
        assert 1 <= step.cue_velocity <= 127


def test_single_and_double_stroke_sticking_and_levels() -> None:
    singles = generate_pattern("single_stroke", bars=1, level=1)
    snare = [step for step in singles.steps if step.target_group == "snare"]
    assert len(snare) == 16
    assert "".join(step.sticking for step in snare) == "RL" * 8
    assert [step.subdivision_index for step in singles.steps if step.accent] == [0, 4, 8, 12]

    doubles = generate_pattern("double_stroke", bars=1, level=1)
    snare_doubles = [step for step in doubles.steps if step.target_group == "snare"]
    assert "".join(step.sticking for step in snare_doubles) == "RRLL" * 4

    level_three = generate_pattern("single_stroke", bars=1, level=3)
    kick_indices = [
        step.subdivision_index for step in level_three.steps if step.target_group == "kick"
    ]
    assert kick_indices == [0, 8]


def test_paradiddle_presets() -> None:
    level_one = generate_pattern("paradiddle", bars=1, level=1)
    snare = [step for step in level_one.steps if step.target_group == "snare"]
    assert "".join(step.sticking for step in snare) == "RLRRLRLL" * 2
    assert [step.subdivision_index for step in level_one.steps if step.accent] == [0, 8]

    level_two = generate_pattern("paradiddle", bars=1, level=2)
    assert [step.subdivision_index for step in level_two.steps if step.accent] == [1, 9]

    level_three = generate_pattern("paradiddle", bars=1, level=3)
    kick_indices = [
        step.subdivision_index for step in level_three.steps if step.target_group == "kick"
    ]
    assert kick_indices == [0, 8]

    level_four = generate_pattern("paradiddle", bars=1, level=4)
    accent_groups = {
        step.target_group
        for step in level_four.steps
        if step.accent and step.target_group != "kick"
    }
    assert accent_groups == {"crash1", "tom1"}


def test_paradiddle_diddle_grouping() -> None:
    pattern = generate_pattern("paradiddle_diddle", bars=1, level=1)
    sticking = "".join(
        step.sticking for step in pattern.steps if step.target_group == "snare"
    )
    assert sticking == "RLRRLL" * 4
    assert len(sticking) == 24


def test_polyrhythm_pulse_counts() -> None:
    three_two = generate_pattern("polyrhythm_3_2", bars=1, level=1)
    assert sum(step.target_group == "ride" for step in three_two.steps) == 6
    assert sum(step.target_group in {"kick", "snare"} for step in three_two.steps) == 4

    five_four = generate_pattern("polyrhythm_5_4", bars=1, level=1)
    assert sum(step.target_group == "ride" for step in five_four.steps) == 5
    assert sum(step.target_group in {"kick", "snare"} for step in five_four.steps) == 4


def test_syncopated_groove_is_deterministic_and_scales() -> None:
    first = generate_pattern("syncopated_groove", bars=1, level=3, seed=123)
    second = generate_pattern("syncopated_groove", bars=1, level=3, seed=123)
    assert first.steps == second.steps

    syncopated_counts = []
    for level in range(1, 6):
        pattern = generate_pattern("syncopated_groove", bars=1, level=level, seed=99)
        syncopated_counts.append(
            sum(
                step.target_group == "kick" and not step.accent
                for step in pattern.steps
            )
        )
    assert syncopated_counts == [1, 2, 3, 4, 5]


def test_generate_pattern_validation() -> None:
    with pytest.raises(ValueError, match="unknown pattern"):
        generate_pattern("nope")
    with pytest.raises(ValueError, match="bars"):
        generate_pattern("single_stroke", bars=0)
    with pytest.raises(ValueError, match="level"):
        generate_pattern("single_stroke", level=0)


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------


def test_build_grid_slots_spans_all_bars() -> None:
    pattern = generate_pattern("single_stroke", bars=2, level=1)
    start_ns = 5_000_000
    slots = build_grid_slots(pattern, start_ns=start_ns, bpm=120.0)

    assert len(slots) == len(pattern.steps)
    assert [slot.slot_index for slot in slots] == list(range(len(slots)))

    step_ns = 125_000_000  # 16th at 120 bpm
    assert slots[0].expected_ns == start_ns
    assert slots[1].expected_ns == start_ns + step_ns
    # The second bar starts four beats (2 s) after the first.
    first_bar_steps = len(generate_pattern("single_stroke", bars=1, level=1).steps)
    assert slots[first_bar_steps].expected_ns == start_ns + 2_000_000_000
    assert {slot.bar_index for slot in slots} == {0, 1}

    shifted = build_grid_slots(pattern, start_ns=start_ns, bpm=120.0, start_bar_index=4)
    assert {slot.bar_index for slot in shifted} == {4, 5}
    assert shifted[0].step is pattern.steps[0]


def test_build_grid_slots_validates_bpm() -> None:
    pattern = generate_pattern("single_stroke", bars=1)
    with pytest.raises(ValueError):
        build_grid_slots(pattern, start_ns=0, bpm=0)


# ---------------------------------------------------------------------------
# Mock drummer
# ---------------------------------------------------------------------------


def test_generate_drill_response_is_deterministic(roland: KitProfile) -> None:
    pattern = generate_pattern("paradiddle", bars=2, level=2)
    slots = build_grid_slots(pattern, start_ns=0, bpm=120.0)
    config = MockDrummerConfig(seed=5, jitter_ms=3.0, bias_ms=1.0, realtime=False)

    hits = generate_drill_response(slots, roland, config)
    assert len(hits) == len(slots)
    assert all(isinstance(hit, HitEvent) for hit in hits)
    assert all(1 <= hit.velocity <= 127 for hit in hits)
    assert hits == generate_drill_response(slots, roland, config)

    # Bias shifts the whole performance slightly late.
    assert hits[0].timestamp_ns > slots[0].expected_ns
    # Jitter stays inside a sane band around the grid.
    for hit, slot in zip(hits, slots):
        assert abs(hit.timestamp_ns - slot.expected_ns) < 100_000_000


def test_generate_drill_response_misses_and_extras(roland: KitProfile) -> None:
    pattern = generate_pattern("single_stroke", bars=1, level=1)
    slots = build_grid_slots(pattern, start_ns=0, bpm=120.0)
    config = MockDrummerConfig(seed=8, jitter_ms=2.0, realtime=False)

    assert generate_drill_response(slots, roland, config, miss_prob=1.0) == []

    with_extras = generate_drill_response(slots, roland, config, extra_prob=1.0)
    assert len(with_extras) == len(slots) * 2

    with pytest.raises(ValueError):
        generate_drill_response(slots, roland, config, miss_prob=1.5)


def test_generate_drill_response_respects_left_hand_factor(roland: KitProfile) -> None:
    pattern = generate_pattern("single_stroke", bars=1, level=1)
    slots = build_grid_slots(pattern, start_ns=0, bpm=120.0)
    config = MockDrummerConfig(
        seed=11, jitter_ms=0.0, bias_ms=0.0, left_hand_factor=0.25, realtime=False
    )
    hits = generate_drill_response(slots, roland, config)
    assert len(hits) == len(slots)

    left_velocities = [
        hit.velocity for hit, slot in zip(hits, slots) if slot.step.sticking == "L"
    ]
    right_velocities = [
        hit.velocity for hit, slot in zip(hits, slots) if slot.step.sticking == "R"
    ]
    assert sum(left_velocities) / len(left_velocities) < sum(right_velocities) / len(
        right_velocities
    )


def test_generate_monitor_stream_contents(roland: KitProfile) -> None:
    config = MockDrummerConfig(seed=11, jitter_ms=4.0, realtime=False)
    events = generate_monitor_stream(roland, duration_s=6.0, config=config)

    assert events
    assert events == generate_monitor_stream(roland, duration_s=6.0, config=config)
    assert [event.session_time_s for event in events] == sorted(
        event.session_time_s for event in events
    )
    assert all(0.0 <= event.session_time_s <= 6.0 for event in events)
    assert any(isinstance(event, HitEvent) for event in events)
    assert any(
        isinstance(event, PedalEvent) and event.control == roland.hihat_cc
        for event in events
    )
    assert any(isinstance(event, ChokeEvent) for event in events)

    assert generate_monitor_stream(roland, duration_s=0.0, config=config) == []
    with pytest.raises(ValueError):
        generate_monitor_stream(roland, duration_s=-1.0, config=config)


def test_generate_monitor_stream_models_fatigue(roland: KitProfile) -> None:
    config = MockDrummerConfig(
        seed=21,
        jitter_ms=4.0,
        fatigue_after_s=1.0,
        fatigue_rate=0.2,
        realtime=False,
    )
    events = generate_monitor_stream(roland, duration_s=8.0, config=config)
    hits = [event for event in events if isinstance(event, HitEvent)]

    early = [hit.velocity for hit in hits if hit.session_time_s < 2.0]
    late = [hit.velocity for hit in hits if hit.session_time_s > 5.0]
    assert early and late
    assert sum(late) / len(late) < sum(early) / len(early)


def test_mock_source_live_interface(roland: KitProfile) -> None:
    config = MockDrummerConfig(bpm=240.0, jitter_ms=2.0, seed=3, realtime=False)
    source = MockMidiSource(roland, config)
    assert source.port_name == "Mock TD-25"

    source.start()
    try:
        first = source.poll(timeout=1.0)
        assert first is not None
        assert isinstance(first, (HitEvent, PedalEvent, ChokeEvent))
        rest = source.drain()
        assert rest
        assert source.running is True
    finally:
        source.stop()

    assert source.running is False


def test_mock_source_realtime_emits(roland: KitProfile) -> None:
    config = MockDrummerConfig(bpm=600.0, jitter_ms=1.0, seed=4, realtime=True)
    with MockMidiSource(roland, config) as source:
        event = source.poll(timeout=2.0)
        assert event is not None
        assert event.session_time_s >= 0.0
