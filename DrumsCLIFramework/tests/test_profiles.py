"""Tests for kit profile parsing, discovery and lookup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drum_bench.models import KitProfile, PadSpec
from drum_bench.profiles import list_profiles, load_profile, parse_profile_dict

BUILTIN_PROFILES = ("roland_default", "alesis_nitro", "yamaha_dtx")

CUSTOM_YAML = """\
name: custom_kit
description: Custom test kit
device_match:
  - Test Kit
hihat_cc: 4
hihat_invert: false
positional_cc: 16
choke_aftertouch: true
notes:
  36: {pad: kick, group: kick, zone: head}
  38: {pad: snare_head, group: snare, zone: head}
  40: {pad: snare_rim, group: snare, zone: rim}
"""


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep user profile discovery away from the real home directory."""
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DRUM_BENCH_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("DRUM_BENCH_DATA_DIR", str(data_dir))
    return tmp_path


@pytest.mark.parametrize("name", BUILTIN_PROFILES)
def test_load_builtin_profiles(name: str) -> None:
    profile = load_profile(name)

    assert isinstance(profile, KitProfile)
    assert profile.name == name
    assert profile.notes
    assert profile.device_match
    assert 36 in profile.notes
    assert profile.notes[36] == PadSpec(pad="kick", group="kick", zone="head")
    assert profile.hihat_cc == 4


def test_roland_default_details() -> None:
    profile = load_profile("roland_default")

    assert "TD-27" in profile.device_match
    assert profile.hihat_invert is False
    assert profile.positional_cc == 16
    assert profile.choke_aftertouch is True

    assert profile.lookup_note(38) == PadSpec(pad="snare_head", group="snare", zone="head")
    assert profile.lookup_note(40) == PadSpec(pad="snare_rim", group="snare", zone="rim")
    assert profile.lookup_note(37) == PadSpec(pad="snare_xstick", group="snare", zone="xstick")
    assert profile.lookup_note(44) == PadSpec(pad="hihat_pedal", group="hihat", zone="pedal")
    assert profile.lookup_note(53) == PadSpec(pad="ride_bell", group="ride", zone="bell")
    assert profile.lookup_note(59) == PadSpec(pad="ride_edge", group="ride", zone="edge")
    assert profile.lookup_note(46) == PadSpec(pad="hihat_open_bow", group="hihat", zone="open_bow")
    assert profile.lookup_note(26) == PadSpec(pad="hihat_open_edge", group="hihat", zone="open_edge")
    assert profile.lookup_note(42) == PadSpec(pad="hihat_closed_bow", group="hihat", zone="closed_bow")
    assert profile.lookup_note(22) == PadSpec(pad="hihat_closed_edge", group="hihat", zone="closed_edge")

    # Default profile must not transform hi-hat CC values.
    assert profile.normalize_hihat_cc(0) == 0
    assert profile.normalize_hihat_cc(64) == 64
    assert profile.normalize_hihat_cc(127) == 127


def test_alesis_and_yamaha_map_expected_groups() -> None:
    alesis = load_profile("alesis_nitro")
    assert alesis.lookup_note(38).pad == "snare_head"
    assert alesis.lookup_note(40).pad == "snare_rim"
    assert alesis.lookup_note(48).group == "tom1"
    assert alesis.lookup_note(45).group == "tom2"
    assert alesis.lookup_note(43).group == "tom3"
    assert alesis.lookup_note(49).group == "crash1"
    assert alesis.lookup_note(57).group == "crash2"
    assert alesis.lookup_note(51).group == "ride"
    assert alesis.positional_cc is None

    yamaha = load_profile("yamaha_dtx")
    assert yamaha.lookup_note(36).pad == "kick"
    assert yamaha.lookup_note(38).pad == "snare_head"
    assert yamaha.lookup_note(40).pad == "snare_rim"
    assert yamaha.lookup_note(48).group == "tom1"
    assert yamaha.lookup_note(47).group == "tom2"
    assert yamaha.lookup_note(45).group == "tom3"
    assert yamaha.lookup_note(53).zone == "bell"
    assert yamaha.lookup_note(59).zone == "edge"


def test_load_custom_yaml_file(tmp_path: Path) -> None:
    path = tmp_path / "custom_kit.yaml"
    path.write_text(CUSTOM_YAML, encoding="utf-8")

    profile = load_profile(str(path))

    assert profile.name == "custom_kit"
    assert profile.description == "Custom test kit"
    assert profile.device_match == ("Test Kit",)
    assert profile.positional_cc == 16
    assert profile.lookup_note(40) == PadSpec(pad="snare_rim", group="snare", zone="rim")


def test_load_custom_json_file(tmp_path: Path) -> None:
    path = tmp_path / "custom_kit.json"
    payload = {
        "name": "json_kit",
        "description": "JSON test kit",
        "hihat_cc": 4,
        "hihat_invert": False,
        "positional_cc": None,
        "choke_aftertouch": False,
        "notes": {
            "36": {"pad": "kick", "group": "kick", "zone": "head"},
            "51": {"pad": "ride_bow", "group": "ride", "zone": "bow"},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    profile = load_profile(str(path))

    assert profile.name == "json_kit"
    assert profile.choke_aftertouch is False
    assert profile.positional_cc is None
    assert profile.notes[36].pad == "kick"
    assert profile.notes[51].zone == "bow"


def test_custom_profile_without_name_uses_filename(tmp_path: Path) -> None:
    path = tmp_path / "nameless_kit.yaml"
    path.write_text(
        "notes:\n  36: {pad: kick, group: kick, zone: head}\n",
        encoding="utf-8",
    )

    profile = load_profile(str(path))

    assert profile.name == "nameless_kit"


def test_unmapped_note_fallback() -> None:
    profile = load_profile("roland_default")

    fallback = profile.lookup_note(99)

    assert fallback == PadSpec(pad="note_99", group="unmapped", zone="unknown")
    assert profile.lookup_note(99) == fallback
    assert 99 not in profile.notes


def test_hihat_cc_inversion() -> None:
    profile = parse_profile_dict(
        {
            "name": "inverted",
            "hihat_cc": 4,
            "hihat_invert": True,
            "notes": {36: {"pad": "kick", "group": "kick", "zone": "head"}},
        }
    )

    assert profile.hihat_invert is True
    assert profile.normalize_hihat_cc(0) == 127
    assert profile.normalize_hihat_cc(127) == 0
    assert profile.normalize_hihat_cc(64) == 63
    # Out-of-range input is clamped after inversion.
    assert profile.normalize_hihat_cc(-10) == 127
    assert profile.normalize_hihat_cc(200) == 0


def test_hihat_cc_clamped_without_inversion() -> None:
    profile = load_profile("roland_default")

    assert profile.normalize_hihat_cc(-5) == 0
    assert profile.normalize_hihat_cc(200) == 127


def test_list_profiles_includes_builtins_and_extra_dir(tmp_path: Path) -> None:
    extra = tmp_path / "extra_profiles"
    extra.mkdir()
    (extra / "extra_kit.yaml").write_text(CUSTOM_YAML, encoding="utf-8")

    names = list_profiles(extra_dir=extra)

    for builtin in BUILTIN_PROFILES:
        assert builtin in names
    assert "extra_kit" in names
    assert names == sorted(names)


def test_load_profile_by_name_from_extra_dir(tmp_path: Path) -> None:
    extra = tmp_path / "extra_profiles"
    extra.mkdir()
    (extra / "extra_kit.yaml").write_text(CUSTOM_YAML, encoding="utf-8")

    profile = load_profile("extra_kit", extra_dir=extra)

    assert profile.name == "custom_kit"
    assert profile.notes[38].pad == "snare_head"


def test_load_profile_from_user_profiles_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_dir = tmp_path / "config" / "profiles"
    user_dir.mkdir(parents=True)
    (user_dir / "user_kit.yaml").write_text(CUSTOM_YAML, encoding="utf-8")

    names = list_profiles()
    assert "user_kit" in names

    profile = load_profile("user_kit")
    assert profile.name == "custom_kit"


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"notes": {36: {"pad": "kick"}}}, "name"),
        ({"name": "no_notes"}, "notes"),
        ({"name": "empty_notes", "notes": {}}, "notes"),
        ({"name": "bad_notes", "notes": ["kick"]}, "mapping"),
        ({"name": "bad_key", "notes": {"abc": {"pad": "kick"}}}, "MIDI note"),
        ({"name": "bad_range", "notes": {200: {"pad": "kick"}}}, "between 0 and 127"),
        ({"name": "bad_spec", "notes": {36: {"group": "kick"}}}, "pad"),
        ({"name": "bad_type", "notes": {36: 42}}, "mapping"),
        ({"name": "bad_cc", "hihat_cc": "loud", "notes": {36: {"pad": "kick"}}}, "integer"),
        ({"name": "bad_bool", "hihat_invert": "maybe", "notes": {"36": {"pad": "kick"}}}, "boolean"),
        ({"name": "bad_devices", "device_match": 5, "notes": {36: {"pad": "kick"}}}, "device_match"),
    ],
)
def test_invalid_profile_dicts_raise_value_error(data: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_profile_dict(data)


def test_invalid_yaml_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("name: broken\nnotes: [unclosed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="failed to parse"):
        load_profile(str(path))


def test_top_level_non_mapping_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        load_profile(str(path))


def test_unsupported_extension_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "kit.txt"
    path.write_text(CUSTOM_YAML, encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported profile format"):
        load_profile(str(path))


def test_unsupported_extension_without_file_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported profile format"):
        load_profile(str(tmp_path / "kit.txt"))


def test_missing_profile_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_profile("does_not_exist")


def test_missing_profile_path_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="profile file not found"):
        load_profile(str(tmp_path / "missing.yaml"))
