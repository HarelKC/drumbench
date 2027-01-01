"""Kit profile loading and discovery.

Profiles describe how a drum module maps MIDI notes to pads. Built-in profiles
ship in this package as YAML; users can drop their own ``.yaml``/``.yml``/
``.json`` files into ``get_user_profiles_dir()``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from drum_bench.config import get_user_profiles_dir
from drum_bench.models import KitProfile, PadSpec

PROFILES_DIR = Path(__file__).resolve().parent
SUPPORTED_SUFFIXES = (".yaml", ".yml", ".json")
DEFAULT_PROFILE = "roland_default"


def _parse_int(field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"profile field {field!r} must be an integer, got {type(value).__name__}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"profile field {field!r} must be an integer, got {value!r}") from exc
    return parsed


def _parse_optional_int(field: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return _parse_int(field, value)


def _parse_cc(field: str, value: Any) -> int:
    parsed = _parse_int(field, value)
    if not 0 <= parsed <= 127:
        raise ValueError(f"profile field {field!r} must be between 0 and 127, got {parsed}")
    return parsed


def _parse_optional_cc(field: str, value: Any) -> int | None:
    parsed = _parse_optional_int(field, value)
    if parsed is None:
        return None
    if not 0 <= parsed <= 127:
        raise ValueError(f"profile field {field!r} must be between 0 and 127, got {parsed}")
    return parsed


def _parse_bool(field: str, value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    raise ValueError(f"profile field {field!r} must be a boolean, got {value!r}")


def _parse_note_key(key: Any) -> int:
    if isinstance(key, bool):
        raise ValueError(f"invalid MIDI note key {key!r}: booleans are not notes")
    try:
        note = int(str(key).strip()) if not isinstance(key, int) else key
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid MIDI note key {key!r}: expected an integer between 0 and 127"
        ) from exc
    if not 0 <= note <= 127:
        raise ValueError(f"invalid MIDI note {note}: must be between 0 and 127")
    return note


def _parse_pad_spec(note: int, value: Any) -> PadSpec:
    if isinstance(value, PadSpec):
        return value
    if isinstance(value, str):
        pad = value.strip()
        if not pad:
            raise ValueError(f"note {note}: pad name must not be empty")
        return PadSpec(pad=pad, group=pad, zone="head")
    if not isinstance(value, dict):
        raise ValueError(
            f"note {note}: expected a mapping with 'pad'/'group'/'zone' or a pad name string, "
            f"got {type(value).__name__}"
        )
    pad_value = value.get("pad", value.get("name"))
    pad = str(pad_value).strip() if pad_value is not None else ""
    if not pad:
        raise ValueError(f"note {note}: mapping is missing required key 'pad'")
    group_value = value.get("group")
    group = str(group_value).strip() if group_value is not None else pad
    if not group:
        raise ValueError(f"note {note}: 'group' must not be empty")
    zone_value = value.get("zone")
    zone = str(zone_value).strip() if zone_value is not None else "unknown"
    if not zone:
        zone = "unknown"
    min_velocity = _parse_optional_int(
        f"note {note}.min_velocity", value.get("min_velocity")
    )
    if min_velocity is not None and not 0 <= min_velocity <= 127:
        raise ValueError(
            f"note {note}: min_velocity must be between 0 and 127, got {min_velocity}"
        )
    return PadSpec(
        pad=pad,
        group=group,
        zone=zone,
        min_velocity=min_velocity or 0,
    )


def _parse_device_match(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("profile field 'device_match' must be a list of strings")
    return tuple(str(item).strip() for item in value if str(item).strip())


def _parse_notes(value: Any) -> dict[int, PadSpec]:
    if value is None:
        raise ValueError("profile is missing required mapping 'notes'")
    if not isinstance(value, dict):
        raise ValueError(f"profile field 'notes' must be a mapping, got {type(value).__name__}")
    if not value:
        raise ValueError("profile field 'notes' must not be empty")
    parsed: dict[int, PadSpec] = {}
    for key, spec in value.items():
        note = _parse_note_key(key)
        if note in parsed:
            raise ValueError(f"duplicate MIDI note {note} in profile")
        parsed[note] = _parse_pad_spec(note, spec)
    return dict(sorted(parsed.items()))


def parse_profile_dict(data: dict) -> KitProfile:
    """Build a :class:`KitProfile` from a decoded YAML/JSON mapping.

    Raises:
        ValueError: if the mapping is not a valid profile.
    """
    if not isinstance(data, dict):
        raise ValueError(f"profile must be a mapping, got {type(data).__name__}")

    name = str(data.get("name") or "").strip()
    if not name:
        raise ValueError("profile is missing required key 'name'")

    description = str(data.get("description") or "").strip()

    return KitProfile(
        name=name,
        description=description,
        device_match=_parse_device_match(data.get("device_match")),
        hihat_cc=_parse_cc("hihat_cc", data.get("hihat_cc", 4)),
        hihat_cc_max=_parse_cc("hihat_cc_max", data.get("hihat_cc_max", 127)),
        hihat_invert=_parse_bool("hihat_invert", data.get("hihat_invert"), default=False),
        positional_cc=_parse_optional_cc("positional_cc", data.get("positional_cc")),
        choke_aftertouch=_parse_bool(
            "choke_aftertouch", data.get("choke_aftertouch"), default=True
        ),
        notes=_parse_notes(data.get("notes")),
    )


def _load_profile_file(path: Path, *, default_name: str | None = None) -> KitProfile:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"cannot read profile file {path}: {exc}") from exc

    try:
        if path.suffix.lower() == ".json":
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"failed to parse profile file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"profile file {path} must contain a mapping at the top level")

    if not str(data.get("name") or "").strip() and default_name:
        data = {**data, "name": default_name}

    try:
        return parse_profile_dict(data)
    except ValueError as exc:
        raise ValueError(f"invalid profile {path}: {exc}") from exc


def _profile_files_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _profile_dirs(extra_dir: Path | None = None) -> list[Path]:
    """Return profile search directories in precedence order (overrides first)."""
    dirs: list[Path] = []
    if extra_dir is not None:
        dirs.append(Path(extra_dir).expanduser())
    dirs.append(get_user_profiles_dir())
    dirs.append(PROFILES_DIR)
    return dirs


def _strip_suffix(name: str) -> str:
    for suffix in SUPPORTED_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def list_profiles(extra_dir: Path | None = None) -> list[str]:
    """Return available profile names from built-ins, *extra_dir* and user dirs."""
    names: set[str] = set()
    for directory in _profile_dirs(extra_dir):
        for path in _profile_files_in(directory):
            names.add(path.stem)
    return sorted(names)


def load_profile(
    name_or_path: str = DEFAULT_PROFILE,
    extra_dir: Path | None = None,
) -> KitProfile:
    """Load a kit profile by built-in name, user profile name or file path.

    Args:
        name_or_path: ``roland_default``-style name, a profile stem found in the
            built-in/user/extra directories, or a path to a ``.yaml``/``.yml``/
            ``.json`` file.
        extra_dir: Optional additional directory to search for profile names.

    Raises:
        FileNotFoundError: if no profile matches.
        ValueError: if the profile format is unsupported or the file is invalid.
    """
    requested = str(name_or_path or "").strip()
    if not requested:
        raise ValueError("profile name must not be empty")

    candidate = Path(requested).expanduser()
    suffix = candidate.suffix.lower()

    if candidate.is_file():
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"unsupported profile format {suffix!r} for {candidate}; "
                f"expected one of {', '.join(SUPPORTED_SUFFIXES)}"
            )
        return _load_profile_file(candidate, default_name=candidate.stem)

    looks_like_path = suffix in SUPPORTED_SUFFIXES or "/" in requested or "\\" in requested
    if looks_like_path and suffix and suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"unsupported profile format {suffix!r} for {requested!r}; "
            f"expected one of {', '.join(SUPPORTED_SUFFIXES)}"
        )

    stem = _strip_suffix(candidate.name if looks_like_path else requested)
    for directory in _profile_dirs(extra_dir):
        for candidate_suffix in SUPPORTED_SUFFIXES:
            path = directory / f"{stem}{candidate_suffix}"
            if path.is_file():
                return _load_profile_file(path, default_name=stem)

    available = ", ".join(list_profiles(extra_dir)) or "<none>"
    searched = ", ".join(str(directory) for directory in _profile_dirs(extra_dir))
    if looks_like_path:
        raise FileNotFoundError(
            f"profile file not found: {requested} (searched: {searched})"
        )
    raise FileNotFoundError(
        f"profile {requested!r} not found. Available profiles: {available} "
        f"(searched: {searched})"
    )


def profile_to_dict(profile: KitProfile) -> dict:
    """Serialize a :class:`KitProfile` into a YAML/JSON-ready mapping."""

    return {
        "name": profile.name,
        "description": profile.description,
        "device_match": list(profile.device_match),
        "hihat_cc": profile.hihat_cc,
        "hihat_cc_max": profile.hihat_cc_max,
        "hihat_invert": profile.hihat_invert,
        "positional_cc": profile.positional_cc,
        "choke_aftertouch": profile.choke_aftertouch,
        "notes": {
            note: {
                "pad": spec.pad,
                "group": spec.group,
                "zone": spec.zone,
                "min_velocity": spec.min_velocity,
            }
            for note, spec in sorted(profile.notes.items())
        },
    }


def write_profile(profile: KitProfile, path: Path | str) -> Path:
    """Write *profile* as YAML or JSON and verify it loads back.

    Args:
        profile: Profile to persist.
        path: Destination path.  ``.yaml``/``.yml`` files use PyYAML's
            ``safe_dump``; ``.json`` files use indented JSON.

    Returns:
        The resolved destination path (``~`` expanded, parent dirs created).

    Raises:
        ValueError: if the suffix is not a supported profile format, or if
            the written file does not parse as a valid profile.
        IsADirectoryError: if *path* points at an existing directory.
        FileNotFoundError: if the written file cannot be loaded back.
    """

    target = Path(path).expanduser()
    suffix = target.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"unsupported profile format {suffix!r} for {target}; "
            f"expected one of {', '.join(SUPPORTED_SUFFIXES)}"
        )
    if target.is_dir():
        raise IsADirectoryError(f"profile path {target} is a directory")

    target.parent.mkdir(parents=True, exist_ok=True)
    data = profile_to_dict(profile)

    if suffix == ".json":
        with target.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
    else:
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)

    # Round-trip immediately so a caller never leaves an unloadable profile.
    load_profile(str(target))
    return target
