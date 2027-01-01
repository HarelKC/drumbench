"""XDG-style filesystem locations for drum-bench.

Every helper accepts environment variable overrides so tests (and users) can
relocate state without touching the real home directory:

* ``DRUM_BENCH_DATA_DIR``   overrides the data directory (sessions.db, ...)
* ``DRUM_BENCH_CONFIG_DIR`` overrides the configuration directory (profiles, ...)
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DATA_DIR_ENV = "DRUM_BENCH_DATA_DIR"
CONFIG_DIR_ENV = "DRUM_BENCH_CONFIG_DIR"

APP_DIR_NAME = "drum-bench"
DB_FILENAME = "sessions.db"
PROFILES_DIRNAME = "profiles"
SETTINGS_FILENAME = "settings.json"

#: Bounds for the persisted input-latency offset in milliseconds.  Anything
#: beyond a quarter second is a configuration mistake, not a pad property.
LATENCY_OFFSET_MIN_MS = -250.0
LATENCY_OFFSET_MAX_MS = 250.0


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return Path(value).expanduser()


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir(ensure: bool = False) -> Path:
    """Return the data directory (``~/.local/share/drum-bench`` by default)."""
    override = _env_path(DATA_DIR_ENV)
    path = override if override is not None else Path.home() / ".local" / "share" / APP_DIR_NAME
    return _ensure_dir(path) if ensure else path


def get_config_dir(ensure: bool = False) -> Path:
    """Return the config directory (``~/.config/drum-bench`` by default)."""
    override = _env_path(CONFIG_DIR_ENV)
    path = override if override is not None else Path.home() / ".config" / APP_DIR_NAME
    return _ensure_dir(path) if ensure else path


def get_db_path(ensure_dir: bool = False) -> Path:
    """Return the SQLite session database path."""
    return get_data_dir(ensure=ensure_dir) / DB_FILENAME


def get_user_profiles_dir(ensure: bool = False) -> Path:
    """Return the user profile directory inside the config directory."""
    path = get_config_dir(ensure=ensure) / PROFILES_DIRNAME
    return _ensure_dir(path) if ensure else path


def get_settings_path() -> Path:
    """Return the persisted user-settings path (``settings.json``)."""
    return get_config_dir() / SETTINGS_FILENAME


def load_settings() -> dict[str, Any]:
    """Read the settings mapping, returning ``{}`` when it is unavailable.

    A missing, unreadable, malformed or non-mapping file must never break a
    command, so every failure resolves to empty settings.
    """

    path = get_settings_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(settings: Mapping[str, Any]) -> Path:
    """Atomically write *settings* as pretty, key-sorted JSON.

    The write goes through a temporary file in the config directory followed by
    :func:`os.replace`, so an interrupted save cannot leave a truncated file.
    Returns the settings path.
    """

    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(dict(settings), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def _clamp_latency_offset_ms(value: float) -> float:
    return max(LATENCY_OFFSET_MIN_MS, min(LATENCY_OFFSET_MAX_MS, float(value)))


def get_latency_offset_ms() -> float:
    """Return the stored input-latency offset, clamped, defaulting to ``0.0``."""

    raw = load_settings().get("latency_offset_ms", 0.0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):  # pragma: no cover - numbers convert
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return _clamp_latency_offset_ms(value)


def set_latency_offset_ms(value: float) -> Path:
    """Persist a latency offset (clamped to ±250 ms, rounded to 0.1 ms).

    Raises:
        ValueError: if *value* is NaN or infinite.
    """

    offset = float(value)
    if not math.isfinite(offset):
        raise ValueError(f"latency offset must be finite, got {value!r}")
    offset = round(_clamp_latency_offset_ms(offset), 1)

    settings = load_settings()
    settings["latency_offset_ms"] = offset
    return save_settings(settings)
