"""Static startup loader and validator for contracts/body.json."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BodyAdvisoryConfig:
    finger_descent_clearance: bool


@dataclass(frozen=True)
class BodyConfig:
    advisory: BodyAdvisoryConfig


DEFAULT_BODY_CONFIG_PATH = Path(__file__).resolve().parents[2] / "contracts" / "body.json"
_CACHED_BODY_CONFIG: BodyConfig | None = None


def parse_body_config(raw: Any, filename: str = "contracts/body.json") -> BodyConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid body config ({filename}): root must be a JSON object.")
    unknown_root = set(raw.keys()) - {"advisory"}
    if unknown_root:
        raise ValueError(f"Invalid body config ({filename}): unknown top-level key(s) {sorted(unknown_root)}.")
    if "advisory" not in raw or not isinstance(raw["advisory"], dict):
        raise ValueError(f"Invalid body config ({filename}): missing 'advisory' object.")
    advisory = raw["advisory"]
    unknown_adv = set(advisory.keys()) - {"fingerDescentClearance"}
    if unknown_adv:
        raise ValueError(f"Invalid body config ({filename}): unknown advisory key(s) {sorted(unknown_adv)}.")
    if "fingerDescentClearance" not in advisory:
        raise ValueError(f"Invalid body config ({filename}): missing 'advisory.fingerDescentClearance'.")
    val = advisory["fingerDescentClearance"]
    if type(val) is not bool:
        raise ValueError(f"Invalid body config ({filename}): 'advisory.fingerDescentClearance' must be a boolean.")
    return BodyConfig(advisory=BodyAdvisoryConfig(finger_descent_clearance=val))


def load_body_config(path: Path | None = None) -> BodyConfig:
    target = path if path is not None else DEFAULT_BODY_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Missing body config file: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in body config ({target}): {exc}") from exc
    return parse_body_config(raw, str(target))


def get_body_config() -> BodyConfig:
    global _CACHED_BODY_CONFIG
    if _CACHED_BODY_CONFIG is None:
        _CACHED_BODY_CONFIG = load_body_config()
    return _CACHED_BODY_CONFIG
