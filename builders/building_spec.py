from __future__ import annotations

import hashlib
import json
from typing import Any


def normalize_building_spec(building: dict[str, Any]) -> dict[str, Any]:
    """Build a canonical, geometry-only spec (excluding world position!) so pure translation reuses the same GLB."""
    walls = sorted(
        [{"id": str(w["id"]), "side": str(w["side"])} for w in building.get("walls", [])],
        key=lambda w: w["id"],
    )
    windows = {str(k): int(v) for k, v in sorted((building.get("windows") or {}).items())}
    corridors = {str(k): str(v) for k, v in sorted((building.get("corridors") or {}).items())}
    entry = building.get("entry")
    norm_entry = (
        {"wall": str(entry["wall"]), "offsetFromMidpoint": round(float(entry.get("offsetFromMidpoint", 0.0)), 4)}
        if entry
        else None
    )
    size = [round(float(v), 4) for v in building["size"]]
    floors = int(building["floors"])
    return {
        "id": str(building["id"]),
        "name": str(building.get("name", building["id"])),
        "style": "library" if "lib" in str(building["id"]).lower() or "图书" in str(building.get("name", "")) else "academic",
        "size": size,
        "floors": floors,
        "walls": walls,
        "windows": windows,
        "corridors": corridors,
        "entry": norm_entry,
    }


def building_spec_hash(spec: dict[str, Any]) -> str:
    payload = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
