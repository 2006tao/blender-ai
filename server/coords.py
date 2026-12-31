from __future__ import annotations

import math
from typing import Iterable


def enu_to_blender(enu: Iterable[float]) -> list[float]:
    """Internal ENU [East, North, Up] -> Blender [X, Y, Z]."""
    x, y, z = [float(v) for v in enu]
    return [round(x, 6), round(y, 6), round(z, 6)]


def blender_to_enu(bl: Iterable[float]) -> list[float]:
    x, y, z = [float(v) for v in bl]
    return [round(x, 6), round(y, 6), round(z, 6)]


def enu_to_three(enu: Iterable[float]) -> list[float]:
    """Internal ENU [East, North, Up] -> Three.js Y-up [X, Z, -Y]."""
    x, y, z = [float(v) for v in enu]
    return [round(x, 6), round(z, 6), round(-y, 6)]


def three_to_enu(three: Iterable[float]) -> list[float]:
    """Three.js Y-up [X, Y, Z] -> Internal ENU [East, North, Up] = [X, -Z, Y]."""
    x, y, z = [float(v) for v in three]
    return [round(x, 6), round(-z, 6), round(y, 6)]


def wall_side_vector(side: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (outward_normal_xy, tangent_xy) in local ENU for a cardinal wall side."""
    mapping = {
        "north": ((0.0, 1.0), (1.0, 0.0)),
        "south": ((0.0, -1.0), (1.0, 0.0)),
        "east": ((1.0, 0.0), (0.0, 1.0)),
        "west": ((-1.0, 0.0), (0.0, 1.0)),
    }
    if side not in mapping:
        raise ValueError(f"Unsupported wall side: {side}")
    return mapping[side]


def wall_local_center_enu(size: list[float], side: str) -> list[float]:
    """Bottom midpoint of the given cardinal wall in local building ENU."""
    east_w, north_d, _height = [float(v) for v in size]
    if side == "north":
        return [0.0, north_d / 2.0, 0.0]
    if side == "south":
        return [0.0, -north_d / 2.0, 0.0]
    if side == "east":
        return [east_w / 2.0, 0.0, 0.0]
    if side == "west":
        return [-east_w / 2.0, 0.0, 0.0]
    raise ValueError(f"Unsupported wall side: {side}")


def compute_entry_world_enu(
    position: list[float],
    size: list[float],
    walls: list[dict],
    entry: dict | None,
) -> list[float] | None:
    """Compute world ENU of building entry from wall persistent ID (order-independent)."""
    if not entry:
        return None
    wall_id = entry.get("wall")
    offset = float(entry.get("offsetFromMidpoint", 0.0))
    wall = next((w for w in walls if w.get("id") == wall_id), None)
    if not wall:
        return None
    side = wall["side"]
    local_mid = wall_local_center_enu(size, side)
    _, tangent = wall_side_vector(side)
    local_pt = [
        local_mid[0] + tangent[0] * offset,
        local_mid[1] + tangent[1] * offset,
        local_mid[2],
    ]
    return [
        round(float(position[0]) + local_pt[0], 6),
        round(float(position[1]) + local_pt[1], 6),
        round(float(position[2]) + local_pt[2], 6),
    ]


def compute_building_bbox_enu(position: list[float], size: list[float]) -> dict:
    px, py, pz = [float(v) for v in position]
    ew, nd, h = [float(v) for v in size]
    return {
        "min": [round(px - ew / 2.0, 4), round(py - nd / 2.0, 4), round(pz, 4)],
        "max": [round(px + ew / 2.0, 4), round(py + nd / 2.0, 4), round(pz + h, 4)],
    }


def distance_xy_enu(pos_a: list[float], pos_b: list[float]) -> float:
    return round(math.hypot(float(pos_a[0]) - float(pos_b[0]), float(pos_a[1]) - float(pos_b[1])), 3)
