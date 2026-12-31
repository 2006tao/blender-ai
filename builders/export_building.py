"""Controlled Blender 4.5 background exporter for WorldForge synthetic buildings.

Invoked ONLY with:
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
      --python builders/export_building.py -- --spec <spec.json> --out <out.glb>

Builds architectural geometry in local ENU coordinates (origin = bottom center):
  X = East, Y = North, Z = Up.
Blender's glTF 2.0 exporter converts (X, Y, Z) -> glTF Y-up (X, Z, -Y) once.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.65, metallic: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_box(bm: bmesh.types.BMesh, center: tuple[float, float, float], dims: tuple[float, float, float], mat_idx: int) -> None:
    cx, cy, cz = center
    dx, dy, dz = dims
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    verts = [
        bm.verts.new((cx - hx, cy - hy, cz - hz)),
        bm.verts.new((cx + hx, cy - hy, cz - hz)),
        bm.verts.new((cx + hx, cy + hy, cz - hz)),
        bm.verts.new((cx - hx, cy + hy, cz - hz)),
        bm.verts.new((cx - hx, cy - hy, cz + hz)),
        bm.verts.new((cx + hx, cy - hy, cz + hz)),
        bm.verts.new((cx + hx, cy + hy, cz + hz)),
        bm.verts.new((cx - hx, cy + hy, cz + hz)),
    ]
    faces = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # south (-y)
        (2, 3, 7, 6),  # north (+y)
        (1, 2, 6, 5),  # east (+x)
        (3, 0, 4, 7),  # west (-x)
    ]
    for f in faces:
        try:
            face = bm.faces.new([verts[i] for i in f])
            face.material_index = mat_idx
        except ValueError:
            pass


def wall_frame(side: str, east_w: float, north_d: float):
    """Return (center_xy, normal_xy, tangent_xy, wall_length)."""
    if side == "north":
        return (0.0, north_d / 2.0), (0.0, 1.0), (1.0, 0.0), east_w
    if side == "south":
        return (0.0, -north_d / 2.0), (0.0, -1.0), (1.0, 0.0), east_w
    if side == "east":
        return (east_w / 2.0, 0.0), (1.0, 0.0), (0.0, 1.0), north_d
    if side == "west":
        return (-east_w / 2.0, 0.0), (-1.0, 0.0), (0.0, 1.0), north_d
    raise ValueError(f"Unsupported side: {side}")


def oriented_dims(side: str, along: float, thick: float, height: float) -> tuple[float, float, float]:
    if side in ("north", "south"):
        return (along, thick, height)
    return (thick, along, height)


def build_building_mesh(spec: dict) -> bpy.types.Object:
    east_w, north_d, height = [float(v) for v in spec["size"]]
    floors = max(1, int(spec["floors"]))
    floor_h = height / floors
    style = spec.get("style", "academic")
    bid = spec["id"]

    if style == "library":
        # Cool architectural stone & slate palette + pavilion crown
        wall_col = (0.78, 0.81, 0.85, 1.0)
        trim_col = (0.34, 0.40, 0.48, 1.0)
        accent_col = (0.24, 0.46, 0.62, 1.0)
        roof_col = (0.32, 0.35, 0.40, 1.0)
    else:
        # Warm limestone & terracotta academic palette
        wall_col = (0.87, 0.82, 0.74, 1.0)
        trim_col = (0.58, 0.31, 0.24, 1.0)
        accent_col = (0.72, 0.67, 0.60, 1.0)
        roof_col = (0.42, 0.38, 0.35, 1.0)

    mats = [
        make_mat("FacadeWall", wall_col, roughness=0.78),            # 0
        make_mat("FloorBandTrim", trim_col, roughness=0.65),         # 1
        make_mat("WindowGlass", (0.14, 0.28, 0.42, 1.0), roughness=0.14, metallic=0.15),  # 2
        make_mat("WindowFrame", (0.18, 0.20, 0.23, 1.0), roughness=0.45, metallic=0.25),  # 3
        make_mat("CorridorDeck", accent_col, roughness=0.75),        # 4
        make_mat("RailMetal", (0.22, 0.25, 0.29, 1.0), roughness=0.35, metallic=0.55),    # 5
        make_mat("RoofParapet", roof_col, roughness=0.82),           # 6
        make_mat("EntryDoor", (0.12, 0.13, 0.16, 1.0), roughness=0.30, metallic=0.10),    # 7
        make_mat("CorridorGlass", (0.28, 0.46, 0.58, 1.0), roughness=0.12, metallic=0.10),# 8
    ]

    bm = bmesh.new()

    # 1. Plinth & main volume
    plinth_h = 0.45
    add_box(bm, (0.0, 0.0, plinth_h / 2.0), (east_w + 0.4, north_d + 0.4, plinth_h), 1)
    add_box(bm, (0.0, 0.0, height / 2.0), (east_w, north_d, height), 0)

    # 2. Horizontal floor divider bands (cornices)
    band_h = 0.28
    for fl in range(1, floors + 1):
        z = fl * floor_h
        add_box(bm, (0.0, 0.0, z - band_h / 2.0), (east_w + 0.36, north_d + 0.36, band_h), 1)

    # 3. Roof parapet & mechanical crown / skylight pavilion
    parapet_h = 0.85
    parapet_t = 0.45
    add_box(bm, (0.0, north_d / 2.0 - parapet_t / 2.0, height + parapet_h / 2.0), (east_w + 0.3, parapet_t, parapet_h), 6)
    add_box(bm, (0.0, -north_d / 2.0 + parapet_t / 2.0, height + parapet_h / 2.0), (east_w + 0.3, parapet_t, parapet_h), 6)
    add_box(bm, (east_w / 2.0 - parapet_t / 2.0, 0.0, height + parapet_h / 2.0), (parapet_t, north_d, parapet_h), 6)
    add_box(bm, (-east_w / 2.0 + parapet_t / 2.0, 0.0, height + parapet_h / 2.0), (parapet_t, north_d, parapet_h), 6)
    if style == "library":
        # Distinct central clerestory skylight pavilion on roof
        add_box(bm, (0.0, 0.0, height + 1.15), (east_w * 0.52, north_d * 0.46, 2.3), 2)
        add_box(bm, (0.0, 0.0, height + 2.45), (east_w * 0.58, north_d * 0.52, 0.32), 1)
    else:
        # Roof stair bulkhead + subtle gable trim
        add_box(bm, (-east_w * 0.32, 0.0, height + 1.1), (4.8, 4.2, 2.2), 6)
        add_box(bm, (east_w * 0.32, 0.0, height + 1.1), (4.8, 4.2, 2.2), 6)

    walls_by_id = {w["id"]: w for w in spec.get("walls", [])}
    windows_map = spec.get("windows") or {}
    corridors_map = spec.get("corridors") or {}
    entry = spec.get("entry")

    # 4. Windows on configured walls (plus subtle secondary windows on unmarked walls)
    for wid, wdef in walls_by_id.items():
        side = wdef["side"]
        count = int(windows_map.get(wid, 0))
        if count <= 0:
            continue
        (wx, wy), (nx, ny), (tx, ty), wall_len = wall_frame(side, east_w, north_d)
        margin = max(1.1, wall_len * 0.05)
        usable = max(1.0, wall_len - 2.0 * margin)
        pitch = usable / count
        win_w = min(max(0.55, pitch * 0.62), 2.6)
        win_h = min(floor_h * 0.56, 2.1)
        frame_t = 0.14
        glass_out = 0.09
        frame_out = 0.14

        for fl in range(floors):
            # Leave doorway bay clear on ground floor near entry
            z_center = fl * floor_h + floor_h * 0.54
            for i in range(count):
                s = -usable / 2.0 + (i + 0.5) * pitch
                if fl == 0 and entry and entry.get("wall") == wid:
                    if abs(s - float(entry.get("offsetFromMidpoint", 0.0))) < 2.2:
                        continue
                cx = wx + tx * s + nx * glass_out
                cy = wy + ty * s + ny * glass_out
                add_box(bm, (cx, cy, z_center), oriented_dims(side, win_w, 0.12, win_h), 2)
                # Top & bottom frame sills + center mullion
                fx = wx + tx * s + nx * frame_out
                fy = wy + ty * s + ny * frame_out
                add_box(bm, (fx, fy, z_center + win_h / 2.0 + frame_t / 2.0), oriented_dims(side, win_w + 0.2, 0.20, frame_t), 3)
                add_box(bm, (fx, fy, z_center - win_h / 2.0 - frame_t / 2.0), oriented_dims(side, win_w + 0.2, 0.24, frame_t), 3)
                add_box(bm, (fx, fy, z_center), oriented_dims(side, 0.10, 0.18, win_h), 3)

    # 5. Corridors (open = deck + columns + handrail; closed = deck + glazed enclosure)
    corridor_depth = 2.1
    for wid, state in corridors_map.items():
        if wid not in walls_by_id:
            continue
        side = walls_by_id[wid]["side"]
        (wx, wy), (nx, ny), (tx, ty), wall_len = wall_frame(side, east_w, north_d)
        corr_len = max(2.0, wall_len - 1.2)
        deck_cx = wx + nx * (corridor_depth / 2.0)
        deck_cy = wy + ny * (corridor_depth / 2.0)
        edge_cx = wx + nx * (corridor_depth - 0.12)
        edge_cy = wy + ny * (corridor_depth - 0.12)

        num_cols = max(3, int(math.ceil(corr_len / 5.5)) + 1)
        for fl in range(1, floors):
            z_deck = fl * floor_h
            # Deck slab
            add_box(bm, (deck_cx, deck_cy, z_deck - 0.14), oriented_dims(side, corr_len, corridor_depth, 0.28), 4)
            # Support columns along outer edge
            for ci in range(num_cols):
                s = -corr_len / 2.0 + (ci / max(1, num_cols - 1)) * corr_len
                pcx = edge_cx + tx * s
                pcy = edge_cy + ty * s
                add_box(bm, (pcx, pcy, z_deck - floor_h / 2.0), (0.28, 0.28, floor_h), 4)

            if state == "open":
                # Open corridor: low handrail + balusters, NO glass wall
                rail_h = 1.08
                add_box(bm, (edge_cx, edge_cy, z_deck + rail_h), oriented_dims(side, corr_len, 0.09, 0.09), 5)
                add_box(bm, (edge_cx, edge_cy, z_deck + rail_h * 0.55), oriented_dims(side, corr_len, 0.06, 0.06), 5)
                posts = max(6, int(corr_len / 1.8))
                for pi in range(posts + 1):
                    s = -corr_len / 2.0 + (pi / posts) * corr_len
                    add_box(bm, (edge_cx + tx * s, edge_cy + ty * s, z_deck + rail_h / 2.0), (0.07, 0.07, rail_h), 5)
            else:
                # Closed corridor: solid spandrel + full-height enclosing glass curtain wall
                add_box(bm, (edge_cx, edge_cy, z_deck + 0.50), oriented_dims(side, corr_len, 0.18, 1.0), 1)
                add_box(bm, (edge_cx, edge_cy, z_deck + floor_h * 0.62), oriented_dims(side, corr_len - 0.2, 0.12, floor_h - 1.15), 8)

    # 6. Entrance canopy, steps, and doorway on the entry wall
    if entry and entry.get("wall") in walls_by_id:
        side = walls_by_id[entry["wall"]]["side"]
        offset = float(entry.get("offsetFromMidpoint", 0.0))
        (wx, wy), (nx, ny), (tx, ty), _ = wall_frame(side, east_w, north_d)
        door_w = 3.4
        door_h = min(3.1, floor_h * 0.85)
        # Door frame & recessed glass door
        dx = wx + tx * offset + nx * 0.16
        dy = wy + ty * offset + ny * 0.16
        add_box(bm, (dx, dy, door_h / 2.0 + 0.25), oriented_dims(side, door_w, 0.26, door_h), 7)
        # Canopy slab + 2 portico columns
        canopy_d = 2.4
        cx = wx + tx * offset + nx * (canopy_d / 2.0)
        cy = wy + ty * offset + ny * (canopy_d / 2.0)
        add_box(bm, (cx, cy, door_h + 0.42), oriented_dims(side, door_w + 2.2, canopy_d, 0.34), 1)
        for sign in (-1.0, 1.0):
            px = wx + tx * (offset + sign * (door_w / 2.0 + 0.7)) + nx * (canopy_d - 0.22)
            py = wy + ty * (offset + sign * (door_w / 2.0 + 0.7)) + ny * (canopy_d - 0.22)
            add_box(bm, (px, py, (door_h + 0.25) / 2.0), (0.32, 0.32, door_h + 0.25), 1)
        # Entrance steps
        sx = wx + tx * offset + nx * 1.15
        sy = wy + ty * offset + ny * 1.15
        add_box(bm, (sx, sy, 0.15), oriented_dims(side, door_w + 2.4, 2.3, 0.30), 4)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name=f"{bid}_mesh")
    bm.to_mesh(mesh)
    bm.free()

    for m in mats:
        mesh.materials.append(m)

    obj = bpy.data.objects.new(name=bid, object_data=mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def main() -> None:
    args = parse_args()
    spec_path = Path(args.spec)
    out_path = Path(args.out)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    clear_scene()
    obj = build_building_mesh(spec)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    if not out_path.is_file() or out_path.stat().st_size < 100:
        raise RuntimeError(f"GLB export produced invalid file: {out_path}")
    print(f"EXPORTED_OK verts={len(obj.data.vertices)} faces={len(obj.data.polygons)} bytes={out_path.stat().st_size}")


if __name__ == "__main__":
    main()
