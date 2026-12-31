from __future__ import annotations

import json
import re
import struct
import subprocess
from pathlib import Path
from typing import Any

from server.config import detect_xiangyang_dir

ID_TOKEN_RE = re.compile(r"(?:^|_)(\d{6,})(?:_|$)")


def _read_glb_node_names(glb_path: Path) -> list[str]:
    """Read glTF 2.0 JSON chunk from GLB strictly read-only to extract original node names."""
    with glb_path.open("rb") as f:
        header = f.read(20)
        if len(header) < 20:
            raise ValueError("GLB header too short")
        magic, version, _total_len = struct.unpack_from("<4sII", header, 0)
        if magic != b"glTF" or version != 2:
            raise ValueError("Not a valid glTF 2.0 GLB")
        chunk_len, chunk_type = struct.unpack_from("<I4s", header, 12)
        if chunk_type != b"JSON":
            raise ValueError("Missing JSON chunk")
        json_bytes = f.read(chunk_len)
    gltf = json.loads(json_bytes.decode("utf-8"))
    return [str(n.get("name", "")) for n in gltf.get("nodes", [])]


def _git_head_readonly(repo_dir: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


class XiangyangReadOnlyLoader:
    """Strictly read-only compatibility importer for Xiangyang No. 4 campus baseline."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or detect_xiangyang_dir()
        self._cached_index: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        if not self.base_dir or not self.base_dir.is_dir():
            return {"available": False, "reason": "未检测到襄阳四中参考工程目录"}
        osm_p = self.base_dir / "data" / "osmData.json"
        glb_p = self.base_dir / "export" / "campus_normal.glb"
        tp_p = self.base_dir / "export" / "teleport_points.json"
        missing = [str(p.relative_to(self.base_dir)) for p in (osm_p, glb_p) if not p.is_file()]
        if missing:
            return {"available": False, "reason": f"缺少必要只读输入: {', '.join(missing)}"}
        return {
            "available": True,
            "readOnly": True,
            "commit": _git_head_readonly(self.base_dir),
            "hasTeleports": tp_p.is_file(),
            "glbBytes": glb_p.stat().st_size,
        }

    def load_index(self) -> dict[str, Any]:
        if self._cached_index is not None:
            return self._cached_index

        st = self.status()
        if not st.get("available"):
            return st

        assert self.base_dir is not None
        osm = json.loads((self.base_dir / "data" / "osmData.json").read_text(encoding="utf-8"))
        campus_buildings: list[dict[str, Any]] = osm.get("campusBuildings", [])
        glb_nodes = _read_glb_node_names(self.base_dir / "export" / "campus_normal.glb")

        # Index GLB nodes by numeric OSM ID token
        nodes_by_osm_id: dict[str, list[str]] = {}
        shared_parts: list[str] = []
        for n in glb_nodes:
            if not n:
                continue
            m = ID_TOKEN_RE.search(n)
            if m:
                nodes_by_osm_id.setdefault(m.group(1), []).append(n)
            elif any(k in n.lower() for k in ("stair", "sign", "corridor", "podium", "roof", "interior")):
                shared_parts.append(n)

        buildings_out: list[dict[str, Any]] = []
        mapped_count = 0
        unmapped_count = 0
        ambiguous_count = 0

        for b in campus_buildings:
            oid = str(b.get("id"))
            matched_nodes = nodes_by_osm_id.get(oid, [])
            if len(matched_nodes) == 1:
                match_status = "mapped"
                mapped_count += 1
            elif len(matched_nodes) > 1:
                match_status = "ambiguous"
                ambiguous_count += 1
            else:
                match_status = "unmapped"
                unmapped_count += 1

            buildings_out.append(
                {
                    "id": oid,
                    "name": b.get("name") or f"建筑_{oid}",
                    "altName": b.get("altName") or "",
                    "nameEn": b.get("nameEn") or "",
                    "levels": b.get("levels"),
                    "buildingType": b.get("building") or "yes",
                    "center": b.get("center"),
                    "area": b.get("area"),
                    "matchStatus": match_status,
                    "glbNodes": matched_nodes,
                    "readOnly": True,
                    "notes": "主楼节点不包含所有楼梯、室内和标识牌；真实工程仅只读查看与局部上下文检查。",
                }
            )

        teleports = []
        tp_p = self.base_dir / "export" / "teleport_points.json"
        if tp_p.is_file():
            tp_raw = json.loads(tp_p.read_text(encoding="utf-8"))
            teleports = tp_raw.get("points", []) if isinstance(tp_raw, dict) else tp_raw

        self._cached_index = {
            "available": True,
            "readOnly": True,
            "commit": st["commit"],
            "glbUrl": "/xiangyang/campus_normal.glb",
            "totalCampusBuildings": len(campus_buildings),
            "mappedCount": mapped_count,
            "unmappedCount": unmapped_count,
            "ambiguousCount": ambiguous_count,
            "sharedPartSampleCount": len(shared_parts),
            "totalGlbNodes": len(glb_nodes),
            "buildings": buildings_out,
            "teleports": teleports,
        }
        return self._cached_index

    def inspect_building(self, source_id: str) -> dict[str, Any] | None:
        idx = self.load_index()
        if not idx.get("available"):
            return None
        by_id = {b["id"]: b for b in idx["buildings"]}
        target = by_id.get(str(source_id))
        if not target:
            return None
        # Compute 3 nearest neighbors in OSM plane for localized context verification
        neighbors = []
        tc = target.get("center")
        if tc and len(tc) == 2:
            import math
            for other in idx["buildings"]:
                if other["id"] == target["id"] or not other.get("center"):
                    continue
                oc = other["center"]
                d = round(math.hypot(tc[0] - oc[0], tc[1] - oc[1]), 2)
                neighbors.append({"id": other["id"], "name": other["name"], "distanceM": d, "levels": other["levels"]})
            neighbors.sort(key=lambda x: x["distanceM"])
        return {
            "readOnly": True,
            "commit": idx["commit"],
            "building": target,
            "directNeighbors": neighbors[:3],
            "contextPolicy": "仅加载选中建筑与 3 个直接邻居摘要，未发送全部 46 栋建筑",
        }

    def get_glb_path(self) -> Path | None:
        if not self.base_dir:
            return None
        p = (self.base_dir / "export" / "campus_normal.glb").resolve()
        return p if p.is_file() else None
