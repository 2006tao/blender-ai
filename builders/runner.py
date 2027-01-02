from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from builders.building_spec import building_spec_hash, normalize_building_spec
from server.config import (
    PROJECT_ROOT,
    detect_blender,
    get_blender_timeout_sec,
    get_data_dir,
    sanitize_subprocess_env,
)

EXPORT_SCRIPT = PROJECT_ROOT / "builders" / "export_building.py"


@dataclass
class BuildResult:
    ok: bool
    asset_key: str | None = None
    rel_path: str | None = None
    byte_size: int = 0
    sha256: str | None = None
    duration_ms: float = 0.0
    cached: bool = False
    meta: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    log_ref: str | None = None


def verify_glb_file(path: Path) -> dict[str, Any]:
    """Validate binary glTF 2.0 header and JSON chunk structure."""
    if not path.is_file():
        raise ValueError("GLB file missing")
    data = path.read_bytes()
    if len(data) < 28:
        raise ValueError("GLB file too small")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Invalid GLB header: magic={magic!r}, version={version}")
    if length > len(data):
        raise ValueError(f"Truncated GLB: declared={length}, actual={len(data)}")
    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    if chunk_type != b"JSON":
        raise ValueError(f"First GLB chunk is not JSON: {chunk_type!r}")
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    if not meshes:
        raise ValueError("GLB contains zero meshes")
    return {
        "meshes": len(meshes),
        "nodes": len(nodes),
        "materials": len(gltf.get("materials", [])),
        "generator": gltf.get("asset", {}).get("generator", "unknown"),
    }


def export_building_glb(
    building: dict[str, Any],
    *,
    blender_path: str | None = None,
    timeout_sec: int | None = None,
    data_dir: Path | None = None,
    force_rebuild: bool = False,
) -> BuildResult:
    """Run Blender in an isolated temp dir, validate GLB, and atomically publish by content hash."""
    t0 = time.perf_counter()
    ddir = data_dir or get_data_dir()
    assets_dir = ddir / "assets"
    logs_dir = ddir / "logs"
    tmp_root = ddir / "tmp"
    for p in (assets_dir, logs_dir, tmp_root):
        p.mkdir(parents=True, exist_ok=True)

    spec = normalize_building_spec(building)
    spec_hash = building_spec_hash(spec)

    # Check if an identical geometry spec was already built & verified in this workspace
    cache_meta_path = assets_dir / f"spec_{spec_hash[:16]}.json"
    if not force_rebuild and cache_meta_path.is_file():
        try:
            cached = json.loads(cache_meta_path.read_text(encoding="utf-8"))
            target_file = ddir / cached["rel_path"]
            if target_file.is_file():
                # Verify cached GLB integrity on hit (corrupted/truncated cache triggers clean rebuild)
                verify_glb_file(target_file)
                if hashlib.sha256(target_file.read_bytes()).hexdigest() != cached.get("sha256"):
                    raise ValueError("Cached GLB checksum mismatch")
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                return BuildResult(
                    ok=True,
                    asset_key=cached["asset_key"],
                    rel_path=cached["rel_path"],
                    byte_size=cached["byte_size"],
                    sha256=cached["sha256"],
                    duration_ms=dur,
                    cached=True,
                    meta=cached.get("meta"),
                )
        except Exception:
            pass

    blender = blender_path or detect_blender()
    if not blender or not Path(blender).is_file():
        return BuildResult(
            ok=False,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code="BLENDER_NOT_FOUND",
            error_message="未找到 Blender 可执行文件（请设置 WORLDFORGE_BLENDER_PATH 或安装至 PATH）",
        )

    work_dir = tmp_root / f"bld_{spec['id']}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_file = work_dir / "spec.json"
    candidate_glb = work_dir / f"{spec['id']}.glb"
    spec_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [
        blender,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(EXPORT_SCRIPT),
        "--",
        "--spec",
        str(spec_file),
        "--out",
        str(candidate_glb),
    ]
    timeout = timeout_sec or get_blender_timeout_sec()
    log_id = f"blender_{spec['id']}_{uuid.uuid4().hex[:8]}.log"
    log_path = logs_dir / log_id

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=sanitize_subprocess_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            timeout=timeout,
            check=False,
        )
        combined_log = (proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or "")
        log_path.write_text(combined_log, encoding="utf-8")

        if proc.returncode != 0:
            return BuildResult(
                ok=False,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="BLENDER_EXPORT_FAILED",
                error_message=f"Blender 导出失败（exit={proc.returncode}），已保留旧版本资源",
                log_ref=log_id,
            )

        gltf_meta = verify_glb_file(candidate_glb)
        raw = candidate_glb.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        asset_key = f"glb_{spec['id']}_{sha[:16]}.glb"
        rel_path = f"assets/{asset_key}"
        final_path = ddir / rel_path

        # Atomic rename into assets dir (stage in assets dir first to guarantee same filesystem)
        staged_path = assets_dir / f".tmp_{uuid.uuid4().hex[:8]}_{asset_key}"
        shutil.copy2(candidate_glb, staged_path)
        os.replace(staged_path, final_path)

        meta = {
            "specHash": spec_hash,
            "buildingId": spec["id"],
            "floors": spec["floors"],
            "windows": spec["windows"],
            "corridors": spec["corridors"],
            "blender": Path(blender).name,
            "gltf": gltf_meta,
            "builtAt": time.time(),
        }
        cache_meta_path.write_text(
            json.dumps(
                {
                    "asset_key": asset_key,
                    "rel_path": rel_path,
                    "byte_size": len(raw),
                    "sha256": sha,
                    "meta": meta,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return BuildResult(
            ok=True,
            asset_key=asset_key,
            rel_path=rel_path,
            byte_size=len(raw),
            sha256=sha,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cached=False,
            meta=meta,
            log_ref=log_id,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(f"TIMEOUT after {timeout}s\n{exc.stdout or ''}\n{exc.stderr or ''}", encoding="utf-8")
        return BuildResult(
            ok=False,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code="BLENDER_TIMEOUT",
            error_message=f"Blender 导出超时（>{timeout}s），已保留旧版本资源",
            log_ref=log_id,
        )
    except Exception as exc:
        log_path.write_text(f"VERIFY_ERROR: {exc}\n", encoding="utf-8")
        return BuildResult(
            ok=False,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code="GLB_VALIDATION_FAILED",
            error_message=f"候选 GLB 校验失败: {exc}",
            log_ref=log_id,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
