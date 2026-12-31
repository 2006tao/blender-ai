from __future__ import annotations

from pathlib import Path

from builders.runner import export_building_glb, verify_glb_file
from server.config import detect_blender
from server.scene import load_demo_site_fixture


def test_real_blender_export_and_geometry_variation(tmp_path: Path):
    blender = detect_blender()
    assert blender is not None, "Blender 4.5 must be available for M1 verification"

    site = load_demo_site_fixture()
    teach_a = dict(site["buildings"][0])
    lib_b = dict(site["buildings"][1])

    res_a = export_building_glb(teach_a, data_dir=tmp_path, force_rebuild=True)
    assert res_a.ok is True
    assert res_a.asset_key and res_a.rel_path
    assert (tmp_path / res_a.rel_path).is_file()
    gltf_a = verify_glb_file(tmp_path / res_a.rel_path)
    assert gltf_a["meshes"] >= 1
    assert "Blender" in gltf_a["generator"]

    res_b = export_building_glb(lib_b, data_dir=tmp_path, force_rebuild=True)
    assert res_b.ok is True
    assert res_b.sha256 != res_a.sha256  # Two buildings have distinct geometry/materials

    # Changing south windows from 10 to 12 MUST produce a distinct GLB hash & larger mesh
    teach_a_12 = {**teach_a, "windows": {**teach_a["windows"], "ta-s": 12}}
    res_a12 = export_building_glb(teach_a_12, data_dir=tmp_path, force_rebuild=True)
    assert res_a12.ok is True
    assert res_a12.sha256 != res_a.sha256
    assert res_a12.byte_size > res_a.byte_size

    # Pure position translation MUST hit the exact same geometry spec hash (cache hit, zero rebuild)
    teach_a_moved = {**teach_a_12, "position": [3.0, 12.0, 0.0]}
    res_moved = export_building_glb(teach_a_moved, data_dir=tmp_path, force_rebuild=False)
    assert res_moved.ok is True
    assert res_moved.cached is True
    assert res_moved.asset_key == res_a12.asset_key


def test_blender_failure_preserves_old_assets(tmp_path: Path):
    site = load_demo_site_fixture()
    teach_a = dict(site["buildings"][0])
    # First build succeeds
    res_ok = export_building_glb(teach_a, data_dir=tmp_path, force_rebuild=True)
    assert res_ok.ok is True
    ok_path = tmp_path / res_ok.rel_path
    assert ok_path.is_file()

    # Nonexistent blender executable produces structured error & does NOT delete existing valid asset
    res_fail = export_building_glb(
        teach_a,
        blender_path="/nonexistent/blender-bin",
        data_dir=tmp_path,
        force_rebuild=True,
    )
    assert res_fail.ok is False
    assert res_fail.error_code == "BLENDER_NOT_FOUND"
    assert ok_path.is_file()
