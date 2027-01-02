from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from builders.runner import BuildResult, export_building_glb
from server.app import create_app
from server.coords import blender_to_enu, compute_entry_world_enu, enu_to_blender, enu_to_three, three_to_enu
from server.db import Database
from server.run import RunManager
from server.scene import SceneEngine, SceneError, load_acceptance_fixture, load_demo_site_fixture


def test_coordinate_roundtrip_and_entry_order_independence():
    # Three unit axes + known south entry point round-trip across ENU <-> Blender <-> Three.js
    for pt in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [3.0, 6.0, 0.0]):
        assert blender_to_enu(enu_to_blender(pt)) == pt
        assert three_to_enu(enu_to_three(pt)) == pt

    # East=+X, North=-Z, Up=+Y in Three.js
    assert enu_to_three([3.0, 12.0, 0.0]) == [3.0, 0.0, -12.0]

    # Reordering walls (cyclic shift of wall list) must NOT change entry attribution
    walls = [
        {"id": "ta-n", "side": "north"},
        {"id": "ta-e", "side": "east"},
        {"id": "ta-s", "side": "south"},
        {"id": "ta-w", "side": "west"},
    ]
    shifted = walls[2:] + walls[:2]
    entry = {"wall": "ta-s", "offsetFromMidpoint": 0}
    assert compute_entry_world_enu([0, 12, 0], [36, 12, 18], walls, entry) == [0.0, 6.0, 0.0]
    assert compute_entry_world_enu([3, 12, 0], [36, 12, 18], shifted, entry) == [3.0, 6.0, 0.0]


def test_m0_m1_m2_full_acceptance_flow_with_real_blender(tmp_path: Path):
    """Drives fixtures/acceptance.json end-to-end: build -> gate -> intervene -> finish lib-b -> refine -> undo -> redo -> resume."""
    acc = load_acceptance_fixture()
    db = Database(tmp_path / "wf.db")
    scene = SceneEngine(db, data_dir=tmp_path)
    runs = RunManager(db, scene)
    try:
        # M0: initial site layout has NO built geometry
        snap0 = scene.ensure_demo_project(reset=True)
        assert snap0["headRevision"] == 0
        assert all(not o["built"] for o in snap0["objects"])

        # M1: Start build with deterministic gate BEFORE lib-b (no sleep!)
        run_info = runs.start_run(
            "demo-school",
            mode="replay",
            command_text=acc["build"]["text"],
            ops=acc["build"]["replay"],
            hold_before_targets=["lib-b"],
        )
        rid = run_info["runId"]
        wait1 = runs.wait_until_idle(rid, timeout=30.0)
        assert wait1["status"] == "gated"
        assert wait1["gatedTarget"] == "lib-b"

        snap_mid = scene.get_state_snapshot("demo-school")
        by_id_mid = {o["id"]: o for o in snap_mid["objects"]}
        assert by_id_mid["ground"]["built"] is True
        assert by_id_mid["roads"]["built"] is True
        assert by_id_mid["teach-a"]["built"] is True
        assert by_id_mid["teach-a"]["assetKey"] is not None
        assert by_id_mid["lib-b"]["built"] is False
        teach_a_glb_initial = by_id_mid["teach-a"]["assetKey"]

        # M2 Intervene while lib-b is held: move teach-a east 3m + keep ta-n open
        intervene_res = runs.intervene(
            "demo-school",
            command_text=acc["intervene"]["text"],
            ops=acc["intervene"]["replay"],
            selected_id=acc["intervene"]["selected"],
            request_id="req-intervene-1",
            run_id=rid,
        )
        assert intervene_res["ok"] is True
        move_change = next(c for c in intervene_res["changes"] if c["op"] == "move")
        corridor_change = next(c for c in intervene_res["changes"] if c["op"] == "set_corridor")
        assert corridor_change["noOp"] is True  # ta-n was already open -> no useless geometry rebuild!

        # Pure translation MUST NOT re-export GLB!
        snap_after_int = scene.get_state_snapshot("demo-school")
        by_id_int = {o["id"]: o for o in snap_after_int["objects"]}
        assert by_id_int["teach-a"]["assetKey"] == teach_a_glb_initial
        assert by_id_int["teach-a"]["state"]["position"] == acc["intervene"]["expect"]["position"]
        assert by_id_int["teach-a"]["state"]["entryWorldEnu"] == acc["intervene"]["expect"]["entry"]

        # User explicit confirmation & lock on corridors.ta-n = open
        uc = acc["intervene"]["userConfirm"]
        fact = scene.confirm_field("demo-school", uc["target"], uc["field"], uc["value"], locked=True)
        assert fact["locked"] is True

        # Release gate so lib-b completes at its original position
        runs.release_gate(rid, "lib-b")
        wait2 = runs.wait_until_idle(rid, timeout=30.0)
        assert wait2["status"] == "completed"

        snap_built = scene.get_state_snapshot("demo-school")
        by_id_built = {o["id"]: o for o in snap_built["objects"]}
        assert by_id_built["lib-b"]["built"] is True
        assert by_id_built["lib-b"]["assetKey"] is not None
        assert by_id_built["lib-b"]["state"]["position"] == acc["intervene"]["expect"]["libraryPositionAfterBuild"]
        lib_asset_before_refine = by_id_built["lib-b"]["assetKey"]

        # M2 Refine: change south windows on teach-a to 12 per floor (re-exports ONLY teach-a GLB)
        refine_res = scene.apply_operations("demo-school", acc["refine"]["replay"], selected_id="teach-a", source="refine")
        assert refine_res["ok"] is True
        snap_refined = scene.get_state_snapshot("demo-school")
        by_id_ref = {o["id"]: o for o in snap_refined["objects"]}
        assert by_id_ref["teach-a"]["state"]["windows"]["ta-s"] == acc["refine"]["expect"]["windowsPerFloor"]
        assert by_id_ref["teach-a"]["state"]["floors"] == acc["refine"]["expect"]["floors"]
        assert by_id_ref["teach-a"]["state"]["corridors"]["ta-n"] == acc["refine"]["expect"]["corridor"]
        assert by_id_ref["teach-a"]["assetKey"] != teach_a_glb_initial  # new GLB with 12 windows!
        assert by_id_ref["lib-b"]["assetKey"] == lib_asset_before_refine  # library untouched!
        teach_a_glb_12win = by_id_ref["teach-a"]["assetKey"]

        # M2 Partial Undo: undo ONLY the move from intervene; keep lib-b, 12 windows, and locked corridor!
        undo_res = scene.undo_change("demo-school", move_change["id"])
        assert undo_res["ok"] is True
        snap_undone = scene.get_state_snapshot("demo-school")
        by_id_un = {o["id"]: o for o in snap_undone["objects"]}
        assert by_id_un["teach-a"]["state"]["position"] == acc["undo"]["expect"]["position"]
        assert by_id_un["teach-a"]["state"]["entryWorldEnu"] == acc["undo"]["expect"]["entry"]
        assert by_id_un["lib-b"]["built"] == acc["undo"]["expect"]["hasLibrary"]
        assert by_id_un["teach-a"]["state"]["windows"]["ta-s"] == acc["undo"]["expect"]["windowsPerFloor"]
        assert by_id_un["teach-a"]["assetKey"] == teach_a_glb_12win  # undo move kept 12-window GLB!
        locked_facts = [f for f in snap_undone["facts"] if f["objectId"] == "teach-a" and f["field"] == "corridors.ta-n" and f["locked"]]
        assert len(locked_facts) == 1 and locked_facts[0]["value"] == "open"

        # Redo by undoing the undo change -> new revision restores position [3, 12, 0]!
        redo_res = scene.undo_change("demo-school", undo_res["redoChangeId"])
        assert redo_res["ok"] is True
        snap_redone = scene.get_state_snapshot("demo-school")
        assert {o["id"]: o for o in snap_redone["objects"]}["teach-a"]["state"]["position"] == [3.0, 12.0, 0.0]

        # Undo once more to leave final state matching undo expectation, then verify restart persistence
        scene.undo_change("demo-school", redo_res["redoChangeId"])
    finally:
        runs.stop()

    # Simulate service restart on same SQLite DB
    db2 = Database(tmp_path / "wf.db")
    scene2 = SceneEngine(db2, data_dir=tmp_path)
    snap_restarted = scene2.get_state_snapshot("demo-school")
    by_id_rs = {o["id"]: o for o in snap_restarted["objects"]}
    assert by_id_rs["teach-a"]["state"]["position"] == [0.0, 12.0, 0.0]
    assert by_id_rs["teach-a"]["state"]["windows"]["ta-s"] == 12
    assert by_id_rs["lib-b"]["built"] is True
    assert any(f["field"] == "corridors.ta-n" and f["locked"] and f["value"] == "open" for f in snap_restarted["facts"])


def test_m2_negative_cases_and_race_condition(tmp_path: Path):
    """Covers all 6 negative cases + race condition from fixtures/acceptance.json."""
    acc = load_acceptance_fixture()
    db = Database(tmp_path / "wf_neg.db")
    scene = SceneEngine(db, data_dir=tmp_path)
    scene.ensure_demo_project(reset=True)
    # Lock corridors.ta-n = open
    scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)
    rev_before = scene.get_state_snapshot("demo-school")["headRevision"]

    # Negative 1: locked field attempt to close -> reject with FIELD_LOCKED, no revision bump
    with pytest.raises(SceneError) as e1:
        scene.apply_operations("demo-school", acc["negative"][0]["replay"])
    assert e1.value.code == "FIELD_LOCKED"
    assert e1.value.field == "corridors.ta-n"
    assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_before

    # Negative 2: invalid window count 0 -> reject with valid integer range
    with pytest.raises(SceneError) as e2:
        scene.apply_operations("demo-school", acc["negative"][1]["replay"])
    assert e2.value.code == "INVALID_RANGE"
    assert "1..40" in str(e2.value.required)
    assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_before

    # Negative 3: duplicate delivery of same move requestId -> applies ONLY ONCE (+3m total, NOT +6m!)
    r1 = scene.apply_operations("demo-school", [{"op": "move", "target": "teach-a", "delta": [3, 0, 0]}], request_id="idem-move-1")
    r2 = scene.apply_operations("demo-school", [{"op": "move", "target": "teach-a", "delta": [3, 0, 0]}], request_id="idem-move-1")
    assert r2.get("idempotentReplay") is True
    assert r1["revision"] == r2["revision"]
    pos = {o["id"]: o for o in scene.get_state_snapshot("demo-school")["objects"]}["teach-a"]["state"]["position"]
    assert pos == [3.0, 12.0, 0.0]

    # Negative 4: duplicate display name without selection -> AMBIGUOUS_TARGET listing candidates, zero mutation
    scene.add_duplicate_named_building("demo-school", "teach-a-dup", "教学楼 A", [-40.0, 12.0, 0.0])
    rev_dup = scene.get_state_snapshot("demo-school")["headRevision"]
    with pytest.raises(SceneError) as e4:
        scene.apply_operations("demo-school", [{"op": "move", "target": "教学楼 A", "delta": [1, 0, 0]}])
    assert e4.value.code == "AMBIGUOUS_TARGET"
    assert len(e4.value.details["candidates"]) == 2
    assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_dup

    # Negative 5 & 6 + Race: slow candidate arriving after pause, cancel, or newer intervention on same building
    # Use a deterministic barrier builder (no arbitrary sleep!)
    started_ev = threading.Event()
    release_ev = threading.Event()

    def slow_builder(b_state: dict) -> BuildResult:
        started_ev.set()
        release_ev.wait(timeout=5.0)
        return export_building_glb(b_state, data_dir=tmp_path)

    # First build teach-a normally
    scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])

    # Negative 5: candidate finishes while paused -> MUST NOT commit while paused, resumes & commits after resume!
    scene_slow = SceneEngine(db, data_dir=tmp_path, builder_fn=slow_builder)
    runs_pause = RunManager(db, scene_slow)
    try:
        started_ev.clear()
        release_ev.clear()
        r_pause = runs_pause.start_run(
            "demo-school",
            mode="replay",
            command_text="pause test",
            ops=[{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 11}],
        )
        assert started_ev.wait(timeout=5.0)
        runs_pause.control_run("demo-school", r_pause["runId"], "pause")
        rev_paused = scene.get_state_snapshot("demo-school")["headRevision"]
        release_ev.set()
        time.sleep(0.3)
        # Still paused: MUST NOT have committed 11 windows!
        assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_paused
        assert {o["id"]: o for o in scene.get_state_snapshot("demo-school")["objects"]}["teach-a"]["state"]["windows"]["ta-s"] == 10
        # Resume: re-validates and commits cleanly!
        runs_pause.control_run("demo-school", r_pause["runId"], "resume")
        assert runs_pause.wait_until_idle(r_pause["runId"], timeout=15.0)["status"] == "completed"
        assert {o["id"]: o for o in scene.get_state_snapshot("demo-school")["objects"]}["teach-a"]["state"]["windows"]["ta-s"] == 11
    finally:
        runs_pause.stop()

    # Negative 6: candidate finishes after cancel -> MUST be discarded, preserving committed scene!
    runs_cancel = RunManager(db, scene_slow)
    try:
        started_ev.clear()
        release_ev.clear()
        r_can = runs_cancel.start_run(
            "demo-school",
            mode="replay",
            command_text="cancel test",
            ops=[{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 14}],
        )
        assert started_ev.wait(timeout=5.0)
        runs_cancel.control_run("demo-school", r_can["runId"], "cancel")
        rev_can = scene.get_state_snapshot("demo-school")["headRevision"]
        release_ev.set()
        time.sleep(0.3)
        assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_can
        assert {o["id"]: o for o in scene.get_state_snapshot("demo-school")["objects"]}["teach-a"]["state"]["windows"]["ta-s"] == 11
    finally:
        runs_cancel.stop()

    # Race test: stale window change starts on older version; newer intervention commits first; stale candidate arrives last -> NO overwrite!
    runs_race = RunManager(db, scene_slow)
    try:
        started_ev.clear()
        release_ev.clear()
        r_race = runs_race.start_run(
            "demo-school",
            mode="replay",
            command_text="old window edit 8",
            ops=[{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 8}],
        )
        assert started_ev.wait(timeout=5.0)
        # While old candidate (8 windows) is still exporting in Blender, newer intervention sets 12 windows directly
        scene.apply_operations("demo-school", [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 12}])
        runs_race.bump_target_generation("demo-school", "teach-a")
        rev_after_new = scene.get_state_snapshot("demo-school")["headRevision"]

        # Now let old candidate (8 windows) finish last
        release_ev.set()
        runs_race.wait_until_idle(r_race["runId"], timeout=15.0)

        snap_final = scene.get_state_snapshot("demo-school")
        assert snap_final["headRevision"] == rev_after_new
        assert {o["id"]: o for o in snap_final["objects"]}["teach-a"]["state"]["windows"]["ta-s"] == 12
    finally:
        runs_race.stop()


def test_m0_api_modes_and_security_boundaries(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("WORLDFORGE_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("WORLDFORGE_GEMINI_API_KEY", raising=False)
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["ok"] is True
        assert h["model"]["configured"] is False

        # Real mode without credentials returns structured error (no silent fake success, no billing)
        r_real = client.post("/commands", json={"projectId": "demo-school", "text": "把教学楼往西挪1.7米", "mode": "real"})
        assert r_real.status_code == 200
        body_real = r_real.json()
        assert body_real["ok"] is False
        assert body_real["code"] == "MODEL_NOT_CONFIGURED"

        # Replay mode refuses to fake Chinese NLU when no structured ops/scenarioStep provided
        r_rep = client.post("/commands", json={"projectId": "demo-school", "text": "把教学楼往西挪1.7米", "mode": "replay"})
        assert r_rep.status_code == 200
        body_rep = r_rep.json()
        assert body_rep["ok"] is False
        assert body_rep["code"] == "REPLAY_REQUIRES_STRUCTURED_INTENT"

        # Asset path traversal blocked
        r_bad = client.get("/assets/..%2Fworldforge.db")
        assert r_bad.status_code in (400, 404)

        # Non-localhost origin rejected
        r_origin = client.get("/state", headers={"Origin": "https://evil.example.com"})
        assert r_origin.status_code == 403

        # Empty project prompts for school info or explicit demo authorization
        client.post("/projects/blank")
        r_blank = client.post("/commands", json={"projectId": "blank-school", "text": "帮我造一个我的学校", "mode": "replay"})
        assert r_blank.status_code == 200
        b = r_blank.json()
        assert b["needsInput"] is True
        assert b["offerDemoFallback"] is True
