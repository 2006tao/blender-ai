from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from server.agent import AgentOrchestrator
from server.context import ContextBuilder, generate_synthetic_reference_image
from server.db import Database
from server.run import RunManager
from server.scene import SceneEngine, SceneError


def _register_test_png(scene: SceneEngine, tmp_path: Path, name: str, w: int, h: int, color: tuple[int, int, int]) -> str:
    obs_dir = tmp_path / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)
    p = obs_dir / name
    Image.new("RGB", (w, h), color).save(p, format="PNG")
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    scene.register_asset("demo-school", name, "image", f"observations/{name}", len(raw), sha, {"width": w, "height": h})
    return name


def test_m4_on_demand_context_100_buildings_and_constraints(tmp_path: Path):
    db = Database(tmp_path / "wf_m4.db")
    scene = SceneEngine(db, data_dir=tmp_path)
    runs = RunManager(db, scene)
    ctx_builder = ContextBuilder(db, scene)
    agent = AgentOrchestrator(db, scene, runs, ctx_builder)
    try:
        scene.ensure_demo_project(reset=True)
        scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])
        scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)
        scene.apply_operations("demo-school", [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 12}])

        try:
            scene.apply_operations("demo-school", [{"op": "set_corridor", "target": "teach-a", "wall": "ta-n", "value": "closed"}])
        except SceneError as exc:
            scene.record_failed_attempt("demo-school", "teach-a", "corridors.ta-n", exc.to_dict())

        # Record real PNG observation files so dimensions are read from actual PNGs (never hardcoded)
        rev = scene.get_state_snapshot("demo-school")["headRevision"]
        full_k = _register_test_png(scene, tmp_path, "full_test.png", 1280, 720, (120, 160, 200))
        crop_k = _register_test_png(scene, tmp_path, "crop_test.png", 440, 280, (180, 140, 110))
        mini_k = _register_test_png(scene, tmp_path, "mini_test.png", 256, 144, (100, 130, 160))
        scene.record_observation(
            "demo-school",
            "test-client",
            rev,
            camera={"position": [14, 28, 56], "target": [16, 6, -12]},
            selected_id="teach-a",
            screenshot_key=crop_k,
            meta={"fullAssetKey": full_k, "cropAssetKey": crop_k, "minimapAssetKey": mini_k},
        )

        # Add 100 unrelated buildings deterministically on non-overlapping grid
        added = scene.add_synthetic_buildings("demo-school", 100)
        assert len(added) == 100

        goal = "只把南侧每层窗户改成十二扇。"
        ctx_a = ctx_builder.build_context(
            "demo-school", user_goal=goal, strategy="full", selected_id="teach-a", include_visual=True, allow_external_image_send=True
        )
        ctx_b = ctx_builder.build_context(
            "demo-school", user_goal=goal, strategy="on_demand", selected_id="teach-a", include_visual=True, allow_external_image_send=True
        )

        # Strategy B MUST preserve 100% of locks and reduce context payload bytes & real image pixels
        assert ctx_b["allLocksPreserved"] is True
        assert ctx_b["lockedFactsIncluded"] == 1
        assert ctx_b["promptBytes"] < ctx_a["promptBytes"] * 0.35
        assert ctx_a["imagePixels"] == 1280 * 720
        assert ctx_b["imagePixels"] == 440 * 280 + 256 * 144
        assert ctx_b["imagePixels"] < ctx_a["imagePixels"] * 0.35
        assert "extra-bldg-099" not in str(ctx_b["payload"])

        # Without allow_external_image_send -> actual sent image pixels MUST be 0 (never falsely claimed!)
        ctx_b_ref = ctx_builder.build_context(
            "demo-school", user_goal=goal, strategy="on_demand", selected_id="teach-a", include_visual=True, allow_external_image_send=False
        )
        assert ctx_b_ref["imagePixels"] == 0
        assert ctx_b_ref["externalImageBytesAttached"] is False
        assert ctx_b_ref["capturedImagePixels"] == 440 * 280 + 256 * 144

        # Hard constraint budget protection: refuse silent truncation if locks exceed tiny max_bytes
        ctx_over = ctx_builder.build_context("demo-school", user_goal=goal, strategy="on_demand", selected_id="teach-a", max_bytes=30)
        assert ctx_over["budgetExceeded"] is True

        # Visual deduplication: same revision + camera + content MUST NOT attach duplicate pixels
        seen = {ctx_b["payload"]["visual"]["viewKey"]}
        ctx_b_dedup = ctx_builder.build_context(
            "demo-school",
            user_goal=goal,
            strategy="on_demand",
            selected_id="teach-a",
            include_visual=True,
            allow_external_image_send=True,
            seen_view_keys=seen,
        )
        assert ctx_b_dedup["imagePixels"] == 0
        assert ctx_b_dedup["payload"]["visual"]["deduped"] is True

        # Cross-session resume query (no mutation, reports confirmed corridor + 12 windows)
        rev_before = scene.get_state_snapshot("demo-school")["headRevision"]
        res_resume = agent.handle_command("demo-school", text="我上次确认的走廊是什么状态？", mode="replay", scenario_step="resume")
        assert res_resume["ok"] is True
        assert res_resume["mutated"] is False
        assert scene.get_state_snapshot("demo-school")["headRevision"] == rev_before
        assert "corridors.ta-n" in res_resume["answer"] and "开放" in res_resume["answer"]
        assert "12 扇窗" in res_resume["answer"]

        # Deliberate tool failure returns compact error first; log excerpt loaded only on explicit diagnose
        fail_tool = agent.execute_tool("demo-school", "apply", {"ops": [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 0}]})
        assert fail_tool["ok"] is False
        assert fail_tool["error"]["code"] == "INVALID_RANGE"
        assert "traceback" not in str(fail_tool).lower()

        # Local synthetic reference image creation
        ref = generate_synthetic_reference_image("demo-school", "teach-a", data_dir=tmp_path)
        assert (tmp_path / ref["relPath"]).is_file()
        assert ref["registered"] is False
    finally:
        runs.stop()
