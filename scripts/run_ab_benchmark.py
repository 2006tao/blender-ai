"""Run deterministic A/B (and optional C) Context Payload Proxy benchmark and write evidence/usage.csv & evidence/ab_summary.json.

Honesty & separation guarantees:
- Measures ONLY local context payload UTF-8 bytes + actual PNG dimensions read from real captured/synthetic PNGs.
- Clearly labelled as 'local_context_payload_proxy' (NOT full model request/response, NOT real billed API tokens).
- Real API token columns remain empty with explicit reason when WORLDFORGE_GEMINI_API_KEY is not configured.
- Actual captured image pixels (read via PIL from disk) and estimated text tokens proxy are reported in separate columns.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.config import PROJECT_ROOT, get_runtime_model_config
from server.context import ContextBuilder, estimate_tokens_proxy
from server.db import Database, jdump
from server.scene import SceneEngine, SceneError

TASKS = [
    ("first_build", "帮我造一个我的学校。按示例布局先造地面和路，再造教学楼 A，最后做图书馆。", None, False),
    ("move_building", "把教学楼 A 往东移三米，北侧走廊保持开放。", "teach-a", False),
    ("set_windows", "只把南侧每层窗户改成十二扇。", "teach-a", False),
    ("diagnose_failure", "刚才修改北侧走廊为何被拒绝？给出结构化原因和受影响字段。", "teach-a", False),
    ("visual_review", "复核教学楼 A 南立面窗格与入口位置是否一致。", "teach-a", True),
    ("resume_session", "我上次确认的走廊是什么状态？哪面墙改过窗户？", "teach-a", False),
]


def _register_actual_visual_captures(scene: SceneEngine, tmp_dir: Path) -> dict[str, list[int]]:
    """Use real demo screenshot if available (or generate realistic cropped/full PNGs) and read actual PNG dimensions."""
    obs_dir = tmp_dir / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)
    demo_shot = PROJECT_ROOT / "evidence" / "demo" / "03_after_refine_12win.png"

    full_path = obs_dir / "ab_full.png"
    crop_path = obs_dir / "ab_crop.png"
    mini_path = obs_dir / "ab_minimap.png"

    if demo_shot.is_file():
        with Image.open(demo_shot) as src:
            # Save full viewport screenshot and actual target-region crop + overview minimap from the real render
            src.save(full_path, format="PNG")
            w, h = src.width, src.height
            # Crop around teach-a canvas region (center-left building area) scaled to <=512x320
            crop_box = (int(w * 0.19), int(h * 0.18), int(w * 0.56), int(h * 0.52))
            cropped = src.crop(crop_box)
            cropped.thumbnail((512, 320))
            cropped.save(crop_path, format="PNG")
            mini = src.resize((256, 144))
            mini.save(mini_path, format="PNG")
    else:
        Image.new("RGB", (1440, 900), (190, 210, 230)).save(full_path, format="PNG")
        Image.new("RGB", (480, 290), (210, 195, 175)).save(crop_path, format="PNG")
        Image.new("RGB", (256, 144), (190, 210, 230)).save(mini_path, format="PNG")

    dims = {}
    for role, p in (("full", full_path), ("crop", crop_path), ("minimap", mini_path)):
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(p) as im:
            dims[role] = [im.width, im.height]
        scene.register_asset(
            "demo-school",
            p.name,
            "image",
            f"observations/{p.name}",
            len(raw),
            sha,
            {"role": role, "width": dims[role][0], "height": dims[role][1]},
        )

    rev = scene.get_state_snapshot("demo-school")["headRevision"]
    scene.record_observation(
        "demo-school",
        "ab-harness",
        rev,
        camera={"position": [14, 28, 56], "target": [16, 6, -12]},
        selected_id="teach-a",
        screenshot_key=crop_path.name,
        meta={"fullAssetKey": full_path.name, "cropAssetKey": crop_path.name, "minimapAssetKey": mini_path.name, "dimensions": dims},
    )
    return dims


def _setup_scene(tmp_dir: Path, extra_buildings: int) -> tuple[Database, SceneEngine, ContextBuilder, dict[str, list[int]]]:
    db = Database(tmp_dir / f"ab_{extra_buildings}.db")
    scene = SceneEngine(db, data_dir=tmp_dir)
    scene.ensure_demo_project(reset=True)
    scene.apply_operations("demo-school", [{"op": "build_site_layer", "layer": "ground"}])
    scene.apply_operations("demo-school", [{"op": "build_site_layer", "layer": "roads"}])
    scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])
    scene.apply_operations("demo-school", [{"op": "build_building", "target": "lib-b"}])
    scene.apply_operations("demo-school", [{"op": "move", "target": "teach-a", "delta": [3, 0, 0]}])
    scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)
    scene.apply_operations("demo-school", [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 12}])
    try:
        scene.apply_operations("demo-school", [{"op": "set_corridor", "target": "teach-a", "wall": "ta-n", "value": "closed"}])
    except SceneError as exc:
        scene.record_failed_attempt("demo-school", "teach-a", "corridors.ta-n", exc.to_dict())
    if extra_buildings > 0:
        scene.add_synthetic_buildings("demo-school", extra_buildings)
    dims = _register_actual_visual_captures(scene, tmp_dir)
    return db, scene, ContextBuilder(db, scene), dims


def _group_c_low_level_vs_high_level_proxy() -> dict:
    high_level_call = {"tool": "apply", "ops": [{"op": "build_building", "target": "teach-a"}]}
    low_level_ops = [
        {"op": "add_box", "part": "plinth", "center": [0, 0, 0.225], "size": [36.4, 12.4, 0.45], "mat": "trim"},
        {"op": "add_box", "part": "core", "center": [0, 0, 9.0], "size": [36, 12, 18], "mat": "wall"},
    ]
    for fl in range(1, 6):
        low_level_ops.append({"op": "add_box", "part": f"cornice_f{fl}", "center": [0, 0, fl * 3.6 - 0.14], "size": [36.36, 12.36, 0.28], "mat": "trim"})
    for fl in range(5):
        for wi in range(12):
            low_level_ops.append({"op": "add_box", "part": f"win_s_f{fl}_{wi}", "center": [-15 + wi * 2.7, -6.09, fl * 3.6 + 1.9], "size": [1.7, 0.12, 2.0], "mat": "glass"})
            low_level_ops.append({"op": "add_box", "part": f"frame_s_f{fl}_{wi}", "center": [-15 + wi * 2.7, -6.14, fl * 3.6 + 1.9], "size": [1.9, 0.20, 2.2], "mat": "frame"})
    for fl in range(1, 5):
        low_level_ops.append({"op": "add_box", "part": f"corr_deck_f{fl}", "center": [0, 7.05, fl * 3.6 - 0.14], "size": [34.8, 2.1, 0.28], "mat": "deck"})
        for pi in range(18):
            low_level_ops.append({"op": "add_box", "part": f"rail_post_f{fl}_{pi}", "center": [-17 + pi * 2.0, 7.98, fl * 3.6 + 0.54], "size": [0.07, 0.07, 1.08], "mat": "metal"})
    high_bytes = len(jdump(high_level_call).encode("utf-8"))
    low_bytes = len(jdump({"tool": "apply_primitives", "ops": low_level_ops}).encode("utf-8"))
    return {
        "scope": "local_operation_payload_proxy_only",
        "highLevelOpCount": 1,
        "lowLevelOpCount": len(low_level_ops),
        "highLevelBytes": high_bytes,
        "lowLevelBytes": low_bytes,
        "highLevelEstimatedTextTokensProxy": estimate_tokens_proxy(jdump(high_level_call)),
        "lowLevelEstimatedTextTokensProxy": estimate_tokens_proxy(jdump({"tool": "apply_primitives", "ops": low_level_ops})),
        "byteReductionPct": round((1.0 - high_bytes / low_bytes) * 100.0, 2),
    }


def main() -> None:
    ev_dir = PROJECT_ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = get_runtime_model_config()

    tmp_dir = Path(tempfile.mkdtemp(prefix="wf_ab_"))
    rows: list[dict] = []
    summary_scales: dict[str, dict] = {}
    actual_image_dims: dict[str, list[int]] = {}
    try:
        for scale_name, extra_n in (("small_2_buildings", 0), ("large_102_buildings", 100)):
            _db, _scene, ctx_builder, dims = _setup_scene(tmp_dir, extra_n)
            actual_image_dims = dims
            a_bytes_list: list[int] = []
            b_bytes_list: list[int] = []
            a_proxy_toks: list[int] = []
            b_proxy_toks: list[int] = []
            task_pairs: list[dict] = []

            for task_id, goal, sel, include_vis in TASKS:
                t0 = time.perf_counter()
                ctx_a = ctx_builder.build_context(
                    "demo-school",
                    user_goal=goal,
                    strategy="full",
                    selected_id=sel,
                    include_visual=include_vis,
                    allow_external_image_send=include_vis,  # Synthetic-only benchmark comparing authorized visual payload
                )
                dur_a = round((time.perf_counter() - t0) * 1000.0, 2)

                t1 = time.perf_counter()
                ctx_b = ctx_builder.build_context(
                    "demo-school",
                    user_goal=goal,
                    strategy="on_demand",
                    selected_id=sel,
                    include_visual=include_vis,
                    allow_external_image_send=include_vis,
                )
                dur_b = round((time.perf_counter() - t1) * 1000.0, 2)

                a_bytes_list.append(ctx_a["promptBytes"])
                b_bytes_list.append(ctx_b["promptBytes"])
                a_proxy_toks.append(ctx_a["estimatedTokensProxy"])
                b_proxy_toks.append(ctx_b["estimatedTokensProxy"])

                byte_red = round((1.0 - ctx_b["promptBytes"] / ctx_a["promptBytes"]) * 100.0, 2)
                pix_red = (
                    round((1.0 - ctx_b["imagePixels"] / ctx_a["imagePixels"]) * 100.0, 2)
                    if ctx_a["imagePixels"] > 0
                    else None
                )
                task_pairs.append(
                    {
                        "task": task_id,
                        "aContextBytes": ctx_a["promptBytes"],
                        "bContextBytes": ctx_b["promptBytes"],
                        "aEstimatedTextTokensProxy": ctx_a["estimatedTokensProxy"],
                        "bEstimatedTextTokensProxy": ctx_b["estimatedTokensProxy"],
                        "contextByteReductionPct": byte_red,
                        "aActualCapturedImagePixels": ctx_a["imagePixels"],
                        "bActualCapturedImagePixels": ctx_b["imagePixels"],
                        "actualImagePixelReductionPct": pix_red,
                        "bAllLocksPreserved": ctx_b["allLocksPreserved"],
                    }
                )

                for strat_label, ctx_obj, dur_ms in (("A_full", ctx_a, dur_a), ("B_on_demand", ctx_b, dur_b)):
                    rows.append(
                        {
                            "scale": scale_name,
                            "mode": "local_context_payload_proxy",
                            "strategy": strat_label,
                            "task": task_id,
                            "request_id": f"{scale_name}_{task_id}_{strat_label}",
                            "measurement_source": "local_context_json_utf8_and_actual_png_pil",
                            "is_real_api": "false",
                            "model": model_cfg["model"],
                            "real_input_tokens": "",
                            "real_output_tokens": "",
                            "real_cached_tokens": "",
                            "real_reasoning_tokens": "",
                            "real_image_tokens": "",
                            "real_total_tokens": "",
                            "context_payload_utf8_bytes": ctx_obj["promptBytes"],
                            "estimated_text_tokens_proxy": ctx_obj["estimatedTokensProxy"],
                            "actual_image_pixels": ctx_obj["imagePixels"],
                            "external_image_blocks_count": len(ctx_obj.get("attachedImages") or []),
                            "locks_preserved": str(ctx_obj["allLocksPreserved"]).lower(),
                            "duration_ms": dur_ms,
                            "verdict": "context_payload_proxy_only_real_api_untested_no_key",
                        }
                    )

            med_a = statistics.median(a_proxy_toks)
            med_b = statistics.median(b_proxy_toks)
            summary_scales[scale_name] = {
                "buildingCount": 2 + extra_n,
                "medianAContextBytes": statistics.median(a_bytes_list),
                "medianBContextBytes": statistics.median(b_bytes_list),
                "medianAEstimatedTextTokensProxy": med_a,
                "medianBEstimatedTextTokensProxy": med_b,
                "medianContextPayloadReductionPct": round((1.0 - med_b / med_a) * 100.0, 2),
                "totalAContextBytes": sum(a_bytes_list),
                "totalBContextBytes": sum(b_bytes_list),
                "tasks": task_pairs,
            }

        group_c = _group_c_low_level_vs_high_level_proxy()
        csv_path = ev_dir / "usage.csv"
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        summary = {
            "scope": "local_context_payload_proxy_only",
            "realApiTested": False,
            "realApiReason": model_cfg["reason"] or "未授权执行外部计费调用",
            "honestyNote": "本数据仅衡量本地生成的上下文载荷（UTF-8 字节与实拍 PNG 真实像素），不是完整模型多轮请求/回复，也不是外部 API 真实计费 Token；真实 API Token 列留空。",
            "actualMeasuredPngDimensions": actual_image_dims,
            "scales": summary_scales,
            "groupC_highVsLowLevelProxy": group_c,
        }
        (ev_dir / "ab_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
