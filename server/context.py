from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from server.config import get_data_dir
from server.coords import distance_xy_enu
from server.db import Database, jdump, jload
from server.scene import SceneEngine


# Conservative UTF-8 byte proxy ONLY for local context payload comparison (never reported as real API tokens)
def estimate_tokens_proxy(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text.encode("utf-8")) / 3.2)))


def read_image_dimensions(path: Path) -> tuple[int, int]:
    """Read actual pixel dimensions directly from an image file on disk (never hardcoded)."""
    with Image.open(path) as img:
        return int(img.width), int(img.height)


def generate_synthetic_reference_image(project_id: str, target_id: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Generate a local synthetic architectural facade reference card (no external uploads)."""
    ddir = data_dir or get_data_dir()
    out_dir = ddir / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 360), (225, 236, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 260, 640, 360], fill=(168, 178, 165))
    draw.rectangle([100, 70, 540, 260], fill=(224, 210, 190), outline=(90, 70, 60), width=3)
    for fl in range(5):
        y0 = 260 - (fl + 1) * 36
        draw.line([(96, y0), (544, y0)], fill=(150, 82, 62), width=3)
        for wi in range(12):
            wx0 = 114 + wi * 35
            wy0 = y0 + 8
            if fl == 0 and 5 <= wi <= 6:
                continue
            draw.rectangle([wx0, wy0, wx0 + 22, wy0 + 20], fill=(42, 78, 114), outline=(45, 50, 55), width=1)
    draw.rectangle([290, 224, 350, 260], fill=(34, 38, 46))
    draw.rectangle([276, 216, 364, 225], fill=(150, 82, 62))
    draw.text((14, 12), f"Synthetic Ref (Unregistered Elevation) | {project_id}:{target_id}", fill=(25, 35, 50))

    raw_path = out_dir / f"ref_{project_id}_{target_id}.png"
    img.save(raw_path, format="PNG")
    raw_bytes = raw_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    key = f"ref_{target_id}_{sha[:12]}.png"
    final_path = out_dir / key
    raw_path.replace(final_path)
    w, h = read_image_dimensions(final_path)
    return {
        "key": key,
        "relPath": f"assets/{key}",
        "byteSize": len(raw_bytes),
        "sha256": sha,
        "width": w,
        "height": h,
        "registered": False,
        "provenance": "synthetic-local-reference",
    }


class ContextBuilder:
    """Builds transparent, auditable model context packets for both Strategy A (full) and Strategy B (on-demand).

    Visual policy:
    - NEVER hardcodes image dimensions or claims externalImageBytesAttached=True without real verified PNG files.
    - Reads actual pixel dimensions from registered observation assets matching (revision, objectId, camera).
    - Blocks external image transmission by default (allow_external_image_send=False) and ALWAYS blocks
      non-synthetic / private projects (e.g. Xiangyang No. 4) from external image attachment.
    """

    def __init__(self, db: Database, scene: SceneEngine):
        self.db = db
        self.scene = scene

    def _resolve_real_visual_attachment(
        self,
        project_id: str,
        *,
        snap: dict[str, Any],
        strategy: str,
        selected_id: str | None,
        full_frame_fallback: bool,
        allow_external_image_send: bool,
        seen_view_keys: set[str] | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], int, list[str], list[str]]:
        """Resolve real captured PNG observation assets for the current revision & target.

        Returns (visual_payload_dict, attached_images_list, actual_image_pixels, sources_add, why_add).
        """
        head_rev = snap["headRevision"]
        provenance = str(snap["project"].get("provenance", "unknown"))
        obs = self._find_matching_observation(project_id, head_rev, selected_id)

        if not obs:
            return (
                {
                    "status": "no_matching_capture",
                    "revision": head_rev,
                    "objectId": selected_id,
                    "actualImagePixels": 0,
                    "externalImageBytesAttached": False,
                    "attachedAssetKeys": [],
                    "note": "当前版本/对象尚无实拍视口截图，未附带任何图像像素",
                },
                [],
                0,
                [],
                ["视觉按需：当前版本尚无匹配截图，未虚标图像像素"],
            )

        meta = obs.get("meta") or {}
        cam_sig = hashlib.sha256(jdump(obs.get("camera") or {}).encode("utf-8")).hexdigest()[:8]
        want_full = (strategy == "full") or full_frame_fallback
        mode_lbl = "full_frame" if strategy == "full" else ("full_fallback" if full_frame_fallback else "target_crop_with_minimap")

        candidate_roles: list[tuple[str, str | None]]
        if want_full:
            candidate_roles = [("full", meta.get("fullAssetKey") or obs.get("screenshotKey"))]
        else:
            crop_key = meta.get("cropAssetKey") or obs.get("screenshotKey")
            mini_key = meta.get("minimapAssetKey")
            candidate_roles = [("crop", crop_key)]
            if mini_key:
                candidate_roles.append(("minimap", mini_key))

        # Verify actual image files on disk and read real width x height
        verified: list[dict[str, Any]] = []
        for role, akey in candidate_roles:
            if not akey:
                continue
            try:
                fpath, kind = self.scene.get_asset_path(akey)
                if kind != "image":
                    continue
                w, h = read_image_dimensions(fpath)
                raw = fpath.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                verified.append(
                    {
                        "role": role,
                        "assetKey": akey,
                        "filePath": str(fpath),
                        "mimeType": "image/png",
                        "width": w,
                        "height": h,
                        "pixels": w * h,
                        "byteSize": len(raw),
                        "sha256": sha,
                    }
                )
            except Exception:
                continue

        if not verified:
            return (
                {
                    "status": "capture_assets_missing",
                    "revision": head_rev,
                    "objectId": selected_id,
                    "actualImagePixels": 0,
                    "externalImageBytesAttached": False,
                    "attachedAssetKeys": [],
                    "note": "未找到可用的本地 PNG 截图文件，未附带图像像素",
                },
                [],
                0,
                [],
                ["视觉按需：无有效 PNG 截图文件，未附带图像"],
            )

        content_sig = "+".join(v["sha256"][:10] for v in verified)
        view_key = f"{project_id}:v{head_rev}:{selected_id or 'all'}:{cam_sig}:{mode_lbl}:{content_sig}"
        if seen_view_keys is not None and (view_key in seen_view_keys or content_sig in seen_view_keys):
            return (
                {
                    "status": "deduped",
                    "deduped": True,
                    "mode": mode_lbl,
                    "viewKey": view_key,
                    "revision": head_rev,
                    "objectId": selected_id,
                    "actualImagePixels": 0,
                    "externalImageBytesAttached": False,
                    "attachedAssetKeys": [],
                    "note": "同机位同版本或相同内容的截图已发送过，已去重跳过",
                },
                [],
                0,
                [],
                ["视觉去重：同版本同机位/同内容截图未重复附加像素"],
            )

        captured_pixels = sum(v["pixels"] for v in verified)
        is_synthetic = provenance == "synthetic"
        if not is_synthetic:
            blocked_reason = f"项目来源为 {provenance}（非合成数据），严格禁止将图像像素外传至外部模型"
            return (
                {
                    "status": "blocked_non_synthetic",
                    "mode": mode_lbl,
                    "viewKey": view_key,
                    "revision": head_rev,
                    "objectId": selected_id,
                    "capturedImagePixels": captured_pixels,
                    "actualImagePixels": 0,
                    "externalImageBytesAttached": False,
                    "externalBlockedReason": blocked_reason,
                    "localAssetRefs": [
                        {"role": v["role"], "assetKey": v["assetKey"], "dimensions": [v["width"], v["height"]], "pixels": v["pixels"]}
                        for v in verified
                    ],
                    "attachedAssetKeys": [],
                    "note": blocked_reason,
                },
                [],
                0,
                [f"view_local_only:{view_key}"],
                [f"视觉隐私保护：{blocked_reason}"],
            )

        if not allow_external_image_send:
            return (
                {
                    "status": "local_reference_only",
                    "mode": mode_lbl,
                    "viewKey": view_key,
                    "revision": head_rev,
                    "objectId": selected_id,
                    "capturedImagePixels": captured_pixels,
                    "actualImagePixels": 0,
                    "externalImageBytesAttached": False,
                    "localAssetRefs": [
                        {"role": v["role"], "assetKey": v["assetKey"], "dimensions": [v["width"], v["height"]], "pixels": v["pixels"]}
                        for v in verified
                    ],
                    "attachedAssetKeys": [],
                    "note": "默认仅保存本地截图引用，用户未授权外传图像像素（实际发送图像像素=0）",
                },
                [],
                0,
                [f"view_ref:{view_key}"],
                [f"视觉本地引用：{mode_lbl}（本地实测 {captured_pixels} px，未授权外传，实际发送 0 px）"],
            )

        # Authorized synthetic project with real verified PNG files!
        return (
            {
                "status": "attached",
                "mode": mode_lbl,
                "viewKey": view_key,
                "contentSig": content_sig,
                "revision": head_rev,
                "objectId": selected_id,
                "capturedImagePixels": captured_pixels,
                "actualImagePixels": captured_pixels,
                "externalImageBytesAttached": True,
                "attachedAssetKeys": [v["assetKey"] for v in verified],
                "images": [
                    {"role": v["role"], "assetKey": v["assetKey"], "dimensions": [v["width"], v["height"]], "pixels": v["pixels"]}
                    for v in verified
                ],
                "note": f"已获合成图像外传授权，实际附加 {len(verified)} 张 PNG（实测 {captured_pixels} px）",
            },
            verified,
            captured_pixels,
            [f"view:{view_key}"],
            [f"按需视觉已附加：{mode_lbl}（实测 {captured_pixels} px，来自真实 PNG）"],
        )

    def _find_matching_observation(self, project_id: str, head_rev: int, selected_id: str | None) -> dict[str, Any] | None:
        with self.db.read_tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM observations
                WHERE project_id = ? AND drawn_revision = ?
                ORDER BY id DESC LIMIT 12
                """,
                (project_id, head_rev),
            ).fetchall()
        for r in rows:
            meta = jload(r["meta_json"], {}) or {}
            has_img = bool(r["screenshot_key"] or meta.get("cropAssetKey") or meta.get("fullAssetKey"))
            if not has_img:
                continue
            if selected_id and r["selected_id"] and r["selected_id"] != selected_id:
                continue
            return {
                "id": r["id"],
                "clientId": r["client_id"],
                "drawnRevision": r["drawn_revision"],
                "camera": jload(r["camera_json"]),
                "selectedId": r["selected_id"],
                "screenshotKey": r["screenshot_key"],
                "meta": meta,
            }
        return None

    def build_context(
        self,
        project_id: str,
        *,
        user_goal: str,
        strategy: str = "on_demand",  # "on_demand" (B) or "full" (A)
        selected_id: str | None = None,
        task_hint: str | None = None,
        include_visual: bool = False,
        full_frame_fallback: bool = False,
        allow_external_image_send: bool = False,
        max_bytes: int = 32768,
        catalog_page: int = 1,
        catalog_page_size: int = 12,
        seen_view_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        snap = self.scene.get_state_snapshot(project_id)
        head_rev = snap["headRevision"]
        objects = snap["objects"]
        facts = snap["facts"]
        revisions = snap["revisions"]
        active_locks = [f for f in facts if f["locked"]]

        if strategy == "full":
            return self._build_full_context(
                project_id,
                snap=snap,
                user_goal=user_goal,
                selected_id=selected_id,
                include_visual=include_visual,
                allow_external_image_send=allow_external_image_send,
                seen_view_keys=seen_view_keys,
            )

        why_loaded: list[str] = []
        sources: list[str] = []

        hard_constraints = {
            "units": "local ENU meters [East, North, Up]",
            "projectId": project_id,
            "projectName": snap["project"]["name"],
            "provenance": snap["project"]["provenance"],
            "headRevision": head_rev,
            "userGoal": user_goal,
            "taskHint": task_hint,
            "selectedId": selected_id,
            "lockedFacts": [
                {
                    "objectId": f["objectId"],
                    "field": f["field"],
                    "value": f["value"],
                    "revision": f["revision"],
                    "source": f["source"],
                }
                for f in active_locks
            ],
        }
        hard_bytes = len(jdump(hard_constraints).encode("utf-8"))
        if hard_bytes > max_bytes:
            return {
                "strategy": "on_demand",
                "budgetExceeded": True,
                "reason": f"硬约束上下文已占 {hard_bytes} bytes，超过预算 {max_bytes} bytes；请缩小目标范围，系统拒绝静默截断锁定约束。",
                "hardConstraintBytes": hard_bytes,
                "maxBytes": max_bytes,
                "lockedFactCount": len(active_locks),
                "attachedImages": [],
                "imagePixels": 0,
            }

        sources.append(f"project:{project_id}@v{head_rev}")
        why_loaded.append("固定保留：用户目标、当前版本、单位约定与所有已锁定人工确认项")

        by_id = {o["id"]: o for o in objects}
        selected_obj = by_id.get(selected_id) if selected_id else None

        focused_section: dict[str, Any] | None = None
        if selected_obj is not None:
            neighbors = []
            if selected_obj["kind"] == "building":
                pos = selected_obj["state"]["position"]
                for o in objects:
                    if o["id"] == selected_obj["id"] or o["kind"] != "building":
                        continue
                    neighbors.append(
                        {
                            "id": o["id"],
                            "name": o["name"],
                            "distanceM": distance_xy_enu(pos, o["state"]["position"]),
                            "position": o["state"]["position"],
                        }
                    )
                neighbors.sort(key=lambda x: x["distanceM"])
                neighbors = neighbors[:3]

            obj_facts = [
                {
                    "id": f["id"],
                    "field": f["field"],
                    "value": f["value"],
                    "status": f["status"],
                    "locked": f["locked"],
                    "revision": f["revision"],
                }
                for f in facts
                if f["objectId"] == selected_obj["id"] and f["status"] != "stale"
            ][:10]

            stale_facts_count = sum(
                1 for f in facts if f["objectId"] == selected_obj["id"] and f["status"] == "stale"
            )

            recent_changes = []
            for rev in reversed(revisions):
                for c in rev.get("changes", []):
                    if c["objectId"] == selected_obj["id"]:
                        recent_changes.append(
                            {
                                "changeId": c["id"],
                                "revision": c["revision"],
                                "op": c["op"],
                                "after": c["after"],
                                "undone": bool(c.get("undoneByChangeId")),
                            }
                        )
                if len(recent_changes) >= 5:
                    break

            focused_section = {
                "object": {
                    "id": selected_obj["id"],
                    "kind": selected_obj["kind"],
                    "name": selected_obj["name"],
                    "built": selected_obj["built"],
                    "version": selected_obj["version"],
                    "assetKey": selected_obj["assetKey"],
                    "state": selected_obj["state"],
                },
                "directNeighbors": neighbors,
                "activeFacts": obj_facts,
                "staleFactsOmitted": stale_facts_count,
                "recentChanges": recent_changes[:5],
            }
            sources.append(f"object:{selected_obj['id']}@ver{selected_obj['version']}")
            why_loaded.append(f"命中当前选中对象 {selected_obj['name']}（{selected_obj['id']}）及其 {len(neighbors)} 个最近邻摘要与最近变更")

        session_facts = [
            {
                "objectId": f["objectId"],
                "field": f["field"],
                "value": f["value"],
                "status": f["status"],
                "locked": f["locked"],
                "revision": f["revision"],
            }
            for f in facts
            if f["status"] in ("confirmed", "observed", "failed_attempt", "unresolved")
        ][:16]
        if session_facts:
            sources.append(f"facts:active({len(session_facts)})")
            why_loaded.append("跨会话事实摘要：仅加载已确认、当前有效与未解决/失败记录，已过期结论已失效隔离")

        total_objects = len(objects)
        start = max(0, (catalog_page - 1) * catalog_page_size)
        page_slice = objects[start : start + catalog_page_size]
        catalog_summary = {
            "totalObjects": total_objects,
            "buildingCount": sum(1 for o in objects if o["kind"] == "building"),
            "builtCount": sum(1 for o in objects if o["built"]),
            "page": catalog_page,
            "pageSize": catalog_page_size,
            "items": [
                {"id": o["id"], "kind": o["kind"], "name": o["name"], "built": o["built"]}
                for o in page_slice
            ],
            "note": "完整对象详情请按需调用 inspect(target=id)",
        }
        if total_objects > catalog_page_size:
            why_loaded.append(f"场景共 {total_objects} 个对象，仅发送第 {catalog_page} 页精简索引（{len(page_slice)} 项），其余按需 inspect")

        visual_section = None
        attached_images: list[dict[str, Any]] = []
        actual_image_pixels = 0
        if include_visual:
            visual_section, attached_images, actual_image_pixels, v_src, v_why = self._resolve_real_visual_attachment(
                project_id,
                snap=snap,
                strategy="on_demand",
                selected_id=selected_id,
                full_frame_fallback=full_frame_fallback,
                allow_external_image_send=allow_external_image_send,
                seen_view_keys=seen_view_keys,
            )
            sources.extend(v_src)
            why_loaded.extend(v_why)

        payload = {
            "hardConstraints": hard_constraints,
            "focused": focused_section,
            "sessionFacts": session_facts,
            "catalog": catalog_summary,
            "visual": visual_section,
        }
        serialized = jdump(payload)
        if len(serialized.encode("utf-8")) > max_bytes:
            payload["catalog"]["items"] = payload["catalog"]["items"][:4]
            payload["catalog"]["truncated"] = True
            serialized = jdump(payload)

        section_bytes = {k: len(jdump(v).encode("utf-8")) for k, v in payload.items() if v is not None}
        total_bytes = len(serialized.encode("utf-8"))

        return {
            "strategy": "on_demand",
            "budgetExceeded": False,
            "projectId": project_id,
            "headRevision": head_rev,
            "sources": sources,
            "whyLoaded": why_loaded,
            "sectionBytes": section_bytes,
            "promptBytes": total_bytes,
            "estimatedTokensProxy": estimate_tokens_proxy(serialized),
            "imagePixels": actual_image_pixels,
            "capturedImagePixels": (visual_section or {}).get("capturedImagePixels", 0),
            "externalImageBytesAttached": len(attached_images) > 0,
            "attachedImages": attached_images,
            "lockedFactsIncluded": len(active_locks),
            "allLocksPreserved": True,
            "payload": payload,
        }

    def _build_full_context(
        self,
        project_id: str,
        *,
        snap: dict[str, Any],
        user_goal: str,
        selected_id: str | None,
        include_visual: bool,
        allow_external_image_send: bool,
        seen_view_keys: set[str] | None,
    ) -> dict[str, Any]:
        with self.db.read_tx() as conn:
            ev_rows = conn.execute(
                "SELECT seq, kind, revision, payload_json FROM events WHERE project_id = ? ORDER BY seq ASC",
                (project_id,),
            ).fetchall()
            full_events = [
                {"seq": r["seq"], "kind": r["kind"], "revision": r["revision"], "payload": jload(r["payload_json"])}
                for r in ev_rows
            ]

        raw_logs: list[dict[str, Any]] = []
        logs_dir = get_data_dir() / "logs"
        for f in snap["facts"]:
            if f["status"] == "failed_attempt":
                lref = (f.get("evidence") or {}).get("details", {}).get("logRef")
                if lref and (logs_dir / lref).is_file():
                    raw_logs.append({"logRef": lref, "content": (logs_dir / lref).read_text(encoding="utf-8", errors="replace")[:8000]})

        visual_section = None
        attached_images: list[dict[str, Any]] = []
        actual_image_pixels = 0
        why_extra: list[str] = []
        if include_visual:
            visual_section, attached_images, actual_image_pixels, _v_src, why_extra = self._resolve_real_visual_attachment(
                project_id,
                snap=snap,
                strategy="full",
                selected_id=selected_id,
                full_frame_fallback=True,
                allow_external_image_send=allow_external_image_send,
                seen_view_keys=seen_view_keys,
            )

        payload = {
            "units": "local ENU meters [East, North, Up]",
            "userGoal": user_goal,
            "selectedId": selected_id,
            "project": snap["project"],
            "headRevision": snap["headRevision"],
            "allObjects": snap["objects"],
            "allFacts": snap["facts"],
            "allRevisions": snap["revisions"],
            "recentToolEvents": full_events[-40:],
            "rawErrorLogs": raw_logs,
            "visual": visual_section,
        }
        serialized = jdump(payload)
        total_bytes = len(serialized.encode("utf-8"))
        active_locks = [f for f in snap["facts"] if f["locked"]]
        return {
            "strategy": "full",
            "budgetExceeded": False,
            "projectId": project_id,
            "headRevision": snap["headRevision"],
            "sources": [f"full_scene:{project_id}({len(snap['objects'])} objects)", f"revisions({len(snap['revisions'])})", f"facts({len(snap['facts'])})"],
            "whyLoaded": ["基线策略 A：发送完整结构化场景、全部历史与事实"] + why_extra,
            "sectionBytes": {k: len(jdump(v).encode("utf-8")) for k, v in payload.items() if v is not None},
            "promptBytes": total_bytes,
            "estimatedTokensProxy": estimate_tokens_proxy(serialized),
            "imagePixels": actual_image_pixels,
            "capturedImagePixels": (visual_section or {}).get("capturedImagePixels", 0),
            "externalImageBytesAttached": len(attached_images) > 0,
            "attachedImages": attached_images,
            "lockedFactsIncluded": len(active_locks),
            "allLocksPreserved": True,
            "payload": payload,
        }

    def read_log_excerpt(self, log_ref: str, max_chars: int = 1200) -> dict[str, Any]:
        if "/" in log_ref or "\\" in log_ref or ".." in log_ref:
            return {"ok": False, "code": "INVALID_LOG_REF", "message": "非法日志引用"}
        p = (get_data_dir() / "logs" / log_ref).resolve()
        if not p.is_file():
            return {"ok": False, "code": "LOG_NOT_FOUND", "message": f"未找到日志: {log_ref}"}
        text = p.read_text(encoding="utf-8", errors="replace")
        home = str(Path.home())
        text = text.replace(home, "<HOME>")
        return {
            "ok": True,
            "logRef": log_ref,
            "totalChars": len(text),
            "excerpt": text[-max_chars:],
        }
