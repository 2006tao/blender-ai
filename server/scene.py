from __future__ import annotations

import copy
import json
import math
import uuid
from pathlib import Path
from typing import Any, Callable

from builders.runner import BuildResult, export_building_glb
from server.config import FIXTURES_DIR, get_data_dir
from server.coords import compute_building_bbox_enu, compute_entry_world_enu, distance_xy_enu
from server.db import Database, jdump, jload

SUPPORTED_OPS = {
    "build_site_layer",
    "build_building",
    "move",
    "set_windows",
    "set_corridor",
}

WINDOW_MIN = 1
WINDOW_MAX = 40
MOVE_MAX_ABS = 500.0


class SceneError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        target: str | None = None,
        field: str | None = None,
        actual: Any = None,
        required: Any = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.target = target
        self.field = field
        self.actual = actual
        self.required = required
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.target is not None:
            out["target"] = self.target
        if self.field is not None:
            out["field"] = self.field
        if self.actual is not None:
            out["actual"] = self.actual
        if self.required is not None:
            out["required"] = self.required
        if self.details:
            out["details"] = self.details
        return out


def _enrich_building_state(state: dict[str, Any]) -> dict[str, Any]:
    s = copy.deepcopy(state)
    s["position"] = [round(float(v), 6) for v in s["position"]]
    s["size"] = [round(float(v), 6) for v in s["size"]]
    s["floors"] = int(s["floors"])
    s["windows"] = {str(k): int(v) for k, v in (s.get("windows") or {}).items()}
    s["corridors"] = {str(k): str(v) for k, v in (s.get("corridors") or {}).items()}
    s["entryWorldEnu"] = compute_entry_world_enu(s["position"], s["size"], s.get("walls", []), s.get("entry"))
    s["bboxEnu"] = compute_building_bbox_enu(s["position"], s["size"])
    return s


def load_demo_site_fixture() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "site.json").read_text(encoding="utf-8"))


def load_acceptance_fixture() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "acceptance.json").read_text(encoding="utf-8"))


class SceneEngine:
    """Authoritative scene state, validation, atomic commits, locks, facts, and partial undo."""

    def __init__(
        self,
        db: Database,
        *,
        data_dir: Path | None = None,
        builder_fn: Callable[[dict[str, Any]], BuildResult] | None = None,
    ):
        self.db = db
        self.data_dir = data_dir or get_data_dir()
        self._builder_fn = builder_fn or (lambda b: export_building_glb(b, data_dir=self.data_dir))
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_event_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._event_listeners.append(fn)

    def remove_event_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        if fn in self._event_listeners:
            self._event_listeners.remove(fn)

    def _notify_events(self, events: list[dict[str, Any]]) -> None:
        for ev in events:
            for fn in list(self._event_listeners):
                try:
                    fn(ev)
                except Exception:
                    pass

    def emit_event(
        self,
        project_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        run_id: str | None = None,
        task_id: str | None = None,
        revision: int | None = None,
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO events(project_id, run_id, task_id, kind, revision, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, run_id, task_id, kind, revision, jdump(payload), now),
            )
            seq = cur.lastrowid
        ev = {
            "seq": seq,
            "projectId": project_id,
            "runId": run_id,
            "taskId": task_id,
            "kind": kind,
            "revision": revision,
            "payload": payload,
            "createdAt": now,
        }
        self._notify_events([ev])
        return ev

    def ensure_demo_project(self, reset: bool = False) -> dict[str, Any]:
        site = load_demo_site_fixture()
        return self.init_project_from_site(site, reset=reset)

    def init_project_from_site(self, site: dict[str, Any], *, reset: bool = False) -> dict[str, Any]:
        project_id = str(site["id"])
        now = self.db.now()
        with self.db.write_tx() as conn:
            existing = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
            if existing and not reset:
                return self.get_state_snapshot(project_id)
            if existing and reset:
                for tbl in ("objects", "revisions", "changes", "events", "tasks", "runs", "facts", "usage", "idempotency", "observations"):
                    conn.execute(f"DELETE FROM {tbl} WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

            conn.execute(
                """
                INSERT INTO projects(id, name, provenance, site_json, head_revision, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (project_id, site["name"], site.get("provenance", "synthetic"), jdump(site), now, now),
            )

            objects_init: list[dict[str, Any]] = []
            if site.get("ground"):
                g_state = {
                    "layer": "ground",
                    "size": [float(v) for v in site["ground"]["size"]],
                    "position": [float(v) for v in site["ground"].get("position", [0, 0, 0])],
                }
                objects_init.append(
                    {
                        "id": "ground",
                        "kind": "site_layer",
                        "name": "校园地面",
                        "provenance": site.get("provenance", "synthetic"),
                        "built": 0,
                        "state": g_state,
                    }
                )
            if site.get("roads"):
                r_state = {"layer": "roads", "roads": site["roads"]}
                objects_init.append(
                    {
                        "id": "roads",
                        "kind": "site_layer",
                        "name": "校园道路",
                        "provenance": site.get("provenance", "synthetic"),
                        "built": 0,
                        "state": r_state,
                    }
                )
            for b in site.get("buildings", []):
                b_state = _enrich_building_state(b)
                objects_init.append(
                    {
                        "id": str(b["id"]),
                        "kind": "building",
                        "name": str(b["name"]),
                        "provenance": site.get("provenance", "synthetic"),
                        "built": 0,
                        "state": b_state,
                    }
                )

            for obj in objects_init:
                conn.execute(
                    """
                    INSERT INTO objects(project_id, id, kind, name, provenance, built, state_json, asset_key, asset_meta_json, version, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?)
                    """,
                    (project_id, obj["id"], obj["kind"], obj["name"], obj["provenance"], obj["built"], jdump(obj["state"]), now),
                )

            snap = {
                obj["id"]: {
                    "id": obj["id"],
                    "kind": obj["kind"],
                    "name": obj["name"],
                    "provenance": obj["provenance"],
                    "built": bool(obj["built"]),
                    "state": obj["state"],
                    "assetKey": None,
                    "assetMeta": None,
                    "version": 0,
                }
                for obj in objects_init
            }
            conn.execute(
                """
                INSERT INTO revisions(project_id, revision, run_id, task_id, command_id, summary, source, reason, created_at, snapshot_json)
                VALUES (?, 0, NULL, NULL, NULL, '初始底图布局（未构建几何）', 'site_init', 'init', ?, ?)
                """,
                (project_id, now, jdump(snap)),
            )
            conn.execute(
                """
                INSERT INTO events(project_id, run_id, task_id, kind, revision, payload_json, created_at)
                VALUES (?, NULL, NULL, 'project.initialized', 0, ?, ?)
                """,
                (project_id, jdump({"projectId": project_id, "name": site["name"], "objectCount": len(objects_init)}), now),
            )
        return self.get_state_snapshot(project_id)

    def create_blank_project(self, project_id: str = "blank-school", name: str = "未提供资料的新校园") -> dict[str, Any]:
        site = {
            "id": project_id,
            "name": name,
            "provenance": "empty",
            "coordinates": "local ENU, meters",
            "ground": None,
            "roads": [],
            "buildings": [],
            "notes": ["无底图资料，需用户提供学校名/布局或明确授权使用示意校园。"],
        }
        return self.init_project_from_site(site, reset=True)

    def list_projects(self) -> list[dict[str, Any]]:
        with self.db.read_tx() as conn:
            rows = conn.execute(
                "SELECT id, name, provenance, head_revision, updated_at FROM projects ORDER BY created_at ASC"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "provenance": r["provenance"],
                    "headRevision": r["head_revision"],
                    "updatedAt": r["updated_at"],
                }
                for r in rows
            ]

    def get_state_snapshot(self, project_id: str) -> dict[str, Any]:
        with self.db.read_tx() as conn:
            proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj:
                raise SceneError("PROJECT_NOT_FOUND", f"未找到项目: {project_id}", target=project_id)
            last_seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS s FROM events WHERE project_id = ?", (project_id,)
            ).fetchone()
            last_seq = int(last_seq_row["s"]) if last_seq_row else 0

            obj_rows = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? ORDER BY kind DESC, id ASC", (project_id,)
            ).fetchall()
            objects = [self._row_to_object(r) for r in obj_rows]

            fact_rows = conn.execute(
                "SELECT * FROM facts WHERE project_id = ? ORDER BY updated_at DESC", (project_id,)
            ).fetchall()
            facts = [self._row_to_fact(r) for r in fact_rows]

            rev_rows = conn.execute(
                """
                SELECT revision, run_id, task_id, command_id, summary, source, reason, created_at
                FROM revisions WHERE project_id = ? ORDER BY revision ASC
                """,
                (project_id,),
            ).fetchall()
            change_rows = conn.execute(
                "SELECT * FROM changes WHERE project_id = ? ORDER BY revision ASC, created_at ASC",
                (project_id,),
            ).fetchall()
            changes_by_rev: dict[int, list[dict[str, Any]]] = {}
            for cr in change_rows:
                cdict = self._row_to_change(cr)
                changes_by_rev.setdefault(cdict["revision"], []).append(cdict)

            revisions = [
                {
                    "revision": r["revision"],
                    "runId": r["run_id"],
                    "taskId": r["task_id"],
                    "commandId": r["command_id"],
                    "summary": r["summary"],
                    "source": r["source"],
                    "reason": r["reason"],
                    "createdAt": r["created_at"],
                    "changes": changes_by_rev.get(r["revision"], []),
                }
                for r in rev_rows
            ]

            run_row = conn.execute(
                "SELECT * FROM runs WHERE project_id = ? ORDER BY created_at DESC LIMIT 1",
                (project_id,),
            ).fetchone()
            active_run = None
            tasks: list[dict[str, Any]] = []
            if run_row:
                active_run = {
                    "id": run_row["id"],
                    "mode": run_row["mode"],
                    "status": run_row["status"],
                    "paused": bool(run_row["paused"]),
                    "interventionGen": run_row["intervention_gen"],
                    "commandText": run_row["command_text"],
                    "plan": jload(run_row["plan_json"], []),
                    "createdAt": run_row["created_at"],
                    "updatedAt": run_row["updated_at"],
                }
                t_rows = conn.execute(
                    "SELECT * FROM tasks WHERE run_id = ? ORDER BY seq_in_run ASC",
                    (run_row["id"],),
                ).fetchall()
                tasks = [
                    {
                        "id": t["id"],
                        "runId": t["run_id"],
                        "seq": t["seq_in_run"],
                        "title": t["title"],
                        "targetId": t["target_id"],
                        "op": jload(t["op_json"]),
                        "status": t["status"],
                        "startedAt": t["started_at"],
                        "finishedAt": t["finished_at"],
                        "durationMs": t["duration_ms"],
                        "error": jload(t["error_json"]),
                        "artifact": jload(t["artifact_json"]),
                    }
                    for t in t_rows
                ]

            obs_row = conn.execute(
                "SELECT * FROM observations WHERE project_id = ? ORDER BY id DESC LIMIT 1",
                (project_id,),
            ).fetchone()
            last_observation = (
                {
                    "clientId": obs_row["client_id"],
                    "drawnRevision": obs_row["drawn_revision"],
                    "camera": jload(obs_row["camera_json"]),
                    "selectedId": obs_row["selected_id"],
                    "screenshotKey": obs_row["screenshot_key"],
                    "createdAt": obs_row["created_at"],
                }
                if obs_row
                else None
            )

            return {
                "project": {
                    "id": proj["id"],
                    "name": proj["name"],
                    "provenance": proj["provenance"],
                    "site": jload(proj["site_json"]),
                },
                "headRevision": proj["head_revision"],
                "lastSeq": last_seq,
                "objects": objects,
                "facts": facts,
                "revisions": revisions,
                "activeRun": active_run,
                "tasks": tasks,
                "lastObservation": last_observation,
            }

    def get_revision(self, project_id: str, revision: int) -> dict[str, Any]:
        with self.db.read_tx() as conn:
            row = conn.execute(
                "SELECT * FROM revisions WHERE project_id = ? AND revision = ?",
                (project_id, revision),
            ).fetchone()
            if not row:
                raise SceneError("REVISION_NOT_FOUND", f"未找到版本 v{revision}", target=str(revision))
            c_rows = conn.execute(
                "SELECT * FROM changes WHERE project_id = ? AND revision = ? ORDER BY created_at ASC",
                (project_id, revision),
            ).fetchall()
            snap_map = jload(row["snapshot_json"], {})
            return {
                "projectId": project_id,
                "revision": row["revision"],
                "runId": row["run_id"],
                "taskId": row["task_id"],
                "commandId": row["command_id"],
                "summary": row["summary"],
                "source": row["source"],
                "reason": row["reason"],
                "createdAt": row["created_at"],
                "objects": list(snap_map.values()),
                "changes": [self._row_to_change(r) for r in c_rows],
            }

    def get_events_after(self, project_id: str, after_seq: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with self.db.read_tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                WHERE project_id = ? AND seq > ?
                ORDER BY seq ASC LIMIT ?
                """,
                (project_id, after_seq, limit),
            ).fetchall()
            return [
                {
                    "seq": r["seq"],
                    "projectId": r["project_id"],
                    "runId": r["run_id"],
                    "taskId": r["task_id"],
                    "kind": r["kind"],
                    "revision": r["revision"],
                    "payload": jload(r["payload_json"], {}),
                    "createdAt": r["created_at"],
                }
                for r in rows
            ]

    def resolve_target(
        self,
        project_id: str,
        target: str | None = None,
        *,
        selected_id: str | None = None,
    ) -> dict[str, Any]:
        with self.db.read_tx() as conn:
            rows = conn.execute("SELECT * FROM objects WHERE project_id = ?", (project_id,)).fetchall()
        objs = [self._row_to_object(r) for r in rows]
        by_id = {o["id"]: o for o in objs}

        if target and target in by_id:
            return by_id[target]
        if selected_id and selected_id in by_id and not target:
            return by_id[selected_id]

        query = (target or "").strip()
        if query:
            matches = [o for o in objs if o["name"] == query]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                if selected_id and any(m["id"] == selected_id for m in matches):
                    return by_id[selected_id]
                raise SceneError(
                    "AMBIGUOUS_TARGET",
                    f"名称“{query}”匹配到多个对象，请先点选目标或指定对象 ID",
                    target=query,
                    details={
                        "candidates": [
                            {"id": m["id"], "name": m["name"], "position": m["state"].get("position")}
                            for m in matches
                        ]
                    },
                )
        raise SceneError(
            "OBJECT_NOT_FOUND",
            f"未找到目标对象: {target or selected_id or '(未指定)'}",
            target=target or selected_id,
            details={"availableIds": [o["id"] for o in objs]},
        )

    def add_synthetic_buildings(self, project_id: str, count: int) -> list[str]:
        """Deterministically add non-overlapping synthetic buildings for 100-building scale & A/B tests."""
        now = self.db.now()
        added: list[str] = []
        with self.db.write_tx() as conn:
            existing = conn.execute("SELECT id FROM objects WHERE project_id = ?", (project_id,)).fetchall()
            existing_ids = {r["id"] for r in existing}
            cols = 10
            idx = 1
            while len(added) < count:
                bid = f"extra-bldg-{idx:03d}"
                if bid in existing_ids:
                    idx += 1
                    continue
                row_i = (idx - 1) // cols
                col_i = (idx - 1) % cols
                # Placed north of the main demo campus (y >= 60) on a clean non-overlapping 30x25m grid
                px = -135.0 + col_i * 30.0
                py = 60.0 + row_i * 26.0
                state = _enrich_building_state(
                    {
                        "id": bid,
                        "name": f"扩展楼 {idx:03d}",
                        "position": [px, py, 0.0],
                        "size": [18.0, 10.0, 12.0],
                        "floors": 3 + (idx % 3),
                        "walls": [
                            {"id": f"{bid}-n", "side": "north"},
                            {"id": f"{bid}-e", "side": "east"},
                            {"id": f"{bid}-s", "side": "south"},
                            {"id": f"{bid}-w", "side": "west"},
                        ],
                        "windows": {f"{bid}-s": 6},
                        "corridors": {},
                        "entry": {"wall": f"{bid}-s", "offsetFromMidpoint": 0.0},
                    }
                )
                conn.execute(
                    """
                    INSERT INTO objects(project_id, id, kind, name, provenance, built, state_json, asset_key, asset_meta_json, version, updated_at)
                    VALUES (?, ?, 'building', ?, 'synthetic-scale', 1, ?, NULL, NULL, 1, ?)
                    """,
                    (project_id, bid, state["name"], jdump(state), now),
                )
                added.append(bid)
                existing_ids.add(bid)
                idx += 1
        return added

    def add_duplicate_named_building(self, project_id: str, bid: str, name: str, position: list[float]) -> dict[str, Any]:
        """Insert a building with a specified display name (used to test disambiguation cleanly)."""
        now = self.db.now()
        state = _enrich_building_state(
            {
                "id": bid,
                "name": name,
                "position": position,
                "size": [24.0, 12.0, 14.0],
                "floors": 4,
                "walls": [
                    {"id": f"{bid}-n", "side": "north"},
                    {"id": f"{bid}-e", "side": "east"},
                    {"id": f"{bid}-s", "side": "south"},
                    {"id": f"{bid}-w", "side": "west"},
                ],
                "windows": {f"{bid}-s": 8},
                "corridors": {},
                "entry": {"wall": f"{bid}-s", "offsetFromMidpoint": 0.0},
            }
        )
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO objects(project_id, id, kind, name, provenance, built, state_json, asset_key, asset_meta_json, version, updated_at)
                VALUES (?, ?, 'building', ?, 'synthetic', 0, ?, NULL, NULL, 0, ?)
                """,
                (project_id, bid, name, jdump(state), now),
            )
        return self.resolve_target(project_id, bid)

    def confirm_field(
        self,
        project_id: str,
        object_id: str,
        field: str,
        value: Any,
        *,
        locked: bool = True,
        source: str = "user_confirm",
        reason: str = "用户显式确认",
    ) -> dict[str, Any]:
        obj = self.resolve_target(project_id, object_id)
        # Validate that the field actually exists on the object and matches its real current state when locking!
        if locked:
            self._validate_confirmable_field(obj, field, value)
        now = self.db.now()
        with self.db.write_tx() as conn:
            proj = conn.execute("SELECT head_revision FROM projects WHERE id = ?", (project_id,)).fetchone()
            rev = int(proj["head_revision"])
            existing = conn.execute(
                "SELECT id FROM facts WHERE project_id = ? AND object_id = ? AND field = ? AND source = 'user_confirm'",
                (project_id, obj["id"], field),
            ).fetchone()
            status = "confirmed" if locked else "unlocked"
            evidence = {"reason": reason, "objectName": obj["name"]}
            if existing:
                fact_id = existing["id"]
                conn.execute(
                    """
                    UPDATE facts
                    SET value_json = ?, status = ?, source = ?, evidence_json = ?, revision = ?, locked = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (jdump(value), status, source, jdump(evidence), rev, 1 if locked else 0, now, fact_id),
                )
            else:
                fact_id = f"fact_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO facts(id, project_id, object_id, field, value_json, status, source, evidence_json, revision, locked, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fact_id, project_id, obj["id"], field, jdump(value), status, source, jdump(evidence), rev, 1 if locked else 0, now),
                )
            fact_payload = {
                "id": fact_id,
                "objectId": obj["id"],
                "field": field,
                "value": value,
                "status": status,
                "locked": locked,
                "revision": rev,
                "source": source,
                "evidence": evidence,
            }
            cur = conn.execute(
                """
                INSERT INTO events(project_id, run_id, task_id, kind, revision, payload_json, created_at)
                VALUES (?, NULL, NULL, 'fact.updated', ?, ?, ?)
                """,
                (project_id, rev, jdump(fact_payload), now),
            )
            ev = {
                "seq": cur.lastrowid,
                "projectId": project_id,
                "runId": None,
                "taskId": None,
                "kind": "fact.updated",
                "revision": rev,
                "payload": fact_payload,
                "createdAt": now,
            }
        self._notify_events([ev])
        return fact_payload

    def record_failed_attempt(
        self,
        project_id: str,
        object_id: str | None,
        field: str,
        error: dict[str, Any],
        *,
        revision: int | None = None,
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            if revision is None:
                row = conn.execute("SELECT head_revision FROM projects WHERE id = ?", (project_id,)).fetchone()
                revision = int(row["head_revision"]) if row else 0
            fact_id = f"fact_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO facts(id, project_id, object_id, field, value_json, status, source, evidence_json, revision, locked, updated_at)
                VALUES (?, ?, ?, ?, ?, 'failed_attempt', 'validation', ?, ?, 0, ?)
                """,
                (fact_id, project_id, object_id, field, jdump(error.get("actual")), jdump(error), revision, now),
            )
        return {"id": fact_id, "objectId": object_id, "field": field, "status": "failed_attempt", "evidence": error}

    def delete_fact(self, project_id: str, fact_id: str) -> bool:
        with self.db.write_tx() as conn:
            row = conn.execute(
                "SELECT id, object_id, field, locked FROM facts WHERE project_id = ? AND id = ?",
                (project_id, fact_id),
            ).fetchone()
            if not row:
                return False
            if int(row["locked"]) == 1:
                raise SceneError(
                    "FIELD_LOCKED",
                    f"事实 {row['object_id']}.{row['field']} 当前已锁定，必须先显式解锁才能删除",
                    target=row["object_id"],
                    field=row["field"],
                    required="请先点击解锁，再执行删除",
                )
            cur = conn.execute("DELETE FROM facts WHERE project_id = ? AND id = ?", (project_id, fact_id))
            return cur.rowcount > 0

    def _validate_confirmable_field(self, obj: dict[str, Any], field: str, value: Any) -> None:
        st = obj.get("state") or {}
        if obj.get("kind") != "building":
            raise SceneError("INVALID_FIELD", f"对象 {obj['id']} 不支持字段锁定: {field}", target=obj["id"], field=field)
        if field == "position":
            if st.get("position") != value:
                raise SceneError(
                    "FIELD_VALUE_MISMATCH",
                    f"待确认的位置值与对象当前位置不一致",
                    target=obj["id"],
                    field=field,
                    actual=st.get("position"),
                    required=value,
                )
            return
        if field.startswith("windows."):
            wid = field.split(".", 1)[1]
            windows = st.get("windows") or {}
            if wid not in windows:
                raise SceneError(
                    "FIELD_NOT_FOUND",
                    f"{obj['name']} 不存在墙段窗户配置 {wid}，禁止确认虚构字段",
                    target=obj["id"],
                    field=field,
                    required=sorted(windows.keys()),
                )
            if windows[wid] != value:
                raise SceneError(
                    "FIELD_VALUE_MISMATCH",
                    f"{obj['name']} 的 {field} 当前值为 {windows[wid]}，与待确认值 {value} 不一致",
                    target=obj["id"],
                    field=field,
                    actual=windows[wid],
                    required=value,
                )
            return
        if field.startswith("corridors."):
            wid = field.split(".", 1)[1]
            corridors = st.get("corridors") or {}
            if wid not in corridors:
                raise SceneError(
                    "FIELD_NOT_FOUND",
                    f"{obj['name']} 没有外廊配置 {wid}，不能确认并锁定不存在的外廊",
                    target=obj["id"],
                    field=field,
                    required=sorted(corridors.keys()),
                )
            if corridors[wid] != value:
                raise SceneError(
                    "FIELD_VALUE_MISMATCH",
                    f"{obj['name']} 的 {field} 当前值为 {corridors[wid]}，与待确认值 {value} 不一致",
                    target=obj["id"],
                    field=field,
                    actual=corridors[wid],
                    required=value,
                )
            return
        raise SceneError(
            "INVALID_FIELD",
            f"不支持锁定的字段: {field}",
            target=obj["id"],
            field=field,
            required="position | windows.<wallId> | corridors.<wallId>",
        )

    def _get_locked_fields(self, conn, project_id: str) -> dict[tuple[str, str], Any]:
        rows = conn.execute(
            "SELECT object_id, field, value_json FROM facts WHERE project_id = ? AND locked = 1",
            (project_id,),
        ).fetchall()
        return {(r["object_id"], r["field"]): jload(r["value_json"]) for r in rows}

    def apply_operations(
        self,
        project_id: str,
        ops: list[dict[str, Any]],
        *,
        run_id: str | None = None,
        task_id: str | None = None,
        command_id: str | None = None,
        source: str = "apply",
        reason: str = "",
        request_id: str | None = None,
        selected_id: str | None = None,
        expected_read_versions: dict[str, int] | None = None,
        validate_before_commit: Callable[[], str | None] | None = None,
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        """Validate, optionally build GLBs outside DB lock, re-validate versions/locks, and atomically commit."""
        if not ops:
            raise SceneError("EMPTY_OPS", "操作列表不能为空")

        # 1. Idempotency check
        if request_id:
            with self.db.read_tx() as conn:
                idem = conn.execute(
                    "SELECT response_json FROM idempotency WHERE request_id = ? AND project_id = ?",
                    (request_id, project_id),
                ).fetchone()
                if idem:
                    cached = jload(idem["response_json"])
                    cached["idempotentReplay"] = True
                    return cached

        # 2. Read current state & locks, validate and plan changes in memory
        with self.db.read_tx() as conn:
            proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj:
                raise SceneError("PROJECT_NOT_FOUND", f"未找到项目: {project_id}", target=project_id)
            obj_rows = conn.execute("SELECT * FROM objects WHERE project_id = ?", (project_id,)).fetchall()
            objects_map = {r["id"]: self._row_to_object(r) for r in obj_rows}
            locks = self._get_locked_fields(conn, project_id)

        working = copy.deepcopy(objects_map)
        read_versions: dict[str, int] = dict(expected_read_versions or {})
        planned: list[dict[str, Any]] = []
        buildings_needing_glb: dict[str, dict[str, Any]] = {}

        for raw_op in ops:
            op_name = str(raw_op.get("op", ""))
            if op_name not in SUPPORTED_OPS:
                raise SceneError(
                    "UNSUPPORTED_OP",
                    f"不支持的操作: {op_name}",
                    actual=op_name,
                    required=sorted(SUPPORTED_OPS),
                )

            if op_name == "build_site_layer":
                layer = str(raw_op.get("layer", ""))
                if layer not in ("ground", "roads"):
                    raise SceneError("INVALID_LAYER", f"无效图层: {layer}", field="layer", actual=layer, required=["ground", "roads"])
                if layer not in working:
                    raise SceneError("OBJECT_NOT_FOUND", f"底图中不存在图层: {layer}", target=layer)
                obj = working[layer]
                read_versions.setdefault(layer, obj["version"])
                before = {"built": obj["built"], "state": copy.deepcopy(obj["state"])}
                obj["built"] = True
                after = {"built": obj["built"], "state": copy.deepcopy(obj["state"])}
                planned.append(
                    {
                        "object_id": layer,
                        "op": op_name,
                        "params": {"layer": layer},
                        "before": before,
                        "after": after,
                        "inverse_op": {"op": "unbuild_object", "target": layer},
                        "field_deps": ["built"],
                        "needs_glb": False,
                        "no_op": before["built"] == after["built"],
                    }
                )
            else:
                target_raw = raw_op.get("target")
                resolved = self._resolve_in_map(working, target_raw, selected_id)
                oid = resolved["id"]
                if resolved["kind"] != "building":
                    raise SceneError("INVALID_TARGET_KIND", f"对象 {oid} 不是建筑", target=oid, actual=resolved["kind"], required="building")
                read_versions.setdefault(oid, resolved["version"])
                st = resolved["state"]

                if op_name == "build_building":
                    before = {"built": resolved["built"], "assetKey": resolved["assetKey"]}
                    resolved["built"] = True
                    buildings_needing_glb[oid] = copy.deepcopy(st)
                    planned.append(
                        {
                            "object_id": oid,
                            "op": op_name,
                            "params": {"target": oid},
                            "before": before,
                            "after": {"built": True},
                            "inverse_op": {"op": "unbuild_object", "target": oid},
                            "field_deps": ["built"],
                            "needs_glb": True,
                            "no_op": False,
                        }
                    )

                elif op_name == "move":
                    delta = raw_op.get("delta")
                    if not isinstance(delta, (list, tuple)) or len(delta) != 3:
                        raise SceneError("INVALID_DELTA", "delta 必须是 3 维米制向量 [东, 北, 上]", target=oid, field="position", actual=delta, required="[dx, dy, dz]")
                    try:
                        dx, dy, dz = [float(v) for v in delta]
                    except (TypeError, ValueError):
                        raise SceneError("INVALID_DELTA", "delta 包含非数字项", target=oid, field="position", actual=delta, required="有限实数")
                    if any(not math.isfinite(v) or abs(v) > MOVE_MAX_ABS for v in (dx, dy, dz)):
                        raise SceneError(
                            "INVALID_RANGE",
                            f"移动增量超出合法范围 [-{MOVE_MAX_ABS}, {MOVE_MAX_ABS}] 米",
                            target=oid,
                            field="position",
                            actual=[dx, dy, dz],
                            required=f"每轴 [-{MOVE_MAX_ABS}, {MOVE_MAX_ABS}] 米",
                        )
                    if (oid, "position") in locks:
                        raise SceneError(
                            "FIELD_LOCKED",
                            f"{resolved['name']} 的位置字段已被用户锁定",
                            target=oid,
                            field="position",
                            actual=locks[(oid, "position")],
                            required="需用户显式解锁后才可移动",
                        )
                    before_pos = list(st["position"])
                    before_entry = st.get("entryWorldEnu")
                    new_pos = [round(before_pos[0] + dx, 6), round(before_pos[1] + dy, 6), round(before_pos[2] + dz, 6)]
                    st["position"] = new_pos
                    resolved["state"] = _enrich_building_state(st)
                    planned.append(
                        {
                            "object_id": oid,
                            "op": op_name,
                            "params": {"target": oid, "delta": [dx, dy, dz]},
                            "before": {"position": before_pos, "entryWorldEnu": before_entry},
                            "after": {"position": resolved["state"]["position"], "entryWorldEnu": resolved["state"]["entryWorldEnu"]},
                            "inverse_op": {"op": "move", "target": oid, "delta": [round(-dx, 6), round(-dy, 6), round(-dz, 6)]},
                            "field_deps": ["position"],
                            "needs_glb": False,  # Pure translation NEVER re-exports GLB!
                            "no_op": before_pos == new_pos,
                        }
                    )

                elif op_name == "set_windows":
                    wall_id = str(raw_op.get("wall", ""))
                    valid_walls = {w["id"] for w in st.get("walls", [])}
                    if wall_id not in valid_walls:
                        raise SceneError(
                            "INVALID_WALL",
                            f"建筑 {oid} 不存在墙段 {wall_id}",
                            target=oid,
                            field="wall",
                            actual=wall_id,
                            required=sorted(valid_walls),
                        )
                    raw_cnt = raw_op.get("perFloor")
                    if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < WINDOW_MIN or raw_cnt > WINDOW_MAX:
                        raise SceneError(
                            "INVALID_RANGE",
                            f"每层窗数必须在整数范围 {WINDOW_MIN}..{WINDOW_MAX} 内",
                            target=oid,
                            field=f"windows.{wall_id}",
                            actual=raw_cnt,
                            required=f"整数范围 {WINDOW_MIN}..{WINDOW_MAX}",
                        )
                    field_key = f"windows.{wall_id}"
                    if (oid, field_key) in locks and locks[(oid, field_key)] != raw_cnt:
                        raise SceneError(
                            "FIELD_LOCKED",
                            f"字段 {field_key} 已被用户锁定为 {locks[(oid, field_key)]}",
                            target=oid,
                            field=field_key,
                            actual=locks[(oid, field_key)],
                            required="用户锁定字段不得由模型修改",
                        )
                    before_cnt = st["windows"].get(wall_id, 0)
                    st["windows"][wall_id] = raw_cnt
                    resolved["state"] = _enrich_building_state(st)
                    changed = before_cnt != raw_cnt
                    if changed and resolved["built"]:
                        buildings_needing_glb[oid] = copy.deepcopy(resolved["state"])
                    planned.append(
                        {
                            "object_id": oid,
                            "op": op_name,
                            "params": {"target": oid, "wall": wall_id, "perFloor": raw_cnt},
                            "before": {field_key: before_cnt},
                            "after": {field_key: raw_cnt},
                            "inverse_op": {"op": "set_windows", "target": oid, "wall": wall_id, "perFloor": before_cnt},
                            "field_deps": [field_key],
                            "needs_glb": bool(changed and resolved["built"]),
                            "no_op": not changed,
                        }
                    )

                elif op_name == "set_corridor":
                    wall_id = str(raw_op.get("wall", ""))
                    valid_walls = {w["id"] for w in st.get("walls", [])}
                    if wall_id not in valid_walls:
                        raise SceneError(
                            "INVALID_WALL",
                            f"建筑 {oid} 不存在墙段 {wall_id}",
                            target=oid,
                            field="wall",
                            actual=wall_id,
                            required=sorted(valid_walls),
                        )
                    val = str(raw_op.get("value", ""))
                    if val not in ("open", "closed"):
                        raise SceneError(
                            "INVALID_VALUE",
                            f"走廊状态只能是 open 或 closed",
                            target=oid,
                            field=f"corridors.{wall_id}",
                            actual=val,
                            required=["open", "closed"],
                        )
                    field_key = f"corridors.{wall_id}"
                    if (oid, field_key) in locks and locks[(oid, field_key)] != val:
                        raise SceneError(
                            "FIELD_LOCKED",
                            f"字段 {field_key} 已被用户锁定为 {locks[(oid, field_key)]}，拒绝改为 {val}",
                            target=oid,
                            field=field_key,
                            actual=locks[(oid, field_key)],
                            required=f"保持锁定值 {locks[(oid, field_key)]}（需用户显式解锁）",
                        )
                    before_val = st["corridors"].get(wall_id)
                    st["corridors"][wall_id] = val
                    resolved["state"] = _enrich_building_state(st)
                    changed = before_val != val
                    if changed and resolved["built"]:
                        buildings_needing_glb[oid] = copy.deepcopy(resolved["state"])
                    planned.append(
                        {
                            "object_id": oid,
                            "op": op_name,
                            "params": {"target": oid, "wall": wall_id, "value": val},
                            "before": {field_key: before_val},
                            "after": {field_key: val},
                            "inverse_op": {"op": "set_corridor", "target": oid, "wall": wall_id, "value": before_val or "open"},
                            "field_deps": [field_key],
                            "needs_glb": bool(changed and resolved["built"]),
                            "no_op": not changed,
                        }
                    )

        # 3. Execute heavy Blender geometry export OUTSIDE SQLite write lock
        build_results: dict[str, BuildResult] = {}
        for oid, b_state in buildings_needing_glb.items():
            if force_rebuild and self._builder_fn is not None:
                res = export_building_glb(b_state, data_dir=self.data_dir, force_rebuild=True)
            else:
                res = self._builder_fn(b_state)
            if not res.ok:
                err = SceneError(
                    res.error_code or "BUILD_FAILED",
                    res.error_message or "构件导出失败",
                    target=oid,
                    details={"logRef": res.log_ref, "durationMs": res.duration_ms},
                )
                self.record_failed_attempt(project_id, oid, "geometry", err.to_dict())
                raise err
            build_results[oid] = res

        # 4. Atomic SQLite commit with strict stale/version/lock/pause/cancel verification
        now = self.db.now()
        events_to_notify: list[dict[str, Any]] = []

        # If every single op in the batch is a pure no-op (e.g. setting an already-open corridor to open alone),
        # avoid creating an invalid/empty geometry revision while still returning a clean result.
        all_noop = all(p["no_op"] for p in planned) and not build_results

        with self.db.write_tx() as conn:
            if validate_before_commit is not None:
                abort_reason = validate_before_commit()
                if abort_reason:
                    raise SceneError("STALE_CANDIDATE", abort_reason, details={"reason": abort_reason})

            # Re-verify idempotency inside write lock
            if request_id:
                idem = conn.execute(
                    "SELECT response_json FROM idempotency WHERE request_id = ? AND project_id = ?",
                    (request_id, project_id),
                ).fetchone()
                if idem:
                    cached = jload(idem["response_json"])
                    cached["idempotentReplay"] = True
                    return cached

            # Re-verify optimistic read versions
            for oid, expected_ver in read_versions.items():
                cur_row = conn.execute(
                    "SELECT version FROM objects WHERE project_id = ? AND id = ?",
                    (project_id, oid),
                ).fetchone()
                if not cur_row or int(cur_row["version"]) != int(expected_ver):
                    raise SceneError(
                        "STALE_CANDIDATE",
                        f"对象 {oid} 版本已从 v{expected_ver} 变更，旧候选已作废",
                        target=oid,
                        actual=int(cur_row["version"]) if cur_row else None,
                        required=expected_ver,
                    )

            # Re-verify locks inside write tx
            fresh_locks = self._get_locked_fields(conn, project_id)
            for p in planned:
                oid = p["object_id"]
                for fdep in p["field_deps"]:
                    if (oid, fdep) in fresh_locks:
                        desired = p["after"].get(fdep)
                        if desired is not None and fresh_locks[(oid, fdep)] != desired:
                            raise SceneError(
                                "FIELD_LOCKED",
                                f"字段 {fdep} 在提交前已被锁定",
                                target=oid,
                                field=fdep,
                                actual=fresh_locks[(oid, fdep)],
                            )

            proj_row = conn.execute("SELECT head_revision FROM projects WHERE id = ?", (project_id,)).fetchone()
            head_rev = int(proj_row["head_revision"])

            if all_noop:
                result_payload = {
                    "ok": True,
                    "noOp": True,
                    "revision": head_rev,
                    "changes": [],
                    "summary": "状态已满足要求，未生成重复几何版本",
                }
                if request_id:
                    conn.execute(
                        "INSERT INTO idempotency(request_id, project_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                        (request_id, project_id, jdump(result_payload), now),
                    )
                return result_payload

            new_rev = head_rev + 1

            # Register any newly built assets
            for oid, bres in build_results.items():
                assert bres.asset_key and bres.rel_path and bres.sha256
                conn.execute(
                    """
                    INSERT OR IGNORE INTO assets(key, project_id, kind, filename, rel_path, byte_size, sha256, meta_json, created_at)
                    VALUES (?, ?, 'glb', ?, ?, ?, ?, ?, ?)
                    """,
                    (bres.asset_key, project_id, bres.asset_key, bres.rel_path, bres.byte_size, bres.sha256, jdump(bres.meta or {}), now),
                )
                working[oid]["assetKey"] = bres.asset_key
                working[oid]["assetMeta"] = bres.meta

            # Persist modified objects
            touched_ids = {p["object_id"] for p in planned}
            for oid in touched_ids:
                obj = working[oid]
                new_ver = obj["version"] + 1
                obj["version"] = new_ver
                conn.execute(
                    """
                    UPDATE objects
                    SET built = ?, state_json = ?, asset_key = ?, asset_meta_json = ?, version = ?, updated_at = ?
                    WHERE project_id = ? AND id = ?
                    """,
                    (
                        1 if obj["built"] else 0,
                        jdump(obj["state"]),
                        obj["assetKey"],
                        jdump(obj["assetMeta"]) if obj["assetMeta"] is not None else None,
                        new_ver,
                        now,
                        project_id,
                        oid,
                    ),
                )

            # Build full snapshot for this revision
            all_rows = conn.execute("SELECT * FROM objects WHERE project_id = ?", (project_id,)).fetchall()
            snap_map = {r["id"]: self._row_to_object(r) for r in all_rows}

            summary_parts = [self._describe_op(p, snap_map[p["object_id"]]["name"]) for p in planned]
            summary = "；".join(summary_parts)

            conn.execute(
                "UPDATE projects SET head_revision = ?, updated_at = ? WHERE id = ?",
                (new_rev, now, project_id),
            )
            conn.execute(
                """
                INSERT INTO revisions(project_id, revision, run_id, task_id, command_id, summary, source, reason, created_at, snapshot_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, new_rev, run_id, task_id, command_id, summary, source, reason or summary, now, jdump(snap_map)),
            )

            recorded_changes: list[dict[str, Any]] = []
            event_changes: list[dict[str, Any]] = []
            for p in planned:
                oid = p["object_id"]
                cid = f"chg_{uuid.uuid4().hex[:10]}"
                asset_before = objects_map[oid]["assetKey"]
                asset_after = snap_map[oid]["assetKey"]
                after_full = dict(p["after"])
                if asset_after != asset_before:
                    after_full["assetKey"] = asset_after

                conn.execute(
                    """
                    INSERT INTO changes(
                        id, project_id, revision, object_id, op, params_json, before_json, after_json,
                        inverse_op_json, field_deps_json, asset_before, asset_after, undone_by_change_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        cid,
                        project_id,
                        new_rev,
                        oid,
                        p["op"],
                        jdump(p["params"]),
                        jdump(p["before"]),
                        jdump(after_full),
                        jdump(p["inverse_op"]),
                        jdump(p["field_deps"]),
                        asset_before,
                        asset_after,
                        now,
                    ),
                )
                cdict = {
                    "id": cid,
                    "revision": new_rev,
                    "objectId": oid,
                    "op": p["op"],
                    "params": p["params"],
                    "before": p["before"],
                    "after": after_full,
                    "fieldDeps": p["field_deps"],
                    "assetBefore": asset_before,
                    "assetAfter": asset_after,
                    "noOp": p["no_op"],
                }
                recorded_changes.append(cdict)

                ev_entry: dict[str, Any] = {
                    "changeId": cid,
                    "objectId": oid,
                    "op": p["op"],
                    "built": snap_map[oid]["built"],
                    "assetKey": asset_after,
                    "version": snap_map[oid]["version"],
                }
                if snap_map[oid]["kind"] == "building":
                    ev_entry["position"] = snap_map[oid]["state"]["position"]
                    ev_entry["entryWorldEnu"] = snap_map[oid]["state"]["entryWorldEnu"]
                    ev_entry["windows"] = snap_map[oid]["state"]["windows"]
                    ev_entry["corridors"] = snap_map[oid]["state"]["corridors"]
                event_changes.append(ev_entry)

                # Update cross-session non-locked facts & invalidate stale ones
                for fdep in p["field_deps"]:
                    if fdep in after_full:
                        self._upsert_observed_fact(conn, project_id, oid, fdep, after_full[fdep], new_rev, source, summary, now)

            ev_payload = {
                "revision": new_rev,
                "summary": summary,
                "source": source,
                "changes": event_changes,
                "objects": [snap_map[oid] for oid in touched_ids],
                "buildDurationsMs": {oid: bres.duration_ms for oid, bres in build_results.items()},
            }
            cur = conn.execute(
                """
                INSERT INTO events(project_id, run_id, task_id, kind, revision, payload_json, created_at)
                VALUES (?, ?, ?, 'scene.committed', ?, ?, ?)
                """,
                (project_id, run_id, task_id, new_rev, jdump(ev_payload), now),
            )
            events_to_notify.append(
                {
                    "seq": cur.lastrowid,
                    "projectId": project_id,
                    "runId": run_id,
                    "taskId": task_id,
                    "kind": "scene.committed",
                    "revision": new_rev,
                    "payload": ev_payload,
                    "createdAt": now,
                }
            )

            result_payload = {
                "ok": True,
                "noOp": False,
                "revision": new_rev,
                "summary": summary,
                "changes": recorded_changes,
                "objects": [snap_map[oid] for oid in touched_ids],
                "buildDurationsMs": {oid: bres.duration_ms for oid, bres in build_results.items()},
            }
            if request_id:
                conn.execute(
                    "INSERT INTO idempotency(request_id, project_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                    (request_id, project_id, jdump(result_payload), now),
                )

        self._notify_events(events_to_notify)
        return result_payload

    def undo_change(self, project_id: str, change_id: str, *, force: bool = False) -> dict[str, Any]:
        """Partially undo a single change as a new revision, preserving unrelated later edits."""
        with self.db.read_tx() as conn:
            row = conn.execute(
                "SELECT * FROM changes WHERE project_id = ? AND id = ?",
                (project_id, change_id),
            ).fetchone()
            if not row:
                raise SceneError("CHANGE_NOT_FOUND", f"未找到变更记录: {change_id}", target=change_id)
            if row["undone_by_change_id"]:
                raise SceneError("ALREADY_UNDONE", f"变更 {change_id} 已被撤销", target=change_id)

            oid = row["object_id"]
            field_deps = jload(row["field_deps_json"], [])
            inverse_op = jload(row["inverse_op_json"])
            target_rev = int(row["revision"])

            later_rows = conn.execute(
                """
                SELECT id, revision, op, field_deps_json
                FROM changes
                WHERE project_id = ? AND object_id = ? AND revision > ? AND undone_by_change_id IS NULL
                ORDER BY revision ASC
                """,
                (project_id, oid, target_rev),
            ).fetchall()

            conflicts = []
            for lr in later_rows:
                lr_deps = set(jload(lr["field_deps_json"], []))
                overlap = sorted(lr_deps.intersection(field_deps))
                if overlap:
                    conflicts.append(
                        {
                            "changeId": lr["id"],
                            "revision": lr["revision"],
                            "op": lr["op"],
                            "fields": overlap,
                        }
                    )

            locks = self._get_locked_fields(conn, project_id)
            locked_overlap = [f for f in field_deps if (oid, f) in locks]
            if locked_overlap:
                raise SceneError(
                    "FIELD_LOCKED",
                    f"目标字段 {locked_overlap} 已被用户锁定，请先解除锁定再撤销",
                    target=oid,
                    field=locked_overlap[0],
                    actual=locks[(oid, locked_overlap[0])],
                )

            if conflicts and not force:
                raise SceneError(
                    "UNDO_CONFLICT",
                    f"后续版本也修改了 {oid} 的相关字段，需用户确认是否仍执行反向变更",
                    target=oid,
                    details={"changeId": change_id, "conflicts": conflicts},
                )

        if inverse_op.get("op") == "unbuild_object":
            return self._unbuild_object_as_undo(project_id, change_id, oid)

        res = self.apply_operations(
            project_id,
            [inverse_op],
            source="undo",
            reason=f"撤销变更 {change_id}（v{target_rev}）",
        )
        new_change_id = res["changes"][0]["id"] if res.get("changes") else None
        if new_change_id:
            with self.db.write_tx() as conn:
                conn.execute(
                    "UPDATE changes SET undone_by_change_id = ? WHERE project_id = ? AND id = ?",
                    (new_change_id, project_id, change_id),
                )
        res["undoneChangeId"] = change_id
        res["redoChangeId"] = new_change_id
        return res

    def _unbuild_object_as_undo(self, project_id: str, change_id: str, oid: str) -> dict[str, Any]:
        now = self.db.now()
        events_to_notify: list[dict[str, Any]] = []
        with self.db.write_tx() as conn:
            row = conn.execute("SELECT * FROM objects WHERE project_id = ? AND id = ?", (project_id, oid)).fetchone()
            if not row:
                raise SceneError("OBJECT_NOT_FOUND", f"未找到对象: {oid}", target=oid)
            obj = self._row_to_object(row)
            proj_row = conn.execute("SELECT head_revision FROM projects WHERE id = ?", (project_id,)).fetchone()
            new_rev = int(proj_row["head_revision"]) + 1
            new_ver = obj["version"] + 1
            conn.execute(
                "UPDATE objects SET built = 0, version = ?, updated_at = ? WHERE project_id = ? AND id = ?",
                (new_ver, now, project_id, oid),
            )
            all_rows = conn.execute("SELECT * FROM objects WHERE project_id = ?", (project_id,)).fetchall()
            snap_map = {r["id"]: self._row_to_object(r) for r in all_rows}
            summary = f"撤销构建 {obj['name']}"
            conn.execute("UPDATE projects SET head_revision = ?, updated_at = ? WHERE id = ?", (new_rev, now, project_id))
            conn.execute(
                """
                INSERT INTO revisions(project_id, revision, run_id, task_id, command_id, summary, source, reason, created_at, snapshot_json)
                VALUES (?, ?, NULL, NULL, NULL, ?, 'undo', ?, ?, ?)
                """,
                (project_id, new_rev, summary, f"撤销 {change_id}", now, jdump(snap_map)),
            )
            new_cid = f"chg_{uuid.uuid4().hex[:10]}"
            restore_op = {"op": "build_building", "target": oid} if obj["kind"] == "building" else {"op": "build_site_layer", "layer": oid}
            conn.execute(
                """
                INSERT INTO changes(
                    id, project_id, revision, object_id, op, params_json, before_json, after_json,
                    inverse_op_json, field_deps_json, asset_before, asset_after, undone_by_change_id, created_at
                )
                VALUES (?, ?, ?, ?, 'unbuild_object', ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    new_cid,
                    project_id,
                    new_rev,
                    oid,
                    jdump({"target": oid}),
                    jdump({"built": True}),
                    jdump({"built": False}),
                    jdump(restore_op),
                    jdump(["built"]),
                    obj["assetKey"],
                    obj["assetKey"],
                    now,
                ),
            )
            conn.execute(
                "UPDATE changes SET undone_by_change_id = ? WHERE project_id = ? AND id = ?",
                (new_cid, project_id, change_id),
            )
            ev_payload = {
                "revision": new_rev,
                "summary": summary,
                "source": "undo",
                "changes": [{"changeId": new_cid, "objectId": oid, "op": "unbuild_object", "built": False}],
                "objects": [snap_map[oid]],
            }
            cur = conn.execute(
                """
                INSERT INTO events(project_id, run_id, task_id, kind, revision, payload_json, created_at)
                VALUES (?, NULL, NULL, 'scene.committed', ?, ?, ?)
                """,
                (project_id, new_rev, jdump(ev_payload), now),
            )
            events_to_notify.append(
                {
                    "seq": cur.lastrowid,
                    "projectId": project_id,
                    "runId": None,
                    "taskId": None,
                    "kind": "scene.committed",
                    "revision": new_rev,
                    "payload": ev_payload,
                    "createdAt": now,
                }
            )
        self._notify_events(events_to_notify)
        return {
            "ok": True,
            "revision": new_rev,
            "summary": summary,
            "undoneChangeId": change_id,
            "redoChangeId": new_cid,
            "changes": [{"id": new_cid, "objectId": oid, "op": "unbuild_object"}],
        }

    def inspect_object(self, project_id: str, target: str | None = None, *, selected_id: str | None = None, include_neighbors: bool = True) -> dict[str, Any]:
        obj = self.resolve_target(project_id, target, selected_id=selected_id)
        with self.db.read_tx() as conn:
            all_rows = conn.execute("SELECT * FROM objects WHERE project_id = ?", (project_id,)).fetchall()
            all_objs = [self._row_to_object(r) for r in all_rows]
            fact_rows = conn.execute(
                "SELECT * FROM facts WHERE project_id = ? AND object_id = ? ORDER BY updated_at DESC",
                (project_id, obj["id"]),
            ).fetchall()
            chg_rows = conn.execute(
                "SELECT * FROM changes WHERE project_id = ? AND object_id = ? ORDER BY revision DESC LIMIT 8",
                (project_id, obj["id"]),
            ).fetchall()

        neighbors = []
        if include_neighbors and obj["kind"] == "building":
            pos = obj["state"]["position"]
            for other in all_objs:
                if other["id"] == obj["id"] or other["kind"] != "building":
                    continue
                dist = distance_xy_enu(pos, other["state"]["position"])
                neighbors.append({"id": other["id"], "name": other["name"], "distanceM": dist, "position": other["state"]["position"]})
            neighbors.sort(key=lambda x: x["distanceM"])
            neighbors = neighbors[:5]

        return {
            "object": obj,
            "facts": [self._row_to_fact(r) for r in fact_rows],
            "recentChanges": [self._row_to_change(r) for r in chg_rows],
            "neighbors": neighbors,
        }

    def get_asset_path(self, asset_key: str) -> tuple[Path, str]:
        """Strictly resolve registered asset keys; forbid arbitrary path traversal."""
        if "/" in asset_key or "\\" in asset_key or ".." in asset_key:
            raise SceneError("INVALID_ASSET_KEY", "非法的资源标识", target=asset_key)
        with self.db.read_tx() as conn:
            row = conn.execute("SELECT rel_path, kind FROM assets WHERE key = ?", (asset_key,)).fetchone()
        if not row:
            raise SceneError("ASSET_NOT_FOUND", f"未登记的资源: {asset_key}", target=asset_key)
        full = (self.data_dir / row["rel_path"]).resolve()
        if not str(full).startswith(str(self.data_dir.resolve())):
            raise SceneError("INVALID_ASSET_PATH", "资源路径越界", target=asset_key)
        if not full.is_file():
            raise SceneError("ASSET_FILE_MISSING", f"资源文件缺失: {asset_key}", target=asset_key)
        return full, row["kind"]

    def register_asset(
        self,
        project_id: str,
        key: str,
        kind: str,
        rel_path: str,
        byte_size: int,
        sha256: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO assets(key, project_id, kind, filename, rel_path, byte_size, sha256, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (key, project_id, kind, key, rel_path, byte_size, sha256, jdump(meta or {}), now),
            )
        return {"key": key, "kind": kind, "relPath": rel_path, "byteSize": byte_size, "sha256": sha256, "meta": meta or {}}

    def record_observation(
        self,
        project_id: str,
        client_id: str,
        drawn_revision: int,
        *,
        camera: dict[str, Any] | None = None,
        selected_id: str | None = None,
        screenshot_key: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO observations(project_id, client_id, drawn_revision, camera_json, selected_id, screenshot_key, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    client_id,
                    drawn_revision,
                    jdump(camera) if camera is not None else None,
                    selected_id,
                    screenshot_key,
                    jdump(meta) if meta is not None else None,
                    now,
                ),
            )
            obs_id = cur.lastrowid
        return {
            "id": obs_id,
            "projectId": project_id,
            "clientId": client_id,
            "drawnRevision": drawn_revision,
            "camera": camera,
            "selectedId": selected_id,
            "screenshotKey": screenshot_key,
            "createdAt": now,
        }

    def _upsert_observed_fact(
        self,
        conn,
        project_id: str,
        object_id: str,
        field: str,
        value: Any,
        revision: int,
        source: str,
        summary: str,
        now: float,
    ) -> None:
        # Mark older non-locked facts for the same (object_id, field) with a different value as stale
        old_rows = conn.execute(
            """
            SELECT id, value_json FROM facts
            WHERE project_id = ? AND object_id = ? AND field = ? AND locked = 0 AND status NOT IN ('stale', 'failed_attempt')
            """,
            (project_id, object_id, field),
        ).fetchall()
        for r in old_rows:
            if jload(r["value_json"]) != value:
                conn.execute("UPDATE facts SET status = 'stale', updated_at = ? WHERE id = ?", (now, r["id"]))

        fact_id = f"fact_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """
            INSERT INTO facts(id, project_id, object_id, field, value_json, status, source, evidence_json, revision, locked, updated_at)
            VALUES (?, ?, ?, ?, ?, 'observed', ?, ?, ?, 0, ?)
            """,
            (fact_id, project_id, object_id, field, jdump(value), source, jdump({"summary": summary}), revision, now),
        )

    def _resolve_in_map(self, objects_map: dict[str, dict[str, Any]], target: str | None, selected_id: str | None) -> dict[str, Any]:
        if target and target in objects_map:
            return objects_map[target]
        if selected_id and selected_id in objects_map and not target:
            return objects_map[selected_id]
        query = (target or "").strip()
        if query:
            matches = [o for o in objects_map.values() if o["name"] == query]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                if selected_id and any(m["id"] == selected_id for m in matches):
                    return objects_map[selected_id]
                raise SceneError(
                    "AMBIGUOUS_TARGET",
                    f"名称“{query}”匹配到多个对象，请先点选目标或指定对象 ID",
                    target=query,
                    details={"candidates": [{"id": m["id"], "name": m["name"], "position": m["state"].get("position")} for m in matches]},
                )
        raise SceneError("OBJECT_NOT_FOUND", f"未找到目标对象: {target or selected_id or '(未指定)'}", target=target or selected_id)

    @staticmethod
    def _describe_op(planned: dict[str, Any], obj_name: str) -> str:
        op = planned["op"]
        p = planned["params"]
        if op == "build_site_layer":
            return f"构建{obj_name}"
        if op == "build_building":
            return f"构建{obj_name}（Blender GLB）"
        if op == "move":
            d = p["delta"]
            return f"平移{obj_name} Δ=[{d[0]}, {d[1]}, {d[2]}]m"
        if op == "set_windows":
            return f"{obj_name} {p['wall']} 每层窗数改为 {p['perFloor']}"
        if op == "set_corridor":
            st_lbl = "开放" if p["value"] == "open" else "封闭"
            return f"{obj_name} {p['wall']} 外廊设为{st_lbl}"
        return f"{op} {obj_name}"

    @staticmethod
    def _row_to_object(r) -> dict[str, Any]:
        return {
            "id": r["id"],
            "kind": r["kind"],
            "name": r["name"],
            "provenance": r["provenance"],
            "built": bool(r["built"]),
            "state": jload(r["state_json"], {}),
            "assetKey": r["asset_key"],
            "assetMeta": jload(r["asset_meta_json"]),
            "version": int(r["version"]),
            "updatedAt": r["updated_at"],
        }

    @staticmethod
    def _row_to_change(r) -> dict[str, Any]:
        return {
            "id": r["id"],
            "revision": int(r["revision"]),
            "objectId": r["object_id"],
            "op": r["op"],
            "params": jload(r["params_json"], {}),
            "before": jload(r["before_json"], {}),
            "after": jload(r["after_json"], {}),
            "inverseOp": jload(r["inverse_op_json"], {}),
            "fieldDeps": jload(r["field_deps_json"], []),
            "assetBefore": r["asset_before"],
            "assetAfter": r["asset_after"],
            "undoneByChangeId": r["undone_by_change_id"],
            "createdAt": r["created_at"],
        }

    @staticmethod
    def _row_to_fact(r) -> dict[str, Any]:
        return {
            "id": r["id"],
            "objectId": r["object_id"],
            "field": r["field"],
            "value": jload(r["value_json"]),
            "status": r["status"],
            "source": r["source"],
            "evidence": jload(r["evidence_json"], {}),
            "revision": int(r["revision"]),
            "locked": bool(r["locked"]),
            "updatedAt": r["updated_at"],
        }
