from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from server.db import Database, jdump, jload
from server.scene import SceneEngine, SceneError


class RunManager:
    """Single-queue execution engine supporting pause/resume/cancel, step gates, intervention preemption, and restart recovery."""

    def __init__(self, db: Database, scene: SceneEngine):
        self.db = db
        self.scene = scene
        self._cond = threading.Condition()
        self._stop = False
        self._active_run_id: str | None = None
        self._paused_runs: set[str] = set()
        self._cancelled_runs: set[str] = set()
        self._gates: dict[str, set[str]] = {}  # run_id -> set of target_ids held before execution
        self._intervention_gens: dict[str, int] = {}
        self._target_gens: dict[tuple[str, str], int] = {}  # (project_id, target_id) -> generation
        self._run_stages: dict[str, dict[str, Any]] = {}  # run_id -> {stage, label, detail, updatedAt}
        self._mark_interrupted_on_startup()
        self._worker = threading.Thread(target=self._worker_loop, name="worldforge-worker", daemon=True)
        self._worker.start()

    def _mark_interrupted_on_startup(self) -> None:
        now = self.db.now()
        with self.db.write_tx() as conn:
            conn.execute(
                "UPDATE runs SET status = 'interrupted', updated_at = ? WHERE status IN ('planning', 'running')",
                (now,),
            )
            conn.execute(
                "UPDATE tasks SET status = 'interrupted' WHERE status IN ('running', 'queued')",
            )

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._worker.join(timeout=2.0)

    def set_run_stage(
        self,
        project_id: str,
        run_id: str,
        stage: str,
        label: str,
        *,
        detail: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        info = {
            "stage": stage,
            "label": label,
            "detail": detail,
            "updatedAt": self.db.now(),
            **(extra or {}),
        }
        with self._cond:
            self._run_stages[run_id] = info
        self.scene.emit_event(project_id, "run.stage", {"runId": run_id, **info}, run_id=run_id)
        return info

    def get_run_stage(self, run_id: str | None) -> dict[str, Any] | None:
        if not run_id:
            return None
        with self._cond:
            return self._run_stages.get(run_id)

    def register_external_run(
        self,
        project_id: str,
        *,
        run_id: str,
        mode: str,
        command_text: str,
        status: str = "running",
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO runs(id, project_id, mode, status, paused, intervention_gen, command_text, plan_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 0, ?, '[]', ?, ?)
                """,
                (run_id, project_id, mode, status, command_text, now, now),
            )
        with self._cond:
            self._active_run_id = run_id
            self._intervention_gens[run_id] = 0
            self._run_stages[run_id] = {"stage": "waiting_model", "label": "等待模型响应", "detail": None, "updatedAt": now}
            self._cond.notify_all()
        self.scene.emit_event(
            project_id,
            "plan.updated",
            {"runId": run_id, "mode": mode, "commandText": command_text, "tasks": [], "total": 0},
            run_id=run_id,
        )
        return {"runId": run_id, "status": status, "mode": mode}

    def record_external_task(
        self,
        project_id: str,
        run_id: str,
        *,
        seq_in_run: int,
        title: str,
        target_id: str | None,
        op: dict[str, Any],
        status: str,
        duration_ms: float | None = None,
        error: dict[str, Any] | None = None,
        artifact: dict[str, Any] | None = None,
    ) -> str:
        tid = f"rt{seq_in_run}_{uuid.uuid4().hex[:6]}"
        now = self.db.now()
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO tasks(id, project_id, run_id, seq_in_run, title, target_id, op_json, status, started_at, finished_at, duration_ms, error_json, artifact_json, intervention_gen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    project_id,
                    run_id,
                    seq_in_run,
                    title,
                    target_id,
                    jdump(op),
                    status,
                    now,
                    now if status in ("committed", "failed", "cancelled", "superseded") else None,
                    duration_ms,
                    jdump(error) if error is not None else None,
                    jdump(artifact) if artifact is not None else None,
                    self._intervention_gens.get(run_id, 0),
                ),
            )
        return tid

    def finish_external_run(
        self,
        project_id: str,
        run_id: str,
        status: str,
        *,
        message: str | None = None,
        last_error: dict[str, Any] | None = None,
    ) -> None:
        now = self.db.now()
        with self.db.write_tx() as conn:
            row = conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return
            if row["status"] == "cancelled":
                status = "cancelled"
            else:
                conn.execute(
                    "UPDATE runs SET status = ?, paused = 0, updated_at = ? WHERE id = ?",
                    (status, now, run_id),
                )
        stage_labels = {
            "completed": "模型任务已完成",
            "partial": "模型任务部分完成（已保留已提交修改）",
            "failed": "模型任务失败（已保留现有场景）",
            "cancelled": "模型任务已取消",
        }
        with self._cond:
            self._paused_runs.discard(run_id)
            if status == "cancelled":
                self._cancelled_runs.add(run_id)
            self._run_stages[run_id] = {
                "stage": status,
                "label": stage_labels.get(status, status),
                "detail": message,
                "updatedAt": now,
            }
            self._cond.notify_all()
        self.scene.emit_event(
            project_id,
            "run.completed" if status in ("completed", "partial") else ("run.cancelled" if status == "cancelled" else "run.failed"),
            {"runId": run_id, "status": status, "message": message, "lastError": last_error},
            run_id=run_id,
        )

    def wait_while_paused(self, run_id: str, timeout: float = 60.0) -> str:
        """Block external worker thread while run is paused; returns 'active', 'cancelled', or 'timeout'."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._stop or run_id in self._cancelled_runs:
                    return "cancelled"
                if run_id not in self._paused_runs:
                    return "active"
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "timeout"
                self._cond.wait(timeout=min(0.2, remaining))

    def get_run_intervention_gen(self, run_id: str) -> int:
        with self._cond:
            return self._intervention_gens.get(run_id, 0)

    def get_all_target_generations(self, project_id: str) -> dict[str, int]:
        with self._cond:
            return {tid: gen for (pid, tid), gen in self._target_gens.items() if pid == project_id}

    def start_run(
        self,
        project_id: str,
        *,
        mode: str,
        command_text: str,
        ops: list[dict[str, Any]],
        selected_id: str | None = None,
        request_id: str | None = None,
        hold_before_targets: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
        now = self.db.now()

        plan = []
        for idx, op in enumerate(ops, start=1):
            tid = f"t{idx}_{uuid.uuid4().hex[:6]}"
            target = op.get("target") or op.get("layer") or selected_id
            plan.append(
                {
                    "id": tid,
                    "seq": idx,
                    "title": self._op_title(op),
                    "targetId": target,
                    "op": op,
                }
            )

        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO runs(id, project_id, mode, status, paused, intervention_gen, command_text, plan_json, created_at, updated_at)
                VALUES (?, ?, ?, 'running', 0, 0, ?, ?, ?, ?)
                """,
                (rid, project_id, mode, command_text, jdump(plan), now, now),
            )
            for item in plan:
                conn.execute(
                    """
                    INSERT INTO tasks(id, project_id, run_id, seq_in_run, title, target_id, op_json, status, intervention_gen)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0)
                    """,
                    (item["id"], project_id, rid, item["seq"], item["title"], item["targetId"], jdump(item["op"])),
                )

        self.scene.emit_event(
            project_id,
            "plan.updated",
            {"runId": rid, "mode": mode, "commandText": command_text, "tasks": plan, "total": len(plan)},
            run_id=rid,
        )

        with self._cond:
            self._active_run_id = rid
            self._intervention_gens[rid] = 0
            if hold_before_targets:
                self._gates[rid] = set(hold_before_targets)
            else:
                self._gates.pop(rid, None)
            self._cond.notify_all()

        return {
            "runId": rid,
            "status": "running",
            "mode": mode,
            "tasks": plan,
            "requestId": request_id,
        }

    def release_gate(self, run_id: str, target_id: str | None = None) -> dict[str, Any]:
        with self._cond:
            if target_id is None:
                self._gates.pop(run_id, None)
            else:
                g = self._gates.get(run_id)
                if g:
                    g.discard(target_id)
                    if not g:
                        self._gates.pop(run_id, None)
            self._cond.notify_all()
        return {"runId": run_id, "released": target_id or "*", "remainingGates": sorted(self._gates.get(run_id, set()))}

    def hold_gate(self, run_id: str, target_id: str) -> dict[str, Any]:
        with self._cond:
            self._gates.setdefault(run_id, set()).add(target_id)
        return {"runId": run_id, "gates": sorted(self._gates.get(run_id, set()))}

    def is_run_paused(self, run_id: str) -> bool:
        with self._cond:
            return run_id in self._paused_runs

    def is_run_cancelled(self, run_id: str) -> bool:
        with self._cond:
            return run_id in self._cancelled_runs

    def control_run(self, project_id: str, run_id: str, action: str) -> dict[str, Any]:
        if action not in ("pause", "resume", "cancel", "dismiss"):
            raise SceneError(
                "INVALID_ACTION",
                f"不支持的控制动作: {action}",
                actual=action,
                required=["pause", "resume", "cancel", "dismiss"],
            )
        now = self.db.now()
        with self.db.write_tx() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ? AND project_id = ?", (run_id, project_id)).fetchone()
            if not row:
                raise SceneError("RUN_NOT_FOUND", f"未找到运行记录: {run_id}", target=run_id)
            cur_status = row["status"]
            run_mode = row["mode"]
            if action == "pause":
                if cur_status in ("completed", "cancelled", "failed", "partial", "interrupted"):
                    return {"runId": run_id, "status": cur_status, "paused": False}
                conn.execute("UPDATE runs SET paused = 1, updated_at = ? WHERE id = ?", (now, run_id))
                with self._cond:
                    self._paused_runs.add(run_id)
                    self._run_stages[run_id] = {"stage": "paused", "label": "已暂停", "detail": None, "updatedAt": now}
                new_status, paused = cur_status, True
            elif action == "resume":
                if cur_status in ("cancelled", "completed", "failed", "partial"):
                    return {"runId": run_id, "status": cur_status, "paused": False}
                if cur_status == "interrupted" and run_mode == "real":
                    # Never falsely claim to resume an interrupted real-model run with no live worker thread!
                    raise SceneError(
                        "INTERRUPTED_RUN_CANNOT_RESUME",
                        "服务重启导致原模型任务中断且无活跃执行线程，禁止虚假恢复；请结束该中断任务后重新发起指令。",
                        target=run_id,
                        required="调用 action=dismiss 或 cancel 结束中断任务，然后重新提交指令",
                    )
                if cur_status == "interrupted":
                    conn.execute(
                        "UPDATE tasks SET status = 'queued' WHERE run_id = ? AND status = 'interrupted'",
                        (run_id,),
                    )
                    cur_status = "running"
                conn.execute("UPDATE runs SET status = ?, paused = 0, updated_at = ? WHERE id = ?", (cur_status, now, run_id))
                with self._cond:
                    self._paused_runs.discard(run_id)
                    self._gates.pop(run_id, None)
                    self._active_run_id = run_id
                    self._cond.notify_all()
                new_status, paused = cur_status, False
            else:  # cancel or dismiss
                final_st = "cancelled"
                conn.execute("UPDATE runs SET status = ?, paused = 0, updated_at = ? WHERE id = ?", (final_st, now, run_id))
                conn.execute(
                    "UPDATE tasks SET status = 'cancelled', finished_at = ? WHERE run_id = ? AND status IN ('queued', 'running', 'interrupted')",
                    (now, run_id),
                )
                with self._cond:
                    self._paused_runs.discard(run_id)
                    self._cancelled_runs.add(run_id)
                    self._gates.pop(run_id, None)
                    self._run_stages[run_id] = {"stage": "cancelled", "label": "已结束/取消", "detail": None, "updatedAt": now}
                    self._cond.notify_all()
                new_status, paused = final_st, False

        ev_kind = "run.cancelled" if action in ("cancel", "dismiss") else f"run.{action}d"
        self.scene.emit_event(
            project_id,
            ev_kind,
            {"runId": run_id, "status": new_status, "paused": paused},
            run_id=run_id,
        )
        return {"runId": run_id, "status": new_status, "paused": paused}

    def intervene(
        self,
        project_id: str,
        *,
        command_text: str,
        ops: list[dict[str, Any]],
        selected_id: str | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        source: str = "intervention",
    ) -> dict[str, Any]:
        """Prioritize user intervention immediately, superseding queued tasks on the same target."""
        now = self.db.now()
        affected = sorted({str(op.get("target") or op.get("layer") or selected_id or "") for op in ops if op.get("target") or op.get("layer") or selected_id})
        active_rid = run_id or self._find_running_run_id(project_id)

        # Bump generation per affected target so in-flight candidates for the same target become stale!
        with self._cond:
            for tid in affected:
                self._target_gens[(project_id, tid)] = self._target_gens.get((project_id, tid), 0) + 1
            if active_rid:
                self._intervention_gens[active_rid] = self._intervention_gens.get(active_rid, 0) + 1

        if active_rid:
            with self.db.write_tx() as conn:
                conn.execute(
                    "UPDATE runs SET intervention_gen = intervention_gen + 1, updated_at = ? WHERE id = ?",
                    (now, active_rid),
                )
                # Supersede queued tasks touching the exact same target
                for tid in affected:
                    conn.execute(
                        "UPDATE tasks SET status = 'superseded', finished_at = ? WHERE run_id = ? AND target_id = ? AND status = 'queued'",
                        (now, active_rid, tid),
                    )

        self.scene.emit_event(
            project_id,
            "command.received",
            {
                "commandText": command_text,
                "selectedId": selected_id,
                "affectedTargets": affected,
                "requestId": request_id,
                "preemptedRunId": active_rid,
            },
            run_id=active_rid,
        )

        # Execute the intervention atomically right away (respecting idempotency, locks, and validation)
        res = self.scene.apply_operations(
            project_id,
            ops,
            run_id=active_rid,
            command_id=request_id,
            source=source,
            reason=command_text,
            request_id=request_id,
            selected_id=selected_id,
        )
        return res

    def bump_target_generation(self, project_id: str, target_id: str) -> int:
        with self._cond:
            g = self._target_gens.get((project_id, target_id), 0) + 1
            self._target_gens[(project_id, target_id)] = g
            return g

    def get_target_generation(self, project_id: str, target_id: str) -> int:
        with self._cond:
            return self._target_gens.get((project_id, target_id), 0)

    def wait_until_idle(self, run_id: str, timeout: float = 30.0) -> dict[str, Any]:
        """Helper for deterministic tests: wait until a run finishes, pauses, cancels, or hits a gate."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.db.read_tx() as conn:
                r = conn.execute("SELECT status, paused FROM runs WHERE id = ?", (run_id,)).fetchone()
                if not r:
                    return {"status": "missing"}
                status = r["status"]
                paused = bool(r["paused"])
                if status in ("completed", "failed", "cancelled", "interrupted") or paused:
                    return {"status": status, "paused": paused}
                next_t = conn.execute(
                    "SELECT target_id FROM tasks WHERE run_id = ? AND status = 'queued' ORDER BY seq_in_run ASC LIMIT 1",
                    (run_id,),
                ).fetchone()
                running_t = conn.execute(
                    "SELECT id FROM tasks WHERE run_id = ? AND status = 'running' LIMIT 1",
                    (run_id,),
                ).fetchone()
                with self._cond:
                    gates = self._gates.get(run_id, set())
                if not running_t and next_t and next_t["target_id"] in gates:
                    return {"status": "gated", "paused": False, "gatedTarget": next_t["target_id"]}
            time.sleep(0.05)
        return {"status": "timeout"}

    def _find_running_run_id(self, project_id: str) -> str | None:
        with self.db.read_tx() as conn:
            row = conn.execute(
                "SELECT id FROM runs WHERE project_id = ? AND status = 'running' ORDER BY created_at DESC LIMIT 1",
                (project_id,),
            ).fetchone()
            return row["id"] if row else None

    def _worker_loop(self) -> None:
        while True:
            task_row = None
            with self._cond:
                if self._stop:
                    return
                task_row = self._pick_next_task()
                if task_row is None:
                    self._cond.wait(timeout=0.15)
                    continue

            self._execute_task(task_row)

    def _pick_next_task(self) -> dict[str, Any] | None:
        with self.db.read_tx() as conn:
            runs = conn.execute(
                "SELECT id, project_id, paused, status FROM runs WHERE status = 'running' AND mode = 'replay' ORDER BY created_at ASC"
            ).fetchall()
            for r in runs:
                rid = r["id"]
                if r["paused"] or rid in self._paused_runs or rid in self._cancelled_runs:
                    continue
                t = conn.execute(
                    "SELECT * FROM tasks WHERE run_id = ? AND status = 'queued' ORDER BY seq_in_run ASC LIMIT 1",
                    (rid,),
                ).fetchone()
                if not t:
                    # All tasks done for this run; mark run completed
                    now = self.db.now()
                    with self.db.write_tx() as wconn:
                        failed = wconn.execute(
                            "SELECT COUNT(*) AS c FROM tasks WHERE run_id = ? AND status = 'failed'", (rid,)
                        ).fetchone()["c"]
                        final_st = "failed" if failed else "completed"
                        wconn.execute("UPDATE runs SET status = ?, updated_at = ? WHERE id = ?", (final_st, now, rid))
                    self.scene.emit_event(
                        r["project_id"],
                        "run.completed",
                        {"runId": rid, "status": final_st},
                        run_id=rid,
                    )
                    continue
                gates = self._gates.get(rid, set())
                if t["target_id"] and t["target_id"] in gates:
                    continue
                return dict(t)
        return None

    def _execute_task(self, task_row: dict[str, Any]) -> None:
        rid = task_row["run_id"]
        tid = task_row["id"]
        project_id = task_row["project_id"]
        target_id = task_row["target_id"]
        op = jload(task_row["op_json"])
        t0 = time.perf_counter()
        now = self.db.now()

        # Capture read versions and target generation before starting heavy work
        read_versions: dict[str, int] = {}
        with self.db.read_tx() as conn:
            if target_id:
                orow = conn.execute(
                    "SELECT version FROM objects WHERE project_id = ? AND id = ?", (project_id, target_id)
                ).fetchone()
                if orow:
                    read_versions[target_id] = int(orow["version"])

        start_gen = self.get_target_generation(project_id, target_id) if target_id else 0

        with self.db.write_tx() as conn:
            cur_t = conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()
            if not cur_t or cur_t["status"] != "queued":
                return
            conn.execute(
                "UPDATE tasks SET status = 'running', started_at = ?, read_versions_json = ?, intervention_gen = ? WHERE id = ?",
                (now, jdump(read_versions), start_gen, tid),
            )

        self.scene.emit_event(
            project_id,
            "task.started",
            {"taskId": tid, "title": task_row["title"], "targetId": target_id, "op": op},
            run_id=rid,
            task_id=tid,
        )
        is_blender = op.get("op") in ("build_building", "set_windows", "set_corridor")
        self.set_run_stage(
            project_id,
            rid,
            "building_blender" if is_blender else "committing",
            f"Blender 构建：{task_row['title']}" if is_blender else f"执行：{task_row['title']}",
            detail=target_id,
        )

        def _validate_commit() -> str | None:
            if self.is_run_cancelled(rid):
                return "任务所属运行已取消，候选结果作废"
            if self.is_run_paused(rid):
                return "运行已暂停，禁止提交候选结果"
            if target_id and self.get_target_generation(project_id, target_id) != start_gen:
                return f"对象 {target_id} 已被更新的用户指令接管，旧候选作废"
            return None

        try:
            res = self.scene.apply_operations(
                project_id,
                [op],
                run_id=rid,
                task_id=tid,
                source="task",
                reason=task_row["title"],
                expected_read_versions=read_versions,
                validate_before_commit=_validate_commit,
            )
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self.db.write_tx() as conn:
                conn.execute(
                    "UPDATE tasks SET status = 'committed', finished_at = ?, duration_ms = ?, artifact_json = ? WHERE id = ?",
                    (self.db.now(), dur_ms, jdump({"revision": res.get("revision"), "buildDurationsMs": res.get("buildDurationsMs")}), tid),
                )
            self.scene.emit_event(
                project_id,
                "task.committed",
                {"taskId": tid, "title": task_row["title"], "targetId": target_id, "revision": res.get("revision"), "durationMs": dur_ms},
                run_id=rid,
                task_id=tid,
                revision=res.get("revision"),
            )
        except SceneError as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if self.is_run_cancelled(rid):
                new_status = "cancelled"
            elif self.is_run_paused(rid) and exc.code == "STALE_CANDIDATE":
                # Paused before commit: keep queued so resume re-validates cleanly!
                new_status = "queued"
            elif exc.code == "STALE_CANDIDATE":
                new_status = "superseded"
            else:
                new_status = "failed"
            with self.db.write_tx() as conn:
                conn.execute(
                    "UPDATE tasks SET status = ?, finished_at = ?, duration_ms = ?, error_json = ? WHERE id = ?",
                    (new_status, self.db.now() if new_status != "queued" else None, dur_ms, jdump(exc.to_dict()), tid),
                )
            self.scene.emit_event(
                project_id,
                "task.failed" if new_status == "failed" else f"task.{new_status}",
                {"taskId": tid, "title": task_row["title"], "targetId": target_id, "error": exc.to_dict(), "durationMs": dur_ms},
                run_id=rid,
                task_id=tid,
            )

    @staticmethod
    def _op_title(op: dict[str, Any]) -> str:
        name = op.get("op", "")
        if name == "build_site_layer":
            return "构建地面" if op.get("layer") == "ground" else "构建道路"
        if name == "build_building":
            return f"构建建筑 {op.get('target')}"
        if name == "move":
            return f"平移 {op.get('target')} {op.get('delta')}"
        if name == "set_windows":
            return f"调整 {op.get('target')} {op.get('wall')} 窗数为 {op.get('perFloor')}"
        if name == "set_corridor":
            return f"设置 {op.get('target')} {op.get('wall')} 外廊为 {op.get('value')}"
        return name
