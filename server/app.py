from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import platform
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from PIL import Image

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.agent import AgentOrchestrator
from server.config import (
    WEB_DIST_DIR,
    detect_blender,
    get_data_dir,
    get_runtime_model_config,
    is_local_origin,
)
from server.context import ContextBuilder, generate_synthetic_reference_image
from server.db import Database
from server.run import RunManager
from server.scene import SceneEngine, SceneError
from server.xiangyang import XiangyangReadOnlyLoader


class CommandRequest(BaseModel):
    projectId: str = "demo-school"
    text: str = ""
    selectedId: str | None = None
    drawnRevision: int | None = None
    requestId: str | None = None
    mode: str = "replay"  # "replay" | "real"
    strategy: str = "on_demand"  # "on_demand" | "full"
    ops: list[dict[str, Any]] | None = None
    scenarioStep: str | None = None
    holdBeforeTargets: list[str] | None = None
    allowExternalImageSend: bool = False
    includeVisual: bool = False


class RunControlRequest(BaseModel):
    projectId: str = "demo-school"
    action: str  # pause | resume | cancel | release_gate | hold_gate
    targetId: str | None = None


class UndoRequest(BaseModel):
    projectId: str = "demo-school"
    force: bool = False


class ConfirmRequest(BaseModel):
    projectId: str = "demo-school"
    field: str
    value: Any
    locked: bool = True
    reason: str = "用户在检查面板确认"


class ObservationRequest(BaseModel):
    projectId: str = "demo-school"
    clientId: str = "browser-1"
    drawnRevision: int
    camera: dict[str, Any] | None = None
    selectedId: str | None = None
    screenshotDataUrl: str | None = None
    fullDataUrl: str | None = None
    cropDataUrl: str | None = None
    minimapDataUrl: str | None = None
    meta: dict[str, Any] | None = None


class RuntimeState:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or get_data_dir()
        self.db = Database(self.data_dir / "worldforge.db")
        self.scene = SceneEngine(self.db, data_dir=self.data_dir)
        self.runs = RunManager(self.db, self.scene)
        self.context = ContextBuilder(self.db, self.scene)
        self.agent = AgentOrchestrator(self.db, self.scene, self.runs, self.context)
        self.xiangyang = XiangyangReadOnlyLoader()
        self.scene.ensure_demo_project(reset=False)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self.scene.add_event_listener(self._broadcast_event)

    def _broadcast_event(self, ev: dict[str, Any]) -> None:
        for loop, q in list(self._subscribers):
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except Exception:
                pass

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=512)
        self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        self._subscribers.discard((loop, q))

    def shutdown(self) -> None:
        self.runs.stop()


def create_app(data_dir: Path | None = None) -> FastAPI:
    rt = RuntimeState(data_dir=data_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        rt.shutdown()

    app = FastAPI(title="blender-ai (WorldForge v0.1) Local Workbench", lifespan=lifespan)
    app.state.rt = rt

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8765", "http://localhost:8765"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def check_local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and not is_local_origin(origin):
            return JSONResponse(status_code=403, content={"code": "FORBIDDEN_ORIGIN", "message": "仅允许本机回环来源访问"})
        return await call_next(request)

    @app.exception_handler(SceneError)
    async def handle_scene_error(_request: Request, exc: SceneError):
        status = 409 if exc.code in ("FIELD_LOCKED", "UNDO_CONFLICT", "STALE_CANDIDATE", "AMBIGUOUS_TARGET", "ALREADY_UNDONE") else 400
        if exc.code.endswith("_NOT_FOUND"):
            status = 404
        return JSONResponse(status_code=status, content={"ok": False, "error": exc.to_dict()})

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "blender": detect_blender(),
            "model": get_runtime_model_config(),
            "xiangyang": rt.xiangyang.status(),
            "webBuilt": (WEB_DIST_DIR / "index.html").is_file(),
        }

    @app.get("/projects")
    def list_projects():
        return {"projects": rt.scene.list_projects(), "xiangyang": rt.xiangyang.status()}

    @app.post("/projects/reset")
    def reset_demo():
        snap = rt.scene.ensure_demo_project(reset=True)
        return {"ok": True, "state": snap}

    @app.post("/projects/blank")
    def create_blank():
        snap = rt.scene.create_blank_project()
        return {"ok": True, "state": snap}

    @app.get("/state")
    def get_state(projectId: str = Query(default="demo-school")):
        snap = rt.scene.get_state_snapshot(projectId)
        snap["modelConfig"] = get_runtime_model_config()
        snap["blenderAvailable"] = bool(detect_blender())
        snap["lastSentContext"] = rt.agent.get_last_sent_context(projectId)
        snap["usageSummary"] = rt.agent.get_usage(projectId)["summary"]
        active_run = snap.get("activeRun")
        snap["runStage"] = rt.runs.get_run_stage(active_run["id"]) if active_run else None
        snap["activeRunUsage"] = (
            rt.agent.get_usage(projectId, run_id=active_run["id"])["summary"] if active_run else None
        )
        snap["lastRealResult"] = rt.agent.get_real_run_result(active_run["id"]) if active_run else None
        return snap

    @app.post("/commands")
    def post_command(req: CommandRequest):
        t0 = time.perf_counter()
        result = rt.agent.handle_command(
            req.projectId,
            text=req.text,
            mode=req.mode,
            strategy=req.strategy,
            selected_id=req.selectedId,
            request_id=req.requestId,
            ops=req.ops,
            scenario_step=req.scenarioStep,
            hold_before_targets=req.holdBeforeTargets,
            allow_external_image_send=req.allowExternalImageSend,
            include_visual=req.includeVisual,
        )
        result["serverAckMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result

    @app.get("/events")
    async def stream_events(
        request: Request,
        projectId: str = Query(default="demo-school"),
        after: int = Query(default=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ):
        start_after = after
        if last_event_id and last_event_id.isdigit():
            start_after = max(start_after, int(last_event_id))

        loop = asyncio.get_running_loop()
        q = rt.subscribe(loop)

        async def event_gen():
            last_sent = start_after
            try:
                # 1. Catch up persisted events strictly in increasing seq order
                backlog = rt.scene.get_events_after(projectId, last_sent)
                for ev in backlog:
                    last_sent = max(last_sent, int(ev["seq"]))
                    yield f"id: {ev['seq']}\nevent: {ev['kind']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"

                # 2. Stream live events deduplicating by seq
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=12.0)
                    except asyncio.TimeoutError:
                        yield f": heartbeat {int(time.time())}\n\n"
                        continue
                    if ev.get("projectId") != projectId:
                        continue
                    seq = int(ev["seq"])
                    if seq <= last_sent:
                        continue
                    if seq > last_sent + 1:
                        # Fill any missed gap from DB
                        for gap_ev in rt.scene.get_events_after(projectId, last_sent):
                            gseq = int(gap_ev["seq"])
                            if gseq > last_sent:
                                last_sent = gseq
                                yield f"id: {gseq}\nevent: {gap_ev['kind']}\ndata: {json.dumps(gap_ev, ensure_ascii=False)}\n\n"
                        continue
                    last_sent = seq
                    yield f"id: {seq}\nevent: {ev['kind']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            finally:
                rt.unsubscribe(loop, q)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/runs/{run_id}/control")
    def control_run(run_id: str, req: RunControlRequest):
        if req.action == "release_gate":
            return rt.runs.release_gate(run_id, req.targetId)
        if req.action == "hold_gate":
            if not req.targetId:
                raise SceneError("MISSING_TARGET", "hold_gate 需要指定 targetId")
            return rt.runs.hold_gate(run_id, req.targetId)
        return rt.runs.control_run(req.projectId, run_id, req.action)

    @app.get("/revisions/{revision}")
    def get_revision(revision: int, projectId: str = Query(default="demo-school")):
        return rt.scene.get_revision(projectId, revision)

    @app.post("/changes/{change_id}/undo")
    def undo_change(change_id: str, req: UndoRequest):
        return rt.scene.undo_change(req.projectId, change_id, force=req.force)

    @app.post("/objects/{object_id}/confirm")
    def confirm_object_field(object_id: str, req: ConfirmRequest):
        fact = rt.scene.confirm_field(
            req.projectId,
            object_id,
            req.field,
            req.value,
            locked=req.locked,
            reason=req.reason,
        )
        return {"ok": True, "fact": fact}

    @app.delete("/facts/{fact_id}")
    def delete_fact(fact_id: str, projectId: str = Query(default="demo-school")):
        deleted = rt.scene.delete_fact(projectId, fact_id)
        return {"ok": deleted, "factId": fact_id}

    @app.get("/assets/{asset_key}")
    def get_asset(asset_key: str):
        path, kind = rt.scene.get_asset_path(asset_key)
        media = "model/gltf-binary" if kind == "glb" else ("image/png" if path.suffix.lower() == ".png" else "application/octet-stream")
        return FileResponse(path, media_type=media, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.post("/observations")
    def post_observation(req: ObservationRequest):
        snap = rt.scene.get_state_snapshot(req.projectId)
        proj_provenance = snap["project"]["provenance"]
        obs_meta: dict[str, Any] = dict(req.meta or {})
        dims_meta: dict[str, list[int]] = {}

        def _save_png(data_url: str | None, role: str) -> str | None:
            if not data_url or not data_url.startswith("data:image/png;base64,"):
                return None
            b64 = data_url.split(",", 1)[1]
            raw = base64.b64decode(b64)
            with Image.open(io.BytesIO(raw)) as im:
                w, h = int(im.width), int(im.height)
            sha = hashlib.sha256(raw).hexdigest()
            key = f"obs_{role}_v{req.drawnRevision}_{sha[:12]}.png"
            rel_path = f"observations/{key}"
            out_p = rt.data_dir / rel_path
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(raw)
            rt.scene.register_asset(
                req.projectId,
                key,
                "image",
                rel_path,
                len(raw),
                sha,
                {
                    "role": role,
                    "width": w,
                    "height": h,
                    "pixels": w * h,
                    "drawnRevision": req.drawnRevision,
                    "selectedId": req.selectedId,
                    "camera": req.camera,
                    "provenance": proj_provenance,
                },
            )
            dims_meta[role] = [w, h]
            return key

        screenshot_key = _save_png(req.screenshotDataUrl, "screenshot")
        full_key = _save_png(req.fullDataUrl, "full")
        crop_key = _save_png(req.cropDataUrl, "crop")
        mini_key = _save_png(req.minimapDataUrl, "minimap")
        if full_key:
            obs_meta["fullAssetKey"] = full_key
        if crop_key:
            obs_meta["cropAssetKey"] = crop_key
        if mini_key:
            obs_meta["minimapAssetKey"] = mini_key
        if dims_meta:
            obs_meta["dimensions"] = dims_meta

        primary_key = screenshot_key or crop_key or full_key
        obs = rt.scene.record_observation(
            req.projectId,
            req.clientId,
            req.drawnRevision,
            camera=req.camera,
            selected_id=req.selectedId,
            screenshot_key=primary_key,
            meta=obs_meta,
        )
        return {"ok": True, "observation": obs, "dimensions": dims_meta}

    @app.get("/usage")
    def get_usage(projectId: str = Query(default="demo-school"), runId: str | None = Query(default=None)):
        return rt.agent.get_usage(projectId, run_id=runId)

    @app.get("/context/preview")
    def preview_context(
        projectId: str = Query(default="demo-school"),
        strategy: str = Query(default="on_demand"),
        selectedId: str | None = Query(default=None),
        goal: str = Query(default="预览当前发送上下文"),
        includeVisual: bool = Query(default=False),
        allowExternalImageSend: bool = Query(default=False),
    ):
        ctx = rt.context.build_context(
            projectId,
            user_goal=goal,
            strategy=strategy,
            selected_id=selectedId,
            include_visual=includeVisual,
            allow_external_image_send=allowExternalImageSend,
        )
        out = {k: v for k, v in ctx.items() if k != "attachedImages"}
        out["attachedImageCount"] = len(ctx.get("attachedImages") or [])
        return out

    @app.post("/reference/{target_id}")
    def create_reference_image(target_id: str, projectId: str = Query(default="demo-school")):
        ref = generate_synthetic_reference_image(projectId, target_id, data_dir=rt.data_dir)
        rt.scene.register_asset(
            projectId,
            ref["key"],
            "image",
            ref["relPath"],
            ref["byteSize"],
            ref["sha256"],
            {"registered": False, "provenance": ref["provenance"]},
        )
        return {"ok": True, "reference": ref, "url": f"/assets/{ref['key']}"}

    # Read-only Xiangyang No. 4 endpoints
    @app.get("/xiangyang/index")
    def xiangyang_index():
        return rt.xiangyang.load_index()

    @app.get("/xiangyang/buildings/{source_id}")
    def xiangyang_inspect(source_id: str):
        info = rt.xiangyang.inspect_building(source_id)
        if not info:
            raise HTTPException(status_code=404, detail=f"未找到襄阳四中建筑 ID: {source_id}")
        return info

    @app.get("/xiangyang/campus_normal.glb")
    def xiangyang_glb():
        p = rt.xiangyang.get_glb_path()
        if not p:
            raise HTTPException(status_code=404, detail="未找到襄阳四中只读 campus_normal.glb")
        return FileResponse(p, media_type="model/gltf-binary")

    # Serve built Vite frontend at root
    if (WEB_DIST_DIR / "index.html").is_file():
        if (WEB_DIST_DIR / "static").is_dir():
            app.mount("/static", StaticFiles(directory=str(WEB_DIST_DIR / "static")), name="web-static")
        if (WEB_DIST_DIR / "draco").is_dir():
            app.mount("/draco", StaticFiles(directory=str(WEB_DIST_DIR / "draco")), name="draco")

        @app.get("/")
        def serve_index():
            return FileResponse(WEB_DIST_DIR / "index.html")

        @app.get("/{full_path:path}")
        def serve_static_fallback(full_path: str):
            candidate = (WEB_DIST_DIR / full_path).resolve()
            if str(candidate).startswith(str(WEB_DIST_DIR.resolve())) and candidate.is_file():
                return FileResponse(candidate)
            raise HTTPException(status_code=404, detail="Not found")

    return app


app = create_app()
