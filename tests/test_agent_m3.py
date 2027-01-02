from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from server.agent import NARROW_TOOLS_DECLARATIONS, to_openai_tools
from server.app import create_app
from server.config import DEEPSEEK_OFFICIAL_ENDPOINT


def _make_png_data_url(w: int, h: int, color: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _install_fake_genai(monkeypatch, interactions_factory):
    class FakeClient:
        def __init__(self, api_key: str):
            self.api_key = api_key
            self.interactions = interactions_factory()

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeClient
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setenv("WORLDFORGE_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("WORLDFORGE_GEMINI_API_KEY", "test-only-local-stub-key")
    monkeypatch.setenv("WORLDFORGE_GEMINI_MODEL", "gemini-local-stub")
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)


def test_m3_http_async_runmanager_idempotency_cancel_pause_and_intervention(tmp_path: Path, monkeypatch):
    """Real HTTP path regression for Finding #1:
    - Fast ack while provider blocks in background
    - Run registered in RunManager / runs table
    - Duplicate requestId does NOT invoke provider twice
    - User intervention accepted immediately while model waits; late model tool rejected as stale
    - Cancel / Pause while model waits prevents late tool result from mutating scene
    """
    assert [t["name"] for t in NARROW_TOOLS_DECLARATIONS] == ["plan", "inspect", "apply", "view", "diagnose"]

    app = create_app(data_dir=tmp_path)
    rt = app.state.rt
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])

    with TestClient(app) as client:
        # 1. Fast ack + unseen move ('向西挪 1.7 米') + duplicate requestId idempotency + usage accounting
        call_count = {"n": 0}
        started_ev = threading.Event()
        release_ev = threading.Event()

        class BlockingUnseenInteractions:
            def create(self, **kwargs):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    started_ev.set()
                    release_ev.wait(timeout=5.0)
                    return SimpleNamespace(
                        id="inter_1",
                        steps=[
                            SimpleNamespace(
                                type="function_call",
                                id="fc_1",
                                name="apply",
                                arguments={"ops": [{"op": "move", "target": "teach-a", "delta": [-1.7, 0, 0]}], "reason": "向西挪 1.7 米"},
                            )
                        ],
                        output_text=None,
                        usage=SimpleNamespace(
                            total_input_tokens=420,
                            total_output_tokens=65,
                            total_cached_tokens=100,
                            total_thought_tokens=20,
                            total_tokens=485,
                            input_tokens_by_modality=[],
                        ),
                    )
                return SimpleNamespace(
                    id="inter_2",
                    steps=[],
                    output_text="已将教学楼 A 向西移动 1.7 米。",
                    usage=SimpleNamespace(
                        total_input_tokens=510,
                        total_output_tokens=30,
                        total_cached_tokens=300,
                        total_thought_tokens=0,
                        total_tokens=540,
                        input_tokens_by_modality=[],
                    ),
                )

        _install_fake_genai(monkeypatch, lambda: BlockingUnseenInteractions())

        t0 = time.perf_counter()
        r1 = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "把刚才那栋教学楼向西挪 1.7 米", "mode": "real", "selectedId": "teach-a", "requestId": "req-real-idem-1"},
        ).json()
        ack_ms = (time.perf_counter() - t0) * 1000.0
        assert r1["ok"] is True and r1["accepted"] is True and r1["status"] == "running"
        assert ack_ms < 250.0, f"Real model POST /commands must return fast, got {ack_ms:.1f}ms"
        assert started_ev.wait(timeout=3.0)

        # Verify run is tracked in GET /state activeRun
        st_mid = client.get("/state").json()
        assert st_mid["activeRun"]["id"] == r1["runId"]
        assert st_mid["activeRun"]["mode"] == "real"
        assert st_mid["activeRun"]["status"] == "running"

        # Duplicate requestId MUST NOT start a second run or duplicate provider call
        r1_dup = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "把刚才那栋教学楼向西挪 1.7 米", "mode": "real", "selectedId": "teach-a", "requestId": "req-real-idem-1"},
        ).json()
        assert r1_dup["idempotentReplay"] is True
        assert r1_dup["runId"] == r1["runId"]

        release_ev.set()
        final1 = rt.agent.wait_for_real_run(r1["runId"], timeout=5.0)
        assert final1 and final1["status"] == "completed"
        assert call_count["n"] == 2  # 1 tool turn + 1 final answer turn (NOT doubled by duplicate request!)
        ta = next(o for o in client.get("/state").json()["objects"] if o["id"] == "teach-a")
        assert ta["state"]["position"] == [-1.7, 12.0, 0.0]

        u = client.get(f"/usage?projectId=demo-school&runId={r1['runId']}").json()
        assert u["summary"]["realTotalTokens"] == 1025  # 485 + 540, cached/thought NOT double-counted

        # 2. User intervention while real model is blocked -> intervention succeeds, late model tool rejected!
        int_started = threading.Event()
        int_release = threading.Event()

        class BlockingStaleInteractions:
            def create(self, **kwargs):
                int_started.set()
                int_release.wait(timeout=5.0)
                return SimpleNamespace(
                    id="inter_stale",
                    steps=[SimpleNamespace(type="function_call", id="fc_stale", name="apply", arguments={"ops": [{"op": "move", "target": "teach-a", "delta": [9.0, 0, 0]}]})],
                    output_text=None,
                    usage=None,
                )

        _install_fake_genai(monkeypatch, lambda: BlockingStaleInteractions())
        r2 = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "挪动教学楼", "mode": "real", "selectedId": "teach-a", "requestId": "req-real-int-2"},
        ).json()
        assert int_started.wait(timeout=3.0)

        # User intervenes immediately while model is blocked!
        r_user = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "人工东移 1.7m 回到原点", "mode": "replay", "selectedId": "teach-a", "ops": [{"op": "move", "target": "teach-a", "delta": [1.7, 0, 0]}]},
        ).json()
        assert r_user["ok"] is True
        assert next(o for o in client.get("/state").json()["objects"] if o["id"] == "teach-a")["state"]["position"] == [0.0, 12.0, 0.0]

        # Now release slow model; its stale +9m move MUST be rejected!
        int_release.set()
        # Cancel run after first turn or let no-progress stop it cleanly
        time.sleep(0.15)
        client.post(f"/runs/{r2['runId']}/control", json={"projectId": "demo-school", "action": "cancel"})
        rt.agent.wait_for_real_run(r2["runId"], timeout=5.0)
        assert next(o for o in client.get("/state").json()["objects"] if o["id"] == "teach-a")["state"]["position"] == [0.0, 12.0, 0.0]

        # 3. Cancel while model is blocked -> late tool result MUST NOT mutate scene!
        can_started = threading.Event()
        can_release = threading.Event()

        class BlockingCancelInteractions:
            def create(self, **kwargs):
                can_started.set()
                can_release.wait(timeout=5.0)
                return SimpleNamespace(
                    id="inter_can",
                    steps=[SimpleNamespace(type="function_call", id="fc_can", name="apply", arguments={"ops": [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 16}]})],
                    output_text=None,
                    usage=None,
                )

        _install_fake_genai(monkeypatch, lambda: BlockingCancelInteractions())
        rev_before_can = client.get("/state").json()["headRevision"]
        r3 = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "改 16 扇窗", "mode": "real", "selectedId": "teach-a", "requestId": "req-real-can-3"},
        ).json()
        assert can_started.wait(timeout=3.0)
        ctrl = client.post(f"/runs/{r3['runId']}/control", json={"projectId": "demo-school", "action": "cancel"}).json()
        assert ctrl["status"] == "cancelled"
        can_release.set()
        fin3 = rt.agent.wait_for_real_run(r3["runId"], timeout=5.0)
        assert fin3["status"] == "cancelled"
        assert client.get("/state").json()["headRevision"] == rev_before_can

        # 4. Pause while model is blocked -> late tool MUST NOT commit until resumed!
        p_started = threading.Event()
        p_release = threading.Event()
        p_turns = {"n": 0}

        class BlockingPauseInteractions:
            def create(self, **kwargs):
                p_turns["n"] += 1
                if p_turns["n"] == 1:
                    p_started.set()
                    p_release.wait(timeout=5.0)
                    return SimpleNamespace(
                        id="inter_p1",
                        steps=[SimpleNamespace(type="function_call", id="fc_p1", name="apply", arguments={"ops": [{"op": "move", "target": "teach-a", "delta": [2.0, 0, 0]}]})],
                        output_text=None,
                        usage=None,
                    )
                return SimpleNamespace(id="inter_p2", steps=[], output_text="完成", usage=None)

        _install_fake_genai(monkeypatch, lambda: BlockingPauseInteractions())
        rev_before_p = client.get("/state").json()["headRevision"]
        r4 = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "东移 2 米", "mode": "real", "selectedId": "teach-a", "requestId": "req-real-pause-4"},
        ).json()
        assert p_started.wait(timeout=3.0)
        client.post(f"/runs/{r4['runId']}/control", json={"projectId": "demo-school", "action": "pause"})
        p_release.set()
        time.sleep(0.25)
        # Still paused: MUST NOT have committed!
        assert client.get("/state").json()["headRevision"] == rev_before_p
        # Resume -> commits cleanly!
        client.post(f"/runs/{r4['runId']}/control", json={"projectId": "demo-school", "action": "resume"})
        fin4 = rt.agent.wait_for_real_run(r4["runId"], timeout=5.0)
        assert fin4["status"] == "completed"
        assert next(o for o in client.get("/state").json()["objects"] if o["id"] == "teach-a")["state"]["position"] == [2.0, 12.0, 0.0]


def test_m3_multimodal_image_attachment_auth_dedup_and_private_block(tmp_path: Path, monkeypatch):
    """Real HTTP path regression for Finding #2:
    - Real PNG dimensions read from uploaded observation files (NOT hardcoded)
    - Default allowExternalImageSend=False sends ZERO image blocks
    - Authorized synthetic project sends actual multimodal image content blocks with exact pixel counts
    - Duplicate identical view is deduplicated (0 pixels on second turn)
    - Non-synthetic / private project ALWAYS blocks external image attachment even if flag=True
    """
    app = create_app(data_dir=tmp_path)
    rt = app.state.rt
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])

    captured_inputs: list = []

    class CaptureInteractions:
        def create(self, **kwargs):
            captured_inputs.append(kwargs.get("input"))
            return SimpleNamespace(id="inter_v", steps=[], output_text="已查看", usage=None)

    _install_fake_genai(monkeypatch, lambda: CaptureInteractions())

    with TestClient(app) as client:
        rev = client.get("/state").json()["headRevision"]

        # Upload real PNGs with non-standard dimensions (320x200 crop + 160x90 minimap + 800x600 full)
        obs_resp = client.post(
            "/observations",
            json={
                "projectId": "demo-school",
                "clientId": "test-web",
                "drawnRevision": rev,
                "selectedId": "teach-a",
                "camera": {"position": [14, 28, 56], "target": [16, 6, -12]},
                "cropDataUrl": _make_png_data_url(320, 200, (180, 140, 110)),
                "minimapDataUrl": _make_png_data_url(160, 90, (110, 150, 190)),
                "fullDataUrl": _make_png_data_url(800, 600, (120, 160, 200)),
            },
        ).json()
        assert obs_resp["ok"] is True
        assert obs_resp["dimensions"]["crop"] == [320, 200]
        assert obs_resp["dimensions"]["minimap"] == [160, 90]
        assert obs_resp["dimensions"]["full"] == [800, 600]

        # 1. Default allowExternalImageSend=False -> ZERO external image bytes sent!
        r_noauth = client.post(
            "/commands",
            json={
                "projectId": "demo-school",
                "text": "看看南立面",
                "mode": "real",
                "strategy": "on_demand",
                "selectedId": "teach-a",
                "includeVisual": True,
                "allowExternalImageSend": False,
                "requestId": "req-vis-noauth",
            },
        ).json()
        rt.agent.wait_for_real_run(r_noauth["runId"], timeout=5.0)
        assert r_noauth["contextSummary"]["externalImageBytesAttached"] is False
        assert r_noauth["contextSummary"]["actualImagePixels"] == 0
        assert isinstance(captured_inputs[-1], str)  # Plain text only!

        # 2. Authorized synthetic project -> REAL multimodal image blocks attached with exact 320*200 + 160*90 = 78400 px!
        r_auth = client.post(
            "/commands",
            json={
                "projectId": "demo-school",
                "text": "复核教学楼南立面",
                "mode": "real",
                "strategy": "on_demand",
                "selectedId": "teach-a",
                "includeVisual": True,
                "allowExternalImageSend": True,
                "requestId": "req-vis-auth-1",
            },
        ).json()
        fin_auth = rt.agent.wait_for_real_run(r_auth["runId"], timeout=5.0)
        assert r_auth["contextSummary"]["externalImageBytesAttached"] is True
        assert r_auth["contextSummary"]["actualImagePixels"] == 320 * 200 + 160 * 90
        assert fin_auth["actualImagePixelsSent"] == 78400
        sent_blocks = captured_inputs[-1]
        assert isinstance(sent_blocks, list)
        img_blocks = [b for b in sent_blocks if b.get("type") == "image"]
        assert len(img_blocks) == 2
        assert img_blocks[0]["mime_type"] == "image/png"
        assert len(base64.b64decode(img_blocks[0]["data"])) > 50

        # 3. Duplicate same-revision/same-camera visual request -> deduplicated (0 pixels, plain text)!
        r_dup_vis = client.post(
            "/commands",
            json={
                "projectId": "demo-school",
                "text": "再看一次同版本南立面",
                "mode": "real",
                "strategy": "on_demand",
                "selectedId": "teach-a",
                "includeVisual": True,
                "allowExternalImageSend": True,
                "requestId": "req-vis-auth-2-dedup",
            },
        ).json()
        fin_dup = rt.agent.wait_for_real_run(r_dup_vis["runId"], timeout=5.0)
        assert r_dup_vis["contextSummary"]["externalImageBytesAttached"] is False
        assert fin_dup["actualImagePixelsSent"] == 0
        assert isinstance(captured_inputs[-1], str)

        # 4. Non-synthetic / private project (e.g. Xiangyang private) -> STRICTLY BLOCKED before external call!
        rt.scene.init_project_from_site(
            {
                "id": "private-campus",
                "name": "私有校园测试",
                "provenance": "private-xiangyang",
                "ground": {"size": [100, 100], "position": [0, 0, 0]},
                "roads": [],
                "buildings": [
                    {
                        "id": "b1",
                        "name": "私有楼",
                        "position": [0, 0, 0],
                        "size": [20, 10, 12],
                        "floors": 3,
                        "walls": [{"id": "b1-s", "side": "south"}],
                        "windows": {"b1-s": 5},
                        "corridors": {},
                        "entry": {"wall": "b1-s", "offsetFromMidpoint": 0},
                    }
                ],
            },
            reset=True,
        )
        client.post(
            "/observations",
            json={
                "projectId": "private-campus",
                "clientId": "test-web",
                "drawnRevision": 0,
                "selectedId": "b1",
                "cropDataUrl": _make_png_data_url(300, 200, (90, 90, 90)),
            },
        )
        calls_before_priv = len(captured_inputs)
        r_priv = client.post(
            "/commands",
            json={
                "projectId": "private-campus",
                "text": "检查私有楼图像",
                "mode": "real",
                "strategy": "on_demand",
                "selectedId": "b1",
                "includeVisual": True,
                "allowExternalImageSend": True,
                "requestId": "req-vis-private-block",
            },
        ).json()
        assert r_priv["ok"] is False
        assert r_priv["code"] == "NON_SYNTHETIC_PROJECT_BLOCKED"
        assert len(captured_inputs) == calls_before_priv  # Private project NEVER reaches external provider!

def test_gemini_optional_explicit_model_and_error_guards(tmp_path: Path, monkeypatch):
    # Explicit model required when provider=gemini (no unverified hardcoded default)
    monkeypatch.setenv('WORLDFORGE_LLM_PROVIDER', 'gemini')
    monkeypatch.setenv('WORLDFORGE_GEMINI_API_KEY', 'test-only-local-stub-key')
    monkeypatch.delenv('WORLDFORGE_GEMINI_MODEL', raising=False)
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        r = client.post('/commands', json={'projectId': 'demo-school', 'text': '检查教学楼', 'mode': 'real', 'requestId': 'req-gem-nomodel'}).json()
        assert r['ok'] is False
        assert r['code'] == 'MODEL_NOT_SELECTED'

        # Interaction status='failed' and client init exception must NEVER leave running zombie or false completed
        monkeypatch.setenv('WORLDFORGE_GEMINI_MODEL', 'gemini-local-stub')

        class FailedStatusInteractions:
            def create(self, **kwargs):
                return SimpleNamespace(id='inter_fail', status='failed', steps=[], output_text='', usage=None)

        _install_fake_genai(monkeypatch, lambda: FailedStatusInteractions())
        r2 = client.post('/commands', json={'projectId': 'demo-school', 'text': '检查', 'mode': 'real', 'requestId': 'req-gem-failstatus'}).json()
        fin2 = app.state.rt.agent.wait_for_real_run(r2['runId'], timeout=5.0)
        assert fin2 and fin2['ok'] is False and fin2['status'] == 'failed' and fin2['code'] == 'MODEL_STATUS_FAILED'

        def broken_factory():
            raise RuntimeError('init boom sk-secret123456789')

        _install_fake_genai(monkeypatch, broken_factory)
        r3 = client.post('/commands', json={'projectId': 'demo-school', 'text': '检查', 'mode': 'real', 'requestId': 'req-gem-initerr'}).json()
        fin3 = app.state.rt.agent.wait_for_real_run(r3['runId'], timeout=5.0)
        assert fin3 and fin3['ok'] is False and fin3['status'] == 'failed' and fin3['code'] == 'WORKER_EXCEPTION'
        assert 'sk-secret' not in str(fin3['lastError'])
