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

        # 4. Non-synthetic / private project (e.g. Xiangyang private) -> STRICTLY BLOCKED even if allowExternalImageSend=True!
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
        fin_priv = rt.agent.wait_for_real_run(r_priv["runId"], timeout=5.0)
        assert r_priv["contextSummary"]["externalImageBytesAttached"] is False
        assert fin_priv["actualImagePixelsSent"] == 0
        assert isinstance(captured_inputs[-1], str)  # Private image NEVER attached!


def test_deepseek_mock_transport_three_turn_inspect_apply_and_blender(tmp_path: Path, monkeypatch):
    """Offline httpx.MockTransport verification of DeepSeek official Chat Completions protocol:
    - Fixed official endpoint, disabled thinking, temperature=0, max_tokens=512, OpenAI-format 5 tools
    - 3 turns: inspect -> apply (real Blender GLB export) -> final confirmation
    - Preserves assistant tool_calls and appends exact matching role=tool + tool_call_id
    - Updates teach-a windows 10->11 and GLB asset hash while preserving lib-b & locked ta-n corridor
    - Strips images even if visual requested; rejects private/non-synthetic projects before HTTP call
    """
    monkeypatch.setenv("WORLDFORGE_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_API_KEY", "sk-local-mock-only-never-sent-online")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("WORLDFORGE_MAX_MODEL_CALLS_PER_RUN", "99")  # Must hard-cap at 4!

    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == DEEPSEEK_OFFICIAL_ENDPOINT
        assert request.headers.get("authorization") == "Bearer sk-local-mock-only-never-sent-online"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        turn = len(captured_requests)

        assert body["model"] == "deepseek-flash"
        assert body["temperature"] == 0
        assert body["max_tokens"] == 512
        assert body["thinking"] == {"type": "disabled"}
        assert [t["function"]["name"] for t in body["tools"]] == ["plan", "inspect", "apply", "view", "diagnose"]
        assert body["tools"] == to_openai_tools(NARROW_TOOLS_DECLARATIONS)

        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl_1",
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_ds_inspect_1",
                                        "type": "function",
                                        "function": {
                                            "name": "inspect",
                                            "arguments": json.dumps({"target": "teach-a", "includeNeighbors": False}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 520,
                        "completion_tokens": 28,
                        "total_tokens": 548,
                        "prompt_cache_hit_tokens": 128,
                    },
                },
            )

        if turn == 2:
            # Verify turn 1 assistant tool_calls & matching role=tool message were preserved!
            msgs = body["messages"]
            assert msgs[-2]["role"] == "assistant"
            assert msgs[-2]["tool_calls"][0]["id"] == "call_ds_inspect_1"
            assert msgs[-1]["role"] == "tool"
            assert msgs[-1]["tool_call_id"] == "call_ds_inspect_1"
            inspect_payload = json.loads(msgs[-1]["content"])
            assert inspect_payload["ok"] is True
            assert inspect_payload["object"]["state"]["windows"]["ta-s"] == 10

            return httpx.Response(
                200,
                json={
                    "id": "cmpl_2",
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_ds_apply_2",
                                        "type": "function",
                                        "function": {
                                            "name": "apply",
                                            "arguments": json.dumps(
                                                {
                                                    "ops": [
                                                        {
                                                            "op": "set_windows",
                                                            "target": "teach-a",
                                                            "wall": "ta-s",
                                                            "perFloor": 11,
                                                        }
                                                    ],
                                                    "reason": "将教学楼 A 南侧每层窗数由 10 改为 11",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 680,
                        "completion_tokens": 44,
                        "total_tokens": 724,
                        "prompt_cache_hit_tokens": 512,
                    },
                },
            )

        # Turn 3: verify apply tool result was appended with exact call_ds_apply_2 ID
        msgs = body["messages"]
        assert msgs[-2]["role"] == "assistant"
        assert msgs[-2]["tool_calls"][0]["id"] == "call_ds_apply_2"
        assert msgs[-1]["role"] == "tool"
        assert msgs[-1]["tool_call_id"] == "call_ds_apply_2"
        apply_payload = json.loads(msgs[-1]["content"])
        assert apply_payload["ok"] is True
        rev = apply_payload["revision"]

        return httpx.Response(
            200,
            json={
                "id": "cmpl_3",
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f"已检查教学楼 A 并将其南侧每层窗户从 10 扇更新为 11 扇（当前版本 v{rev}），图书馆与北侧外廊锁定保持不变。",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 740,
                    "completion_tokens": 38,
                    "total_tokens": 778,
                    "prompt_cache_hit_tokens": 640,
                },
            },
        )

    app = create_app(data_dir=tmp_path)
    rt = app.state.rt
    rt.agent.deepseek_transport = httpx.MockTransport(handler)

    # Build both synthetic buildings via real Blender & lock teach-a north corridor
    rt.scene.apply_operations(
        "demo-school",
        [
            {"op": "build_building", "target": "teach-a"},
            {"op": "build_building", "target": "lib-b"},
        ],
    )
    rt.scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)

    with TestClient(app) as client:
        st_before = client.get("/state").json()
        assert st_before["modelConfig"]["provider"] == "deepseek"
        assert st_before["modelConfig"]["maxCallsPerRun"] == 4
        assert st_before["modelConfig"]["visionSupported"] is False
        ta_before = next(o for o in st_before["objects"] if o["id"] == "teach-a")
        lib_before = next(o for o in st_before["objects"] if o["id"] == "lib-b")
        assert ta_before["state"]["windows"]["ta-s"] == 10

        # Upload a synthetic observation PNG to prove DeepSeek strips external image attachment
        client.post(
            "/observations",
            json={
                "projectId": "demo-school",
                "clientId": "test-ds",
                "drawnRevision": st_before["headRevision"],
                "selectedId": "teach-a",
                "cropDataUrl": _make_png_data_url(200, 120, (120, 130, 140)),
            },
        )

        resp = client.post(
            "/commands",
            json={
                "projectId": "demo-school",
                "text": "先检查这栋楼的窗户配置，再把南侧每层改成十一扇，其他保持不变，完成后告诉我结果。",
                "mode": "real",
                "selectedId": "teach-a",
                "includeVisual": True,
                "allowExternalImageSend": True,
                "requestId": "req-ds-3turn",
            },
        ).json()
        assert resp["ok"] is True and resp["provider"] == "deepseek" and resp["model"] == "deepseek-flash"
        assert resp["contextSummary"]["actualImagePixels"] == 0
        assert resp["contextSummary"]["externalImageBytesAttached"] is False

        fin = rt.agent.wait_for_real_run(resp["runId"], timeout=20.0)
        assert fin is not None
        assert fin["status"] == "completed", f"Unexpected final result: {fin}"
        assert fin["apiCallsMade"] == 3
        assert len(captured_requests) == 3
        assert fin["actualImagePixelsSent"] == 0
        assert [t["tool"] for t in fin["toolTrace"]] == ["inspect", "apply"]

        st_after = client.get("/state").json()
        ta_after = next(o for o in st_after["objects"] if o["id"] == "teach-a")
        lib_after = next(o for o in st_after["objects"] if o["id"] == "lib-b")
        assert ta_after["state"]["windows"]["ta-s"] == 11
        assert ta_after["assetKey"] != ta_before["assetKey"]  # Fresh real Blender GLB hash!
        assert lib_after["assetKey"] == lib_before["assetKey"]  # Library untouched!
        assert any(f["objectId"] == "teach-a" and f["field"] == "corridors.ta-n" and f["locked"] for f in st_after["facts"])
        assert f"v{st_after['headRevision']}" in fin["answer"]

        usage = client.get(f"/usage?projectId=demo-school&runId={resp['runId']}").json()
        assert usage["summary"]["requestCount"] == 3
        assert usage["summary"]["hasRealMetrics"] is True
        assert usage["summary"]["realTotalTokens"] == 548 + 724 + 778
        assert usage["summary"]["realCachedTokens"] == 128 + 512 + 640

        # Private / non-synthetic project MUST be blocked BEFORE any HTTP call!
        rt.scene.init_project_from_site(
            {
                "id": "private-xiangyang-test",
                "name": "私有校园测试",
                "provenance": "private-xiangyang",
                "ground": {"size": [80, 80], "position": [0, 0, 0]},
                "roads": [],
                "buildings": [
                    {
                        "id": "p1",
                        "name": "私有楼",
                        "position": [0, 0, 0],
                        "size": [20, 10, 12],
                        "floors": 3,
                        "walls": [{"id": "p1-s", "side": "south"}],
                        "windows": {"p1-s": 6},
                        "corridors": {},
                    }
                ],
            },
            reset=True,
        )
        priv_resp = client.post(
            "/commands",
            json={
                "projectId": "private-xiangyang-test",
                "text": "检查这栋楼",
                "mode": "real",
                "selectedId": "p1",
                "requestId": "req-ds-priv-block",
            },
        ).json()
        assert priv_resp["ok"] is False and priv_resp["code"] == "PRIVATE_PROJECT_BLOCKED"
        assert len(captured_requests) == 3  # Zero outbound requests for private project!


def test_deepseek_failure_modes_budget_locks_and_interrupted_run(tmp_path: Path, monkeypatch):
    """Verify strict error handling without false-success, zero retries, hard cap, lock integrity, and interrupted runs."""
    monkeypatch.setenv("WORLDFORGE_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_API_KEY", "sk-local-mock-only-errors")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("WORLDFORGE_MAX_MODEL_CALLS_PER_RUN", "4")

    app = create_app(data_dir=tmp_path)
    rt = app.state.rt
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}, {"op": "build_building", "target": "lib-b"}])

    with TestClient(app) as client:
        def _run_case(req_id: str, handler_fn):
            calls = {"n": 0}

            def wrapped(request: httpx.Request) -> httpx.Response:
                calls["n"] += 1
                return handler_fn(request, calls["n"])

            rt.agent.deepseek_transport = httpx.MockTransport(wrapped)
            r = client.post(
                "/commands",
                json={"projectId": "demo-school", "text": "测试异常处理", "mode": "real", "selectedId": "teach-a", "requestId": req_id},
            ).json()
            assert r["ok"] is True
            fin = rt.agent.wait_for_real_run(r["runId"], timeout=5.0)
            return fin, calls["n"]

        # 1. HTTP 401 Auth failure -> failed, 1 attempt (no retry)
        fin_401, n_401 = _run_case("err-401", lambda _req, _n: httpx.Response(401, json={"error": {"message": "invalid key"}}))
        assert fin_401["status"] == "failed" and fin_401["code"] == "MODEL_AUTH_FAILED" and n_401 == 1

        # 2. HTTP 429 Rate limit -> failed, 1 attempt (no auto retry!)
        fin_429, n_429 = _run_case("err-429", lambda _req, _n: httpx.Response(429, json={"error": {"message": "rate limit"}}))
        assert fin_429["status"] == "failed" and fin_429["code"] == "MODEL_RATE_LIMITED" and n_429 == 1

        # 3. Timeout -> failed, 1 attempt (no auto retry!)
        def _timeout(_req, _n):
            raise httpx.ReadTimeout("simulated timeout")

        fin_to, n_to = _run_case("err-timeout", _timeout)
        assert fin_to["status"] == "failed" and fin_to["code"] == "MODEL_TIMEOUT" and n_to == 1

        # 4. Truncated response (finish_reason=length) -> failed, NEVER completed!
        fin_trunc, _ = _run_case(
            "err-trunc",
            lambda _req, _n: httpx.Response(
                200,
                json={"model": "deepseek-flash", "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "截断了一半"}}]},
            ),
        )
        assert fin_trunc["status"] == "failed" and fin_trunc["code"] == "MODEL_TRUNCATED"

        # 5. Invalid JSON arguments in tool_call -> failed
        fin_badargs, _ = _run_case(
            "err-badargs",
            lambda _req, _n: httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "inspect", "arguments": "{bad json"}}],
                            },
                        }
                    ],
                },
            ),
        )
        assert fin_badargs["status"] == "failed" and fin_badargs["code"] == "INVALID_TOOL_ARGUMENTS"

        # 6. Missing tool_call_id -> failed
        fin_noid, _ = _run_case(
            "err-noid",
            lambda _req, _n: httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"id": "", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}],
                            },
                        }
                    ],
                },
            ),
        )
        assert fin_noid["status"] == "failed" and fin_noid["code"] == "INVALID_TOOL_CALL_ID"

        # 7. Empty content response -> failed
        fin_empty, _ = _run_case(
            "err-empty",
            lambda _req, _n: httpx.Response(
                200,
                json={"model": "deepseek-flash", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "   "}}]},
            ),
        )
        assert fin_empty["status"] == "failed" and fin_empty["code"] == "MODEL_EMPTY_RESPONSE"

        # 8. Repeated identical inspect queries must NOT reset no-progress counter -> stops before burning 4 calls!
        fin_loop, n_loop = _run_case(
            "err-repeat-inspect",
            lambda _req, n: httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": f"cid_{n}", "type": "function", "function": {"name": "inspect", "arguments": '{"target":"teach-a"}'}}
                                ],
                            },
                        }
                    ],
                },
            ),
        )
        assert fin_loop["status"] == "failed" and fin_loop["code"] == "MODEL_NO_PROGRESS_PAUSED" and n_loop == 3

        # 9. Budget exhaustion after a real committed move -> status='partial' (keeps committed edit, does NOT falsely report completed!)
        def _budget_exhaust(_req, n):
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"mv_{n}",
                                        "type": "function",
                                        "function": {
                                            "name": "apply",
                                            "arguments": json.dumps({"ops": [{"op": "move", "target": "teach-a", "delta": [0.5, 0, 0]}]}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )

        fin_budget, n_budget = _run_case("err-budget", _budget_exhaust)
        assert fin_budget["status"] == "partial" and fin_budget["code"] == "MODEL_CALL_BUDGET_EXCEEDED" and n_budget == 4

        # 10. Lock validation: lib-b has NO corridor -> confirm_field must reject with FIELD_NOT_FOUND; locked fact cannot be deleted until unlocked!
        r_bad_lock = client.post(
            "/objects/lib-b/confirm",
            json={"projectId": "demo-school", "field": "corridors.lb-n", "value": "open", "locked": True},
        )
        assert r_bad_lock.status_code == 404
        assert r_bad_lock.json()["error"]["code"] == "FIELD_NOT_FOUND"

        r_good_lock = client.post(
            "/objects/teach-a/confirm",
            json={"projectId": "demo-school", "field": "corridors.ta-n", "value": "open", "locked": True, "reason": "实测北侧开放外廊"},
        )
        assert r_good_lock.status_code == 200
        fact_id = r_good_lock.json()["fact"]["id"]

        r_del_locked = client.delete(f"/facts/{fact_id}?projectId=demo-school")
        assert r_del_locked.status_code == 409
        assert r_del_locked.json()["error"]["code"] == "FIELD_LOCKED"

        # Unlock then delete succeeds
        client.post(
            "/objects/teach-a/confirm",
            json={"projectId": "demo-school", "field": "corridors.ta-n", "value": "open", "locked": False},
        )
        r_del_unlocked = client.delete(f"/facts/{fact_id}?projectId=demo-school")
        assert r_del_unlocked.status_code == 200 and r_del_unlocked.json()["ok"] is True

        # 11. Interrupted real run MUST NOT falsely resume; dismiss cancels cleanly!
        rt.runs.register_external_run("demo-school", run_id="real_interrupted_1", mode="real", command_text="重启前任务", status="interrupted")
        r_res = client.post("/runs/real_interrupted_1/control", json={"projectId": "demo-school", "action": "resume"})
        assert r_res.status_code == 400
        assert r_res.json()["error"]["code"] == "INTERRUPTED_RUN_CANNOT_RESUME"

        r_dis = client.post("/runs/real_interrupted_1/control", json={"projectId": "demo-school", "action": "dismiss"})
        assert r_dis.status_code == 200 and r_dis.json()["status"] == "cancelled"

        # 12. Worker initialization exception must cleanly mark run failed (never dangling running!)
        monkeypatch.setenv("WORLDFORGE_LLM_PROVIDER", "gemini")
        monkeypatch.setenv("WORLDFORGE_GEMINI_API_KEY", "test-crash-init")
        monkeypatch.setenv("WORLDFORGE_GEMINI_MODEL", "gemini-local-stub")

        class CrashClient:
            def __init__(self, **_kw):
                raise RuntimeError("simulated sdk init boom")

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = CrashClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

        r_crash = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": "触发初始化异常", "mode": "real", "selectedId": "teach-a", "requestId": "err-init-crash"},
        ).json()
        assert r_crash["ok"] is True
        fin_crash = rt.agent.wait_for_real_run(r_crash["runId"], timeout=5.0)
        assert fin_crash["status"] == "failed" and fin_crash["code"] == "WORKER_EXCEPTION"
        assert client.get("/state").json()["activeRun"]["status"] == "failed"
