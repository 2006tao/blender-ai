from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from builders.runner import export_building_glb
from server.app import create_app
from server.config import DEEPSEEK_OFFICIAL_ENDPOINT, sanitize_subprocess_env
from server.scene import SceneError


def _configure_deepseek_mock_env(monkeypatch):
    monkeypatch.setenv("WORLDFORGE_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_API_KEY", "sk-mock-local-test-key-only")
    monkeypatch.setenv("WORLDFORGE_DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("WORLDFORGE_MAX_MODEL_CALLS_PER_RUN", "4")


def test_deepseek_three_turn_mock_transport_inspect_apply_confirm(tmp_path: Path, monkeypatch):
    """Full 3-turn DeepSeek Chat Completions protocol contract via httpx.MockTransport (NO real API call):
    Turn 1: model requests inspect(target='teach-a')
    Turn 2: receives role='tool' matching tool_call_id, requests apply(set_windows ta-s -> 11) -> real Blender GLB export
    Turn 3: receives role='tool' apply result, outputs final Chinese confirmation
    Verifies fixed official endpoint, thinking disabled, temperature=0, max_tokens=512, usage, asset hash change, lib-b & lock preserved!
    """
    _configure_deepseek_mock_env(monkeypatch)
    app = create_app(data_dir=tmp_path)
    rt = app.state.rt

    # Build demo campus & lock north open corridor first
    rt.scene.apply_operations("demo-school", [{"op": "build_site_layer", "layer": "ground"}])
    rt.scene.apply_operations("demo-school", [{"op": "build_site_layer", "layer": "roads"}])
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "lib-b"}])
    rt.scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)

    snap0 = rt.scene.get_state_snapshot("demo-school")
    teach_a_asset_before = next(o for o in snap0["objects"] if o["id"] == "teach-a")["assetKey"]
    lib_b_asset_before = next(o for o in snap0["objects"] if o["id"] == "lib-b")["assetKey"]

    recorded_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == DEEPSEEK_OFFICIAL_ENDPOINT
        assert request.headers.get("Authorization") == "Bearer sk-mock-local-test-key-only"
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(body)

        # Verify protocol invariants on EVERY request
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        assert body["temperature"] == 0
        assert body["max_tokens"] == 512
        assert len(body["tools"]) == 5
        assert {t["function"]["name"] for t in body["tools"]} == {"plan", "inspect", "apply", "view", "diagnose"}
        # Synthetic text only: NO image blocks anywhere in messages
        for msg in body["messages"]:
            assert not isinstance(msg.get("content"), list), "DeepSeek must never receive image content blocks"

        turn_num = len(recorded_requests)
        if turn_num == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_mock_1",
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_ds_inspect_1",
                                        "type": "function",
                                        "function": {
                                            "name": "inspect",
                                            "arguments": json.dumps({"target": "teach-a"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 620, "completion_tokens": 24, "prompt_cache_hit_tokens": 0, "total_tokens": 644},
                },
            )
        if turn_num == 2:
            # Verify assistant tool_calls + matching role='tool' tool_call_id were preserved!
            msgs = body["messages"]
            assert msgs[-2]["role"] == "assistant"
            assert msgs[-2]["tool_calls"][0]["id"] == "call_ds_inspect_1"
            assert msgs[-1]["role"] == "tool"
            assert msgs[-1]["tool_call_id"] == "call_ds_inspect_1"
            inspected = json.loads(msgs[-1]["content"])
            assert inspected["ok"] is True
            assert inspected["object"]["state"]["windows"]["ta-s"] == 10

            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_mock_2",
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
                                                    "ops": [{"op": "set_windows", "target": "teach-a", "wall": "ta-s", "perFloor": 11}],
                                                    "reason": "按用户指令将教学楼 A 南侧每层窗户改为 11 扇",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 890, "completion_tokens": 42, "prompt_cache_hit_tokens": 512, "total_tokens": 932},
                },
            )
        if turn_num == 3:
            msgs = body["messages"]
            assert msgs[-2]["role"] == "assistant"
            assert msgs[-2]["tool_calls"][0]["id"] == "call_ds_apply_2"
            assert msgs[-1]["role"] == "tool"
            assert msgs[-1]["tool_call_id"] == "call_ds_apply_2"
            applied = json.loads(msgs[-1]["content"])
            assert applied["ok"] is True
            rev = applied["revision"]

            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_mock_3",
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": f"已检查并将教学楼 A 南侧每层窗户由 10 扇改为 11 扇（已提交 v{rev}），北侧开放外廊锁定与图书馆均保持不变。",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 980, "completion_tokens": 48, "prompt_cache_hit_tokens": 768, "total_tokens": 1028},
                },
            )
        raise AssertionError(f"Unexpected turn {turn_num}")

    rt.agent.set_deepseek_transport(httpx.MockTransport(handler))

    with TestClient(app) as client:
        resp = client.post(
            "/commands",
            json={
                "projectId": "demo-school",
                "text": "先检查这栋楼现在的窗户配置，再把南侧每层改成十一扇，其他保持不变，完成后告诉我结果。",
                "selectedId": "teach-a",
                "mode": "real",
                "requestId": "req-ds-3turn-1",
            },
        ).json()
        assert resp["ok"] is True and resp["accepted"] is True
        assert resp["provider"] == "deepseek" and resp["model"] == "deepseek-flash"
        assert resp["visionSupported"] is False

        final = rt.agent.wait_for_real_run(resp["runId"], timeout=15.0)
        assert final and final["ok"] is True and final["status"] == "completed"
        assert len(recorded_requests) == 3
        assert len(final["toolTrace"]) == 2
        assert [t["tool"] for t in final["toolTrace"]] == ["inspect", "apply"]

        snap_after = client.get("/state").json()
        ta = next(o for o in snap_after["objects"] if o["id"] == "teach-a")
        lb = next(o for o in snap_after["objects"] if o["id"] == "lib-b")
        assert ta["state"]["windows"]["ta-s"] == 11
        assert ta["assetKey"] != teach_a_asset_before  # Real Blender GLB updated!
        assert lb["assetKey"] == lib_b_asset_before  # Library untouched!
        assert any(f["objectId"] == "teach-a" and f["field"] == "corridors.ta-n" and f["locked"] for f in snap_after["facts"])

        usage = client.get(f"/usage?projectId=demo-school&runId={resp['runId']}").json()
        assert usage["summary"]["requestCount"] == 3
        assert usage["summary"]["realTotalTokens"] == 644 + 932 + 1028
        assert usage["summary"]["realCachedTokens"] == 512 + 768


@pytest.mark.parametrize(
    "case_name,expected_code",
    [
        ("http_401", "MODEL_AUTH_FAILED"),
        ("http_429", "MODEL_RATE_LIMITED"),
        ("timeout", "MODEL_TIMEOUT"),
        ("truncated", "RESPONSE_TRUNCATED"),
        ("empty", "EMPTY_MODEL_RESPONSE"),
        ("bad_args_json", "INVALID_TOOL_ARGUMENTS"),
        ("missing_call_id", "INVALID_TOOL_CALL"),
        ("budget_exhausted", "CALL_BUDGET_EXHAUSTED"),
        ("no_progress_repeat_inspect", "MODEL_NO_PROGRESS_PAUSED"),
    ],
)
def test_deepseek_failure_modes_never_report_false_success(tmp_path: Path, monkeypatch, case_name: str, expected_code: str):
    """Every protocol/HTTP/budget/empty/truncated/no-progress failure MUST fail cleanly (no retries, no false completed)."""
    _configure_deepseek_mock_env(monkeypatch)
    app = create_app(data_dir=tmp_path)
    rt = app.state.rt
    rt.scene.apply_operations("demo-school", [{"op": "build_building", "target": "teach-a"}])
    rev_before = rt.scene.get_state_snapshot("demo-school")["headRevision"]

    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if case_name == "http_401":
            return httpx.Response(401, json={"error": {"message": "invalid sk-secret123456789"}})
        if case_name == "http_429":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        if case_name == "timeout":
            raise httpx.ReadTimeout("simulated timeout")
        if case_name == "truncated":
            return httpx.Response(
                200,
                json={"model": "deepseek-flash", "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "截断"}}]},
            )
        if case_name == "empty":
            return httpx.Response(
                200,
                json={"model": "deepseek-flash", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "   "}}]},
            )
        if case_name == "bad_args_json":
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "inspect", "arguments": "{bad-json"}}],
                            },
                        }
                    ],
                },
            )
        if case_name == "missing_call_id":
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{"id": "", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}],
                            },
                        }
                    ],
                },
            )
        if case_name == "budget_exhausted":
            # Distinct inspect targets / steps on every turn until 4-call hard cap hits without final answer
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": f"c_{hits['n']}",
                                        "type": "function",
                                        "function": {"name": "plan", "arguments": json.dumps({"steps": [f"step-{hits['n']}"]})},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        if case_name == "no_progress_repeat_inspect":
            # Exact same read-only inspect repeated -> MUST trigger no-progress stop, not burn all calls!
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {"id": f"c_{hits['n']}", "type": "function", "function": {"name": "inspect", "arguments": '{"target":"teach-a"}'}}
                                ],
                            },
                        }
                    ],
                },
            )
        raise AssertionError(case_name)

    rt.agent.set_deepseek_transport(httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/commands",
            json={"projectId": "demo-school", "text": f"test {case_name}", "selectedId": "teach-a", "mode": "real", "requestId": f"req-{case_name}"},
        ).json()
        assert r["ok"] is True
        final = rt.agent.wait_for_real_run(r["runId"], timeout=10.0)
        assert final is not None
        assert final["ok"] is False
        assert final["status"] == "failed"
        assert final["code"] == expected_code
        assert rt.scene.get_state_snapshot("demo-school")["headRevision"] == rev_before
        if case_name in ("http_401", "http_429", "timeout"):
            assert hits["n"] == 1, "Must NEVER auto-retry failed external requests!"
        if case_name == "budget_exhausted":
            assert hits["n"] == 4, "Hard call cap must stop at exactly 4 requests!"
        if case_name == "no_progress_repeat_inspect":
            assert hits["n"] <= 3, "Repeated identical inspect must stop via no-progress guard!"


def test_wp3_field_validation_lock_delete_cache_integrity_and_security(tmp_path: Path, monkeypatch):
    """Covers WP2/WP3 safety checks:
    - Confirming nonexistent corridor on lib-b is rejected (FIELD_NOT_FOUND)
    - Deleting a locked fact without unlocking first is rejected (FIELD_LOCKED)
    - Non-synthetic project is rejected before calling external DeepSeek provider
    - Interrupted real-model run cannot be falsely resumed; dismiss/cancel works cleanly
    - Corrupted cached GLB triggers verification failure & clean Blender rebuild
    - Blender subprocess env strips API keys
    """
    _configure_deepseek_mock_env(monkeypatch)
    app = create_app(data_dir=tmp_path)
    rt = app.state.rt

    # 1. lib-b has NO corridors -> confirming corridors.lb-n MUST fail with FIELD_NOT_FOUND!
    with pytest.raises(SceneError) as e_corr:
        rt.scene.confirm_field("demo-school", "lib-b", "corridors.lb-n", "open", locked=True)
    assert e_corr.value.code == "FIELD_NOT_FOUND"

    # 2. Valid lock on teach-a corridors.ta-n -> cannot delete while locked; unlock then delete succeeds!
    locked_fact = rt.scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=True)
    with pytest.raises(SceneError) as e_del:
        rt.scene.delete_fact("demo-school", locked_fact["id"])
    assert e_del.value.code == "FIELD_LOCKED"
    rt.scene.confirm_field("demo-school", "teach-a", "corridors.ta-n", "open", locked=False)
    assert rt.scene.delete_fact("demo-school", locked_fact["id"]) is True

    # 3. Private / non-synthetic project refused before any DeepSeek request
    rt.scene.init_project_from_site(
        {
            "id": "private-site",
            "name": "私有校园",
            "provenance": "private-campus",
            "ground": {"size": [80, 80], "position": [0, 0, 0]},
            "roads": [],
            "buildings": [],
        },
        reset=True,
    )
    with TestClient(app) as client:
        r_priv = client.post(
            "/commands",
            json={"projectId": "private-site", "text": "检查场景", "mode": "real", "requestId": "req-priv-block"},
        ).json()
        assert r_priv["ok"] is False
        assert r_priv["code"] == "NON_SYNTHETIC_PROJECT_BLOCKED"

    # 4. Interrupted real-model run cannot falsely resume (no live worker thread)
    rt.runs.register_external_run("demo-school", run_id="real_interrupted_1", mode="real", command_text="interrupted", status="interrupted")
    with pytest.raises(SceneError) as e_res:
        rt.runs.control_run("demo-school", "real_interrupted_1", "resume")
    assert e_res.value.code == "INTERRUPTED_RUN_CANNOT_RESUME"
    dismissed = rt.runs.control_run("demo-school", "real_interrupted_1", "dismiss")
    assert dismissed["status"] == "cancelled"

    # 5. Corrupted cached GLB is detected on cache hit and rebuilt cleanly
    teach_a = next(o for o in rt.scene.get_state_snapshot("demo-school")["objects"] if o["id"] == "teach-a")["state"]
    res1 = export_building_glb(teach_a, data_dir=tmp_path, force_rebuild=True)
    assert res1.ok and res1.rel_path
    (tmp_path / res1.rel_path).write_bytes(b"CORRUPTED_NOT_GLTF")
    res2 = export_building_glb(teach_a, data_dir=tmp_path, force_rebuild=False)
    assert res2.ok and res2.cached is False and res2.sha256 == res1.sha256

    # 6. Blender subprocess env strips API keys
    sanitized = sanitize_subprocess_env({"PATH": "/usr/bin", "WORLDFORGE_DEEPSEEK_API_KEY": "sk-secret", "WORLDFORGE_GEMINI_API_KEY": "AIzaSecret"})
    assert "PATH" in sanitized
    assert "WORLDFORGE_DEEPSEEK_API_KEY" not in sanitized
    assert "WORLDFORGE_GEMINI_API_KEY" not in sanitized
