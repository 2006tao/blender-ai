from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from server.config import (
    DEEPSEEK_MAX_OUTPUT_TOKENS,
    DEEPSEEK_OFFICIAL_ENDPOINT,
    DEEPSEEK_TIMEOUT_SEC,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_TIMEOUT_SEC,
    get_llm_provider,
    get_max_model_calls_per_run,
    get_runtime_api_key,
    get_runtime_model_config,
    sanitize_error_text,
)
from server.context import ContextBuilder, generate_synthetic_reference_image
from server.db import Database, jdump, jload
from server.run import RunManager
from server.scene import SceneEngine, SceneError, load_acceptance_fixture

# 5 narrow high-level tools shared by DeepSeek Chat Completions, optional Gemini Interactions API, and replay driver
NARROW_TOOLS_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "plan",
        "description": "提出简短可交付的构建或修改步骤清单，或说明缺少哪些学校资料。不得自行把任务标记为已完成。",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按执行顺序排列的步骤标题",
                },
                "missingInfo": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "缺少的学校资料（若无则空数组）",
                },
                "offerDemoFallback": {
                    "type": "boolean",
                    "description": "无底图时是否提示用户可明确选择示意校园",
                },
            },
            "required": ["steps"],
        },
    },
    {
        "type": "function",
        "name": "inspect",
        "description": "按对象 ID 或当前选中对象查询事实、参数、近期修改与邻接对象。",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "对象 ID 或名称（留空则使用当前选中对象）"},
                "includeNeighbors": {"type": "boolean", "description": "是否包含邻近建筑摘要"},
            },
        },
    },
    {
        "type": "function",
        "name": "apply",
        "description": "提交一组类型明确的受控场景操作（可批量）。仅支持 build_site_layer/build_building/move/set_windows/set_corridor。",
        "parameters": {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ["build_site_layer", "build_building", "move", "set_windows", "set_corridor"],
                            },
                            "layer": {"type": "string", "enum": ["ground", "roads"]},
                            "target": {"type": "string"},
                            "delta": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "局部米制增量 [东, 北, 上]",
                            },
                            "wall": {"type": "string"},
                            "perFloor": {"type": "integer"},
                            "value": {"type": "string", "enum": ["open", "closed"]},
                        },
                        "required": ["op"],
                    },
                },
                "reason": {"type": "string"},
            },
            "required": ["ops"],
        },
    },
    {
        "type": "function",
        "name": "view",
        "description": "获取目标建筑的局部裁图、同机位前后对比或全图回退引用。",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "mode": {"type": "string", "enum": ["crop", "compare", "full"]},
                "includeReference": {"type": "boolean"},
            },
        },
    },
    {
        "type": "function",
        "name": "diagnose",
        "description": "针对失败步骤或错误码查询结构化测量值与按需日志片段。",
        "parameters": {
            "type": "object",
            "properties": {
                "logRef": {"type": "string"},
                "target": {"type": "string"},
            },
        },
    },
]

SYSTEM_INSTRUCTION = (
    "你是 WorldForge 本地三维创作工作台的受控规划与编辑助手。"
    "内部坐标系严格为局部米制 ENU [东, 北, 上]。"
    "你只能通过提供的 5 个工具（plan/inspect/apply/view/diagnose）读取场景或提交受控操作，绝不输出任意代码或文件路径。"
    "如果项目没有底图资料（objects 为空），不要捏造建筑，先调用 plan 说明缺哪些学校资料并询问用户是否提供布局或明确选择示例校园。"
    "用户锁定（locked=true）的字段绝对不可修改；若工具返回 FIELD_LOCKED，如实向用户报告并停止修改该字段。"
    "完成必要工具调用后，用简短中文回复实际完成的结果、版本号及已确认事实。"
)


def to_openai_tools(decls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["parameters"],
            },
        }
        for d in decls
    ]


@dataclass
class NormalizedToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class NormalizedTurn:
    ok: bool
    model_used: str | None = None
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    output_text: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    http_status: int | None = None


class ProviderAdapter:
    provider_name: str = ""

    def start_session(self, prompt_text: str, attached_images: list[dict[str, Any]]) -> tuple[int, int]:
        raise NotImplementedError

    def next_turn(self, tool_results: list[dict[str, Any]] | None) -> tuple[NormalizedTurn, int]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class DeepSeekAdapter(ProviderAdapter):
    """Minimal official DeepSeek Chat Completions adapter using httpx (fixed endpoint, non-thinking, no retries, synthetic text only)."""

    provider_name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = DEEPSEEK_TIMEOUT_SEC,
    ):
        self.api_key = api_key
        self.model = model
        self._client = httpx.Client(timeout=timeout_sec, transport=transport)
        self._tools = to_openai_tools(NARROW_TOOLS_DECLARATIONS)
        self._messages: list[dict[str, Any]] = []

    def close(self) -> None:
        self._client.close()

    def start_session(self, prompt_text: str, attached_images: list[dict[str, Any]]) -> tuple[int, int]:
        # DeepSeek path is strictly synthetic text only (zero external image bytes)
        self._messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt_text},
        ]
        return len(prompt_text.encode("utf-8")), 0

    def next_turn(self, tool_results: list[dict[str, Any]] | None) -> tuple[NormalizedTurn, int]:
        if tool_results:
            for tr in tool_results:
                self._messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr["call_id"],
                        "content": tr["result"],
                    }
                )
        payload = {
            "model": self.model,
            "messages": self._messages,
            "tools": self._tools,
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": DEEPSEEK_MAX_OUTPUT_TOKENS,
        }
        req_bytes = len(jdump(payload).encode("utf-8"))
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = self._client.post(DEEPSEEK_OFFICIAL_ENDPOINT, headers=headers, json=payload)
        except httpx.TimeoutException:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    error_code="MODEL_TIMEOUT",
                    error_message=f"DeepSeek 请求超时（>{DEEPSEEK_TIMEOUT_SEC:.0f}s），未自动重试，已保留现有场景。",
                ),
                req_bytes,
            )
        except Exception as exc:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    error_code="MODEL_NETWORK_ERROR",
                    error_message=f"DeepSeek 网络请求失败: {sanitize_error_text(str(exc))}",
                ),
                req_bytes,
            )

        if resp.status_code != 200:
            code_map = {
                401: ("MODEL_AUTH_FAILED", "DeepSeek 认证失败（HTTP 401），请检查隔离密钥配置。"),
                403: ("MODEL_FORBIDDEN", "DeepSeek 拒绝访问（HTTP 403）。"),
                429: ("MODEL_RATE_LIMITED", "DeepSeek 请求频率或配额受限（HTTP 429），已停止且不自动重试。"),
            }
            err_code, err_msg = code_map.get(
                resp.status_code,
                (f"MODEL_HTTP_{resp.status_code}", f"DeepSeek 返回 HTTP {resp.status_code}，已停止且不自动重试。"),
            )
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    http_status=resp.status_code,
                    error_code=err_code,
                    error_message=err_msg,
                ),
                req_bytes,
            )

        try:
            data = resp.json()
        except Exception:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    http_status=200,
                    error_code="INVALID_PROVIDER_RESPONSE",
                    error_message="DeepSeek 返回了无法解析的 JSON 响应。",
                ),
                req_bytes,
            )

        model_used = str(data.get("model") or self.model)
        usage = self._extract_usage(data.get("usage"))
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=model_used,
                    http_status=200,
                    usage=usage,
                    error_code="EMPTY_MODEL_RESPONSE",
                    error_message="DeepSeek 响应缺少 choices，未视为成功。",
                ),
                req_bytes,
            )

        choice = choices[0] or {}
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}

        if finish_reason == "length":
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=model_used,
                    http_status=200,
                    finish_reason=finish_reason,
                    usage=usage,
                    error_code="RESPONSE_TRUNCATED",
                    error_message="模型输出达到 512 Token 上限被截断（finish_reason=length），不得视为成功。",
                ),
                req_bytes,
            )

        raw_tool_calls = message.get("tool_calls") or []
        if raw_tool_calls:
            parsed_calls: list[NormalizedToolCall] = []
            for tc in raw_tool_calls:
                cid = str(tc.get("id") or "").strip()
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                if not cid or not fname:
                    return (
                        NormalizedTurn(
                            ok=False,
                            model_used=model_used,
                            http_status=200,
                            finish_reason=finish_reason,
                            usage=usage,
                            error_code="INVALID_TOOL_CALL",
                            error_message="模型返回的工具调用缺少 tool_call_id 或函数名。",
                        ),
                        req_bytes,
                    )
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return (
                            NormalizedTurn(
                                ok=False,
                                model_used=model_used,
                                http_status=200,
                                finish_reason=finish_reason,
                                usage=usage,
                                error_code="INVALID_TOOL_ARGUMENTS",
                                error_message=f"工具 {fname} 的 arguments 不是合法 JSON。",
                            ),
                            req_bytes,
                        )
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    return (
                        NormalizedTurn(
                            ok=False,
                            model_used=model_used,
                            http_status=200,
                            finish_reason=finish_reason,
                            usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS",
                            error_message=f"工具 {fname} 的 arguments 必须为 JSON 对象。",
                        ),
                        req_bytes,
                    )
                if not isinstance(parsed_args, dict):
                    return (
                        NormalizedTurn(
                            ok=False,
                            model_used=model_used,
                            http_status=200,
                            finish_reason=finish_reason,
                            usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS",
                            error_message=f"工具 {fname} 的 arguments 解析后不是对象。",
                        ),
                        req_bytes,
                    )
                parsed_calls.append(NormalizedToolCall(call_id=cid, name=fname, arguments=parsed_args))

            # Preserve full assistant message with tool_calls verbatim before tool results
            self._messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": raw_tool_calls,
                }
            )
            return (
                NormalizedTurn(
                    ok=True,
                    model_used=model_used,
                    http_status=200,
                    tool_calls=parsed_calls,
                    finish_reason=finish_reason,
                    usage=usage,
                ),
                req_bytes,
            )

        content_text = str(message.get("content") or "").strip()
        if not content_text:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=model_used,
                    http_status=200,
                    finish_reason=finish_reason,
                    usage=usage,
                    error_code="EMPTY_MODEL_RESPONSE",
                    error_message="模型返回空内容且未调用工具，未视为成功。",
                ),
                req_bytes,
            )

        self._messages.append({"role": "assistant", "content": content_text})
        return (
            NormalizedTurn(
                ok=True,
                model_used=model_used,
                http_status=200,
                output_text=content_text,
                finish_reason=finish_reason,
                usage=usage,
            ),
            req_bytes,
        )

    @staticmethod
    def _extract_usage(u: Any) -> dict[str, Any] | None:
        if not isinstance(u, dict):
            return None
        cached = u.get("prompt_cache_hit_tokens")
        if cached is None and isinstance(u.get("prompt_tokens_details"), dict):
            cached = u["prompt_tokens_details"].get("cached_tokens")
        reasoning = None
        if isinstance(u.get("completion_tokens_details"), dict):
            reasoning = u["completion_tokens_details"].get("reasoning_tokens")
        return {
            "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
            "cached_tokens": cached,
            "reasoning_tokens": reasoning,
            "image_tokens": None,
            "total_tokens": u.get("total_tokens"),
            "raw": u,
        }


class GeminiAdapter(ProviderAdapter):
    """Optional Google GenAI SDK (Interactions API) adapter with strict status/ID checks and no implicit retries."""

    provider_name = "gemini"

    def __init__(self, *, api_key: str, model: str, genai_mod: Any):
        self.model = model
        try:
            self._client = genai_mod.Client(
                api_key=api_key,
                http_options={"timeout": int(GEMINI_TIMEOUT_SEC * 1000), "retry_options": {"attempts": 1}},
            )
        except TypeError:
            # Lightweight local stub client in unit tests may only accept api_key
            self._client = genai_mod.Client(api_key=api_key)
        self._prev_interaction_id: str | None = None
        self._initial_input: Any = None

    def start_session(self, prompt_text: str, attached_images: list[dict[str, Any]]) -> tuple[int, int]:
        actual_img_pixels = 0
        if attached_images:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for img in attached_images:
                raw_png = Path(img["filePath"]).read_bytes()
                blocks.append(
                    {
                        "type": "image",
                        "data": base64.b64encode(raw_png).decode("ascii"),
                        "mime_type": img["mimeType"],
                    }
                )
                actual_img_pixels += int(img["pixels"])
            self._initial_input = blocks
        else:
            self._initial_input = prompt_text
        return len(prompt_text.encode("utf-8")), actual_img_pixels

    def next_turn(self, tool_results: list[dict[str, Any]] | None) -> tuple[NormalizedTurn, int]:
        if tool_results:
            inp: Any = [
                {
                    "type": "function_result",
                    "call_id": tr["call_id"],
                    "name": tr["name"],
                    "result": tr["result"],
                    "is_error": bool(tr.get("is_error", False)),
                }
                for tr in tool_results
            ]
            req_bytes = len(jdump(inp).encode("utf-8"))
        else:
            inp = self._initial_input
            req_bytes = len(jdump(inp).encode("utf-8")) if isinstance(inp, list) else len(str(inp).encode("utf-8"))

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": inp,
            "tools": NARROW_TOOLS_DECLARATIONS,
            "system_instruction": SYSTEM_INSTRUCTION,
            "generation_config": {"max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS},
            "automatic_continuation": False,
        }
        if self._prev_interaction_id:
            kwargs["previous_interaction_id"] = self._prev_interaction_id

        try:
            interaction = self._client.interactions.create(**kwargs)
        except Exception as exc:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    error_code="MODEL_CALL_FAILED",
                    error_message=f"Gemini 调用失败: {sanitize_error_text(str(exc))}",
                ),
                req_bytes,
            )

        self._prev_interaction_id = getattr(interaction, "id", None)
        usage = self._extract_usage(getattr(interaction, "usage", None))
        status = getattr(interaction, "status", None)
        if status in ("failed", "cancelled", "incomplete"):
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    finish_reason=str(status),
                    usage=usage,
                    error_code=f"MODEL_STATUS_{str(status).upper()}",
                    error_message=f"Gemini Interaction 返回状态 {status}，未视为成功。",
                ),
                req_bytes,
            )

        steps = getattr(interaction, "steps", None) or getattr(interaction, "outputs", None) or []
        fn_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
        if fn_calls:
            parsed: list[NormalizedToolCall] = []
            for fc in fn_calls:
                cid = str(getattr(fc, "id", "") or "").strip()
                fname = str(getattr(fc, "name", "") or "").strip()
                fargs = getattr(fc, "arguments", None)
                if not cid or not fname or not isinstance(fargs, dict):
                    return (
                        NormalizedTurn(
                            ok=False,
                            model_used=self.model,
                            usage=usage,
                            error_code="INVALID_TOOL_CALL",
                            error_message="Gemini 工具调用缺少合法 call_id、工具名或对象参数。",
                        ),
                        req_bytes,
                    )
                parsed.append(NormalizedToolCall(call_id=cid, name=fname, arguments=fargs))
            return NormalizedTurn(ok=True, model_used=self.model, tool_calls=parsed, usage=usage), req_bytes

        text = str(getattr(interaction, "output_text", None) or "").strip()
        if not text:
            return (
                NormalizedTurn(
                    ok=False,
                    model_used=self.model,
                    usage=usage,
                    error_code="EMPTY_MODEL_RESPONSE",
                    error_message="Gemini 返回空内容且无工具调用，未视为成功。",
                ),
                req_bytes,
            )
        return NormalizedTurn(ok=True, model_used=self.model, output_text=text, finish_reason="completed", usage=usage), req_bytes

    @staticmethod
    def _extract_usage(u: Any) -> dict[str, Any] | None:
        if u is None:
            return None
        raw = u.model_dump() if hasattr(u, "model_dump") else (dict(u) if isinstance(u, dict) else None)
        img_tok = None
        if getattr(u, "input_tokens_by_modality", None):
            for mod in u.input_tokens_by_modality:
                if "image" in str(getattr(mod, "modality", "")).lower():
                    img_tok = (img_tok or 0) + (getattr(mod, "tokens", 0) or 0)
        return {
            "input_tokens": getattr(u, "total_input_tokens", None),
            "output_tokens": getattr(u, "total_output_tokens", None),
            "cached_tokens": getattr(u, "total_cached_tokens", None),
            "reasoning_tokens": getattr(u, "total_thought_tokens", None),
            "image_tokens": img_tok,
            "total_tokens": getattr(u, "total_tokens", None),
            "raw": raw,
        }


class AgentOrchestrator:
    """Shared tool execution gateway for DeepSeek, optional Gemini SDK, and Structured Replay."""

    def __init__(
        self,
        db: Database,
        scene: SceneEngine,
        runs: RunManager,
        context: ContextBuilder,
        *,
        deepseek_transport: httpx.BaseTransport | None = None,
    ):
        self.db = db
        self.scene = scene
        self.runs = runs
        self.context = context
        self._deepseek_transport = deepseek_transport
        self._last_sent_context: dict[str, dict[str, Any]] = {}
        self._seen_view_keys: dict[str, set[str]] = {}
        self._real_threads: dict[str, threading.Thread] = {}
        self._real_results: dict[str, dict[str, Any]] = {}
        self._real_lock = threading.Lock()

    def set_deepseek_transport(self, transport: httpx.BaseTransport | None) -> None:
        self._deepseek_transport = transport

    def get_last_sent_context(self, project_id: str) -> dict[str, Any] | None:
        return self._last_sent_context.get(project_id)

    def get_real_run_result(self, run_id: str) -> dict[str, Any] | None:
        with self._real_lock:
            return self._real_results.get(run_id)

    def wait_for_real_run(self, run_id: str, timeout: float = 15.0) -> dict[str, Any] | None:
        with self._real_lock:
            t = self._real_threads.get(run_id)
        if t is not None:
            t.join(timeout=timeout)
        with self._real_lock:
            return self._real_results.get(run_id)

    def execute_tool(
        self,
        project_id: str,
        tool_name: str,
        args: dict[str, Any],
        *,
        selected_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        source: str = "agent",
        expected_read_versions: dict[str, int] | None = None,
        validate_before_commit: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        """Single authoritative implementation of the 5 narrow tools."""
        if tool_name == "plan":
            steps = args.get("steps") or []
            missing = args.get("missingInfo") or []
            offer_demo = bool(args.get("offerDemoFallback", False))
            payload = {"steps": steps, "missingInfo": missing, "offerDemoFallback": offer_demo}
            self.scene.emit_event(project_id, "plan.proposed", payload, run_id=run_id)
            return {"ok": True, **payload}

        if tool_name == "inspect":
            try:
                data = self.scene.inspect_object(
                    project_id,
                    args.get("target"),
                    selected_id=selected_id,
                    include_neighbors=bool(args.get("includeNeighbors", True)),
                )
                return {"ok": True, **data}
            except SceneError as exc:
                return {"ok": False, "error": exc.to_dict()}

        if tool_name == "apply":
            ops = args.get("ops") or []
            reason = str(args.get("reason") or "模型受控编辑")
            try:
                res = self.scene.apply_operations(
                    project_id,
                    ops,
                    run_id=run_id,
                    command_id=request_id,
                    source=source,
                    reason=reason,
                    request_id=request_id,
                    selected_id=selected_id,
                    expected_read_versions=expected_read_versions,
                    validate_before_commit=validate_before_commit,
                )
                return {
                    "ok": True,
                    "noOp": res.get("noOp", False),
                    "revision": res["revision"],
                    "summary": res["summary"],
                    "changes": [
                        {
                            "changeId": c["id"],
                            "objectId": c["objectId"],
                            "op": c["op"],
                            "after": c["after"],
                        }
                        for c in res.get("changes", [])
                    ],
                }
            except SceneError as exc:
                return {"ok": False, "error": exc.to_dict()}

        if tool_name == "view":
            target = args.get("target") or selected_id
            mode = args.get("mode", "crop")
            snap = self.scene.get_state_snapshot(project_id)
            obs = snap.get("lastObservation")
            ref_info = None
            if args.get("includeReference") and target:
                ref_info = generate_synthetic_reference_image(project_id, target)
                self.scene.register_asset(
                    project_id,
                    ref_info["key"],
                    "image",
                    ref_info["relPath"],
                    ref_info["byteSize"],
                    ref_info["sha256"],
                    {"registered": False, "provenance": ref_info["provenance"]},
                )
            return {
                "ok": True,
                "mode": mode,
                "target": target,
                "headRevision": snap["headRevision"],
                "observation": obs,
                "referenceImage": ref_info,
            }

        if tool_name == "diagnose":
            log_ref = args.get("logRef")
            if log_ref:
                return self.context.read_log_excerpt(str(log_ref))
            snap = self.scene.get_state_snapshot(project_id)
            failed_facts = [f for f in snap["facts"] if f["status"] == "failed_attempt"][:5]
            return {"ok": True, "failedAttempts": failed_facts}

        return {"ok": False, "error": {"code": "UNKNOWN_TOOL", "message": f"未知工具: {tool_name}"}}

    def record_usage(
        self,
        project_id: str,
        *,
        run_id: str | None,
        task_id: str | None,
        request_id: str,
        mode: str,
        strategy: str,
        model: str | None,
        provider: str | None,
        is_real: bool,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_tokens: int | None,
        reasoning_tokens: int | None,
        image_tokens: int | None,
        total_tokens: int | None,
        prompt_bytes: int,
        image_pixels: int,
        raw_usage: dict[str, Any] | None,
        duration_ms: float,
        status: str,
    ) -> dict[str, Any]:
        now = self.db.now()
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO usage(
                    project_id, run_id, task_id, request_id, mode, strategy, model, provider, is_real,
                    input_tokens, output_tokens, cached_tokens, reasoning_tokens, image_tokens, total_tokens,
                    prompt_bytes, image_pixels, raw_usage_json, duration_ms, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    run_id,
                    task_id,
                    request_id,
                    mode,
                    strategy,
                    model,
                    provider,
                    1 if is_real else 0,
                    input_tokens,
                    output_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    image_tokens,
                    total_tokens,
                    prompt_bytes,
                    image_pixels,
                    jdump(raw_usage) if raw_usage is not None else None,
                    duration_ms,
                    status,
                    now,
                ),
            )
        rec = {
            "requestId": request_id,
            "runId": run_id,
            "mode": mode,
            "strategy": strategy,
            "model": model,
            "provider": provider,
            "isReal": is_real,
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "cachedTokens": cached_tokens,
            "reasoningTokens": reasoning_tokens,
            "imageTokens": image_tokens,
            "totalTokens": total_tokens,
            "promptBytes": prompt_bytes,
            "imagePixels": image_pixels,
            "durationMs": duration_ms,
            "status": status,
        }
        self.scene.emit_event(project_id, "usage.recorded", rec, run_id=run_id, task_id=task_id)
        return rec

    def get_usage(self, project_id: str, run_id: str | None = None) -> dict[str, Any]:
        with self.db.read_tx() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM usage WHERE project_id = ? AND run_id = ? ORDER BY id ASC",
                    (project_id, run_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM usage WHERE project_id = ? ORDER BY id ASC",
                    (project_id,),
                ).fetchall()
        records = []
        real_total = 0
        real_in = 0
        real_out = 0
        real_cached = 0
        real_image = 0
        has_real_total = False
        has_real_in = False
        has_real_out = False
        has_real_cached = False
        has_real_image = False
        proxy_bytes = 0
        model_wait_ms = 0.0
        has_real = False
        for r in rows:
            is_real = bool(r["is_real"])
            if is_real:
                has_real = True
                model_wait_ms += float(r["duration_ms"] or 0.0)
                if r["total_tokens"] is not None:
                    has_real_total = True
                    real_total += int(r["total_tokens"])
                if r["input_tokens"] is not None:
                    has_real_in = True
                    real_in += int(r["input_tokens"])
                if r["output_tokens"] is not None:
                    has_real_out = True
                    real_out += int(r["output_tokens"])
                if r["cached_tokens"] is not None:
                    has_real_cached = True
                    real_cached += int(r["cached_tokens"])
                if r["image_tokens"] is not None:
                    has_real_image = True
                    real_image += int(r["image_tokens"])
            proxy_bytes += r["prompt_bytes"] or 0
            records.append(
                {
                    "id": r["id"],
                    "runId": r["run_id"],
                    "taskId": r["task_id"],
                    "requestId": r["request_id"],
                    "mode": r["mode"],
                    "strategy": r["strategy"],
                    "model": r["model"],
                    "provider": r["provider"],
                    "isReal": is_real,
                    "inputTokens": r["input_tokens"],
                    "outputTokens": r["output_tokens"],
                    "cachedTokens": r["cached_tokens"],
                    "reasoningTokens": r["reasoning_tokens"],
                    "imageTokens": r["image_tokens"],
                    "totalTokens": r["total_tokens"],
                    "promptBytes": r["prompt_bytes"],
                    "imagePixels": r["image_pixels"],
                    "rawUsage": jload(r["raw_usage_json"]),
                    "durationMs": r["duration_ms"],
                    "status": r["status"],
                    "createdAt": r["created_at"],
                }
            )
        return {
            "projectId": project_id,
            "runId": run_id,
            "records": records,
            "summary": {
                "scope": "run" if run_id else "project_cumulative",
                "requestCount": len(records),
                "hasRealMetrics": has_real and (has_real_total or has_real_in or has_real_out),
                "realInputTokens": real_in if has_real_in else None,
                "realOutputTokens": real_out if has_real_out else None,
                "realCachedTokens": real_cached if has_real_cached else None,
                "realImageTokens": real_image if has_real_image else None,
                "realTotalTokens": real_total if has_real_total else None,
                "modelWaitMsTotal": round(model_wait_ms, 2) if has_real else None,
                "proxyPromptBytesTotal": proxy_bytes,
            },
        }

    def handle_command(
        self,
        project_id: str,
        *,
        text: str,
        mode: str = "replay",
        strategy: str = "on_demand",
        selected_id: str | None = None,
        request_id: str | None = None,
        ops: list[dict[str, Any]] | None = None,
        scenario_step: str | None = None,
        hold_before_targets: list[str] | None = None,
        allow_external_image_send: bool = False,
        include_visual: bool = False,
    ) -> dict[str, Any]:
        req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
        snap = self.scene.get_state_snapshot(project_id)

        cfg = get_runtime_model_config()
        effective_allow_img = bool(allow_external_image_send) and bool(cfg.get("visionSupported", False))
        effective_include_vis = bool(include_visual) and (mode != "real" or bool(cfg.get("visionSupported", False)))

        seen_views = self._seen_view_keys.setdefault(project_id, set())
        ctx = self.context.build_context(
            project_id,
            user_goal=text,
            strategy=strategy,
            selected_id=selected_id,
            include_visual=effective_include_vis,
            allow_external_image_send=effective_allow_img,
            seen_view_keys=seen_views,
        )

        # Empty site without layout: ask for school info or explicit demo authorization
        if not snap["objects"] and not ops and not scenario_step:
            self.scene.emit_event(
                project_id,
                "plan.needs_info",
                {
                    "message": "当前项目缺少学校底图资料。请提供学校名称或基本布局，或点击“授权使用示例校园”明确选择示意布局。",
                    "missingInfo": ["school_name_or_layout"],
                    "offerDemoFallback": True,
                },
            )
            return {
                "ok": True,
                "accepted": True,
                "requestId": req_id,
                "mode": mode,
                "needsInput": True,
                "message": "当前项目缺少学校底图资料。请提供学校名称/布局，或明确选择“示例校园”。",
                "offerDemoFallback": True,
                "contextSummary": {
                    "strategy": ctx["strategy"],
                    "promptBytes": ctx.get("promptBytes", 0),
                    "sources": ctx.get("sources", []),
                },
            }

        if mode == "replay":
            return self._handle_replay(
                project_id,
                text=text,
                req_id=req_id,
                selected_id=selected_id,
                ops=ops,
                scenario_step=scenario_step,
                hold_before_targets=hold_before_targets,
                ctx=ctx,
            )

        if mode == "real":
            return self._handle_real_model(
                project_id,
                text=text,
                req_id=req_id,
                strategy=strategy,
                selected_id=selected_id,
                ctx=ctx,
                snap=snap,
                cfg=cfg,
            )

        raise SceneError("INVALID_MODE", f"不支持的运行模式: {mode}", actual=mode, required=["replay", "real"])

    def _record_last_sent_context(self, project_id: str, ctx: dict[str, Any], *, mode: str, provider: str) -> None:
        ctx_public = {k: v for k, v in ctx.items() if k != "attachedImages"}
        ctx_public["attachedImageCount"] = len(ctx.get("attachedImages") or [])
        ctx_public["isActualSent"] = True
        ctx_public["sentMode"] = mode
        ctx_public["sentProvider"] = provider
        ctx_public["sentAt"] = self.db.now()
        self._last_sent_context[project_id] = ctx_public

    def _handle_replay(
        self,
        project_id: str,
        *,
        text: str,
        req_id: str,
        selected_id: str | None,
        ops: list[dict[str, Any]] | None,
        scenario_step: str | None,
        hold_before_targets: list[str] | None,
        ctx: dict[str, Any],
    ) -> dict[str, Any]:
        resolved_ops = ops
        if scenario_step:
            acc = load_acceptance_fixture()
            if scenario_step == "resume":
                return self._answer_resume_from_facts(project_id, req_id, ctx)
            step_data = acc.get(scenario_step)
            if not isinstance(step_data, dict) or "replay" not in step_data:
                raise SceneError("INVALID_SCENARIO_STEP", f"未找到结构化回放步骤: {scenario_step}", target=scenario_step)
            resolved_ops = step_data["replay"]
            if not selected_id and step_data.get("selected"):
                selected_id = step_data["selected"]

        if not resolved_ops:
            return {
                "ok": False,
                "accepted": False,
                "requestId": req_id,
                "mode": "replay",
                "code": "REPLAY_REQUIRES_STRUCTURED_INTENT",
                "message": "离线回放模式仅执行结构化操作，不根据中文关键词伪装自然语言理解。请使用右侧/底部结构化按钮，或配置密钥后切换「真实模型」。",
                "contextSummary": {
                    "strategy": ctx["strategy"],
                    "promptBytes": ctx.get("promptBytes", 0),
                    "sources": ctx.get("sources", []),
                },
            }

        self._record_last_sent_context(project_id, ctx, mode="replay", provider="local")
        self.record_usage(
            project_id,
            run_id=None,
            task_id=None,
            request_id=req_id,
            mode="replay",
            strategy=ctx["strategy"],
            model="local-replay",
            provider="local",
            is_real=False,
            input_tokens=None,
            output_tokens=None,
            cached_tokens=None,
            reasoning_tokens=None,
            image_tokens=None,
            total_tokens=None,
            prompt_bytes=ctx.get("promptBytes", 0),
            image_pixels=ctx.get("imagePixels", 0),
            raw_usage={"proxyEstimatedTokens": ctx.get("estimatedTokensProxy")},
            duration_ms=0.0,
            status="replay_local",
        )

        is_build_plan = any(o.get("op") in ("build_site_layer", "build_building") for o in resolved_ops)
        if is_build_plan and not self._has_active_run(project_id):
            run_info = self.runs.start_run(
                project_id,
                mode="replay",
                command_text=text or f"回放步骤 {scenario_step or 'custom'}",
                ops=resolved_ops,
                selected_id=selected_id,
                request_id=req_id,
                hold_before_targets=hold_before_targets,
            )
            return {
                "ok": True,
                "accepted": True,
                "mode": "replay",
                "requestId": req_id,
                "runId": run_info["runId"],
                "status": run_info["status"],
                "tasks": run_info["tasks"],
                "contextSummary": {
                    "strategy": ctx["strategy"],
                    "promptBytes": ctx.get("promptBytes", 0),
                    "sources": ctx.get("sources", []),
                },
            }

        res = self.runs.intervene(
            project_id,
            command_text=text or f"结构化操作 ({len(resolved_ops)} 项)",
            ops=resolved_ops,
            selected_id=selected_id,
            request_id=req_id,
            source="replay_intervene" if self._has_active_run(project_id) else "replay",
        )
        return {
            "ok": True,
            "accepted": True,
            "mode": "replay",
            "requestId": req_id,
            "result": res,
            "contextSummary": {
                "strategy": ctx["strategy"],
                "promptBytes": ctx.get("promptBytes", 0),
                "sources": ctx.get("sources", []),
            },
        }

    def _answer_resume_from_facts(self, project_id: str, req_id: str, ctx: dict[str, Any]) -> dict[str, Any]:
        snap = self.scene.get_state_snapshot(project_id)
        by_id = {o["id"]: o for o in snap["objects"]}
        lines: list[str] = []
        confirmed_facts = [f for f in snap["facts"] if f["locked"] or f["status"] == "confirmed"]
        for f in confirmed_facts:
            oname = by_id.get(f["objectId"], {}).get("name", f["objectId"])
            val_lbl = "开放" if f["value"] == "open" else ("封闭" if f["value"] == "closed" else str(f["value"]))
            lines.append(f"{oname} 字段 {f['field']} = {val_lbl}（已确认锁定，v{f['revision']}）")

        for o in snap["objects"]:
            if o["kind"] != "building":
                continue
            for wid, cnt in (o["state"].get("windows") or {}).items():
                wall = next((w for w in o["state"].get("walls", []) if w["id"] == wid), None)
                side_cn = {"north": "北侧", "south": "南侧", "east": "东侧", "west": "西侧"}.get(
                    wall["side"] if wall else "", wid
                )
                lines.append(f"{o['name']} {side_cn}（{wid}）当前每层 {cnt} 扇窗")

        answer = "；".join(lines) if lines else "当前暂无已记录的跨会话确认事实。"
        return {
            "ok": True,
            "accepted": True,
            "mode": "replay",
            "requestId": req_id,
            "mutated": False,
            "headRevision": snap["headRevision"],
            "answer": answer,
            "facts": snap["facts"],
            "contextSummary": {
                "strategy": ctx["strategy"],
                "promptBytes": ctx.get("promptBytes", 0),
                "sources": ctx.get("sources", []),
            },
        }

    def _handle_real_model(
        self,
        project_id: str,
        *,
        text: str,
        req_id: str,
        strategy: str,
        selected_id: str | None,
        ctx: dict[str, Any],
        snap: dict[str, Any],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        # 1. Idempotency check BEFORE spawning any external model call
        with self.db.read_tx() as conn:
            idem = conn.execute(
                "SELECT response_json FROM idempotency WHERE request_id = ? AND project_id = ?",
                (req_id, project_id),
            ).fetchone()
            if idem:
                cached = jload(idem["response_json"])
                cached["idempotentReplay"] = True
                return cached

        provider = cfg["provider"]
        api_key = get_runtime_api_key(provider)
        if not cfg.get("configured") or not api_key or not cfg.get("model"):
            code = "MODEL_NOT_SELECTED" if (api_key and not cfg.get("model")) else "MODEL_NOT_CONFIGURED"
            return {
                "ok": False,
                "accepted": False,
                "mode": "real",
                "provider": provider,
                "requestId": req_id,
                "code": code,
                "message": cfg.get("reason") or "运行时模型未完成配置。",
                "modelConfig": cfg,
            }

        # Enforce synthetic-only privacy boundary before any external model call
        provenance = str(snap["project"].get("provenance", "unknown"))
        if provenance != "synthetic":
            return {
                "ok": False,
                "accepted": False,
                "mode": "real",
                "provider": provider,
                "requestId": req_id,
                "code": "NON_SYNTHETIC_PROJECT_BLOCKED",
                "message": f"项目来源为 {provenance}（非合成项目），服务端禁止将私有场景或真实地理资料发送至外部模型。",
            }

        if ctx.get("budgetExceeded"):
            return {
                "ok": False,
                "accepted": False,
                "mode": "real",
                "provider": provider,
                "requestId": req_id,
                "code": "CONTEXT_BUDGET_EXCEEDED",
                "message": ctx["reason"],
            }

        run_id = f"real_{uuid.uuid4().hex[:8]}"
        model_name = str(cfg["model"])
        actual_img_count = len(ctx.get("attachedImages") or []) if cfg.get("visionSupported") else 0
        actual_img_pixels = int(ctx.get("imagePixels", 0)) if cfg.get("visionSupported") else 0

        accepted_resp = {
            "ok": True,
            "accepted": True,
            "mode": "real",
            "provider": provider,
            "runId": run_id,
            "status": "running",
            "requestId": req_id,
            "model": model_name,
            "visionSupported": bool(cfg.get("visionSupported", False)),
            "contextSummary": {
                "strategy": ctx["strategy"],
                "promptBytes": ctx.get("promptBytes", 0),
                "actualImagePixels": actual_img_pixels,
                "externalImageBytesAttached": actual_img_count > 0,
                "attachedImageCount": actual_img_count,
                "sources": ctx.get("sources", []),
            },
        }
        now = self.db.now()
        with self.db.write_tx() as conn:
            existing = conn.execute(
                "SELECT response_json FROM idempotency WHERE request_id = ? AND project_id = ?",
                (req_id, project_id),
            ).fetchone()
            if existing:
                cached = jload(existing["response_json"])
                cached["idempotentReplay"] = True
                return cached
            conn.execute(
                "INSERT INTO idempotency(request_id, project_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                (req_id, project_id, jdump(accepted_resp), now),
            )

        self._record_last_sent_context(project_id, ctx, mode="real", provider=provider)
        self.runs.register_external_run(project_id, run_id=run_id, mode="real", command_text=text, status="running")
        self.scene.emit_event(
            project_id,
            "command.received",
            {
                "commandText": text,
                "selectedId": selected_id,
                "affectedTargets": [selected_id] if selected_id else [],
                "requestId": req_id,
                "runId": run_id,
                "provider": provider,
                "model": model_name,
            },
            run_id=run_id,
        )

        t = threading.Thread(
            target=self._run_model_worker,
            name=f"worldforge-{run_id}",
            daemon=True,
            kwargs={
                "provider": provider,
                "api_key": api_key,
                "model_name": model_name,
                "vision_supported": bool(cfg.get("visionSupported", False)),
                "project_id": project_id,
                "run_id": run_id,
                "req_id": req_id,
                "text": text,
                "strategy": strategy,
                "selected_id": selected_id,
                "ctx": ctx,
            },
        )
        with self._real_lock:
            self._real_threads[run_id] = t
        t.start()
        return accepted_resp

    def _create_provider_adapter(self, provider: str, api_key: str, model_name: str) -> ProviderAdapter:
        if provider == "deepseek":
            return DeepSeekAdapter(api_key=api_key, model=model_name, transport=self._deepseek_transport)
        from google import genai  # Optional Gemini SDK path

        return GeminiAdapter(api_key=api_key, model=model_name, genai_mod=genai)

    def _run_model_worker(
        self,
        *,
        provider: str,
        api_key: str,
        model_name: str,
        vision_supported: bool,
        project_id: str,
        run_id: str,
        req_id: str,
        text: str,
        strategy: str,
        selected_id: str | None,
        ctx: dict[str, Any],
    ) -> None:
        max_calls = get_max_model_calls_per_run(provider)
        tool_trace: list[dict[str, Any]] = []
        final_text = ""
        last_error: dict[str, Any] | None = None
        final_status = "running"
        final_code: str | None = None
        actual_img_pixels = 0
        model_used = model_name
        mutations_committed = 0
        adapter: ProviderAdapter | None = None

        try:
            adapter = self._create_provider_adapter(provider, api_key, model_name)
            prompt_text = (
                f"用户指令：{text}\n"
                f"当前场景上下文（strategy={strategy}）：\n"
                f"{jdump(ctx['payload'])}"
            )
            attached_images = list(ctx.get("attachedImages") or []) if vision_supported else []
            _init_bytes, actual_img_pixels = adapter.start_session(prompt_text, attached_images)
            if actual_img_pixels > 0:
                vis = (ctx.get("payload") or {}).get("visual") or {}
                seen = self._seen_view_keys.setdefault(project_id, set())
                if vis.get("viewKey"):
                    seen.add(vis["viewKey"])
                if vis.get("contentSig"):
                    seen.add(vis["contentSig"])

            run_start_gens = self.runs.get_all_target_generations(project_id)
            no_progress_streak = 0
            seen_readonly_calls: set[str] = set()
            task_seq = 0
            pending_tool_results: list[dict[str, Any]] | None = None
            got_final_answer = False

            for step_idx in range(1, max_calls + 1):
                wait_res = self.runs.wait_while_paused(run_id)
                if wait_res != "active" or self.runs.is_run_cancelled(run_id):
                    final_status = "cancelled"
                    final_code = "RUN_CANCELLED"
                    break

                self.runs.set_run_stage(
                    project_id,
                    run_id,
                    "waiting_model",
                    f"等待模型响应（{provider}/{model_name} · 第 {step_idx}/{max_calls} 轮）",
                )

                snap_before = self.scene.get_state_snapshot(project_id)
                versions_before = {o["id"]: int(o["version"]) for o in snap_before["objects"]}
                turn_img_pixels = actual_img_pixels if step_idx == 1 else 0
                call_req_id = f"{req_id}_c{step_idx}"

                t0 = time.perf_counter()
                turn, req_bytes = adapter.next_turn(pending_tool_results)
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if turn.model_used:
                    model_used = turn.model_used

                u = turn.usage or {}
                self.record_usage(
                    project_id,
                    run_id=run_id,
                    task_id=None,
                    request_id=call_req_id,
                    mode="real",
                    strategy=strategy,
                    model=model_used,
                    provider=provider,
                    is_real=True,
                    input_tokens=u.get("input_tokens"),
                    output_tokens=u.get("output_tokens"),
                    cached_tokens=u.get("cached_tokens"),
                    reasoning_tokens=u.get("reasoning_tokens"),
                    image_tokens=u.get("image_tokens"),
                    total_tokens=u.get("total_tokens"),
                    prompt_bytes=req_bytes,
                    image_pixels=turn_img_pixels,
                    raw_usage=u.get("raw") if u else ({"error": turn.error_code} if not turn.ok else None),
                    duration_ms=dur_ms,
                    status="ok" if turn.ok else "error",
                )

                if not turn.ok:
                    final_code = turn.error_code or "MODEL_CALL_FAILED"
                    last_error = {"code": final_code, "message": turn.error_message or "模型调用失败"}
                    final_status = "partial" if mutations_committed > 0 else "failed"
                    break

                # Re-check cancel/pause BEFORE touching scene with late response!
                if self.runs.is_run_cancelled(run_id):
                    final_status = "cancelled"
                    final_code = "RUN_CANCELLED_LATE_RESPONSE"
                    break
                if self.runs.is_run_paused(run_id):
                    wait_after = self.runs.wait_while_paused(run_id)
                    if wait_after != "active" or self.runs.is_run_cancelled(run_id):
                        final_status = "cancelled"
                        final_code = "RUN_CANCELLED_WHILE_PAUSED"
                        break

                if not turn.tool_calls:
                    final_text = turn.output_text
                    got_final_answer = True
                    final_status = "completed"
                    break

                # Budget check: if we're already on the last allowed call and model STILL wants tools,
                # execute ONLY if budget allows another confirmation turn? No — hard limit is max_calls total HTTP calls!
                # Execute tool calls if this isn't exceeding budget, or if on last turn execute and report CALL_BUDGET_EXHAUSTED (never fake completed!)
                fn_results: list[dict[str, Any]] = []
                meaningful_progress = False
                for tc in turn.tool_calls:
                    task_seq += 1
                    touched_targets: list[str] = []
                    if tc.name == "apply":
                        for op in tc.arguments.get("ops") or []:
                            tgt = op.get("target") or op.get("layer") or selected_id
                            if tgt:
                                touched_targets.append(str(tgt))
                        self.runs.set_run_stage(
                            project_id,
                            run_id,
                            "building_blender",
                            f"执行工具 apply（Blender 导出与提交）",
                            detail=", ".join(touched_targets) or selected_id,
                        )
                    else:
                        self.runs.set_run_stage(
                            project_id,
                            run_id,
                            "inspecting",
                            f"执行工具 {tc.name}",
                            detail=str(tc.arguments.get("target") or selected_id or ""),
                        )

                    expected_vers = {t: versions_before[t] for t in touched_targets if t in versions_before}

                    def _validate_late_tool(targets=touched_targets, start_gens=run_start_gens) -> str | None:
                        if self.runs.is_run_cancelled(run_id):
                            return "运行已取消，迟到的模型工具结果作废"
                        if self.runs.is_run_paused(run_id):
                            return "运行已暂停，禁止提交模型工具结果"
                        for tgt in targets:
                            if self.runs.get_target_generation(project_id, tgt) != start_gens.get(tgt, 0):
                                return f"对象 {tgt} 在模型等待期间已被人工干预修改，迟到候选作废"
                        return None

                    tool_t0 = time.perf_counter()
                    out = self.execute_tool(
                        project_id,
                        tc.name,
                        tc.arguments,
                        selected_id=selected_id,
                        run_id=run_id,
                        request_id=f"{call_req_id}_{tc.call_id}",
                        source="real_model",
                        expected_read_versions=expected_vers if tc.name == "apply" else None,
                        validate_before_commit=_validate_late_tool if tc.name == "apply" else None,
                    )
                    tool_ms = round((time.perf_counter() - tool_t0) * 1000.0, 2)
                    tool_trace.append({"step": step_idx, "callId": tc.call_id, "tool": tc.name, "arguments": tc.arguments, "result": out})

                    err_code = (out.get("error") or {}).get("code")
                    t_status = "committed" if out.get("ok") else ("superseded" if err_code == "STALE_CANDIDATE" else "failed")
                    self.runs.record_external_task(
                        project_id,
                        run_id,
                        seq_in_run=task_seq,
                        title=f"工具 {tc.name}",
                        target_id=touched_targets[0] if touched_targets else selected_id,
                        op={"tool": tc.name, "args": tc.arguments},
                        status=t_status,
                        duration_ms=tool_ms,
                        error=out.get("error"),
                        artifact={"revision": out.get("revision")} if out.get("revision") is not None else None,
                    )

                    # Meaningful progress check: repeated identical read-only queries or no-op applies MUST NOT reset streak!
                    if out.get("ok"):
                        if tc.name == "apply":
                            if not out.get("noOp"):
                                mutations_committed += 1
                                meaningful_progress = True
                        else:
                            call_sig = f"{tc.name}:{jdump(tc.arguments)}"
                            if call_sig not in seen_readonly_calls:
                                seen_readonly_calls.add(call_sig)
                                meaningful_progress = True
                    else:
                        last_error = out.get("error")

                    fn_results.append(
                        {
                            "call_id": tc.call_id,
                            "name": tc.name,
                            "result": jdump(out),
                            "is_error": not bool(out.get("ok")),
                        }
                    )

                if meaningful_progress:
                    no_progress_streak = 0
                else:
                    no_progress_streak += 1
                    if no_progress_streak >= 2:
                        final_code = "MODEL_NO_PROGRESS_PAUSED"
                        last_error = {
                            "code": final_code,
                            "message": "模型连续重复查询、无变更或失败无进展，已自动停止以避免无效消耗。",
                            "lastError": last_error,
                        }
                        final_status = "partial" if mutations_committed > 0 else "failed"
                        break

                pending_tool_results = fn_results

            if not got_final_answer and final_status not in ("cancelled", "failed", "partial"):
                # Hit max_calls cap without a final answer -> NEVER report completed!
                final_code = "CALL_BUDGET_EXHAUSTED"
                last_error = {
                    "code": final_code,
                    "message": f"已达单轮最大模型请求上限（{max_calls} 次）仍未完成收尾，已停止且保留已提交变更。",
                }
                final_status = "partial" if mutations_committed > 0 else "failed"

        except Exception as exc:
            # Whole worker lifecycle protected: NEVER leave an orphaned 'running' row!
            final_code = "WORKER_EXCEPTION"
            last_error = {"code": final_code, "message": f"模型执行器异常: {sanitize_error_text(str(exc))}"}
            final_status = "partial" if mutations_committed > 0 else "failed"
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
            result_summary = {
                "ok": final_status == "completed",
                "provider": provider,
                "model": model_used,
                "runId": run_id,
                "requestId": req_id,
                "status": final_status,
                "code": final_code,
                "answer": final_text,
                "lastError": last_error,
                "mutationsCommitted": mutations_committed,
                "toolTrace": tool_trace,
                "actualImagePixelsSent": actual_img_pixels,
                "headRevision": self.scene.get_state_snapshot(project_id)["headRevision"],
            }
            with self._real_lock:
                self._real_results[run_id] = result_summary
            self.runs.finish_external_run(
                project_id,
                run_id,
                final_status,
                message=final_text or (last_error.get("message") if last_error else None),
                last_error=last_error,
            )

    def _has_active_run(self, project_id: str) -> bool:
        with self.db.read_tx() as conn:
            row = conn.execute(
                "SELECT id FROM runs WHERE project_id = ? AND status = 'running' LIMIT 1",
                (project_id,),
            ).fetchone()
            return row is not None
