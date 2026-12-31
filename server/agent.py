from __future__ import annotations

import base64
import inspect as py_inspect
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
    get_max_model_calls_per_run,
    get_runtime_api_key,
    get_runtime_model_config,
    sanitize_error_text,
)
from server.context import ContextBuilder, generate_synthetic_reference_image
from server.db import Database, jdump, jload
from server.run import RunManager
from server.scene import SceneEngine, SceneError, load_acceptance_fixture

# 5 narrow high-level tools shared across DeepSeek Chat Completions, Gemini Interactions API, and Replay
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
    "你是 blender-ai（原 WorldForge）本地三维创作工作台的受控规划与编辑助手。"
    "内部坐标系严格为局部米制 ENU [东, 北, 上]。"
    "你只能通过提供的 5 个工具（plan/inspect/apply/view/diagnose）读取场景或提交受控操作，绝不输出任意代码或文件路径。"
    "如果项目没有底图资料（objects 为空），不要捏造建筑，先调用 plan 说明缺哪些学校资料并询问用户是否提供布局或明确选择示例校园。"
    "用户锁定（locked=true）的字段绝对不可修改；若工具返回 FIELD_LOCKED，如实向用户报告并停止修改该字段。"
    "view 工具只返回引用和观察元数据，不返回实际图像像素。未配准合成参考图不是实景或同机位前后对比图，不能声称已看到、比对或生成真实对比图。没有确实收到图像时如实说明。不要无必要地调用 view。"
    "完成必要工具调用后，用简短中文回复实际完成的结果、版本号及已确认事实。"
)


def to_openai_tools(declarations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical 5 narrow tool declarations to OpenAI/DeepSeek Chat Completions format."""
    return [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["parameters"],
            },
        }
        for d in declarations
    ]


@dataclass
class _ProviderTurn:
    ok: bool
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    provider_model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    http_status: int | None = None


class _DeepSeekSession:
    """Minimal official DeepSeek Chat Completions protocol adapter (fixed endpoint, no thinking, no retries)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        prompt_text: str,
        transport: httpx.BaseTransport | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.endpoint = DEEPSEEK_OFFICIAL_ENDPOINT
        self.tools = to_openai_tools(NARROW_TOOLS_DECLARATIONS)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt_text},
        ]
        # Single request per turn, fixed timeout, zero automatic retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(DEEPSEEK_TIMEOUT_SEC),
            transport=transport,
            follow_redirects=False,
        )

    def close(self) -> None:
        self._client.close()

    def next_prompt_bytes(self, pending_tool_results: list[dict[str, Any]] | None) -> int:
        if pending_tool_results:
            return len(jdump(pending_tool_results).encode("utf-8"))
        return len(jdump(self.messages).encode("utf-8"))

    def step(self, tool_results: list[dict[str, Any]] | None = None) -> _ProviderTurn:
        if tool_results:
            for res in tool_results:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": res["call_id"],
                        "content": res["result_json"],
                    }
                )

        body = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tools,
            "temperature": 0,
            "max_tokens": DEEPSEEK_MAX_OUTPUT_TOKENS,
            "thinking": {"type": "disabled"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = self._client.post(self.endpoint, headers=headers, json=body)
        except httpx.TimeoutException:
            return _ProviderTurn(
                ok=False,
                error_code="MODEL_TIMEOUT",
                error_message=f"DeepSeek 请求超时（>{int(DEEPSEEK_TIMEOUT_SEC)}s），未自动重试，已保留现有场景",
            )
        except httpx.HTTPError as exc:
            return _ProviderTurn(
                ok=False,
                error_code="MODEL_CALL_FAILED",
                error_message=f"DeepSeek 网络请求失败（已保留现有场景）：{sanitize_error_text(str(exc))}",
            )

        if resp.status_code == 401:
            return _ProviderTurn(
                ok=False,
                http_status=401,
                error_code="MODEL_AUTH_FAILED",
                error_message="DeepSeek 鉴权失败（HTTP 401），请检查隔离配置的 WORLDFORGE_DEEPSEEK_API_KEY",
            )
        if resp.status_code == 429:
            return _ProviderTurn(
                ok=False,
                http_status=429,
                error_code="MODEL_RATE_LIMITED",
                error_message="DeepSeek 触发限流或额度不足（HTTP 429），未自动重试，已保留现有场景",
            )
        if resp.status_code != 200:
            snippet = sanitize_error_text(resp.text[:240])
            return _ProviderTurn(
                ok=False,
                http_status=resp.status_code,
                error_code="MODEL_HTTP_ERROR",
                error_message=f"DeepSeek 返回异常 HTTP {resp.status_code}：{snippet}",
            )

        try:
            data = resp.json()
        except Exception as exc:
            return _ProviderTurn(
                ok=False,
                http_status=resp.status_code,
                error_code="MODEL_INVALID_JSON",
                error_message=f"DeepSeek 响应不是有效 JSON：{sanitize_error_text(str(exc))}",
            )

        if not isinstance(data, dict):
            return _ProviderTurn(ok=False, http_status=200, error_code="MODEL_INVALID_RESPONSE", error_message="DeepSeek 响应结构异常")

        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        usage = self._parse_usage(raw_usage)
        provider_model = str(data.get("model") or self.model)

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return _ProviderTurn(
                ok=False,
                http_status=200,
                provider_model=provider_model,
                usage=usage,
                error_code="MODEL_EMPTY_RESPONSE",
                error_message="DeepSeek 返回空 choices，未确认任务完成",
            )

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        if not isinstance(message, dict):
            return _ProviderTurn(
                ok=False,
                http_status=200,
                finish_reason=finish_reason,
                provider_model=provider_model,
                usage=usage,
                error_code="MODEL_INVALID_RESPONSE",
                error_message="DeepSeek 缺少 message 对象",
            )

        if finish_reason == "length":
            return _ProviderTurn(
                ok=False,
                http_status=200,
                finish_reason=finish_reason,
                provider_model=provider_model,
                usage=usage,
                error_code="MODEL_TRUNCATED",
                error_message=f"模型输出达到上限（max_tokens={DEEPSEEK_MAX_OUTPUT_TOKENS}）被截断，禁止误报完成",
            )

        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
            return _ProviderTurn(
                ok=False,
                http_status=200,
                finish_reason=finish_reason,
                provider_model=provider_model,
                usage=usage,
                error_code="INVALID_TOOL_CALL",
                error_message="模型返回的 tool_calls 字段格式非法",
            )

        if raw_tool_calls:
            parsed_calls: list[dict[str, Any]] = []
            preserved_calls: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for tc in raw_tool_calls:
                if not isinstance(tc, dict):
                    return _ProviderTurn(
                        ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                        error_code="INVALID_TOOL_CALL", error_message="工具调用条目不是对象",
                    )
                call_id = tc.get("id")
                if not isinstance(call_id, str) or not call_id.strip():
                    return _ProviderTurn(
                        ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                        error_code="INVALID_TOOL_CALL_ID", error_message="模型工具调用缺少有效 tool_call_id",
                    )
                call_id = call_id.strip()
                if call_id in seen_ids:
                    return _ProviderTurn(
                        ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                        error_code="INVALID_TOOL_CALL_ID", error_message=f"模型返回重复 tool_call_id: {call_id}",
                    )
                seen_ids.add(call_id)
                fn = tc.get("function")
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                    return _ProviderTurn(
                        ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                        error_code="INVALID_TOOL_CALL", error_message="模型工具调用缺少有效 function.name",
                    )
                fname = fn["name"].strip()
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                    raw_args_str = jdump(raw_args)
                elif isinstance(raw_args, str):
                    raw_args_str = raw_args
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return _ProviderTurn(
                            ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS", error_message=f"工具 {fname} 参数不是合法 JSON",
                        )
                    if not isinstance(parsed_args, dict):
                        return _ProviderTurn(
                            ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS", error_message=f"工具 {fname} 参数必须是 JSON 对象",
                        )
                else:
                    return _ProviderTurn(
                        ok=False, http_status=200, finish_reason=finish_reason, provider_model=provider_model, usage=usage,
                        error_code="INVALID_TOOL_ARGUMENTS", error_message=f"工具 {fname} 缺少合法参数字段",
                    )

                parsed_calls.append({"id": call_id, "name": fname, "arguments": parsed_args})
                preserved_calls.append(
                    {
                        "id": call_id,
                        "type": tc.get("type") or "function",
                        "function": {"name": fname, "arguments": raw_args_str},
                    }
                )

            # Preserve full assistant tool_calls message in conversation history before appending role=tool messages
            self.messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") if message.get("content") is not None else "",
                    "tool_calls": preserved_calls,
                }
            )
            return _ProviderTurn(
                ok=True,
                tool_calls=parsed_calls,
                finish_reason=finish_reason,
                provider_model=provider_model,
                usage=usage,
                http_status=200,
            )

        text = str(message.get("content") or "").strip()
        if not text:
            return _ProviderTurn(
                ok=False,
                http_status=200,
                finish_reason=finish_reason,
                provider_model=provider_model,
                usage=usage,
                error_code="MODEL_EMPTY_RESPONSE",
                error_message="模型返回空文本且无工具调用，禁止误报完成",
            )

        self.messages.append({"role": "assistant", "content": text})
        return _ProviderTurn(
            ok=True,
            text=text,
            finish_reason=finish_reason,
            provider_model=provider_model,
            usage=usage,
            http_status=200,
        )

    @staticmethod
    def _parse_usage(raw: dict[str, Any] | None) -> dict[str, Any]:
        if not raw:
            return {"raw": None}
        pt_details = raw.get("prompt_tokens_details") if isinstance(raw.get("prompt_tokens_details"), dict) else {}
        ct_details = raw.get("completion_tokens_details") if isinstance(raw.get("completion_tokens_details"), dict) else {}
        cached = raw.get("prompt_cache_hit_tokens")
        if cached is None:
            cached = pt_details.get("cached_tokens")
        return {
            "input_tokens": raw.get("prompt_tokens"),
            "output_tokens": raw.get("completion_tokens"),
            "cached_tokens": cached,
            "reasoning_tokens": ct_details.get("reasoning_tokens"),
            "image_tokens": None,
            "total_tokens": raw.get("total_tokens"),
            "raw": raw,
        }


class _GeminiSession:
    """Optional Google Gemini Interactions SDK adapter sharing the exact same tool loop."""

    def __init__(
        self,
        *,
        genai_mod: Any,
        api_key: str,
        model: str,
        initial_input: Any,
    ):
        self.model = model
        self._next_input = initial_input
        self._prev_interaction_id: str | None = None

        # Pass explicit timeout & single-attempt retry option when real SDK accepts http_options
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        try:
            sig = py_inspect.signature(genai_mod.Client.__init__)
            if "http_options" in sig.parameters or any(
                p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                client_kwargs["http_options"] = {
                    "timeout": int(GEMINI_TIMEOUT_SEC * 1000),
                    "retry_options": {"attempts": 1},
                }
        except Exception:
            pass
        self._client = genai_mod.Client(**client_kwargs)

    def close(self) -> None:
        return None

    def next_prompt_bytes(self, pending_tool_results: list[dict[str, Any]] | None) -> int:
        if pending_tool_results:
            return len(jdump(pending_tool_results).encode("utf-8"))
        if isinstance(self._next_input, str):
            return len(self._next_input.encode("utf-8"))
        return len(jdump(self._next_input).encode("utf-8"))

    def step(self, tool_results: list[dict[str, Any]] | None = None) -> _ProviderTurn:
        if tool_results:
            self._next_input = [
                {
                    "type": "function_result",
                    "call_id": r["call_id"],
                    "name": r["name"],
                    "result": r["result_json"],
                    "is_error": not r["ok"],
                }
                for r in tool_results
            ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": self._next_input,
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
            return _ProviderTurn(
                ok=False,
                error_code="MODEL_CALL_FAILED",
                error_message=f"Gemini 模型调用失败（已保留现有场景）：{sanitize_error_text(str(exc))}",
            )

        self._prev_interaction_id = getattr(interaction, "id", None)
        usage = self._parse_usage(getattr(interaction, "usage", None))
        status = getattr(interaction, "status", None)
        if status in ("failed", "cancelled", "incomplete"):
            code = "MODEL_TRUNCATED" if status == "incomplete" else "MODEL_STATUS_FAILED"
            return _ProviderTurn(
                ok=False,
                finish_reason=str(status),
                provider_model=self.model,
                usage=usage,
                error_code=code,
                error_message=f"Gemini Interaction 状态异常：{status}，禁止误报完成",
            )

        steps = getattr(interaction, "steps", None) or getattr(interaction, "outputs", None) or []
        fn_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
        if fn_calls:
            parsed: list[dict[str, Any]] = []
            for fc in fn_calls:
                call_id = getattr(fc, "id", None)
                if not isinstance(call_id, str) or not call_id.strip():
                    return _ProviderTurn(
                        ok=False,
                        provider_model=self.model,
                        usage=usage,
                        error_code="INVALID_TOOL_CALL_ID",
                        error_message="Gemini function_call 缺少有效 call_id",
                    )
                fname = getattr(fc, "name", "")
                if not isinstance(fname, str) or not fname.strip():
                    return _ProviderTurn(
                        ok=False,
                        provider_model=self.model,
                        usage=usage,
                        error_code="INVALID_TOOL_CALL",
                        error_message="Gemini function_call 缺少有效工具名",
                    )
                raw_args = getattr(fc, "arguments", {})
                if raw_args is None:
                    fargs = {}
                elif isinstance(raw_args, dict):
                    fargs = raw_args
                elif isinstance(raw_args, str):
                    try:
                        fargs = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return _ProviderTurn(
                            ok=False,
                            provider_model=self.model,
                            usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS",
                            error_message=f"工具 {fname} 参数 JSON 解析失败",
                        )
                    if not isinstance(fargs, dict):
                        return _ProviderTurn(
                            ok=False,
                            provider_model=self.model,
                            usage=usage,
                            error_code="INVALID_TOOL_ARGUMENTS",
                            error_message=f"工具 {fname} 参数必须为对象",
                        )
                else:
                    return _ProviderTurn(
                        ok=False,
                        provider_model=self.model,
                        usage=usage,
                        error_code="INVALID_TOOL_ARGUMENTS",
                        error_message=f"工具 {fname} 参数类型非法",
                    )
                parsed.append({"id": call_id.strip(), "name": fname.strip(), "arguments": fargs})
            return _ProviderTurn(ok=True, tool_calls=parsed, provider_model=self.model, usage=usage)

        text = str(getattr(interaction, "output_text", None) or "").strip()
        if not text:
            # Also check text output blocks in outputs/steps if output_text not populated
            text_parts = [
                str(getattr(s, "text", "") or "")
                for s in steps
                if getattr(s, "type", None) == "text" and getattr(s, "text", None)
            ]
            text = "\n".join(p.strip() for p in text_parts if p.strip()).strip()
        if not text:
            return _ProviderTurn(
                ok=False,
                provider_model=self.model,
                usage=usage,
                error_code="MODEL_EMPTY_RESPONSE",
                error_message="Gemini 返回空文本且无工具调用，禁止误报完成",
            )
        return _ProviderTurn(ok=True, text=text, provider_model=self.model, usage=usage)

    @staticmethod
    def _parse_usage(u: Any) -> dict[str, Any]:
        if not u:
            return {"raw": None}
        raw = u.model_dump() if hasattr(u, "model_dump") else (dict(u) if isinstance(u, dict) else None)
        img_tok = None
        if getattr(u, "input_tokens_by_modality", None):
            for mod in u.input_tokens_by_modality:
                mname = str(getattr(mod, "modality", "")).lower()
                if "image" in mname:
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
    """Shared tool execution gateway for DeepSeek Chat Completions, Gemini Interactions API, and Structured Replay."""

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
        self.deepseek_transport = deepseek_transport
        self._last_sent_context: dict[str, dict[str, Any]] = {}
        self._seen_view_keys: dict[str, set[str]] = {}
        self._real_threads: dict[str, threading.Thread] = {}
        self._real_results: dict[str, dict[str, Any]] = {}
        self._real_lock = threading.Lock()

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
            payload = {
                "steps": steps,
                "missingInfo": missing,
                "offerDemoFallback": offer_demo,
            }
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
                # Return compact structured summary (Token-saving mechanism #3)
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
                "viewToolImagePixelsDelivered": False,
                "visualEvidenceNote": "此工具仅返回本地引用与元数据；合成参考图未配准，不是实景或同机位前后对比，不能据此声称视觉检查已完成。",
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
        real_total: int | None = None
        real_in: int | None = None
        real_out: int | None = None
        real_cached: int | None = None
        real_image: int | None = None
        model_wait_ms = 0.0
        proxy_bytes = 0
        has_real_tokens = False
        for r in rows:
            is_real = bool(r["is_real"])
            if is_real:
                model_wait_ms += float(r["duration_ms"] or 0.0)
                if r["total_tokens"] is not None:
                    has_real_tokens = True
                    real_total = (real_total or 0) + int(r["total_tokens"])
                if r["input_tokens"] is not None:
                    has_real_tokens = True
                    real_in = (real_in or 0) + int(r["input_tokens"])
                if r["output_tokens"] is not None:
                    has_real_tokens = True
                    real_out = (real_out or 0) + int(r["output_tokens"])
                if r["cached_tokens"] is not None:
                    real_cached = (real_cached or 0) + int(r["cached_tokens"])
                if r["image_tokens"] is not None:
                    real_image = (real_image or 0) + int(r["image_tokens"])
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
                "requestCount": len(records),
                "hasRealMetrics": has_real_tokens,
                "realInputTokens": real_in,
                "realOutputTokens": real_out,
                "realCachedTokens": real_cached,
                "realImageTokens": real_image,
                "realTotalTokens": real_total,
                "modelWaitMsTotal": round(model_wait_ms, 2) if model_wait_ms > 0 else None,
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
        """Unified entry point for POST /commands.

        - mode='replay': ONLY executes explicit structured `ops` or `scenario_step` from fixtures/acceptance.json.
          NEVER fakes Chinese NLU via keyword matching!
        - mode='real': Calls configured Gemini API via official google-genai Interactions API + function calling.
          Fails cleanly without fake fallback if credentials are missing or quota/network errors occur.
        """
        req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
        snap = self.scene.get_state_snapshot(project_id)

        # Build & save transparent context packet for UI "这次实际发送了什么"
        seen_views = self._seen_view_keys.setdefault(project_id, set())
        ctx = self.context.build_context(
            project_id,
            user_goal=text,
            strategy=strategy,
            selected_id=selected_id,
            include_visual=include_visual,
            allow_external_image_send=allow_external_image_send,
            seen_view_keys=seen_views,
        )
        # Keep non-path metadata in UI preview
        ctx_public = {k: v for k, v in ctx.items() if k != "attachedImages"}
        ctx_public["attachedImageCount"] = len(ctx.get("attachedImages") or [])
        self._last_sent_context[project_id] = ctx_public

        # Empty site without layout: ask for school info or explicit demo authorization
        if not snap["objects"] and not ops and not scenario_step:
            self.scene.emit_event(
                project_id,
                "plan.needs_info",
                {
                    "message": "当前项目缺少学校底图资料。请提供学校名称或基本布局，或点击“使用示例校园”明确授权示意布局。",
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
                snap=snap,
                ctx=ctx,
                allow_external_image_send=allow_external_image_send,
            )

        raise SceneError("INVALID_MODE", f"不支持的运行模式: {mode}", actual=mode, required=["replay", "real"])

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
        # Structured scenario step lookup from fixtures/acceptance.json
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
            # Strictly refuse to fake natural-language understanding in replay mode!
            return {
                "ok": False,
                "accepted": False,
                "requestId": req_id,
                "mode": "replay",
                "code": "REPLAY_REQUIRES_STRUCTURED_INTENT",
                "message": "本地回放模式仅执行结构化意图或验收步骤，不根据中文关键词伪装自然语言理解。请使用下方结构化快捷动作，或配置真实模型密钥后切换至“真实模型”模式。",
                "contextSummary": {
                    "strategy": ctx["strategy"],
                    "promptBytes": ctx.get("promptBytes", 0),
                    "sources": ctx.get("sources", []),
                },
            }

        # Record transparent non-real proxy usage for A/B inspection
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

        # If this is a multi-step build plan (build_site_layer / build_building), dispatch via RunManager queue
        # so UI sees real step-by-step progress, pause/resume/cancel, and blocking gates!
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

        # Otherwise execute via intervention/direct apply path (preempts same target if a run is active)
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
        """Read-only cross-session fact synthesis from persisted facts table (no scene mutation)."""
        snap = self.scene.get_state_snapshot(project_id)
        by_id = {o["id"]: o for o in snap["objects"]}
        lines: list[str] = []
        confirmed_facts = [f for f in snap["facts"] if f["locked"] or f["status"] == "confirmed"]
        for f in confirmed_facts:
            oname = by_id.get(f["objectId"], {}).get("name", f["objectId"])
            val_lbl = "开放" if f["value"] == "open" else ("封闭" if f["value"] == "closed" else str(f["value"]))
            lines.append(f"{oname} 字段 {f['field']} = {val_lbl}（已确认锁定，v{f['revision']}）")

        # Check latest window changes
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
        snap: dict[str, Any],
        ctx: dict[str, Any],
        allow_external_image_send: bool,
    ) -> dict[str, Any]:
        # 1. Idempotency check BEFORE spawning any external model call (duplicate requestId never re-invokes provider!)
        with self.db.read_tx() as conn:
            idem = conn.execute(
                "SELECT response_json FROM idempotency WHERE request_id = ? AND project_id = ?",
                (req_id, project_id),
            ).fetchone()
            if idem:
                cached = jload(idem["response_json"])
                cached["idempotentReplay"] = True
                return cached

        cfg = get_runtime_model_config()
        provider = cfg["provider"]
        api_key = get_runtime_api_key(provider)
        model_name = cfg.get("model")
        if not cfg.get("configured") or not api_key or not model_name:
            return {
                "ok": False,
                "accepted": False,
                "mode": "real",
                "provider": provider,
                "requestId": req_id,
                "code": "MODEL_NOT_CONFIGURED",
                "message": cfg.get("reason")
                or f"未配置 {provider} 运行时凭据或模型。请配置隔离密钥或切换至“本地回放”模式（已保留现有场景）。",
                "modelConfig": cfg,
            }

        # Strict synthetic text-only privacy boundary for DeepSeek
        provenance = str((snap.get("project") or {}).get("provenance") or "unknown")
        if provider == "deepseek" and provenance != "synthetic":
            return {
                "ok": False,
                "accepted": False,
                "mode": "real",
                "provider": "deepseek",
                "requestId": req_id,
                "code": "PRIVATE_PROJECT_BLOCKED",
                "message": f"DeepSeek 仅允许合成文本场景（当前项目来源：{provenance}），已拒绝外传私有/真实校园数据。",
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

        genai_mod = None
        if provider == "gemini":
            try:
                from google import genai as genai_mod
            except Exception as exc:
                return {
                    "ok": False,
                    "accepted": False,
                    "mode": "real",
                    "provider": "gemini",
                    "requestId": req_id,
                    "code": "SDK_IMPORT_ERROR",
                    "message": f"无法导入 google-genai SDK: {sanitize_error_text(str(exc))}",
                }

        # DeepSeek is strictly text-only: never attach image bytes even if client requested visual
        effective_attached_images = [] if provider == "deepseek" else list(ctx.get("attachedImages") or [])
        effective_img_pixels = 0 if provider == "deepseek" else int(ctx.get("imagePixels", 0))
        effective_img_attached = False if provider == "deepseek" else bool(ctx.get("externalImageBytesAttached", False))

        # Keep lastSentContext honest about what will actually be sent for this provider
        sent_ctx = dict(self._last_sent_context.get(project_id) or {})
        sent_ctx["provider"] = provider
        sent_ctx["model"] = model_name
        sent_ctx["externalImageBytesAttached"] = effective_img_attached
        sent_ctx["imagePixels"] = effective_img_pixels
        sent_ctx["attachedImageCount"] = len(effective_attached_images)
        if provider == "deepseek" and ctx.get("attachedImages"):
            sent_ctx["whyLoaded"] = list(sent_ctx.get("whyLoaded") or []) + [
                "DeepSeek 文本模式：已剥离外部图片附件，仅发送合成文本上下文"
            ]
        self._last_sent_context[project_id] = sent_ctx

        run_id = f"real_{uuid.uuid4().hex[:8]}"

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
                "actualImagePixels": effective_img_pixels,
                "externalImageBytesAttached": effective_img_attached,
                "attachedImageCount": len(effective_attached_images),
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

        self.runs.register_external_run(
            project_id,
            run_id=run_id,
            mode="real",
            command_text=text,
            status="running",
        )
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
            target=self._run_real_model_worker,
            name=f"blender-ai-{run_id}",
            daemon=True,
            kwargs={
                "provider": provider,
                "genai_mod": genai_mod,
                "api_key": api_key,
                "model_name": model_name,
                "project_id": project_id,
                "run_id": run_id,
                "req_id": req_id,
                "text": text,
                "strategy": strategy,
                "selected_id": selected_id,
                "ctx": ctx,
                "attached_images": effective_attached_images,
            },
        )
        with self._real_lock:
            self._real_threads[run_id] = t
        t.start()
        return accepted_resp

    def _run_real_model_worker(
        self,
        *,
        provider: str,
        genai_mod: Any,
        api_key: str,
        model_name: str,
        project_id: str,
        run_id: str,
        req_id: str,
        text: str,
        strategy: str,
        selected_id: str | None,
        ctx: dict[str, Any],
        attached_images: list[dict[str, Any]],
    ) -> None:
        max_calls = get_max_model_calls_per_run(provider)
        tool_trace: list[dict[str, Any]] = []
        final_text = ""
        no_progress_streak = 0
        seen_readonly_sigs: set[str] = set()
        last_error: dict[str, Any] | None = None
        task_seq = 0
        final_status = "failed"
        final_code: str | None = None
        committed_any_change = False
        had_unrecovered_tool_error = False
        actual_img_pixels = 0
        reported_model = model_name
        api_calls_made = 0
        session: _DeepSeekSession | _GeminiSession | None = None

        run_start_gens = self.runs.get_all_target_generations(project_id)

        try:
            prompt_payload = dict(ctx.get("payload") or {})
            if provider == "deepseek":
                # Strip any visual metadata block from outbound DeepSeek text context
                prompt_payload.pop("visual", None)
            prompt_text = (
                f"用户指令：{text}\n"
                f"当前场景上下文（strategy={strategy}）：\n"
                f"{jdump(prompt_payload)}"
            )

            if provider == "deepseek":
                session = _DeepSeekSession(
                    api_key=api_key,
                    model=model_name,
                    prompt_text=prompt_text,
                    transport=self.deepseek_transport,
                )
            else:
                if attached_images:
                    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
                    for img in attached_images:
                        raw_png = Path(img["filePath"]).read_bytes()
                        b64_png = base64.b64encode(raw_png).decode("ascii")
                        content_blocks.append(
                            {
                                "type": "image",
                                "data": b64_png,
                                "mime_type": img["mimeType"],
                            }
                        )
                        actual_img_pixels += int(img["pixels"])
                    initial_input: Any = content_blocks
                    vis = (ctx.get("payload") or {}).get("visual") or {}
                    seen = self._seen_view_keys.setdefault(project_id, set())
                    if vis.get("viewKey"):
                        seen.add(vis["viewKey"])
                    if vis.get("contentSig"):
                        seen.add(vis["contentSig"])
                else:
                    initial_input = prompt_text

                session = _GeminiSession(
                    genai_mod=genai_mod,
                    api_key=api_key,
                    model=model_name,
                    initial_input=initial_input,
                )

            pending_tool_results: list[dict[str, Any]] | None = None
            terminated_cleanly = False

            for step_idx in range(1, max_calls + 1):
                wait_res = self.runs.wait_while_paused(run_id)
                if wait_res != "active" or self.runs.is_run_cancelled(run_id):
                    final_status = "cancelled"
                    final_code = "RUN_CANCELLED"
                    terminated_cleanly = True
                    break

                snap_before_call = self.scene.get_state_snapshot(project_id)
                versions_before_call = {o["id"]: int(o["version"]) for o in snap_before_call["objects"]}
                turn_img_pixels = actual_img_pixels if step_idx == 1 else 0
                prompt_bytes = session.next_prompt_bytes(pending_tool_results)

                self.runs.set_run_stage(
                    project_id,
                    run_id,
                    "waiting_model",
                    f"等待 {provider} 模型响应（第 {step_idx}/{max_calls} 轮）",
                    detail=model_name,
                )

                call_req_id = f"{req_id}_c{step_idx}"
                t0 = time.perf_counter()
                turn = session.step(pending_tool_results)
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                api_calls_made += 1
                if turn.provider_model:
                    reported_model = turn.provider_model

                u = turn.usage or {}
                self.record_usage(
                    project_id,
                    run_id=run_id,
                    task_id=None,
                    request_id=call_req_id,
                    mode="real",
                    strategy=strategy,
                    model=reported_model,
                    provider=provider,
                    is_real=True,
                    input_tokens=u.get("input_tokens"),
                    output_tokens=u.get("output_tokens"),
                    cached_tokens=u.get("cached_tokens"),
                    reasoning_tokens=u.get("reasoning_tokens"),
                    image_tokens=u.get("image_tokens"),
                    total_tokens=u.get("total_tokens"),
                    prompt_bytes=prompt_bytes,
                    image_pixels=turn_img_pixels,
                    raw_usage=u.get("raw") if turn.ok else {"errorCode": turn.error_code, "httpStatus": turn.http_status},
                    duration_ms=dur_ms,
                    status="ok" if turn.ok else "error",
                )

                if not turn.ok:
                    last_error = {
                        "code": turn.error_code or "MODEL_CALL_FAILED",
                        "message": sanitize_error_text(turn.error_message or "真实模型调用失败（已保留现有场景）"),
                        "httpStatus": turn.http_status,
                    }
                    final_code = last_error["code"]
                    final_status = "partial" if committed_any_change else "failed"
                    terminated_cleanly = True
                    break

                # Late response arrived: re-check cancel/pause BEFORE touching the scene!
                if self.runs.is_run_cancelled(run_id):
                    final_status = "cancelled"
                    final_code = "RUN_CANCELLED_LATE_RESPONSE"
                    terminated_cleanly = True
                    break
                if self.runs.is_run_paused(run_id):
                    wait_after = self.runs.wait_while_paused(run_id)
                    if wait_after != "active" or self.runs.is_run_cancelled(run_id):
                        final_status = "cancelled"
                        final_code = "RUN_CANCELLED_WHILE_PAUSED"
                        terminated_cleanly = True
                        break

                if not turn.tool_calls:
                    final_text = turn.text
                    if had_unrecovered_tool_error:
                        final_status = "partial" if committed_any_change else "failed"
                        final_code = (last_error or {}).get("code") or "TOOL_EXECUTION_FAILED"
                    else:
                        final_status = "completed"
                        final_code = None
                    terminated_cleanly = True
                    break

                next_results: list[dict[str, Any]] = []
                made_progress = False
                for tc in turn.tool_calls:
                    fname = tc["name"]
                    fargs = tc["arguments"]
                    call_id = tc["id"]
                    task_seq += 1

                    touched_targets: list[str] = []
                    has_blender_op = False
                    if fname == "apply":
                        for op in fargs.get("ops") or []:
                            if isinstance(op, dict):
                                tgt = op.get("target") or op.get("layer") or selected_id
                                if tgt:
                                    touched_targets.append(str(tgt))
                                if op.get("op") in ("build_building", "set_windows", "set_corridor"):
                                    has_blender_op = True

                    if fname == "inspect":
                        self.runs.set_run_stage(project_id, run_id, "inspecting", "正在检查对象", detail=str(fargs.get("target") or selected_id or ""))
                    elif fname == "apply":
                        self.runs.set_run_stage(
                            project_id,
                            run_id,
                            "building_blender" if has_blender_op else "applying",
                            "Blender 构建并提交场景" if has_blender_op else "正在提交场景修改",
                            detail=", ".join(touched_targets) or None,
                        )
                    else:
                        self.runs.set_run_stage(project_id, run_id, "executing_tool", f"执行工具 {fname}")

                    expected_vers = {t: versions_before_call[t] for t in touched_targets if t in versions_before_call}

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
                        fname,
                        fargs,
                        selected_id=selected_id,
                        run_id=run_id,
                        request_id=f"{call_req_id}_{call_id}",
                        source="real_model",
                        expected_read_versions=expected_vers if fname == "apply" else None,
                        validate_before_commit=_validate_late_tool if fname == "apply" else None,
                    )
                    tool_ms = round((time.perf_counter() - tool_t0) * 1000.0, 2)
                    tool_trace.append({"step": step_idx, "callId": call_id, "tool": fname, "arguments": fargs, "result": out})

                    err_code = (out.get("error") or {}).get("code")
                    t_status = "committed" if out.get("ok") else ("superseded" if err_code == "STALE_CANDIDATE" else "failed")
                    self.runs.record_external_task(
                        project_id,
                        run_id,
                        seq_in_run=task_seq,
                        title=f"模型工具 {fname}",
                        target_id=touched_targets[0] if touched_targets else selected_id,
                        op={"tool": fname, "args": fargs},
                        status=t_status,
                        duration_ms=tool_ms,
                        error=out.get("error"),
                        artifact={"revision": out.get("revision")} if out.get("revision") is not None else None,
                    )

                    if out.get("ok"):
                        if fname == "apply":
                            if not out.get("noOp"):
                                committed_any_change = True
                                made_progress = True
                                had_unrecovered_tool_error = False
                                self.runs.set_run_stage(
                                    project_id,
                                    run_id,
                                    "committed",
                                    f"已提交 v{out.get('revision')}",
                                    detail=out.get("summary"),
                                )
                        else:
                            # Repeated identical read-only queries on the same revision must NOT reset no-progress counter
                            sig = f"{fname}:{snap_before_call['headRevision']}:{jdump(fargs)}"
                            if sig not in seen_readonly_sigs:
                                seen_readonly_sigs.add(sig)
                                made_progress = True
                    else:
                        last_error = out.get("error")
                        had_unrecovered_tool_error = True

                    next_results.append(
                        {
                            "call_id": call_id,
                            "name": fname,
                            "ok": bool(out.get("ok")),
                            "result_json": jdump(out),
                        }
                    )

                if made_progress:
                    no_progress_streak = 0
                else:
                    no_progress_streak += 1
                    if no_progress_streak >= 2:
                        final_status = "partial" if committed_any_change else "failed"
                        final_code = "MODEL_NO_PROGRESS_PAUSED"
                        last_error = {
                            "code": "MODEL_NO_PROGRESS_PAUSED",
                            "message": "模型连续多次调用无有效进展（重复查询或操作未生效），已自动停止以避免无效消耗。",
                            "lastError": last_error,
                        }
                        terminated_cleanly = True
                        break

                pending_tool_results = next_results

            if not terminated_cleanly:
                final_status = "partial" if committed_any_change else "failed"
                final_code = "MODEL_CALL_BUDGET_EXCEEDED"
                last_error = {
                    "code": "MODEL_CALL_BUDGET_EXCEEDED",
                    "message": f"已达到单任务最大请求上限（{max_calls} 次），未收到最终确认，已停止继续调用。",
                }
        except Exception as exc:
            final_status = "partial" if committed_any_change else "failed"
            final_code = "WORKER_EXCEPTION"
            last_error = {
                "code": "WORKER_EXCEPTION",
                "message": f"模型任务执行异常（已保留现有场景）：{sanitize_error_text(str(exc))}",
            }
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            result_summary = {
                "ok": final_status == "completed",
                "runId": run_id,
                "requestId": req_id,
                "provider": provider,
                "status": final_status,
                "code": final_code,
                "model": reported_model,
                "apiCallsMade": api_calls_made,
                "answer": final_text,
                "lastError": last_error,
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
