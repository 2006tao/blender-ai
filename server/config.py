from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HANDOFF_DIR = PROJECT_ROOT / "WorldForge-v0.1"
FIXTURES_DIR = HANDOFF_DIR / "fixtures"
WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"

DEEPSEEK_OFFICIAL_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MAX_CALLS_HARD_CAP = 4
DEEPSEEK_MAX_OUTPUT_TOKENS = 512
DEEPSEEK_TIMEOUT_SEC = 30.0
GEMINI_MAX_OUTPUT_TOKENS = 512
GEMINI_TIMEOUT_SEC = 30.0


def load_local_dotenv() -> None:
    """Load simple KEY=VALUE lines from project-local .env without overwriting existing env."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k.startswith("WORLDFORGE_") and k not in os.environ:
            os.environ[k] = v


load_local_dotenv()


def get_data_dir() -> Path:
    custom = os.environ.get("WORLDFORGE_DATA_DIR", "").strip()
    d = Path(custom).resolve() if custom else (PROJECT_ROOT / "data")
    d.mkdir(parents=True, exist_ok=True)
    for sub in ("assets", "observations", "logs", "tmp"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def detect_blender() -> str | None:
    explicit = os.environ.get("WORLDFORGE_BLENDER_PATH", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    if os.name == "nt":
        for candidate in (
            PROJECT_ROOT / ".runtime" / "blender" / "blender.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation" / "Blender 4.5" / "blender.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    default_local = Path("/home/tmz/.local/blender/blender")
    if default_local.is_file():
        return str(default_local)
    return shutil.which("blender")


def detect_xiangyang_dir() -> Path | None:
    explicit = os.environ.get("WORLDFORGE_XIANGYANG_DIR", "").strip()
    candidate = Path(explicit) if explicit else Path("/home/tmz/orca/workspaces/xiangyang-no4-blender/daytime-polish")
    if candidate.is_dir():
        return candidate
    return None


def get_blender_timeout_sec() -> int:
    try:
        return max(5, int(os.environ.get("WORLDFORGE_BLENDER_TIMEOUT_SEC", "60")))
    except ValueError:
        return 60


def get_llm_provider() -> str:
    raw = os.environ.get("WORLDFORGE_LLM_PROVIDER", "deepseek").strip().lower()
    return raw if raw in ("deepseek", "gemini") else "deepseek"


def get_max_model_calls_per_run(provider: str | None = None) -> int:
    prov = provider or get_llm_provider()
    default_cap = DEEPSEEK_MAX_CALLS_HARD_CAP if prov == "deepseek" else 4
    try:
        val = max(1, int(os.environ.get("WORLDFORGE_MAX_MODEL_CALLS_PER_RUN", str(default_cap))))
    except ValueError:
        val = default_cap
    if prov == "deepseek":
        return min(val, DEEPSEEK_MAX_CALLS_HARD_CAP)
    return min(val, 12)


def get_runtime_api_key(provider: str | None = None) -> str | None:
    prov = provider or get_llm_provider()
    if prov == "deepseek":
        key = os.environ.get("WORLDFORGE_DEEPSEEK_API_KEY", "").strip()
        return key or None
    key = os.environ.get("WORLDFORGE_GEMINI_API_KEY", "").strip()
    return key or None


def get_runtime_model_config() -> dict:
    """Only reads explicit WORLDFORGE_* runtime config. Never reads dev CLI credentials or logs secrets."""
    provider = get_llm_provider()
    default_mode = os.environ.get("WORLDFORGE_DEFAULT_MODE", "replay").strip() or "replay"

    if provider == "deepseek":
        has_key = bool(get_runtime_api_key("deepseek"))
        model = os.environ.get("WORLDFORGE_DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        configured = has_key and bool(model)
        status = "configured_unverified" if configured else "unconfigured"
        reason = (
            None
            if configured
            else "未配置 WORLDFORGE_DEEPSEEK_API_KEY（请由用户隔离配置已授权密钥，开发态登录态不作运行时凭据）"
        )
        return {
            "configured": configured,
            "status": status,
            "provider": "deepseek",
            "model": model,
            "endpoint": DEEPSEEK_OFFICIAL_ENDPOINT,
            "visionSupported": False,
            "syntheticTextOnly": True,
            "maxOutputTokens": DEEPSEEK_MAX_OUTPUT_TOKENS,
            "maxCallsPerRun": get_max_model_calls_per_run("deepseek"),
            "timeoutSec": DEEPSEEK_TIMEOUT_SEC,
            "defaultMode": default_mode if default_mode in ("replay", "real") else "replay",
            "reason": reason,
        }

    # Optional Gemini SDK path: explicit model name required (no unverified hardcoded default)
    has_key = bool(get_runtime_api_key("gemini"))
    model = os.environ.get("WORLDFORGE_GEMINI_MODEL", "").strip()
    configured = has_key and bool(model)
    if not has_key:
        status = "unconfigured"
        reason = "未配置 WORLDFORGE_GEMINI_API_KEY（开发态登录态不作为运行时 API 凭据）"
    elif not model:
        status = "unconfigured_model"
        reason = "已配置 Gemini 密钥但未显式指定 WORLDFORGE_GEMINI_MODEL（须指定经核验的真实模型 ID）"
    else:
        status = "configured_unverified"
        reason = None
    return {
        "configured": configured,
        "status": status,
        "provider": "gemini",
        "model": model or None,
        "endpoint": "google-genai-sdk",
        "visionSupported": True,
        "syntheticTextOnly": False,
        "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
        "maxCallsPerRun": get_max_model_calls_per_run("gemini"),
        "timeoutSec": GEMINI_TIMEOUT_SEC,
        "defaultMode": default_mode if default_mode in ("replay", "real") else "replay",
        "reason": reason,
    }


def sanitize_subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip all runtime API keys / secrets before spawning Blender or child build processes."""
    src = dict(os.environ if base_env is None else base_env)
    blocked_tokens = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
    return {
        k: v
        for k, v in src.items()
        if not any(tok in k.upper() for tok in blocked_tokens)
    }


def sanitize_error_text(text: str) -> str:
    """Strip home directory paths and potential key prefixes from error strings before storing or showing."""
    import re

    out = str(text or "")
    home = str(Path.home())
    if home:
        out = out.replace(home, "<HOME>")
    out = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-<REDACTED>", out)
    out = re.sub(r"AIza[A-Za-z0-9_-]{12,}", "AIza<REDACTED>", out)
    return out


def is_local_origin(origin: str | None) -> bool:
    if not origin:
        return True
    allowed_prefixes = (
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]",
    )
    return any(origin.startswith(p) for p in allowed_prefixes)
