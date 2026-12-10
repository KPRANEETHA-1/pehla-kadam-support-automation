from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BATCH_SIZE = 10
DEFAULT_REQUEST_INTERVAL_SECONDS = 4.1
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE_SECONDS = 5.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0

ALLOWED_INTENTS: tuple[str, ...] = (
    "payment_failed",
    "refund_request",
    "certificate_not_received",
    "login_issue",
    "course_access",
    "price_question",
    "job_guarantee_question",
    "stop_messages",
)
ALLOWED_INTENT_SET: frozenset[str] = frozenset(ALLOWED_INTENTS)

PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "your_api_key",
        "your_gemini_api_key",
        "your_gemini_api_key_here",
        "replace_with_your_api_key",
        "changeme",
        "api_key_here",
    }
)


class ConfigurationError(ValueError):
    """Raised when required application configuration or credentials are invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration and workspace paths."""

    api_key: str
    model: str
    root_dir: Path
    data_csv_path: Path
    reply_policy_path: Path
    overrides_path: Path
    prompts_dir: Path
    outputs_dir: Path
    logs_dir: Path
    classification_prompt_path: Path
    reply_prompt_path: Path
    api_usage_log_path: Path
    checkpoint_path: Path
    batch_size: int = DEFAULT_BATCH_SIZE
    request_interval_seconds: float = DEFAULT_REQUEST_INTERVAL_SECONDS
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS


def validate_api_key(raw_key: str | None) -> str:
    """Validate GEMINI_API_KEY without ever including the key value in error messages."""
    cleaned = (raw_key or "").strip()
    if not cleaned:
        raise ConfigurationError("GEMINI_API_KEY is not configured")
    lowered = cleaned.lower()
    if lowered in PLACEHOLDER_API_KEYS or lowered.startswith("your_"):
        raise ConfigurationError("GEMINI_API_KEY is still set to a placeholder value")
    return cleaned


def _resolve_path(env_var: str, default_path: Path) -> Path:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default_path
    return Path(raw)


def _read_float_env(env_var: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{env_var} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"{env_var} must be >= {minimum}, got {value}")
    return value


def _read_int_env(env_var: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{env_var} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"{env_var} must be >= {minimum}, got {value}")
    return value


def load_config(
    root_dir: Path | None = None,
    *,
    require_api_key: bool = True,
    env_file: Path | None = None,
) -> AppConfig:
    """Load environment configuration and standard project paths."""
    root = (root_dir or PROJECT_ROOT).resolve()
    dotenv_path = env_file if env_file is not None else root / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)

    raw_key = os.getenv("GEMINI_API_KEY")
    api_key = validate_api_key(raw_key) if require_api_key else (raw_key or "").strip()

    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL

    data_dir = root / "data"
    prompts_dir = _resolve_path("PEHLA_KADAM_PROMPTS_DIR", root / "prompts")
    outputs_dir = _resolve_path("PEHLA_KADAM_OUTPUTS_DIR", root / "outputs")
    logs_dir = _resolve_path("PEHLA_KADAM_LOGS_DIR", root / "logs")

    return AppConfig(
        api_key=api_key,
        model=model,
        root_dir=root,
        data_csv_path=_resolve_path("PEHLA_KADAM_DATA_CSV", data_dir / "support_messages_200.csv"),
        reply_policy_path=_resolve_path("PEHLA_KADAM_POLICY_PATH", data_dir / "reply_policy.txt"),
        overrides_path=_resolve_path("PEHLA_KADAM_OVERRIDES_PATH", data_dir / "intent_overrides.json"),
        prompts_dir=prompts_dir,
        outputs_dir=outputs_dir,
        logs_dir=logs_dir,
        classification_prompt_path=_resolve_path(
            "PEHLA_KADAM_CLASSIFICATION_PROMPT",
            prompts_dir / "classification_prompt.txt",
        ),
        reply_prompt_path=_resolve_path(
            "PEHLA_KADAM_REPLY_PROMPT",
            prompts_dir / "reply_generation_prompt.txt",
        ),
        api_usage_log_path=_resolve_path(
            "PEHLA_KADAM_USAGE_LOG",
            logs_dir / "api_usage.jsonl",
        ),
        checkpoint_path=_resolve_path(
            "PEHLA_KADAM_CHECKPOINT_PATH",
            outputs_dir / "checkpoints" / "classification_checkpoint.json",
        ),
        batch_size=_read_int_env("PEHLA_KADAM_BATCH_SIZE", DEFAULT_BATCH_SIZE, minimum=1),
        request_interval_seconds=_read_float_env(
            "GEMINI_REQUEST_INTERVAL_SECONDS",
            DEFAULT_REQUEST_INTERVAL_SECONDS,
            minimum=0.0,
        ),
        max_attempts=_read_int_env("GEMINI_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS, minimum=1),
        backoff_base_seconds=_read_float_env(
            "GEMINI_BACKOFF_BASE_SECONDS",
            DEFAULT_BACKOFF_BASE_SECONDS,
            minimum=0.0,
        ),
        max_backoff_seconds=_read_float_env(
            "GEMINI_MAX_BACKOFF_SECONDS",
            DEFAULT_MAX_BACKOFF_SECONDS,
            minimum=0.0,
        ),
    )


def configure_logger(name: str, log_path: Path) -> logging.Logger:
    """Create or reconfigure a console + UTF-8 file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
