from __future__ import annotations

import json
import logging
import os
import random
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from src.config import ALLOWED_INTENT_SET

T = TypeVar("T")

RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*:\s*['\"]?|retry\s+in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)

PERMANENT_STATUS_CODES = {400, 401, 403, 404}
TRANSIENT_STATUS_CODES = {500, 502, 503, 504}
PERMANENT_STATUS_RE = re.compile(r"\b(?:400|401|403|404)\b")
PERMANENT_MARKERS = (
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "API_KEY_INVALID",
    "API KEY NOT VALID",
)
RATE_LIMIT_MARKERS = ("429", "RESOURCE_EXHAUSTED", "RATE_LIMIT")


class PermanentAPIError(RuntimeError):
    """Non-retryable API configuration, authentication, or request error."""


class EmptyResponseError(ValueError):
    """Raised when the model returns an empty or missing text payload."""


@dataclass(frozen=True)
class RetryPolicy:
    """Configurable retry and exponential backoff settings."""

    max_attempts: int = 3
    backoff_base_seconds: float = 5.0
    max_backoff_seconds: float = 60.0
    transient_base_seconds: float = 1.0
    jitter_ratio: float = 0.1


class RateLimiter:
    """Simple monotonic-clock interval limiter to stay below RPM quotas."""

    def __init__(
        self,
        min_interval_seconds: float = 0.0,
        *,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be >= 0")
        self.min_interval_seconds = min_interval_seconds
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._last_call_at: float | None = None

    def wait(self) -> float:
        """Sleep only the remaining interval since the previous request."""
        slept = 0.0
        now = self._monotonic()
        if self.min_interval_seconds > 0 and self._last_call_at is not None:
            elapsed = now - self._last_call_at
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
                slept = remaining
                now = self._monotonic()
        self._last_call_at = now
        return slept


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to `path` via a same-directory temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically serialize `payload` as UTF-8 JSON."""
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def sanitize_error_message(exc: Exception, max_length: int = 240) -> str:
    """Produce a single-line bounded error summary for logs and JSONL records."""
    single_line = " ".join(str(exc).split())
    if len(single_line) > max_length:
        return single_line[: max_length - 3] + "..."
    return single_line


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def classify_api_error(exc: Exception) -> str:
    """Categorize an exception into permanent, rate-limited, validation, or transient."""
    if isinstance(exc, PermanentAPIError):
        return "permanent_error"
    if isinstance(exc, EmptyResponseError):
        return "empty_response"
    if isinstance(exc, (ValueError, json.JSONDecodeError, TypeError)):
        return "validation_error"

    code = _extract_status_code(exc)
    if code in PERMANENT_STATUS_CODES:
        return "permanent_error"
    if code == 429:
        return "rate_limited"
    if code in TRANSIENT_STATUS_CODES:
        return "transient_error"

    upper_msg = str(exc).upper()
    if any(marker in upper_msg for marker in RATE_LIMIT_MARKERS):
        return "rate_limited"
    if any(marker in upper_msg for marker in PERMANENT_MARKERS) or PERMANENT_STATUS_RE.search(upper_msg):
        return "permanent_error"
    return "transient_error"


def parse_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract server-advised retry delay (in seconds) from an exception when available."""
    match = RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        delay = float(match.group(1))
    except ValueError:
        return None
    return delay if delay >= 0 else None


def compute_backoff_seconds(
    category: str,
    attempt: int,
    policy: RetryPolicy,
    exc: Exception,
    *,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute bounded exponential backoff (respecting server retryDelay for 429s)."""
    if category == "rate_limited":
        exp_delay = policy.backoff_base_seconds * (2 ** (attempt - 1))
        advised = parse_retry_delay_seconds(exc) or 0.0
        base = min(max(exp_delay, advised), policy.max_backoff_seconds)
    elif category in ("validation_error", "empty_response"):
        base = min(policy.transient_base_seconds, policy.max_backoff_seconds)
    else:
        base = min(
            policy.transient_base_seconds * (2 ** (attempt - 1)),
            policy.max_backoff_seconds,
        )

    if base <= 0 or policy.jitter_ratio <= 0:
        return max(0.0, base)
    jitter = jitter_fn(0.0, base * policy.jitter_ratio)
    return min(base + max(0.0, jitter), policy.max_backoff_seconds)


def extract_usage_metadata(response: Any) -> dict[str, int | None]:
    """Extract token counts from SDK response.usage_metadata without inventing missing fields."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {"prompt_tokens": None, "output_tokens": None, "total_tokens": None}

    def _to_int_or_none(attr: str) -> int | None:
        raw = getattr(usage, attr, None)
        return int(raw) if raw is not None else None

    return {
        "prompt_tokens": _to_int_or_none("prompt_token_count"),
        "output_tokens": _to_int_or_none("candidates_token_count"),
        "total_tokens": _to_int_or_none("total_token_count"),
    }


def append_usage_record(log_path: Path, record: dict[str, Any]) -> None:
    """Append a single attempt record as one JSON line to `logs/api_usage.jsonl`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def execute_with_retry(
    *,
    stage: str,
    run_id: str,
    batch_id: str,
    model: str,
    logger: logging.Logger,
    call_fn: Callable[[int], Any],
    parse_fn: Callable[[Any], T],
    policy: RetryPolicy,
    rate_limiter: RateLimiter,
    usage_log_path: Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> tuple[T, dict[str, int]]:
    """Run an API call + validation with retry classification, pacing, and usage tracking."""
    usage_totals = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for attempt in range(1, policy.max_attempts + 1):
        rate_limiter.wait()
        started_at = monotonic_fn()
        attempt_usage: dict[str, int | None] = {
            "prompt_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }
        try:
            response = call_fn(attempt)
            attempt_usage = extract_usage_metadata(response)
            for key in usage_totals:
                if attempt_usage[key] is not None:
                    usage_totals[key] += attempt_usage[key] or 0

            result = parse_fn(response)
            latency_ms = round((monotonic_fn() - started_at) * 1000, 2)

            if usage_log_path is not None:
                append_usage_record(
                    usage_log_path,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "stage": stage,
                        "run_id": run_id,
                        "batch_id": batch_id,
                        "attempt": attempt,
                        "model": model,
                        "status": "success",
                        "latency_ms": latency_ms,
                        **attempt_usage,
                        "error_type": None,
                        "error_message": None,
                    },
                )

            logger.info(
                "stage=%s batch=%s attempt=%d status=success latency_ms=%.2f prompt_tokens=%s output_tokens=%s total_tokens=%s",
                stage,
                batch_id,
                attempt,
                latency_ms,
                attempt_usage["prompt_tokens"],
                attempt_usage["output_tokens"],
                attempt_usage["total_tokens"],
            )
            return result, usage_totals

        except Exception as exc:
            latency_ms = round((monotonic_fn() - started_at) * 1000, 2)
            category = classify_api_error(exc)
            sanitized = sanitize_error_message(exc)

            if usage_log_path is not None:
                append_usage_record(
                    usage_log_path,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "stage": stage,
                        "run_id": run_id,
                        "batch_id": batch_id,
                        "attempt": attempt,
                        "model": model,
                        "status": category,
                        "latency_ms": latency_ms,
                        **attempt_usage,
                        "error_type": type(exc).__name__,
                        "error_message": sanitized,
                    },
                )

            if category == "permanent_error":
                logger.error(
                    "stage=%s batch=%s attempt=%d status=permanent_error error=%s detail=%s",
                    stage,
                    batch_id,
                    attempt,
                    type(exc).__name__,
                    sanitized,
                )
                raise PermanentAPIError(f"Permanent API error on {batch_id}: {sanitized}") from exc

            if attempt == policy.max_attempts:
                logger.error(
                    "stage=%s batch=%s attempt=%d status=exhausted error=%s detail=%s",
                    stage,
                    batch_id,
                    attempt,
                    type(exc).__name__,
                    sanitized,
                )
                raise

            delay = compute_backoff_seconds(category, attempt, policy, exc, jitter_fn=jitter_fn)
            logger.warning(
                "stage=%s batch=%s attempt=%d status=%s retry_in_s=%.2f error=%s detail=%s",
                stage,
                batch_id,
                attempt,
                category,
                delay,
                type(exc).__name__,
                sanitized,
            )
            if delay > 0:
                sleep_fn(delay)

    raise RuntimeError("Unexpected retry loop termination")


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted message classifications from a checkpoint JSON file."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("results"), dict):
        raise ValueError(f"Invalid checkpoint structure at {path}")

    loaded: dict[str, dict[str, Any]] = {}
    for message_id, entry in raw["results"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid checkpoint entry for {message_id}")
        intent = entry.get("intent")
        if intent not in ALLOWED_INTENT_SET:
            raise ValueError(f"Invalid intent {intent!r} in checkpoint for {message_id}")
        loaded[str(message_id)] = {
            "intent": intent,
            "source": str(entry.get("source", "checkpoint")),
            "batch_id": entry.get("batch_id"),
            "updated_at": entry.get("updated_at"),
        }
    return loaded


def save_checkpoint(
    path: Path,
    results_by_id: dict[str, dict[str, Any]],
    *,
    model: str,
    run_id: str,
) -> None:
    """Atomically save classification checkpoint state."""
    payload = {
        "version": 1,
        "run_id": run_id,
        "model": model,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "completed_count": len(results_by_id),
        "results": results_by_id,
    }
    atomic_write_json(path, payload)


def load_intent_overrides(path: Path) -> dict[str, dict[str, str]]:
    """Load explicit, documented intent overrides from JSON configuration."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("overrides"), dict):
        raise ValueError(f"Invalid overrides format in {path}")

    validated: dict[str, dict[str, str]] = {}
    for message_id, entry in raw["overrides"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Override for {message_id} must be an object")
        intent = str(entry.get("intent", "")).strip()
        reason = str(entry.get("reason", "")).strip()
        if intent not in ALLOWED_INTENT_SET:
            raise ValueError(f"Invalid override intent {intent!r} for {message_id}")
        if not reason:
            raise ValueError(f"Override for {message_id} must include a non-empty reason")
        validated[str(message_id)] = {"intent": intent, "reason": reason}
    return validated
