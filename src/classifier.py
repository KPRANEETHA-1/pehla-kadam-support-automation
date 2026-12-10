from __future__ import annotations

import json
import logging
import random
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import ALLOWED_INTENTS
from src.runtime import EmptyResponseError, RateLimiter, RetryPolicy, execute_with_retry
from src.validator import parse_and_validate_batch


class ClassificationResult(BaseModel):
    message_id: str
    intent: str = Field(json_schema_extra={"enum": list(ALLOWED_INTENTS)})


class BatchClassification(BaseModel):
    batch_id: str
    results: list[ClassificationResult]


class GeminiClassifier:
    def __init__(
        self,
        api_key: str,
        model: str,
        prompt: str,
        logger: logging.Logger,
        *,
        client: Any | None = None,
        usage_log_path: Path | None = None,
        retry_policy: RetryPolicy | None = None,
        rate_limiter: RateLimiter | None = None,
        run_id: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.client = client if client is not None else genai.Client(api_key=api_key)
        self.model = model
        self.prompt = prompt
        self.logger = logger
        self.usage_log_path = usage_log_path
        self.retry_policy = retry_policy or RetryPolicy()
        self.rate_limiter = rate_limiter or RateLimiter(min_interval_seconds=0.0, sleep_fn=sleep_fn, monotonic_fn=monotonic_fn)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._jitter = jitter_fn

    def classify_batch(
        self,
        batch_id: str,
        rows: list[dict[str, str]],
        max_attempts: int | None = None,
    ) -> tuple[dict, dict[str, int]]:
        submitted_ids = [row["message_id"] for row in rows]
        payload = {
            "batch_id": batch_id,
            "messages": [
                {"message_id": row["message_id"], "message": row["message"]}
                for row in rows
            ],
        }
        policy = (
            RetryPolicy(
                max_attempts=max_attempts,
                backoff_base_seconds=self.retry_policy.backoff_base_seconds,
                max_backoff_seconds=self.retry_policy.max_backoff_seconds,
                transient_base_seconds=self.retry_policy.transient_base_seconds,
                jitter_ratio=self.retry_policy.jitter_ratio,
            )
            if max_attempts is not None
            else self.retry_policy
        )

        def _call(attempt: int) -> Any:
            retry_note = "" if attempt == 1 else " Previous response was invalid. Return valid JSON only."
            return self.client.models.generate_content(
                model=self.model,
                contents=self.prompt + "\n\nInput JSON:\n" + json.dumps(payload, ensure_ascii=False) + retry_note,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=BatchClassification,
                ),
            )

        def _parse(response: Any) -> dict:
            raw_text = response.text
            if not raw_text:
                raise EmptyResponseError("Model returned an empty response")
            return parse_and_validate_batch(raw_text, batch_id, submitted_ids)

        return execute_with_retry(
            stage="classification",
            run_id=self.run_id,
            batch_id=batch_id,
            model=self.model,
            logger=self.logger,
            call_fn=_call,
            parse_fn=_parse,
            policy=policy,
            rate_limiter=self.rate_limiter,
            usage_log_path=self.usage_log_path,
            sleep_fn=self._sleep,
            monotonic_fn=self._monotonic,
            jitter_fn=self._jitter,
        )
