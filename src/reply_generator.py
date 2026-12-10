from __future__ import annotations

if __name__ == "__main__" and __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import io
import json
import logging
import random
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import ConfigurationError, configure_logger, load_config
from src.reply_validator import ReplyValidationError, validate_reply, validate_reply_batch, validate_safe_csv_cell
from src.runtime import (
    EmptyResponseError,
    RateLimiter,
    RetryPolicy,
    atomic_write_json,
    atomic_write_text,
    execute_with_retry,
)


DEFAULT_SELECTED_IDS = ["M018", "M012", "M013", "M039", "M061", "M001", "M002", "M004", "M085", "M137"]


class ReplyResult(BaseModel):
    message_id: str
    draft_reply: str


class ReplyBatch(BaseModel):
    results: list[ReplyResult]


class GeminiReplyGenerator:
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

    def generate_batch(
        self,
        rows: list[dict],
        policy: str,
        max_attempts: int | None = None,
        batch_id: str = "reply-batch-001",
    ) -> tuple[list[dict], dict[str, int]]:
        submitted_ids = [row["message_id"] for row in rows]
        by_id = {row["message_id"]: row for row in rows}
        payload = {
            "reply_policy": policy,
            "messages": [
                {
                    "message_id": row["message_id"],
                    "message": row["message"],
                    "intent": row["intent"],
                }
                for row in rows
            ],
        }
        retry_policy = (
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
                    response_schema=ReplyBatch,
                ),
            )

        def _parse(response: Any) -> list[dict]:
            raw_text = response.text
            if not raw_text:
                raise EmptyResponseError("Reply model returned an empty response")
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ReplyValidationError(f"Malformed reply JSON: {exc}") from exc

            if not isinstance(parsed, dict) or set(parsed) != {"results"}:
                raise ReplyValidationError("Reply response must be a JSON object containing only results")
            raw_results = parsed["results"]
            if not isinstance(raw_results, list):
                raise ReplyValidationError("Reply results must be an array")

            for item in raw_results:
                if not isinstance(item, dict) or set(item) != {"message_id", "draft_reply"}:
                    raise ReplyValidationError("Each reply item must contain only message_id and draft_reply")
                if not isinstance(item["message_id"], str) or not isinstance(item["draft_reply"], str):
                    raise ReplyValidationError("Reply message_id and draft_reply must be strings")

            validated = validate_reply_batch(submitted_ids, raw_results)
            ordered_by_id = {item["message_id"]: item for item in validated}
            ordered = [ordered_by_id[message_id] for message_id in submitted_ids]

            for result in ordered:
                source = by_id[result["message_id"]]
                validate_reply(
                    result["message_id"],
                    source["intent"],
                    source["message"],
                    result["draft_reply"],
                )
            return ordered

        return execute_with_retry(
            stage="reply_generation",
            run_id=self.run_id,
            batch_id=batch_id,
            model=self.model,
            logger=self.logger,
            call_fn=_call,
            parse_fn=_parse,
            policy=retry_policy,
            rate_limiter=self.rate_limiter,
            usage_log_path=self.usage_log_path,
            sleep_fn=self._sleep,
            monotonic_fn=self._monotonic,
            jitter_fn=self._jitter,
        )


def _format_drafts_csv(rows: list[dict[str, str]], results_by_id: dict[str, str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["message_id", "intent", "draft_reply"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        out_row = {
            "message_id": row["message_id"],
            "intent": row["intent"],
            "draft_reply": results_by_id[row["message_id"]],
        }
        for key, value in out_row.items():
            validate_safe_csv_cell(key, value)
        writer.writerow(out_row)
    return buffer.getvalue()


if __name__ == "__main__":
    import argparse
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description="Generate policy-compliant Pehla Kadam draft replies")
    parser.add_argument(
        "--message-ids",
        help="Optional comma-separated message IDs (defaults to the 10 representative IDs)",
    )
    parser.add_argument("--output-csv", default="draft_replies.csv")
    parser.add_argument("--report", default="reply_generation_report.json")
    args = parser.parse_args()

    try:
        config = load_config(require_api_key=True)
    except ConfigurationError as exc:
        raise SystemExit(str(exc)) from exc

    logger = configure_logger("reply_generation", config.logs_dir / "workflow.log")
    selected_ids = (
        [item.strip() for item in args.message_ids.split(",") if item.strip()]
        if args.message_ids
        else list(DEFAULT_SELECTED_IDS)
    )
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise SystemExit("Selected message IDs must be non-empty and unique")

    with config.data_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        messages = {row["message_id"]: row for row in csv.DictReader(handle)}
    with (config.outputs_dir / "classified_messages.csv").open("r", encoding="utf-8", newline="") as handle:
        intents = {row["message_id"]: row["intent"] for row in csv.DictReader(handle)}

    missing = [message_id for message_id in selected_ids if message_id not in messages or message_id not in intents]
    if missing:
        raise SystemExit(f"Missing selected message or intent: {missing}")

    rows = [
        {
            "message_id": message_id,
            "message": messages[message_id]["message"],
            "intent": intents[message_id],
        }
        for message_id in selected_ids
    ]

    policy_text = config.reply_policy_path.read_text(encoding="utf-8")
    prompt_text = config.reply_prompt_path.read_text(encoding="utf-8")

    generator = GeminiReplyGenerator(
        config.api_key,
        config.model,
        prompt_text,
        logger,
        usage_log_path=config.api_usage_log_path,
        retry_policy=RetryPolicy(
            max_attempts=config.max_attempts,
            backoff_base_seconds=config.backoff_base_seconds,
            max_backoff_seconds=config.max_backoff_seconds,
        ),
        rate_limiter=RateLimiter(min_interval_seconds=config.request_interval_seconds),
    )
    results, usage = generator.generate_batch(rows, policy_text)

    results_by_id = {row["message_id"]: row["draft_reply"] for row in results}
    atomic_write_text(config.outputs_dir / args.output_csv, _format_drafts_csv(rows, results_by_id))

    report = {
        "stage": 5,
        "scope": f"{len(selected_ids)}_selected_draft_replies",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "selected_message_ids": selected_ids,
        "generated_reply_count": len(results),
        "usage": usage,
    }
    atomic_write_json(config.outputs_dir / args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
