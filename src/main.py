from __future__ import annotations

if __name__ == "__main__" and __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import csv
import io
import json
import logging
import random
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.classifier import GeminiClassifier
from src.config import (
    ALLOWED_INTENT_SET as ALLOWED_INTENTS,
    PROJECT_ROOT as ROOT,
    AppConfig,
    ConfigurationError,
    configure_logger,
    load_config,
)
from src.data_loader import create_batches, load_messages
from src.reply_validator import validate_safe_csv_cell
from src.runtime import (
    PermanentAPIError,
    RateLimiter,
    RetryPolicy,
    atomic_write_json,
    atomic_write_text,
    load_checkpoint,
    load_intent_overrides,
    save_checkpoint,
)
from src.validator import ValidationError, restore_original_order


def _csv_text(fieldnames: list[str], rows: list[dict[str, str]]) -> str:
    for row in rows:
        for field in fieldnames:
            validate_safe_csv_cell(field, row.get(field, ""))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_pilot_csv(
    results: list[dict[str, str]],
    output_path: Path,
    source_rows: list[dict[str, str]] | None = None,
) -> None:
    if source_rows is None:
        fieldnames = ["message_id", "intent"]
        output_rows = results
    else:
        fieldnames = ["message_id", "original_message", "predicted_intent"]
        intents = {row["message_id"]: row["intent"] for row in results}
        output_rows = [
            {
                "message_id": row["message_id"],
                "original_message": row["message"],
                "predicted_intent": intents[row["message_id"]],
            }
            for row in source_rows
        ]
    atomic_write_text(output_path, _csv_text(fieldnames, output_rows))


def write_classified_messages(rows: list[dict[str, str]], output_path: Path) -> None:
    atomic_write_text(output_path, _csv_text(["message_id", "intent"], rows))


def load_pilot_classifications(outputs_dir: Path) -> dict[str, str]:
    """Load optional pilot classification CSVs if present without silent overrides."""
    pilot: dict[str, str] = {}
    pilot_files = (
        (outputs_dir / "classification_pilot.csv", "intent"),
        (outputs_dir / "classification_second_pilot.csv", "predicted_intent"),
    )
    for path, intent_col in pilot_files:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                message_id = row["message_id"].strip()
                intent = row[intent_col].strip()
                if intent not in ALLOWED_INTENTS:
                    raise ValidationError(f"Invalid intent {intent!r} in {path.name} for {message_id}")
                pilot[message_id] = intent
    return pilot


def apply_documented_overrides(
    known_results: dict[str, dict[str, Any]],
    overrides_path: Path,
    logger: logging.Logger,
    *,
    valid_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """Apply explicit documented intent overrides and log every change."""
    overrides = load_intent_overrides(overrides_path)
    applied: list[dict[str, str]] = []
    now = datetime.now(timezone.utc).isoformat()
    for message_id, entry in overrides.items():
        if valid_ids is not None and message_id not in valid_ids:
            continue
        previous = known_results.get(message_id, {}).get("intent")
        known_results[message_id] = {
            "intent": entry["intent"],
            "source": "documented_override",
            "batch_id": None,
            "updated_at": now,
            "reason": entry["reason"],
        }
        logger.info(
            "override_applied message_id=%s previous_intent=%s new_intent=%s reason=%s",
            message_id,
            previous,
            entry["intent"],
            entry["reason"],
        )
        applied.append(
            {
                "message_id": message_id,
                "previous_intent": str(previous) if previous is not None else "",
                "intent": entry["intent"],
                "reason": entry["reason"],
            }
        )
    return applied


def run_classification(
    config: AppConfig,
    logger: logging.Logger,
    *,
    mode: str = "pilot",
    batch_id_prefix: str = "pilot-batch-001",
    batch_size: int | None = None,
    pilot_size: int = 10,
    message_ids: list[str] | None = None,
    output_csv: str = "classification_pilot.csv",
    report_name: str = "pilot_report.json",
    reuse_pilots: bool = True,
    apply_overrides: bool = True,
    overrides_path: Path | None = None,
    checkpoint_path: Path | None = None,
    force: bool = False,
    client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> tuple[int, dict[str, Any] | None]:
    """Execute pilot, selected-ID, or resumable full classification."""
    effective_batch_size = batch_size if batch_size is not None else config.batch_size
    if effective_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if pilot_size <= 0:
        raise ValueError("pilot_size must be positive")

    rows = load_messages(config.data_csv_path)
    run_id = uuid.uuid4().hex[:12]
    active_checkpoint_path = checkpoint_path or config.checkpoint_path
    active_overrides_path = overrides_path or config.overrides_path

    known_results: dict[str, dict[str, Any]] = {}
    applied_overrides: list[dict[str, str]] = []
    preexisting_count = 0

    if mode == "full":
        if reuse_pilots and not force:
            for msg_id, intent in load_pilot_classifications(config.outputs_dir).items():
                known_results[msg_id] = {
                    "intent": intent,
                    "source": "pilot_csv",
                    "batch_id": None,
                    "updated_at": None,
                }
        if not force:
            checkpoint_entries = load_checkpoint(active_checkpoint_path)
            known_results.update(checkpoint_entries)
        if apply_overrides:
            valid_ids = {row["message_id"] for row in rows}
            applied_overrides = apply_documented_overrides(
                known_results,
                active_overrides_path,
                logger,
                valid_ids=valid_ids,
            )
        preexisting_count = len(known_results)
        target_rows = [row for row in rows if row["message_id"] not in known_results]
        scope = f"full_dataset_{len(rows)}_messages"
    elif mode == "message_ids":
        requested_ids = list(message_ids or [])
        if not requested_ids:
            logger.error("selected pilot must contain at least one message ID")
            return 2, None
        if len(set(requested_ids)) != len(requested_ids):
            logger.error("selected pilot contains duplicate message IDs")
            return 2
        rows_by_id = {row["message_id"]: row for row in rows}
        unknown_ids = [msg_id for msg_id in requested_ids if msg_id not in rows_by_id]
        if unknown_ids:
            logger.error("unknown message IDs: %s", unknown_ids)
            return 2
        target_rows = [rows_by_id[msg_id] for msg_id in requested_ids]
        scope = f"selected_validation_{len(target_rows)}_messages"
    else:
        target_rows = rows[:pilot_size]
        scope = f"pilot_{len(target_rows)}_messages"

    batches = create_batches(target_rows, batch_size=effective_batch_size)
    prompt = config.classification_prompt_path.read_text(encoding="utf-8")
    retry_policy = RetryPolicy(
        max_attempts=config.max_attempts,
        backoff_base_seconds=config.backoff_base_seconds,
        max_backoff_seconds=config.max_backoff_seconds,
    )
    rate_limiter = RateLimiter(
        min_interval_seconds=config.request_interval_seconds,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    )
    classifier = GeminiClassifier(
        api_key=config.api_key,
        model=config.model,
        prompt=prompt,
        logger=logger,
        client=client,
        usage_log_path=config.api_usage_log_path,
        retry_policy=retry_policy,
        rate_limiter=rate_limiter,
        run_id=run_id,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
        jitter_fn=jitter_fn,
    )

    all_new_results: list[dict[str, str]] = []
    total_usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    batch_reports: list[dict[str, Any]] = []
    aborted_error: str | None = None

    for batch_number, batch in enumerate(batches, start=1):
        batch_id = batch_id_prefix if len(batches) == 1 else f"{batch_id_prefix}-{batch_number:03d}"
        submitted_ids = [row["message_id"] for row in batch]
        try:
            payload, usage = classifier.classify_batch(batch_id, batch)
            batch_results = restore_original_order(payload, submitted_ids)
            all_new_results.extend(batch_results)
            for key in total_usage:
                total_usage[key] += usage[key]
            batch_reports.append(
                {
                    "batch_id": batch_id,
                    "status": "success",
                    "message_count": len(batch),
                    "usage": usage,
                }
            )
            if mode == "full":
                now = datetime.now(timezone.utc).isoformat()
                for item in batch_results:
                    known_results[item["message_id"]] = {
                        "intent": item["intent"],
                        "source": "api",
                        "batch_id": batch_id,
                        "updated_at": now,
                    }
                save_checkpoint(
                    active_checkpoint_path,
                    known_results,
                    model=config.model,
                    run_id=run_id,
                )
        except PermanentAPIError as exc:
            logger.error("batch=%s status=permanent_error error=%s", batch_id, type(exc).__name__)
            batch_reports.append(
                {
                    "batch_id": batch_id,
                    "status": "permanent_error",
                    "message_count": len(batch),
                    "error_type": type(exc).__name__,
                }
            )
            aborted_error = type(exc).__name__
            break
        except Exception as exc:
            logger.error("batch=%s status=failed error=%s", batch_id, type(exc).__name__)
            batch_reports.append(
                {
                    "batch_id": batch_id,
                    "status": "failed",
                    "message_count": len(batch),
                    "error_type": type(exc).__name__,
                }
            )
            aborted_error = type(exc).__name__
            break

    if mode == "full":
        if aborted_error is not None:
            logger.error(
                "full classification paused due to %s; checkpoint preserved at %s (%d/%d completed)",
                aborted_error,
                active_checkpoint_path,
                len(known_results),
                len(rows),
            )
            return 1, None

        final_results: list[dict[str, str]] = []
        for source_row in rows:
            message_id = source_row["message_id"]
            entry = known_results.get(message_id)
            intent = entry["intent"] if entry else None
            if intent is None:
                logger.error("missing classification for message_id=%s", message_id)
            elif intent not in ALLOWED_INTENTS:
                logger.error("invalid intent for message_id=%s: %s", message_id, intent)
            else:
                final_results.append({"message_id": message_id, "intent": intent})

        source_ids = [row["message_id"] for row in rows]
        final_ids = [row["message_id"] for row in final_results]
        if (
            len(final_results) != len(rows)
            or len(set(final_ids)) != len(rows)
            or Counter(final_ids) != Counter(source_ids)
        ):
            logger.error("full classification completeness validation failed")
            return 1, None

        write_classified_messages(final_results, config.outputs_dir / "classified_messages.csv")
        distribution = dict(sorted(Counter(row["intent"] for row in final_results).items()))
        report = {
            "stage": 4,
            "run_id": run_id,
            "scope": scope,
            "run_at": datetime.now(timezone.utc).isoformat(),
            "model": config.model,
            "batch_size": effective_batch_size,
            "preexisting_records_reused": preexisting_count,
            "remaining_records_processed": len(all_new_results),
            "total_records": len(final_results),
            "applied_overrides": applied_overrides,
            "intent_distribution": distribution,
            "usage": total_usage,
            "batches": batch_reports,
        }
        atomic_write_json(config.outputs_dir / "classification_report.json", report)
        return 0, report

    if aborted_error is None and len(all_new_results) == len(target_rows):
        write_pilot_csv(
            all_new_results,
            config.outputs_dir / output_csv,
            source_rows=target_rows if mode == "message_ids" else None,
        )

    report = {
        "stage": 3,
        "run_id": run_id,
        "scope": scope,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "batch_size": effective_batch_size,
        "selected_message_ids": [row["message_id"] for row in target_rows] if mode == "message_ids" else None,
        "total_input_records": len(target_rows),
        "classified_records": len(all_new_results),
        "usage": total_usage,
        "batches": batch_reports,
    }
    atomic_write_json(config.outputs_dir / report_name, report)
    exit_code = 0 if (aborted_error is None and len(all_new_results) == len(target_rows)) else 1
    return exit_code, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pehla Kadam support message classifier")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--pilot", action="store_true", help="Process the first N messages only (default)")
    mode_group.add_argument("--message-ids", help="Comma-separated IDs for a selected validation batch")
    mode_group.add_argument("--full", action="store_true", help="Classify all pending messages with checkpoint resume")
    parser.add_argument("--batch-id", default="pilot-batch-001")
    parser.add_argument("--batch-size", type=int, default=None, help="Override configured batch size")
    parser.add_argument("--pilot-size", type=int, default=10, help="Number of messages in --pilot mode")
    parser.add_argument("--output-csv", default="classification_pilot.csv")
    parser.add_argument("--report", default="pilot_report.json")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoint and pilot CSVs")
    parser.add_argument("--no-reuse-pilots", action="store_true", help="Do not seed --full from pilot CSVs")
    parser.add_argument("--no-overrides", action="store_true", help="Do not apply documented intent overrides")
    parser.add_argument("--overrides-file", type=Path, default=None, help="Path to documented intent overrides JSON")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        config = load_config(ROOT, require_api_key=True)
    except ConfigurationError as exc:
        logger = configure_logger("pehla_kadam", ROOT / "logs" / "workflow.log")
        logger.error("configuration_error=%s", exc)
        print("Set a valid GEMINI_API_KEY in .env. Obtain a key from https://aistudio.google.com/app/apikey")
        return 2

    logger = configure_logger("pehla_kadam", config.logs_dir / "workflow.log")
    if args.full:
        mode = "full"
        requested_ids = None
    elif args.message_ids:
        mode = "message_ids"
        requested_ids = [item.strip() for item in args.message_ids.split(",") if item.strip()]
    else:
        mode = "pilot"
        requested_ids = None

    exit_code, report = run_classification(
        config,
        logger,
        mode=mode,
        batch_id_prefix=args.batch_id,
        batch_size=args.batch_size,
        pilot_size=args.pilot_size,
        message_ids=requested_ids,
        output_csv=args.output_csv,
        report_name=args.report,
        reuse_pilots=not args.no_reuse_pilots,
        apply_overrides=not args.no_overrides,
        overrides_path=args.overrides_file,
        force=args.force,
    )
    if report is not None:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
