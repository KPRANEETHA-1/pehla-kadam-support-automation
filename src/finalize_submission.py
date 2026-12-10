from __future__ import annotations

if __name__ == "__main__" and __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ALLOWED_INTENT_SET as ALLOWED_INTENTS, PROJECT_ROOT as ROOT, load_config
from src.reply_validator import validate_reply, validate_safe_csv_cell
from src.runtime import atomic_write_json, atomic_write_text
from src.validator import validate_full_classifications

DEFAULT_STANDARD_INPUT_RATE_PER_1M = 0.30
DEFAULT_STANDARD_OUTPUT_RATE_PER_1M = 2.50
DEFAULT_REPLIES_PER_1000_ASSUMPTION = 50
DEFAULT_PRICING_REFERENCE = "https://ai.google.dev/gemini-api/docs/pricing"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_usage_ledger(usage_log_path: Path) -> dict[str, Any]:
    """Summarize append-only logs/api_usage.jsonl by successful vs failed attempts."""
    if not usage_log_path.exists():
        return {
            "ledger_present": False,
            "path": str(usage_log_path),
            "total_attempts": 0,
            "successful_attempts": 0,
            "failed_attempts": 0,
            "attempts_with_missing_usage": 0,
            "successful_tokens": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "failed_attempts_with_recorded_tokens": {
                "count": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            "by_stage": {},
        }

    records: list[dict[str, Any]] = []
    for raw_line in usage_log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))

    succ_tokens = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    fail_tokens = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    succ_count = 0
    fail_count = 0
    missing_usage_count = 0
    fail_with_tokens_count = 0
    by_stage: dict[str, dict[str, int]] = {}

    for rec in records:
        stage = str(rec.get("stage", "unknown"))
        stage_bucket = by_stage.setdefault(
            stage,
            {
                "total_attempts": 0,
                "successful_attempts": 0,
                "failed_attempts": 0,
                "recorded_prompt_tokens": 0,
                "recorded_output_tokens": 0,
                "recorded_total_tokens": 0,
            },
        )
        stage_bucket["total_attempts"] += 1

        prompt_tok = rec.get("prompt_tokens")
        output_tok = rec.get("output_tokens")
        total_tok = rec.get("total_tokens")
        has_usage = any(val is not None for val in (prompt_tok, output_tok, total_tok))
        if not has_usage:
            missing_usage_count += 1

        p_val = int(prompt_tok or 0)
        o_val = int(output_tok or 0)
        t_val = int(total_tok if total_tok is not None else (p_val + o_val))

        if rec.get("status") == "success":
            succ_count += 1
            stage_bucket["successful_attempts"] += 1
            succ_tokens["prompt_tokens"] += p_val
            succ_tokens["output_tokens"] += o_val
            succ_tokens["total_tokens"] += t_val
        else:
            fail_count += 1
            stage_bucket["failed_attempts"] += 1
            if has_usage:
                fail_with_tokens_count += 1
                fail_tokens["prompt_tokens"] += p_val
                fail_tokens["output_tokens"] += o_val
                fail_tokens["total_tokens"] += t_val

        stage_bucket["recorded_prompt_tokens"] += p_val
        stage_bucket["recorded_output_tokens"] += o_val
        stage_bucket["recorded_total_tokens"] += t_val

    return {
        "ledger_present": True,
        "path": str(usage_log_path),
        "total_attempts": len(records),
        "successful_attempts": succ_count,
        "failed_attempts": fail_count,
        "attempts_with_missing_usage": missing_usage_count,
        "successful_tokens": succ_tokens,
        "failed_attempts_with_recorded_tokens": {
            "count": fail_with_tokens_count,
            **fail_tokens,
        },
        "by_stage": by_stage,
    }


def _extract_report_usage(report: dict[str, Any] | None, label: str) -> dict[str, int]:
    if not report or not isinstance(report.get("usage"), dict):
        raise ValueError(f"Missing usage metadata in {label}")
    usage = report["usage"]
    prompt_tokens = int(usage["prompt_tokens"])
    output_tokens = int(usage["output_tokens"])
    total_tokens = int(usage.get("total_tokens", prompt_tokens + output_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _format_final_csv(final_rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["message_id", "intent", "draft_reply"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(final_rows)
    return buffer.getvalue()


def finalize_submission(
    *,
    source_csv_path: Path,
    classified_csv_path: Path,
    drafts_csv_path: Path,
    classification_report_path: Path,
    reply_report_path: Path,
    pilot_report_paths: list[Path],
    usage_log_path: Path,
    output_csv_path: Path,
    cost_report_path: Path,
    standard_input_rate: float = DEFAULT_STANDARD_INPUT_RATE_PER_1M,
    standard_output_rate: float = DEFAULT_STANDARD_OUTPUT_RATE_PER_1M,
    replies_per_1000_assumption: int = DEFAULT_REPLIES_PER_1000_ASSUMPTION,
    pricing_reference: str = DEFAULT_PRICING_REFERENCE,
) -> dict[str, Any]:
    """Validate outputs, guard against CSV formula injection, and compute dynamic cost report."""
    source_rows = load_csv(source_csv_path)
    classified_rows = load_csv(classified_csv_path)
    draft_rows = load_csv(drafts_csv_path)

    classified = validate_full_classifications(source_rows, classified_rows)
    source_ids = [row["message_id"] for row in source_rows]
    source_by_id = {row["message_id"]: row for row in source_rows}

    draft_ids = [row["message_id"] for row in draft_rows]
    if len(set(draft_ids)) != len(draft_ids):
        raise ValueError("Duplicate draft reply message_id values")
    unknown_drafts = [msg_id for msg_id in draft_ids if msg_id not in source_by_id]
    if unknown_drafts:
        raise ValueError(f"Draft reply IDs not present in source CSV: {unknown_drafts}")

    drafts_by_id = {row["message_id"]: row for row in draft_rows}
    final_rows: list[dict[str, str]] = []

    for message_id in source_ids:
        intent = classified[message_id]
        if intent not in ALLOWED_INTENTS:
            raise ValueError(f"Invalid intent at {message_id}: {intent}")
        validate_safe_csv_cell("message_id", message_id)
        validate_safe_csv_cell("intent", intent)

        draft_entry = drafts_by_id.get(message_id)
        draft_reply = draft_entry["draft_reply"] if draft_entry else ""
        if draft_entry is not None:
            if not draft_reply.strip():
                raise ValueError(f"Draft reply row for {message_id} is blank")
            if draft_entry["intent"] != intent:
                raise ValueError(f"Draft intent mismatch at {message_id}")
            validate_reply(message_id, intent, source_by_id[message_id]["message"], draft_reply)
        validate_safe_csv_cell("draft_reply", draft_reply)

        final_rows.append({"message_id": message_id, "intent": intent, "draft_reply": draft_reply})

    populated = [row for row in final_rows if row["draft_reply"]]
    blank = [row for row in final_rows if not row["draft_reply"]]
    if len(populated) != len(draft_rows) or len(blank) != len(source_rows) - len(draft_rows):
        raise ValueError("Final populated/blank reply counts do not match source and draft inputs")

    atomic_write_text(output_csv_path, _format_final_csv(final_rows))

    classification_report = load_json_if_exists(classification_report_path)
    reply_report = load_json_if_exists(reply_report_path)
    classification_usage = _extract_report_usage(classification_report, str(classification_report_path))
    reply_usage = _extract_report_usage(reply_report, str(reply_report_path))

    assert classification_report is not None and reply_report is not None
    classification_basis_messages = int(
        classification_report.get("remaining_records_processed")
        or classification_report.get("total_records")
        or len(source_rows)
    )
    if classification_basis_messages <= 0:
        raise ValueError("classification_basis_messages must be positive to extrapolate cost")

    reply_basis_count = int(reply_report.get("generated_reply_count") or len(populated))
    if reply_basis_count <= 0:
        raise ValueError("reply_basis_count must be positive to extrapolate cost")

    classification_per_1000_input = classification_usage["prompt_tokens"] / classification_basis_messages * 1000
    classification_per_1000_output = classification_usage["output_tokens"] / classification_basis_messages * 1000
    reply_per_1000_input = reply_usage["prompt_tokens"] / reply_basis_count * replies_per_1000_assumption
    reply_per_1000_output = reply_usage["output_tokens"] / reply_basis_count * replies_per_1000_assumption

    combined_input = classification_per_1000_input + reply_per_1000_input
    combined_output = classification_per_1000_output + reply_per_1000_output
    input_cost = combined_input / 1_000_000 * standard_input_rate
    output_cost = combined_output / 1_000_000 * standard_output_rate
    standard_cost = input_cost + output_cost

    pilot_usage_separate: dict[str, dict[str, int]] = {}
    pilot_prompt_sum = 0
    pilot_output_sum = 0
    for pilot_path in pilot_report_paths:
        pilot_data = load_json_if_exists(pilot_path)
        if pilot_data and isinstance(pilot_data.get("usage"), dict):
            p_usage = _extract_report_usage(pilot_data, str(pilot_path))
            pilot_usage_separate[pilot_path.stem] = p_usage
            pilot_prompt_sum += p_usage["prompt_tokens"]
            pilot_output_sum += p_usage["output_tokens"]

    known_cls_prompt = classification_usage["prompt_tokens"] + pilot_prompt_sum
    known_cls_output = classification_usage["output_tokens"] + pilot_output_sum
    known_prompt_total = known_cls_prompt + reply_usage["prompt_tokens"]
    known_output_total = known_cls_output + reply_usage["output_tokens"]

    ledger_summary = summarize_usage_ledger(usage_log_path)
    usage_audit = classification_report.get("usage_audit")
    unrecorded_notes: dict[str, Any] = {}
    if isinstance(usage_audit, dict) and isinstance(usage_audit.get("first_full_attempt"), dict):
        first_attempt = usage_audit["first_full_attempt"]
        if first_attempt.get("usage") is None:
            unrecorded_notes["historical_first_incomplete_full_attempt"] = {
                "successful_api_responses": first_attempt.get("successful_api_responses"),
                "failed_api_attempts": first_attempt.get("failed_api_attempts"),
                "usage": None,
                "note": first_attempt.get("usage_note")
                or "Historical partial-run token usage was not persisted and is not invented.",
            }
    if ledger_summary["attempts_with_missing_usage"] > 0:
        unrecorded_notes["ledger_attempts_without_usage_metadata"] = ledger_summary["attempts_with_missing_usage"]

    model_name = str(
        classification_report.get("model")
        or reply_report.get("model")
        or "gemini-3.5-flash-lite"
    )

    cost_report: dict[str, Any] = {
        "currency": "USD",
        "model": model_name,
        "pricing_reference": pricing_reference,
        "pricing_tier": "standard",
        "input_price_per_million_tokens": standard_input_rate,
        "output_price_per_million_tokens": standard_output_rate,
        "scope": "estimated Standard paid-tier cost per 1,000 messages",
        "formula": (
            f"(classification usage scaled from {classification_basis_messages} processed records "
            f"+ reply usage scaled from {reply_basis_count} to {replies_per_1000_assumption} replies) "
            "* standard token rates"
        ),
        "classification_usage_recorded": {
            "messages_processed": classification_basis_messages,
            **classification_usage,
        },
        "classification_per_1000_messages": {
            "input_tokens": round(classification_per_1000_input, 6),
            "output_tokens": round(classification_per_1000_output, 6),
        },
        "reply_usage_recorded": {
            "replies_generated": reply_basis_count,
            **reply_usage,
        },
        "reply_per_1000_messages_assumption": {
            "reply_count": replies_per_1000_assumption,
            "input_tokens": round(reply_per_1000_input, 6),
            "output_tokens": round(reply_per_1000_output, 6),
        },
        "standard_paid_tier_equivalent_per_1000_messages": {
            "input_tokens": round(combined_input, 6),
            "output_tokens": round(combined_output, 6),
            "input_cost_usd": round(input_cost, 12),
            "output_cost_usd": round(output_cost, 12),
            "estimated_total_cost_usd": round(standard_cost, 12),
        },
        "actual_free_tier_expenditure": {
            "billed_cost_usd": 0.0,
            "exact_historical_bill_known": False,
            "note": (
                "Project calls ran under Free Tier quota rules ($0.00 billed under free-tier limits); "
                "paid-tier equivalent is reported separately above and missing historical usage is never invented."
            ),
        },
        "pilot_usage_separate": pilot_usage_separate,
        "known_tracked_project_usage": {
            "classification_and_pilots_prompt_tokens": known_cls_prompt,
            "classification_and_pilots_output_tokens": known_cls_output,
            "reply_generation_prompt_tokens": reply_usage["prompt_tokens"],
            "reply_generation_output_tokens": reply_usage["output_tokens"],
            "known_prompt_tokens": known_prompt_total,
            "known_output_tokens": known_output_total,
            "known_total_tokens": known_prompt_total + known_output_total,
        },
        "api_usage_ledger_summary": ledger_summary,
        "unrecorded_usage": unrecorded_notes,
        "validation": {
            "source_rows": len(source_rows),
            "final_rows": len(final_rows),
            "unique_message_ids": len({row["message_id"] for row in final_rows}),
            "populated_draft_replies": len(populated),
            "blank_draft_replies": len(blank),
            "invalid_intents": 0,
            "formula_injection_violations": 0,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    atomic_write_json(cost_report_path, cost_report)
    return cost_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate, merge, and calculate Pehla Kadam submission costs")
    parser.add_argument("--source-csv", type=Path, default=None)
    parser.add_argument("--classified-csv", type=Path, default=None)
    parser.add_argument("--drafts-csv", type=Path, default=None)
    parser.add_argument("--classification-report", type=Path, default=None)
    parser.add_argument("--reply-report", type=Path, default=None)
    parser.add_argument("--usage-log", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--cost-report", type=Path, default=None)
    parser.add_argument("--input-rate", type=float, default=DEFAULT_STANDARD_INPUT_RATE_PER_1M)
    parser.add_argument("--output-rate", type=float, default=DEFAULT_STANDARD_OUTPUT_RATE_PER_1M)
    parser.add_argument("--replies-per-1000", type=int, default=DEFAULT_REPLIES_PER_1000_ASSUMPTION)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(ROOT, require_api_key=False)

    output_csv_path = args.output_csv or (config.outputs_dir / "final_output.csv")
    cost_report_path = args.cost_report or (config.outputs_dir / "cost_report.json")

    cost_report = finalize_submission(
        source_csv_path=args.source_csv or config.data_csv_path,
        classified_csv_path=args.classified_csv or (config.outputs_dir / "classified_messages.csv"),
        drafts_csv_path=args.drafts_csv or (config.outputs_dir / "draft_replies.csv"),
        classification_report_path=args.classification_report or (config.outputs_dir / "classification_report.json"),
        reply_report_path=args.reply_report or (config.outputs_dir / "reply_generation_report.json"),
        pilot_report_paths=[
            config.outputs_dir / "pilot_report.json",
            config.outputs_dir / "second_pilot_report.json",
        ],
        usage_log_path=args.usage_log or config.api_usage_log_path,
        output_csv_path=output_csv_path,
        cost_report_path=cost_report_path,
        standard_input_rate=args.input_rate,
        standard_output_rate=args.output_rate,
        replies_per_1000_assumption=args.replies_per_1000,
    )

    print(
        json.dumps(
            {
                "final_output": str(output_csv_path),
                "cost_report": str(cost_report_path),
                "validation": cost_report["validation"],
                "standard_paid_tier_equivalent_per_1000_messages": cost_report[
                    "standard_paid_tier_equivalent_per_1000_messages"
                ],
                "actual_free_tier_expenditure": cost_report["actual_free_tier_expenditure"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
