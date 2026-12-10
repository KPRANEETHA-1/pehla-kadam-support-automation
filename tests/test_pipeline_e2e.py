import csv
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import AppConfig
from src.finalize_submission import finalize_submission
from src.main import run_classification
from src.reply_generator import GeminiReplyGenerator
from src.reply_validator import ReplyValidationError
from src.runtime import RetryPolicy, atomic_write_json, atomic_write_text


class FakeResponse:
    def __init__(self, text: str, prompt_tokens: int = 120, output_tokens: int = 40) -> None:
        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        )


class PipelineFakeClient:
    def __init__(self, *, mode: str) -> None:
        self.mode = mode
        self.models = self

    def generate_content(self, *, model: str, contents: str, config) -> FakeResponse:
        input_json = contents.split("Input JSON:\n", 1)[1].split(" Previous response", 1)[0]
        payload = json.loads(input_json)
        if self.mode == "classify":
            intent_map = {
                "M001": "price_question",
                "M002": "job_guarantee_question",
                "M003": "login_issue",
                "M004": "stop_messages",
                "M005": "refund_request",
            }
            return FakeResponse(
                json.dumps(
                    {
                        "batch_id": payload["batch_id"],
                        "results": [
                            {"message_id": item["message_id"], "intent": intent_map[item["message_id"]]}
                            for item in payload["messages"]
                        ],
                    }
                ),
                prompt_tokens=150,
                output_tokens=45,
            )

        replies = {
            "M001": "Har course ka price Rs 249 hai (Data Analytics Pro Rs 1,499 hai). Filhal koi discount ya EMI available nahi hai.",
            "M004": "You are unsubscribed.",
        }
        return FakeResponse(
            json.dumps(
                {
                    "results": [
                        {"message_id": item["message_id"], "draft_reply": replies[item["message_id"]]}
                        for item in payload["messages"]
                    ]
                }
            ),
            prompt_tokens=200,
            output_tokens=50,
        )


def test_full_offline_pipeline_from_csv_to_dynamic_cost_report(tmp_path):
    data_dir = tmp_path / "data"
    prompts_dir = tmp_path / "prompts"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"
    data_dir.mkdir()
    prompts_dir.mkdir()

    data_csv = data_dir / "messages.csv"
    data_csv.write_text(
        "message_id,received_at,message\n"
        "M001,2026-11-01 09:00,Pls reply price kya hai spoken english ka\n"
        "M002,2026-11-01 09:05,do you give placement guarantee\n"
        "M003,2026-11-01 09:10,cannot login\n"
        "M004,2026-11-01 09:15,STOP\n"
        "M005,2026-11-01 09:20,refund process\n",
        encoding="utf-8",
    )
    policy_path = data_dir / "reply_policy.txt"
    policy_path.write_text("Policy rules", encoding="utf-8")
    overrides_path = data_dir / "intent_overrides.json"
    overrides_path.write_text('{"overrides": {}}', encoding="utf-8")
    cls_prompt = prompts_dir / "classification_prompt.txt"
    cls_prompt.write_text("Classify", encoding="utf-8")
    rep_prompt = prompts_dir / "reply_generation_prompt.txt"
    rep_prompt.write_text("Reply", encoding="utf-8")

    cfg = AppConfig(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        root_dir=tmp_path,
        data_csv_path=data_csv,
        reply_policy_path=policy_path,
        overrides_path=overrides_path,
        prompts_dir=prompts_dir,
        outputs_dir=outputs_dir,
        logs_dir=logs_dir,
        classification_prompt_path=cls_prompt,
        reply_prompt_path=rep_prompt,
        api_usage_log_path=logs_dir / "api_usage.jsonl",
        checkpoint_path=outputs_dir / "checkpoints" / "classification_checkpoint.json",
        batch_size=3,
        request_interval_seconds=0.0,
        max_attempts=2,
        backoff_base_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    logger = logging.getLogger("e2e_test")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())

    # 1. Classify 5 messages across 2 batches (3 + 2)
    exit_code, cls_report = run_classification(
        cfg,
        logger,
        mode="full",
        batch_id_prefix="e2e",
        batch_size=3,
        client=PipelineFakeClient(mode="classify"),
        sleep_fn=lambda _: None,
    )
    assert exit_code == 0
    assert cls_report is not None
    assert cls_report["total_records"] == 5
    assert cls_report["usage"] == {"prompt_tokens": 300, "output_tokens": 90, "total_tokens": 390}

    # 2. Generate 2 replies for M001 and M004
    gen = GeminiReplyGenerator(
        "dummy",
        cfg.model,
        "Reply",
        logger,
        client=PipelineFakeClient(mode="reply"),
        usage_log_path=cfg.api_usage_log_path,
        retry_policy=RetryPolicy(max_attempts=2, transient_base_seconds=0.0, jitter_ratio=0.0),
        sleep_fn=lambda _: None,
    )
    reply_rows = [
        {"message_id": "M001", "message": "Pls reply price kya hai spoken english ka", "intent": "price_question"},
        {"message_id": "M004", "message": "STOP", "intent": "stop_messages"},
    ]
    drafts, reply_usage = gen.generate_batch(reply_rows, "Policy")
    drafts_csv = outputs_dir / "draft_replies.csv"
    atomic_write_text(
        drafts_csv,
        "message_id,intent,draft_reply\n"
        + "\n".join(
            f"{d['message_id']},{next(r['intent'] for r in reply_rows if r['message_id'] == d['message_id'])},\"{d['draft_reply']}\""
            for d in drafts
        )
        + "\n",
    )
    reply_report_path = outputs_dir / "reply_generation_report.json"
    atomic_write_json(
        reply_report_path,
        {"generated_reply_count": len(drafts), "model": cfg.model, "usage": reply_usage},
    )

    # 3. Finalize dynamically (no hardcoded 200 or 10 or hardcoded tokens)
    final_csv = outputs_dir / "final_output.csv"
    cost_report_path = outputs_dir / "cost_report.json"
    cost_report = finalize_submission(
        source_csv_path=data_csv,
        classified_csv_path=outputs_dir / "classified_messages.csv",
        drafts_csv_path=drafts_csv,
        classification_report_path=outputs_dir / "classification_report.json",
        reply_report_path=reply_report_path,
        pilot_report_paths=[],
        usage_log_path=cfg.api_usage_log_path,
        output_csv_path=final_csv,
        cost_report_path=cost_report_path,
    )

    assert cost_report["validation"] == {
        "source_rows": 5,
        "final_rows": 5,
        "unique_message_ids": 5,
        "populated_draft_replies": 2,
        "blank_draft_replies": 3,
        "invalid_intents": 0,
        "formula_injection_violations": 0,
    }
    # Dynamic token checks: 300 prompt / 5 rows * 1000 = 60,000; 200 prompt / 2 replies * 50 = 5,000 -> 65,000
    assert cost_report["standard_paid_tier_equivalent_per_1000_messages"]["input_tokens"] == 65000.0
    assert cost_report["actual_free_tier_expenditure"]["billed_cost_usd"] == 0.0
    assert cost_report["api_usage_ledger_summary"]["successful_attempts"] == 3
    assert cost_report["api_usage_ledger_summary"]["failed_attempts"] == 0

    with final_csv.open("r", encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert [row["message_id"] for row in exported] == ["M001", "M002", "M003", "M004", "M005"]
    assert sum(1 for row in exported if row["draft_reply"]) == 2


def test_finalize_submission_rejects_formula_injection_in_draft_csv(tmp_path):
    data_csv = tmp_path / "messages.csv"
    data_csv.write_text("message_id,received_at,message\nM004,2026-11-01,STOP\n", encoding="utf-8")
    cls_csv = tmp_path / "classified.csv"
    cls_csv.write_text("message_id,intent\nM004,stop_messages\n", encoding="utf-8")
    drafts_csv = tmp_path / "drafts.csv"
    drafts_csv.write_text('message_id,intent,draft_reply\nM004,stop_messages,"=HYPERLINK(""http://bad"") unsubscribed"\n', encoding="utf-8")
    cls_rep = tmp_path / "cls_rep.json"
    cls_rep.write_text('{"remaining_records_processed": 1, "usage": {"prompt_tokens": 10, "output_tokens": 5}}', encoding="utf-8")
    rep_rep = tmp_path / "rep_rep.json"
    rep_rep.write_text('{"generated_reply_count": 1, "usage": {"prompt_tokens": 10, "output_tokens": 5}}', encoding="utf-8")

    with pytest.raises(ReplyValidationError, match="formula"):
        finalize_submission(
            source_csv_path=data_csv,
            classified_csv_path=cls_csv,
            drafts_csv_path=drafts_csv,
            classification_report_path=cls_rep,
            reply_report_path=rep_rep,
            pilot_report_paths=[],
            usage_log_path=tmp_path / "missing.jsonl",
            output_csv_path=tmp_path / "final.csv",
            cost_report_path=tmp_path / "cost.json",
        )
