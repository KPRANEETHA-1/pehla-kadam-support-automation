import csv
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from src.config import AppConfig
from src.main import run_classification
from src.runtime import load_checkpoint


class FakeResponse:
    def __init__(self, payload: dict, prompt_tokens: int = 100, output_tokens: int = 30) -> None:
        self.text = json.dumps(payload)
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        )


class FailOnBatchClient:
    def __init__(self, *, fail_batch_id: str | None = None, fail_exc: Exception | None = None) -> None:
        self.fail_batch_id = fail_batch_id
        self.fail_exc = fail_exc
        self.submitted_batches: list[tuple[str, list[str]]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config) -> FakeResponse:
        input_json = contents.split("Input JSON:\n", 1)[1].split(" Previous response", 1)[0]
        payload = json.loads(input_json)
        batch_id = payload["batch_id"]
        ids = [item["message_id"] for item in payload["messages"]]
        self.submitted_batches.append((batch_id, ids))

        if self.fail_batch_id == batch_id and self.fail_exc is not None:
            raise self.fail_exc

        return FakeResponse(
            {
                "batch_id": batch_id,
                "results": [{"message_id": msg_id, "intent": "price_question"} for msg_id in ids],
            }
        )


def _make_config(tmp_path: Path, row_count: int = 12) -> AppConfig:
    data_dir = tmp_path / "data"
    prompts_dir = tmp_path / "prompts"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"
    data_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)

    csv_lines = ["message_id,received_at,message"]
    for idx in range(1, row_count + 1):
        csv_lines.append(f"M{idx:03d},2026-11-01 10:00,Test support message {idx}")
    data_csv = data_dir / "messages.csv"
    data_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    policy_path = data_dir / "reply_policy.txt"
    policy_path.write_text("Policy text", encoding="utf-8")

    overrides_path = data_dir / "intent_overrides.json"
    overrides_path.write_text(
        json.dumps(
            {
                "overrides": {
                    "M002": {
                        "intent": "course_access",
                        "reason": "Explicitly approved test override",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    cls_prompt = prompts_dir / "classification_prompt.txt"
    cls_prompt.write_text("Classify these messages.", encoding="utf-8")
    rep_prompt = prompts_dir / "reply_generation_prompt.txt"
    rep_prompt.write_text("Draft replies.", encoding="utf-8")

    return AppConfig(
        api_key="dummy-key",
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
        batch_size=5,
        request_interval_seconds=0.0,
        max_attempts=2,
        backoff_base_seconds=0.0,
        max_backoff_seconds=0.0,
    )


def _silent_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    return logger


def test_checkpoint_recovery_prevents_duplicate_processing_and_records_usage(tmp_path):
    cfg = _make_config(tmp_path, row_count=12)
    logger = _silent_logger("orch_resume")

    # Run 1: override covers M002 -> 11 pending rows -> batches of 5, 5, 1.
    # Batch 2 fails with 503 after retries, while batch 1 (5 rows) is checkpointed immediately.
    client_run1 = FailOnBatchClient(
        fail_batch_id="full-002",
        fail_exc=RuntimeError("503 service unavailable"),
    )
    code1, report1 = run_classification(
        cfg,
        logger,
        mode="full",
        batch_id_prefix="full",
        batch_size=5,
        client=client_run1,
        sleep_fn=lambda _: None,
    )
    assert code1 == 1
    assert report1 is None
    assert not (cfg.outputs_dir / "classified_messages.csv").exists()

    # Batch 1 completed + M002 override were saved atomically to the checkpoint.
    checkpoint = load_checkpoint(cfg.checkpoint_path)
    assert sorted(checkpoint) == ["M001", "M002", "M003", "M004", "M005", "M006"]
    assert checkpoint["M002"]["intent"] == "course_access"

    # Run 2: restart resumes strictly from pending IDs (M007..M012) without duplicating M001..M006.
    client_run2 = FailOnBatchClient()
    code2, report2 = run_classification(
        cfg,
        logger,
        mode="full",
        batch_id_prefix="full",
        batch_size=5,
        client=client_run2,
        sleep_fn=lambda _: None,
    )
    assert code2 == 0
    assert report2 is not None
    assert report2["total_records"] == 12
    assert report2["preexisting_records_reused"] == 6
    assert report2["remaining_records_processed"] == 6
    assert [ids for _, ids in client_run2.submitted_batches] == [
        ["M007", "M008", "M009", "M010", "M011"],
        ["M012"],
    ]

    with (cfg.outputs_dir / "classified_messages.csv").open("r", encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert [row["message_id"] for row in exported] == [f"M{i:03d}" for i in range(1, 13)]
    assert exported[1]["intent"] == "course_access"

    # Run 3: re-running --full after completion is idempotent (0 API calls).
    client_run3 = FailOnBatchClient()
    code3, report3 = run_classification(
        cfg,
        logger,
        mode="full",
        batch_id_prefix="full",
        batch_size=5,
        client=client_run3,
        sleep_fn=lambda _: None,
    )
    assert code3 == 0
    assert report3 is not None
    assert client_run3.submitted_batches == []
    assert report3["remaining_records_processed"] == 0

    # Verify append-only usage ledger recorded Run 1 (1 success + 2 failed retries) + Run 2 (2 successes).
    usage_records = [
        json.loads(line)
        for line in cfg.api_usage_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["status"] for r in usage_records] == [
        "success",
        "transient_error",
        "transient_error",
        "success",
        "success",
    ]


def test_documented_overrides_are_not_silent_and_can_be_disabled(tmp_path):
    cfg = _make_config(tmp_path, row_count=4)
    logger = _silent_logger("orch_no_override")
    client = FailOnBatchClient()

    code, report = run_classification(
        cfg,
        logger,
        mode="full",
        batch_id_prefix="full",
        batch_size=5,
        apply_overrides=False,
        client=client,
        sleep_fn=lambda _: None,
    )
    assert code == 0
    assert report is not None
    assert report["applied_overrides"] == []
    assert client.submitted_batches == [("full", ["M001", "M002", "M003", "M004"])]

    with (cfg.outputs_dir / "classified_messages.csv").open("r", encoding="utf-8", newline="") as handle:
        exported = {row["message_id"]: row["intent"] for row in csv.DictReader(handle)}
    assert exported["M002"] == "price_question"
