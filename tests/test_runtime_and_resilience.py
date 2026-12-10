import json
import logging
from types import SimpleNamespace

import pytest

from src.classifier import GeminiClassifier
from src.data_loader import create_batches, load_messages
from src.reply_generator import GeminiReplyGenerator
from src.runtime import (
    PermanentAPIError,
    RateLimiter,
    RetryPolicy,
    atomic_write_text,
    classify_api_error,
    load_intent_overrides,
    parse_retry_delay_seconds,
)


class FakeStatusError(Exception):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class FakeResponse:
    def __init__(self, text: str | None, prompt_tokens: int = 100, output_tokens: int = 40) -> None:
        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        )


class SequenceClient:
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config) -> FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _silent_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    return logger


def test_data_loader_supports_arbitrary_dataset_sizes(tmp_path):
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text(
        "\ufeffmessage_id,received_at,message\n"
        "M001,2026-11-01 10:00,Price kya hai\n"
        "M002,2026-11-01 10:05,OTP nahi aa raha\n"
        "M003,2026-11-01 10:10,STOP\n",
        encoding="utf-8",
    )
    rows = load_messages(csv_path)
    assert len(rows) == 3
    assert [len(b) for b in create_batches(rows, batch_size=2)] == [2, 1]

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("message_id,received_at,message\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 1 record"):
        load_messages(empty_csv)


def test_atomic_write_text_preserves_target_on_error(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("original", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("src.runtime.os.replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "corrupted")

    assert target.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.glob("*.tmp")) == []


def test_rate_limiter_enforces_minimum_interval():
    clock = [10.0]
    sleeps: list[float] = []

    def monotonic_fn():
        return clock[0]

    def sleep_fn(seconds: float):
        sleeps.append(round(seconds, 2))
        clock[0] += seconds

    limiter = RateLimiter(min_interval_seconds=4.0, monotonic_fn=monotonic_fn, sleep_fn=sleep_fn)
    assert limiter.wait() == 0.0
    clock[0] += 1.5
    assert limiter.wait() == pytest.approx(2.5)
    assert sleeps == [2.5]


def test_parse_retry_delay_and_error_classification():
    err_429 = FakeStatusError("429 RESOURCE_EXHAUSTED retryDelay: '12.5s'", code=429)
    assert classify_api_error(err_429) == "rate_limited"
    assert parse_retry_delay_seconds(err_429) == 12.5

    assert classify_api_error(FakeStatusError("404 NOT_FOUND", code=404)) == "permanent_error"
    assert classify_api_error(FakeStatusError("403 PERMISSION_DENIED", code=403)) == "permanent_error"
    assert classify_api_error(FakeStatusError("400 INVALID_ARGUMENT", code=400)) == "permanent_error"
    assert classify_api_error(FakeStatusError("503 UNAVAILABLE", code=503)) == "transient_error"


def test_classifier_retries_malformed_json_and_records_all_attempts(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    valid_json = json.dumps(
        {
            "batch_id": "b-001",
            "results": [
                {"message_id": "M001", "intent": "price_question"},
                {"message_id": "M002", "intent": "login_issue"},
            ],
        }
    )
    client = SequenceClient(
        [
            FakeResponse("not-valid-json", prompt_tokens=70, output_tokens=15),
            FakeResponse(valid_json, prompt_tokens=80, output_tokens=30),
        ]
    )
    sleeps: list[float] = []
    classifier = GeminiClassifier(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        prompt="Classify",
        logger=_silent_logger("cls_malformed"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=3, transient_base_seconds=1.0, jitter_ratio=0.0),
        sleep_fn=sleeps.append,
    )

    rows = [
        {"message_id": "M001", "message": "price?"},
        {"message_id": "M002", "message": "cannot login"},
    ]
    payload, usage = classifier.classify_batch("b-001", rows)

    assert len(client.calls) == 2
    assert "Previous response was invalid" in client.calls[1]["contents"]
    assert payload["batch_id"] == "b-001"
    assert usage == {"prompt_tokens": 150, "output_tokens": 45, "total_tokens": 195}
    assert sleeps == [1.0]

    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records] == ["validation_error", "success"]
    assert records[0]["prompt_tokens"] == 70
    assert records[1]["prompt_tokens"] == 80


def test_classifier_retries_429_with_server_delay_and_503_transient(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    valid_json = json.dumps(
        {"batch_id": "b-002", "results": [{"message_id": "M001", "intent": "price_question"}]}
    )
    client = SequenceClient(
        [
            FakeStatusError("429 RESOURCE_EXHAUSTED Please retry in 10.5s", code=429),
            FakeStatusError("503 UNAVAILABLE", code=503),
            FakeResponse(valid_json, prompt_tokens=50, output_tokens=20),
        ]
    )
    sleeps: list[float] = []
    classifier = GeminiClassifier(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        prompt="Classify",
        logger=_silent_logger("cls_retry"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(
            max_attempts=3,
            backoff_base_seconds=5.0,
            max_backoff_seconds=30.0,
            transient_base_seconds=1.0,
            jitter_ratio=0.0,
        ),
        sleep_fn=sleeps.append,
    )

    _, usage = classifier.classify_batch("b-002", [{"message_id": "M001", "message": "price"}])
    assert len(client.calls) == 3
    assert sleeps == [10.5, 2.0]
    assert usage["total_tokens"] == 70

    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records] == ["rate_limited", "transient_error", "success"]
    assert records[0]["prompt_tokens"] is None


def test_classifier_fails_immediately_on_permanent_error(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    client = SequenceClient(
        [
            FakeStatusError("404 NOT_FOUND model missing", code=404),
            FakeResponse("{}", prompt_tokens=10, output_tokens=10),
        ]
    )
    sleeps: list[float] = []
    classifier = GeminiClassifier(
        api_key="test-key",
        model="bad-model",
        prompt="Classify",
        logger=_silent_logger("cls_perm"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=sleeps.append,
    )

    with pytest.raises(PermanentAPIError, match="Permanent API error"):
        classifier.classify_batch("b-003", [{"message_id": "M001", "message": "price"}])

    assert len(client.calls) == 1
    assert sleeps == []
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["status"] == "permanent_error"


def test_reply_generator_retries_bad_json_deduplicates_policy_and_restores_order(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    shuffled_valid = json.dumps(
        {
            "results": [
                {"message_id": "M004", "draft_reply": "You are unsubscribed."},
                {"message_id": "M001", "draft_reply": "Each course is Rs 249 and Data Analytics Pro is Rs 1,499."},
            ]
        }
    )
    client = SequenceClient(
        [
            FakeResponse("[]", prompt_tokens=120, output_tokens=20),
            FakeResponse(shuffled_valid, prompt_tokens=130, output_tokens=35),
        ]
    )
    sleeps: list[float] = []
    generator = GeminiReplyGenerator(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        prompt="Draft replies",
        logger=_silent_logger("rep_retry"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=3, transient_base_seconds=0.5, jitter_ratio=0.0),
        sleep_fn=sleeps.append,
    )

    rows = [
        {"message_id": "M001", "message": "price?", "intent": "price_question"},
        {"message_id": "M004", "message": "STOP", "intent": "stop_messages"},
    ]
    policy_text = "UNIQUE_POLICY_MARKER"
    results, usage = generator.generate_batch(rows, policy_text)

    assert [r["message_id"] for r in results] == ["M001", "M004"]
    assert client.calls[0]["contents"].count(policy_text) == 1
    assert usage == {"prompt_tokens": 250, "output_tokens": 55, "total_tokens": 305}
    assert sleeps == [0.5]

    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records] == ["validation_error", "success"]


def test_reply_generator_fails_immediately_on_permanent_error(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    client = SequenceClient([FakeStatusError("401 UNAUTHENTICATED", code=401)])
    generator = GeminiReplyGenerator(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        prompt="Draft replies",
        logger=_silent_logger("rep_perm"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(PermanentAPIError):
        generator.generate_batch(
            [{"message_id": "M004", "message": "STOP", "intent": "stop_messages"}],
            "policy",
        )
    assert len(client.calls) == 1


def test_documented_overrides_config_loads_approved_corrections():
    from src.config import PROJECT_ROOT

    overrides = load_intent_overrides(PROJECT_ROOT / "data" / "intent_overrides.json")
    assert set(overrides) == {"M010", "M061", "M137"}
    for msg_id, entry in overrides.items():
        assert entry["intent"] == "course_access"
        assert entry["reason"]
