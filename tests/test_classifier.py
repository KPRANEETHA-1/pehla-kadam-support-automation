import json
import logging
from types import SimpleNamespace

import pytest

from src.classifier import GeminiClassifier
from src.runtime import PermanentAPIError, RetryPolicy
from src.validator import ValidationError


class FakeStatusError(Exception):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class FakeResponse:
    def __init__(self, text: str | None, prompt_tokens: int = 50, output_tokens: int = 20) -> None:
        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        )


class MockClient:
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


def _logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    return logger


def test_classifier_retries_empty_response_and_wrong_batch_id(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    wrong_batch = json.dumps(
        {"batch_id": "wrong", "results": [{"message_id": "M001", "intent": "price_question"}]}
    )
    valid = json.dumps(
        {"batch_id": "b1", "results": [{"message_id": "M001", "intent": "price_question"}]}
    )
    client = MockClient(
        [
            FakeResponse("", prompt_tokens=30, output_tokens=0),
            FakeResponse(wrong_batch, prompt_tokens=35, output_tokens=10),
            FakeResponse(valid, prompt_tokens=40, output_tokens=15),
        ]
    )
    cls = GeminiClassifier(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Classify",
        logger=_logger("t_cls_retry"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=3, transient_base_seconds=0.0, jitter_ratio=0.0),
        sleep_fn=lambda _: None,
    )
    payload, usage = cls.classify_batch("b1", [{"message_id": "M001", "message": "price"}])
    assert payload["batch_id"] == "b1"
    assert usage == {"prompt_tokens": 105, "output_tokens": 25, "total_tokens": 130}
    statuses = [json.loads(line)["status"] for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert statuses == ["empty_response", "validation_error", "success"]


def test_classifier_exhausts_validation_retries_and_raises(tmp_path):
    client = MockClient([FakeResponse("bad-json"), FakeResponse("still-bad")])
    cls = GeminiClassifier(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Classify",
        logger=_logger("t_cls_exhaust"),
        client=client,
        usage_log_path=tmp_path / "api_usage.jsonl",
        retry_policy=RetryPolicy(max_attempts=2, transient_base_seconds=0.0, jitter_ratio=0.0),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(ValidationError):
        cls.classify_batch("b2", [{"message_id": "M001", "message": "price"}])
    assert len(client.calls) == 2


def test_classifier_aborts_immediately_on_403_permission_error():
    client = MockClient([FakeStatusError("403 PERMISSION_DENIED", code=403)])
    cls = GeminiClassifier(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Classify",
        logger=_logger("t_cls_403"),
        client=client,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(PermanentAPIError):
        cls.classify_batch("b3", [{"message_id": "M001", "message": "price"}])
    assert len(client.calls) == 1
