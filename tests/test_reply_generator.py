import json
import logging
from types import SimpleNamespace

import pytest

from src.reply_generator import GeminiReplyGenerator
from src.reply_validator import ReplyValidationError
from src.runtime import PermanentAPIError, RetryPolicy


class FakeStatusError(Exception):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class FakeResponse:
    def __init__(self, text: str | None, prompt_tokens: int = 80, output_tokens: int = 25) -> None:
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


def test_reply_generator_retries_policy_violation_and_succeeds(tmp_path):
    usage_log = tmp_path / "api_usage.jsonl"
    non_compliant = json.dumps(
        {
            "results": [
                {"message_id": "M004", "draft_reply": "You are unsubscribed.\nThanks!"},
            ]
        }
    )
    compliant = json.dumps(
        {
            "results": [
                {"message_id": "M004", "draft_reply": "You are unsubscribed."},
            ]
        }
    )
    client = MockClient([FakeResponse(non_compliant), FakeResponse(compliant)])
    gen = GeminiReplyGenerator(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Draft",
        logger=_logger("t_rep_policy"),
        client=client,
        usage_log_path=usage_log,
        retry_policy=RetryPolicy(max_attempts=2, transient_base_seconds=0.0, jitter_ratio=0.0),
        sleep_fn=lambda _: None,
    )

    results, usage = gen.generate_batch(
        [{"message_id": "M004", "message": "STOP", "intent": "stop_messages"}],
        "Policy",
    )
    assert results == [{"message_id": "M004", "draft_reply": "You are unsubscribed."}]
    assert usage == {"prompt_tokens": 160, "output_tokens": 50, "total_tokens": 210}


def test_reply_generator_rejects_bad_item_shape_after_max_attempts():
    bad_shape = json.dumps({"results": [{"message_id": "M004", "reply": "missing field"}]})
    client = MockClient([FakeResponse(bad_shape), FakeResponse(bad_shape)])
    gen = GeminiReplyGenerator(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Draft",
        logger=_logger("t_rep_shape"),
        client=client,
        retry_policy=RetryPolicy(max_attempts=2, transient_base_seconds=0.0, jitter_ratio=0.0),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(ReplyValidationError, match="message_id and draft_reply"):
        gen.generate_batch(
            [{"message_id": "M004", "message": "STOP", "intent": "stop_messages"}],
            "Policy",
        )


def test_reply_generator_aborts_immediately_on_400_bad_request():
    client = MockClient([FakeStatusError("400 INVALID_ARGUMENT", code=400)])
    gen = GeminiReplyGenerator(
        api_key="dummy",
        model="gemini-3.5-flash-lite",
        prompt="Draft",
        logger=_logger("t_rep_400"),
        client=client,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(PermanentAPIError):
        gen.generate_batch(
            [{"message_id": "M004", "message": "STOP", "intent": "stop_messages"}],
            "Policy",
        )
    assert len(client.calls) == 1
