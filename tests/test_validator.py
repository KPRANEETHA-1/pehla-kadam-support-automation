import json

import pytest

from src.validator import (
    ValidationError,
    parse_and_validate_batch,
    restore_original_order,
    validate_full_classifications,
)


def valid_payload(batch_id="batch-001", ids=None):
    ids = ids or ["M001", "M002"]
    return {
        "batch_id": batch_id,
        "results": [
            {"message_id": ids[0], "intent": "price_question"},
            {"message_id": ids[1], "intent": "login_issue"},
        ],
    }


def test_valid_payload_is_accepted():
    payload = valid_payload()
    assert parse_and_validate_batch(json.dumps(payload), "batch-001", ["M001", "M002"]) == payload


def test_malformed_json_is_rejected():
    with pytest.raises(ValidationError, match="Malformed JSON"):
        parse_and_validate_batch("not json", "batch-001", ["M001"])


def test_missing_id_is_rejected():
    payload = {"batch_id": "batch-001", "results": [{"message_id": "M001", "intent": "price_question"}]}
    with pytest.raises(ValidationError, match="Missing message_id"):
        parse_and_validate_batch(json.dumps(payload), "batch-001", ["M001", "M002"])


def test_duplicate_id_is_rejected():
    payload = {
        "batch_id": "batch-001",
        "results": [
            {"message_id": "M001", "intent": "price_question"},
            {"message_id": "M001", "intent": "login_issue"},
        ],
    }
    with pytest.raises(ValidationError, match="Duplicate message_id"):
        parse_and_validate_batch(json.dumps(payload), "batch-001", ["M001", "M002"])


def test_invalid_intent_is_rejected():
    payload = {
        "batch_id": "batch-001",
        "results": [{"message_id": "M001", "intent": "unknown_intent"}],
    }
    with pytest.raises(ValidationError, match="Invalid intent"):
        parse_and_validate_batch(json.dumps(payload), "batch-001", ["M001"])


def test_wrong_batch_id_is_rejected():
    payload = valid_payload(batch_id="batch-999")
    with pytest.raises(ValidationError, match="batch_id"):
        parse_and_validate_batch(json.dumps(payload), "batch-001", ["M001", "M002"])


def test_restore_original_order():
    payload = {
        "batch_id": "batch-001",
        "results": [
            {"message_id": "M002", "intent": "login_issue"},
            {"message_id": "M001", "intent": "price_question"},
        ],
    }
    ordered = restore_original_order(payload, ["M001", "M002"])
    assert ordered == [
        {"message_id": "M001", "intent": "price_question"},
        {"message_id": "M002", "intent": "login_issue"},
    ]


def test_validate_full_classifications_checks_completeness_and_duplicates():
    source = [
        {"message_id": "M001", "received_at": "2026-11-01", "message": "a"},
        {"message_id": "M002", "received_at": "2026-11-01", "message": "b"},
    ]
    valid = [
        {"message_id": "M001", "intent": "price_question"},
        {"message_id": "M002", "intent": "login_issue"},
    ]
    assert validate_full_classifications(source, valid) == {
        "M001": "price_question",
        "M002": "login_issue",
    }

    with pytest.raises(ValidationError, match="Missing classified"):
        validate_full_classifications(source, [valid[0]])

    with pytest.raises(ValidationError, match="Duplicate classified"):
        validate_full_classifications(source, [valid[0], valid[0]])
