from __future__ import annotations

import json
from collections import Counter

from src.config import ALLOWED_INTENT_SET as ALLOWED_INTENTS


class ValidationError(ValueError):
    pass


def parse_and_validate_batch(raw_text: str, batch_id: str, submitted_ids: list[str]) -> dict:
    """Parse model JSON and enforce batch IDs, exact ID coverage, and allowed intents."""
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValidationError("Top-level response must be a JSON object")

    if set(payload) != {"batch_id", "results"}:
        raise ValidationError("Top-level response must contain only batch_id and results")
    if not isinstance(payload["batch_id"], str) or payload["batch_id"] != batch_id:
        raise ValidationError("batch_id does not match the submitted batch")

    results = payload["results"]
    if not isinstance(results, list):
        raise ValidationError("results must be an array")

    submitted_set = set(submitted_ids)
    result_ids: list[str] = []
    for result in results:
        if not isinstance(result, dict) or set(result) != {"message_id", "intent"}:
            raise ValidationError("Each result must contain only message_id and intent")

        message_id = result["message_id"]
        intent = result["intent"]
        if not isinstance(message_id, str) or not isinstance(intent, str):
            raise ValidationError("message_id and intent must be strings")
        if not message_id.strip():
            raise ValidationError("message_id must be non-empty")
        if message_id not in submitted_set:
            raise ValidationError(f"Unknown message_id: {message_id}")
        if intent not in ALLOWED_INTENTS:
            raise ValidationError(f"Invalid intent: {intent}")

        result_ids.append(message_id)

    duplicate_ids = [message_id for message_id, count in Counter(result_ids).items() if count > 1]
    if duplicate_ids:
        raise ValidationError(f"Duplicate message_id values: {duplicate_ids}")

    returned_set = set(result_ids)
    missing = [message_id for message_id in submitted_ids if message_id not in returned_set]
    if missing:
        raise ValidationError(f"Missing message_id values: {missing}")
    if len(result_ids) != len(submitted_ids):
        raise ValidationError("Result count does not match submitted message count")

    return payload


def restore_original_order(payload: dict, submitted_ids: list[str]) -> list[dict[str, str]]:
    by_id = {item["message_id"]: item["intent"] for item in payload["results"]}
    return [{"message_id": message_id, "intent": by_id[message_id]} for message_id in submitted_ids]


def validate_full_classifications(
    source_rows: list[dict[str, str]],
    classified_rows: list[dict[str, str]],
) -> dict[str, str]:
    """Validate that classified rows cover every source message_id once with a valid intent."""
    source_ids = [row["message_id"] for row in source_rows]
    if not source_ids or len(set(source_ids)) != len(source_ids):
        raise ValidationError("Source rows must contain unique non-empty message_id values")

    classified_ids = [row.get("message_id", "") for row in classified_rows]
    duplicates = [msg_id for msg_id, count in Counter(classified_ids).items() if count > 1]
    if duplicates:
        raise ValidationError(f"Duplicate classified message_id values: {duplicates}")

    classified: dict[str, str] = {}
    for row in classified_rows:
        message_id = row.get("message_id", "")
        intent = row.get("intent", "")
        if intent not in ALLOWED_INTENTS:
            raise ValidationError(f"Invalid intent for {message_id}: {intent}")
        classified[message_id] = intent

    source_set = set(source_ids)
    classified_set = set(classified)
    missing = [msg_id for msg_id in source_ids if msg_id not in classified_set]
    extra = [msg_id for msg_id in classified_ids if msg_id not in source_set]
    if missing:
        raise ValidationError(f"Missing classified message_id values: {missing}")
    if extra:
        raise ValidationError(f"Unexpected classified message_id values: {extra}")

    return classified
