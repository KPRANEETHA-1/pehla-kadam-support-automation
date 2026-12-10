import csv
from pathlib import Path


REQUIRED_COLUMNS = ("message_id", "received_at", "message")


def load_messages(csv_path: str | Path, *, expected_count: int | None = None) -> list[dict[str, str]]:
    """Load and validate the source CSV without changing the original file."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
            raise ValueError(
                f"Expected CSV columns {list(REQUIRED_COLUMNS)}, got {reader.fieldnames}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"Expected at least 1 record in {path}, found 0")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} records, found {len(rows)}")

    ids: list[str] = []
    for index, row in enumerate(rows, start=2):
        message_id = row["message_id"].strip()
        message = row["message"].strip()
        if not message_id:
            raise ValueError(f"Missing message_id at CSV row {index}")
        if not message:
            raise ValueError(f"Missing message at CSV row {index}")
        ids.append(message_id)

    if len(set(ids)) != len(ids):
        raise ValueError("message_id values must be unique")

    return rows


def create_batches(rows: list[dict[str, str]], batch_size: int = 10) -> list[list[dict[str, str]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [rows[start:start + batch_size] for start in range(0, len(rows), batch_size)]
