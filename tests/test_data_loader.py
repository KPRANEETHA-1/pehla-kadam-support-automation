import pytest

from src.data_loader import create_batches, load_messages


def test_load_messages_valid_with_bom_and_arbitrary_count(tmp_path):
    csv_path = tmp_path / "messages.csv"
    csv_path.write_text(
        "\ufeffmessage_id,received_at,message\n"
        "M001,2026-11-01 10:00,Price kya hai\n"
        "M002,2026-11-01 10:05,OTP nahi aa raha\n"
        "M003,2026-11-01 10:10,STOP\n",
        encoding="utf-8",
    )
    rows = load_messages(csv_path)
    assert len(rows) == 3
    assert rows[0]["message_id"] == "M001"


def test_load_messages_rejects_bad_headers_empty_fields_and_duplicates(tmp_path):
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("id,received_at,message\nM001,2026-11-01,hi\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected CSV columns"):
        load_messages(bad_cols)

    blank_msg = tmp_path / "blank_msg.csv"
    blank_msg.write_text("message_id,received_at,message\nM001,2026-11-01,   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing message"):
        load_messages(blank_msg)

    dup_id = tmp_path / "dup.csv"
    dup_id.write_text(
        "message_id,received_at,message\n"
        "M001,2026-11-01,one\n"
        "M001,2026-11-01,two\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique"):
        load_messages(dup_id)


def test_create_batches_splits_and_rejects_non_positive_size():
    rows = [{"message_id": f"M{i:03d}", "message": "hi"} for i in range(5)]
    batches = create_batches(rows, batch_size=2)
    assert [len(b) for b in batches] == [2, 2, 1]

    with pytest.raises(ValueError, match="positive"):
        create_batches(rows, batch_size=0)
