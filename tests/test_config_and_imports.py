import importlib
import sys
from pathlib import Path

import pytest

from src.config import (
    ALLOWED_INTENTS,
    ALLOWED_INTENT_SET,
    DEFAULT_MODEL,
    PROJECT_ROOT,
    ConfigurationError,
    configure_logger,
    load_config,
    validate_api_key,
)


def test_env_example_uses_placeholder_not_real_key():
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=" in env_example
    key_line = next(line for line in env_example.splitlines() if line.startswith("GEMINI_API_KEY="))
    key_value = key_line.split("=", 1)[1].strip()
    assert key_value == "your_gemini_api_key_here"
    assert not key_value.startswith("AQ.")
    assert not key_value.startswith("AIza")


def test_validate_api_key_rejects_empty_and_placeholders():
    with pytest.raises(ConfigurationError, match="not configured"):
        validate_api_key(None)
    with pytest.raises(ConfigurationError, match="not configured"):
        validate_api_key("   ")
    for placeholder in ("your_api_key", "your_gemini_api_key_here", "CHANGEME"):
        with pytest.raises(ConfigurationError, match="placeholder"):
            validate_api_key(placeholder)


def test_validate_api_key_strips_valid_key_without_leaking():
    assert validate_api_key("  test-dummy-key-123  ") == "test-dummy-key-123"


def test_load_config_reads_custom_env_and_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dummy-key-for-test\nGEMINI_MODEL=custom-model\n", encoding="utf-8")

    custom_outputs = tmp_path / "custom_out"
    monkeypatch.setenv("PEHLA_KADAM_OUTPUTS_DIR", str(custom_outputs))

    cfg = load_config(root_dir=tmp_path, env_file=env_file)
    assert cfg.api_key == "dummy-key-for-test"
    assert cfg.model == "custom-model"
    assert cfg.outputs_dir == custom_outputs
    assert cfg.data_csv_path == tmp_path.resolve() / "data" / "support_messages_200.csv"


def test_load_config_offline_mode_allows_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    cfg = load_config(root_dir=tmp_path, require_api_key=False, env_file=tmp_path / "missing.env")
    assert cfg.api_key == ""
    assert cfg.model == DEFAULT_MODEL


def test_allowed_intents_single_source_of_truth():
    import src.classifier as classifier
    import src.finalize_submission as finalize_submission
    import src.main as main_mod
    import src.reply_validator as reply_validator
    import src.validator as validator

    assert len(ALLOWED_INTENTS) == 8
    assert tuple(classifier.ALLOWED_INTENTS) == ALLOWED_INTENTS
    assert validator.ALLOWED_INTENTS == ALLOWED_INTENT_SET
    assert reply_validator.ALLOWED_INTENTS == ALLOWED_INTENT_SET
    assert finalize_submission.ALLOWED_INTENTS == ALLOWED_INTENT_SET
    assert main_mod.ALLOWED_INTENTS == ALLOWED_INTENT_SET


def test_all_src_modules_import_without_sys_path_mutation():
    before = list(sys.path)
    for mod_name in (
        "src.config",
        "src.data_loader",
        "src.validator",
        "src.classifier",
        "src.reply_validator",
        "src.reply_generator",
        "src.finalize_submission",
        "src.main",
    ):
        importlib.import_module(mod_name)
    assert sys.path == before


def test_configure_logger_writes_to_file_without_duplicate_handlers(tmp_path):
    log_file = tmp_path / "logs" / "test.log"
    logger = configure_logger("test_phase1_logger", log_file)
    configure_logger("test_phase1_logger", log_file)
    assert len(logger.handlers) == 2
    logger.info("phase1 check")
    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logger.handlers.clear()
    assert "phase1 check" in log_file.read_text(encoding="utf-8")
