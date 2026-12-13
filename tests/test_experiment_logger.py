"""Phase 10 tests - experiment logger. Run from project root:  python -m pytest tests"""
import json
import re

import pytest

from src.evaluation.experiment_logger import (REQUIRED_FIELDS, LogError, append_record,
                                              new_run_id, read_runs, scrub)


def make_record(**over):
    record = {f: None for f in REQUIRED_FIELDS}
    record.update(run_id="R1", validation_status="VALID", transaction_id="TX001")
    record.update(over)
    return record


def test_required_fields_cover_protocol_section_31():
    protocol = ["run_id", "timestamp", "transaction_id", "transaction_type", "crid_version",
                "prompt_version", "model_name", "model_version_if_available",
                "model_randomness_setting", "knowledge_selection_method", "supplied_crid_ids",
                "raw_input", "raw_model_response", "parsed_response", "validation_status",
                "error_code_if_any", "latency", "token_usage"]
    assert set(protocol) <= set(REQUIRED_FIELDS)


def test_append_creates_folder_and_one_line_per_run(tmp_path):
    path = tmp_path / "new_logs" / "runs.jsonl"
    append_record(make_record(run_id="R1"), path)
    first = path.read_bytes()
    append_record(make_record(run_id="R2"), path)
    assert path.read_bytes().startswith(first)                   # earlier line untouched
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    assert [r["run_id"] for r in read_runs(path)] == ["R1", "R2"]


def test_multiline_text_stays_on_one_line_and_unicode_kept(tmp_path):
    path = tmp_path / "runs.jsonl"
    append_record(make_record(raw_model_response="line1\nline2 \u20ac"), path)
    text = path.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1 and "\u20ac" in text
    assert read_runs(path)[0]["raw_model_response"] == "line1\nline2 \u20ac"


def test_missing_field_and_bad_status_rejected(tmp_path):
    record = make_record()
    del record["crid_version"]
    with pytest.raises(LogError, match="crid_version"):
        append_record(record, tmp_path / "r.jsonl")
    with pytest.raises(LogError, match="validation_status"):
        append_record(make_record(validation_status="MAYBE"), tmp_path / "r.jsonl")
    assert not (tmp_path / "r.jsonl").exists()                   # nothing written


def test_secrets_redacted_from_the_file(tmp_path):
    path = tmp_path / "r.jsonl"
    record = make_record(llm_error={"type": "LLMError",
                                    "message": "bad key my-secret-value-123 at host"},
                         raw_model_response="also gsk_" "ABCDEFGHIJKLMNOP1234 here")
    append_record(record, path, secrets=["my-secret-value-123"])
    text = path.read_text(encoding="utf-8")
    assert "my-secret-value-123" not in text and "gsk_" "ABCDEFGHIJKLMNOP1234" not in text
    assert "[REDACTED]" in text


def test_scrub_helper():
    assert scrub("key=abcdef123456", ["abcdef123456"]) == "key=[REDACTED]"
    assert scrub("x gsk_" "ABCDEFGH12345678") == "x [REDACTED]"
    assert scrub("nothing here", ["", "ab"]) == "nothing here"   # blank/short secrets ignored


def test_read_errors(tmp_path):
    with pytest.raises(LogError, match="not found"):
        read_runs(tmp_path / "nope.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(LogError, match="line 2"):
        read_runs(bad)


def test_write_to_directory_path_gives_clear_error(tmp_path):
    with pytest.raises(LogError, match="Could not write"):
        append_record(make_record(), tmp_path)


def test_run_ids_unique_and_formatted():
    ids = {new_run_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", i) for i in ids)
