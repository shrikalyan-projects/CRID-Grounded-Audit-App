"""Phase 13 tests - auditor response storage. Offline. Run: python -m pytest tests"""
import json
from datetime import datetime, timezone

import pytest

from src.app import auditor_store as store
from src.evaluation import experiment_logger

TX = {"transaction_id": "TX001", "transaction_type": "journal_entry"}
SHA = "a" * 64


def make(**over):
    args = dict(auditor_id="A-01", transaction=TX, transaction_sha256=SHA, condition=1,
                auditor_classification="INSUFFICIENT_EVIDENCE", confidence=3, review_time_seconds=12.34,
                comments="note", crid_version="0.1", now=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc))
    args.update(over)
    return store.new_response(**args)


def test_valid_response_fields():
    r = make()
    assert r.response_id.startswith("AR-20261209T100000Z-") and r.review_time_seconds == 12.3
    assert r.condition_label == store.CONDITION_LABELS[1] and r.ai_assessment_shown is False
    assert r.ai_run_id is None and r.crid_version == "0.1"


def test_response_never_contains_ai_content():
    banned = {"assessment", "classification", "ai_classification", "rationale", "supporting_evidence",
              "relevant_crid", "raw_model_response", "parsed_response"}
    assert not banned & set(store.AuditorResponse.model_fields)
    assert store.DEFAULT_PATH != experiment_logger.DEFAULT_LOG_PATH
    assert store.DEFAULT_PATH.name == "auditor_responses.jsonl"


@pytest.mark.parametrize("field,value", [
    ("confidence", 0), ("confidence", 6), ("auditor_classification", "FRAUD"),
    ("auditor_classification", "maybe"), ("auditor_id", "  "), ("auditor_id", "x" * 65),
    ("review_time_seconds", -1), ("comments", "x" * 2001), ("condition", 4)])
def test_invalid_values_rejected(field, value):
    with pytest.raises(store.AuditorStoreError):
        make(**{field: value})


def test_ai_fields_follow_the_condition_rules():
    valid = {"run_id": "R1", "validation_status": "VALID"}
    r = make(condition=3, ai_record=valid, ai_shown=True)
    assert r.ai_assessment_shown and r.ai_run_id == "R1" and r.ai_validation_status == "VALID"
    with pytest.raises(store.AuditorStoreError, match="condition 3"):
        make(condition=1, ai_record=valid, ai_shown=True)
    with pytest.raises(store.AuditorStoreError, match="condition 3"):
        make(condition=2, ai_record=valid)                 # a run id cannot be attached in condition 2
    with pytest.raises(store.AuditorStoreError, match="VALID"):
        make(condition=3, ai_record={"run_id": "R2", "validation_status": "INVALID"}, ai_shown=True)
    not_shown = make(condition=3, ai_record={"run_id": "R3", "validation_status": "LLM_ERROR"}, ai_shown=False)
    assert not_shown.ai_assessment_shown is False and not_shown.ai_validation_status == "LLM_ERROR"


def test_key_shaped_text_in_comments_is_redacted():
    r = make(comments="my key gsk_" "XXXXXXXXXXXXXXXXXXXX oops")
    assert "gsk_" not in r.comments and "[REDACTED]" in r.comments


def test_extra_fields_rejected():
    with pytest.raises(Exception):
        store.AuditorResponse(**dict(make().model_dump(), ai_classification="X"))


def test_append_and_read(tmp_path):
    path = tmp_path / "logs" / "responses.jsonl"
    assert store.read_responses(path) == []
    store.append_response(make(), path)
    first = path.read_bytes()
    store.append_response(make(auditor_id="A-02", comments="multi\nline"), path)
    assert path.read_bytes().startswith(first) and len(path.read_text(encoding="utf-8").splitlines()) == 2
    rows = store.read_responses(path)
    assert [r["auditor_id"] for r in rows] == ["A-01", "A-02"] and rows[1]["comments"] == "multi\nline"
    assert rows[0]["auditor_classification"] == "INSUFFICIENT_EVIDENCE" and rows[0]["confidence"] == 3


def test_storage_errors(tmp_path):
    with pytest.raises(store.AuditorStoreError, match="Could not save"):
        store.append_response(make(), tmp_path)             # a directory, not a file
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(store.AuditorStoreError, match="Could not read"):
        store.read_responses(bad)
