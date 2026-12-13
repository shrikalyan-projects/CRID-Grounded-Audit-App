"""Phase 5 tests. Run from project root:  python -m pytest tests"""
import copy
import json

import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import select_crid
from src.reasoning.schemas import (Transaction, TransactionError, load_transaction_file,
                                   main, parse_transaction)

SAMPLE = "data/test_cases/sample_transaction.json"


@pytest.fixture
def data():
    with open(SAMPLE, encoding="utf-8") as f:
        return json.load(f)


def test_sample_file_is_valid():
    tx = load_transaction_file(SAMPLE)
    assert isinstance(tx, Transaction) and tx.transaction_id == "TX001"
    assert tx.amount == 487500 and tx.manual_entry is True
    assert tx.available_control_evidence.approval_status == "UNKNOWN"


def test_minimal_transaction_defaults_to_unknown():
    tx = parse_transaction({"transaction_id": "T1", "transaction_type": "vendor_payment",
                            "amount": 10.5, "currency": "EUR",
                            "posting_date": "2026-01-02", "user_id": "U1"})
    ce = tx.available_control_evidence
    assert (ce.approval_status, ce.supporting_documentation, ce.business_rationale) == \
        ("UNKNOWN", "UNKNOWN", "UNKNOWN")
    assert tx.manual_entry == "UNKNOWN" and tx.signals == [] and tx.ml_evidence is None


def test_blank_none_and_lowercase_become_unknown_not_no(data):
    data["available_control_evidence"] = {"approval_status": None,
                                          "supporting_documentation": "  ",
                                          "business_rationale": "unknown"}
    ce = parse_transaction(data).available_control_evidence
    assert {ce.approval_status, ce.supporting_documentation, ce.business_rationale} == {"UNKNOWN"}


def test_known_values_kept_as_given(data):
    data["available_control_evidence"]["approval_status"] = "Approved by J. Doe"
    assert parse_transaction(data).available_control_evidence.approval_status == "Approved by J. Doe"


def test_control_evidence_must_be_text(data):
    data["available_control_evidence"]["approval_status"] = False  # not coerced to "NO"
    with pytest.raises(TransactionError, match="approval_status"):
        parse_transaction(data)


def test_manual_entry_unknown_ok_but_text_no_rejected(data):
    data["manual_entry"] = "UNKNOWN"
    assert parse_transaction(data).manual_entry == "UNKNOWN"
    data["manual_entry"] = "no"
    with pytest.raises(TransactionError, match="manual_entry"):
        parse_transaction(data)


@pytest.mark.parametrize("field,value", [
    ("transaction_type", "payroll"), ("transaction_id", ""), ("currency", "eur"),
    ("amount", "487500"), ("amount", True), ("posting_date", "31/12/2026"),
    ("posting_time", "25:00"), ("user_id", " "), ("signals", ["manual_je", " "]),
    ("ml_evidence", {"anomaly_score": 1.5}), ("rule_evidence", [{"rule_id": "R1"}]),
    ("shap_evidence", [{"feature": "amount", "importance": "high"}]),
    ("unexpected_field", 1),
])
def test_invalid_input_rejected(data, field, value):
    data[field] = value
    with pytest.raises(TransactionError, match="Invalid transaction"):
        parse_transaction(data)


def test_missing_required_field(data):
    del data["transaction_id"]
    with pytest.raises(TransactionError, match="transaction_id"):
        parse_transaction(data)


def test_signals_normalised_and_not_derived(data):
    data["signals"] = [" Manual_JE "]
    assert parse_transaction(data).signals == ["manual_je"]
    data["signals"] = []  # rule evidence + manual_entry present, but no signals are inferred
    assert parse_transaction(data).to_selection_input()["signals"] == []


def test_to_dict_is_json_serialisable():
    d = load_transaction_file(SAMPLE).to_dict()
    assert d["posting_date"] == "2026-12-31" and d["posting_time"] == "23:48:00"
    json.dumps(d)


def test_file_errors(tmp_path):
    with pytest.raises(TransactionError, match="not found"):
        load_transaction_file(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(TransactionError, match="not valid JSON"):
        load_transaction_file(bad)


@pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
def test_feeds_phase4_selection():
    tx = load_transaction_file(SAMPLE)
    release = load_release()
    out = select_crid(tx.to_selection_input(), release, load_mapping(release=release))
    assert out["crid_ids"] == ["JE-01", "JE-02", "JE-12"]


def test_cli(tmp_path):
    assert main([SAMPLE]) == 0
    assert main([str(tmp_path / "nope.json")]) == 1
    assert main([]) == 1
