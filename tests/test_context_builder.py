"""Phase 7 tests (context builder). Run from project root:  python -m pytest tests"""
import copy
import re

import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import select_context
from src.reasoning.context_builder import ContextError, build_context
from src.reasoning.schemas import load_transaction_file

SAMPLE = "data/test_cases/sample_transaction.json"
pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


@pytest.fixture
def tx():
    return load_transaction_file(SAMPLE).to_dict()


@pytest.fixture
def sel(tx, release, mapping):
    return select_context(tx, release, mapping)


def test_sections_in_protocol_order(tx, sel):
    text = build_context(tx, sel)
    heads = ["TRANSACTION FACTS", "RULE EVIDENCE", "ML / SHAP EVIDENCE",
             "SELECTED CRID", "AVAILABLE CONTROL EVIDENCE"]
    positions = [text.index(h) for h in heads]
    assert positions == sorted(positions)


def test_transaction_facts_and_evidence(tx, sel):
    text = build_context(tx, sel)
    for line in ["Transaction ID: TX001", "Transaction type: journal_entry",
                 "Amount: EUR 487,500", "Posting date: 2026-12-31", "Posting time: 23:48",
                 "User ID: U153", "Manual entry: yes",
                 "- Period-end posting (RBA-JE-02): TRIGGERED",
                 "Anomaly score: 0.996 (scale 0 to 1)", "- amount: +0.31",
                 "- posting_hour: +0.24"]:
        assert line in text


def test_unknown_control_evidence_stays_unknown(tx, sel):
    text = build_context(tx, sel)
    for line in ["Approval status: UNKNOWN", "Documentation: UNKNOWN",
                 "Business rationale: UNKNOWN"]:
        assert line in text
    assert not re.search(r"(?i):\s*no\b", text.split("AVAILABLE CONTROL EVIDENCE")[1])


def test_known_control_values_kept(tx, sel):
    tx["available_control_evidence"]["approval_status"] = "Approved by J. Doe"
    assert "Approval status: Approved by J. Doe" in build_context(tx, sel)


def test_crid_text_preserved_and_only_selected_ids(tx, sel):
    text = build_context(tx, sel)
    listed = re.findall(r"^((?:JE|VP)-\d+):", text, flags=re.M)
    assert listed == sel["crid_ids"]
    for r in sel["records"]:
        assert r["definition"].strip() in text
        assert r["audit_rationale"].strip() in text
        assert r["source_citation"].strip() in text
        assert r["notes"].strip() not in text  # long quotes are left out


def test_records_and_inputs_not_modified(tx, sel):
    tx_before, sel_before = copy.deepcopy(tx), copy.deepcopy(sel)
    build_context(tx, sel)
    assert tx == tx_before and sel == sel_before


def test_selection_trace_not_shown(tx, sel):
    text = build_context(tx, sel)
    assert "after_hours_posting" not in text and "supplementary" not in text.lower()


def test_missing_values_shown_as_unknown_and_false_is_no(tx, sel):
    tx["posting_time"] = None
    tx["manual_entry"] = "UNKNOWN"
    text = build_context(tx, sel)
    assert "Posting time: UNKNOWN" in text and "Manual entry: UNKNOWN" in text
    tx["manual_entry"] = False
    assert "Manual entry: no" in build_context(tx, sel)


def test_untriggered_rule_and_empty_sections(tx, sel):
    tx["rule_evidence"][0]["triggered"] = False
    assert "NOT TRIGGERED" in build_context(tx, sel)
    tx.update(rule_evidence=[], ml_evidence=None, shap_evidence=[])
    text = build_context(tx, sel)
    for line in ["No rule evidence provided.", "No ML evidence provided.",
                 "No SHAP evidence provided."]:
        assert line in text


def test_no_crid_selected(tx, release, mapping):
    tx["signals"], tx["rule_evidence"], tx["shap_evidence"] = [], [], []
    empty = select_context(tx, release, mapping)
    assert "No CRID indicators were selected" in build_context(tx, empty)


def test_non_integer_amount(tx, sel):
    tx["amount"] = 1234.5
    assert "Amount: EUR 1,234.50" in build_context(tx, sel)


def test_mismatched_or_incomplete_input_rejected(tx, sel):
    other = dict(sel, transaction_id="TX999")
    with pytest.raises(ContextError, match="TX999"):
        build_context(tx, other)
    with pytest.raises(ContextError, match="records"):
        build_context(tx, {"transaction_id": "TX001"})
    with pytest.raises(ContextError, match="amount"):
        build_context({"transaction_id": "TX001", "transaction_type": "journal_entry"}, sel)
