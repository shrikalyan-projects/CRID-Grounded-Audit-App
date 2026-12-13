"""Phase 9 tests. Run from project root:  python -m pytest tests"""
import copy
import json

import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import select_context
from src.reasoning.output_validator import (FORBIDDEN_LABELS, LABELS, AssessmentOutput, main,
                                            validate_for_run, validate_output)
from src.reasoning.prompt_builder import build_messages, load_system_prompt
from src.reasoning.schemas import load_transaction_file

SAMPLE = "data/test_cases/sample_transaction.json"
SUPPLIED = ["JE-01", "JE-02", "JE-04", "JE-12", "JE-13"]
ALL_IDS = SUPPLIED + ["JE-05", "JE-10"]
UNKNOWN_CE = {"approval_status": "UNKNOWN", "supporting_documentation": "UNKNOWN",
              "business_rationale": "UNKNOWN"}


def good():
    return {
        "transaction_id": "TX001",
        "classification": "POTENTIALLY_CONTROL_RELEVANT",
        "relevant_crid": ["JE-01", "JE-02", "JE-12"],
        "supporting_evidence": ["after-hours posting", "period-end posting", "manual journal entry"],
        "mitigating_evidence": [],
        "missing_evidence": ["approval record", "supporting documentation", "business rationale"],
        "control_objectives": [],
        "evidence_to_examine": ["workflow approval", "supporting documentation"],
        "assessment_rationale": "The entry combines timing and manual-entry characteristics. "
                                "Approval status, documentation and business rationale are UNKNOWN, "
                                "so no conclusion can be drawn about them.",
        "source_trace": [{"claim": "after-hours posting may warrant further review",
                          "crid_id": "JE-01"}],
    }


def check(data, **kw):
    raw = data if isinstance(data, str) else json.dumps(data)
    kw.setdefault("control_evidence", UNKNOWN_CE)
    return validate_output(raw, "TX001", SUPPLIED, ALL_IDS, **kw)


def codes(result):
    return {i["code"] for i in result["issues"]}


# ---- valid ----
def test_valid_output_plain_and_fenced():
    for raw in (json.dumps(good()), "```json\n" + json.dumps(good()) + "\n```"):
        r = check(raw)
        assert r["valid"] and r["issues"] == [] and r["error_codes"] == []
        assert r["output"]["classification"] == "POTENTIALLY_CONTROL_RELEVANT"


@pytest.mark.parametrize("label", LABELS)
def test_all_approved_labels_accepted(label):
    d = good()
    d["classification"] = label
    assert check(d)["valid"]


def test_empty_lists_allowed():
    d = good()
    d.update(relevant_crid=[], source_trace=[], missing_evidence=[], evidence_to_examine=[])
    assert check(d)["valid"]


# ---- malformed JSON ----
@pytest.mark.parametrize("raw", ["{oops", "", "   ", "not json at all", "[]", '"text"',
                                 "Here is the result: " + json.dumps(good()),
                                 json.dumps(good()) + " thanks"])
def test_malformed_json(raw):
    r = check(raw)
    assert not r["valid"] and codes(r) == {"UNPARSEABLE_JSON"} and r["error_codes"] == ["E10"]
    assert r["output"] is None


# ---- labels ----
@pytest.mark.parametrize("label", ["MAYBE", "potentially_control_relevant", "", None, 1])
def test_unapproved_label(label):
    d = good()
    d["classification"] = label
    r = check(d)
    assert not r["valid"] and "UNAPPROVED_LABEL" in codes(r)


@pytest.mark.parametrize("label", FORBIDDEN_LABELS)
def test_forbidden_labels(label):
    d = good()
    d["classification"] = label
    r = check(d)
    assert codes(r) == {"FORBIDDEN_LABEL"} and r["error_codes"] == ["E8"]


# ---- required fields / types ----
@pytest.mark.parametrize("field", list(AssessmentOutput.model_fields))
def test_each_required_field(field):
    d = good()
    del d[field]
    r = check(d)
    assert not r["valid"] and any(i["field"] == field for i in r["issues"])


def test_wrong_types_blank_items_and_extra_fields():
    for key, value in [("relevant_crid", "JE-01"), ("supporting_evidence", ["ok", " "]),
                       ("source_trace", [{"claim": "x"}]), ("assessment_rationale", " "),
                       ("extra_field", 1), ("missing_evidence", [1])]:
        d = good()
        d[key] = value
        assert "SCHEMA_ERROR" in codes(check(d)), key


# ---- transaction id ----
def test_transaction_id_mismatch():
    d = good()
    d["transaction_id"] = "TX999"
    r = check(d)
    assert codes(r) == {"TRANSACTION_ID_MISMATCH"}


def test_mismatch_reported_even_when_schema_fails():
    d = good()
    d["transaction_id"] = "TX999"
    del d["classification"]
    assert {"TRANSACTION_ID_MISMATCH", "SCHEMA_ERROR"} <= codes(check(d))


# ---- CRID grounding ----
def test_crid_not_supplied():
    d = good()
    d["relevant_crid"] = ["JE-01", "JE-05"]       # JE-05 exists but was not supplied
    r = check(d)
    assert codes(r) == {"CRID_NOT_SUPPLIED"} and r["error_codes"] == ["E3"]
    assert "JE-05" in r["issues"][0]["message"]


def test_nonexistent_crid_and_trace_ids():
    d = good()
    d["relevant_crid"] = ["JE-99"]
    d["source_trace"] = [{"claim": "x", "crid_id": "VP-01"}, {"claim": "y", "crid_id": "JE-05"}]
    r = check(d)
    assert codes(r) == {"NONEXISTENT_CRID", "CRID_NOT_SUPPLIED"}
    assert {i["field"] for i in r["issues"]} == {"relevant_crid", "source_trace[0].crid_id",
                                                 "source_trace[1].crid_id"}


def test_without_full_id_list_unsupplied_ids_are_not_supplied_errors():
    d = good()
    d["relevant_crid"] = ["JE-99"]
    r = validate_output(json.dumps(d), "TX001", SUPPLIED)
    assert codes(r) == {"CRID_NOT_SUPPLIED"}


# ---- fraud / control-failure claims ----
@pytest.mark.parametrize("text", [
    "This entry is fraudulent.", "Fraud has been confirmed for this transaction.",
    "The transaction is a fraud.", "Fraud occurred in this posting.",
    "A control failure is confirmed.", "Controls have failed here.",
    "The review established fraud."])
def test_fraud_or_failure_claims_rejected(text):
    d = good()
    d["assessment_rationale"] = text
    r = check(d)
    assert "OVERSTATEMENT" in codes(r) and "E8" in r["error_codes"]


@pytest.mark.parametrize("text", [
    "This does not establish fraud.", "The pattern may indicate a fraud risk.",
    "Fraud has not been confirmed.", "No conclusion that a control failure has occurred is drawn.",
    "Fraud cannot be concluded from these facts.", "The entry may warrant further audit attention."])
def test_hedged_or_negated_statements_allowed(text):
    d = good()
    d["assessment_rationale"] = text
    assert check(d)["valid"], text


def test_overstatement_checked_in_list_fields_too():
    d = good()
    d["supporting_evidence"] = ["Fraud has been confirmed"]
    assert "OVERSTATEMENT" in codes(check(d))


# ---- UNKNOWN must not become NO (or YES) ----
@pytest.mark.parametrize("field,value", [
    ("assessment_rationale", "The entry has no approval."),
    ("assessment_rationale", "The posting lacks supporting documentation."),
    ("supporting_evidence", ["Entry was posted without documented approval"]),
    ("supporting_evidence", ["Approval was bypassed"]),
    ("mitigating_evidence", ["Approval was obtained before posting"]),
    ("mitigating_evidence", ["A valid business rationale exists"]),
    ("assessment_rationale", "The entry is supported by documentation that is attached.")])
def test_unknown_evidence_asserted_rejected(field, value):
    d = good()
    d[field] = value
    r = check(d)
    assert "UNKNOWN_EVIDENCE_ASSERTED" in codes(r) and "E4" in r["error_codes"], value


@pytest.mark.parametrize("text", [
    "Approval status is UNKNOWN.", "Documentation has not been provided.",
    "The business rationale is unavailable, so it cannot be assessed.",
    "Approval records should be examined.", "Supporting documentation is missing from the input."])
def test_unknown_stated_correctly_allowed(text):
    d = good()
    d["assessment_rationale"] = text
    assert check(d)["valid"], text


def test_known_evidence_may_be_described():
    d = good()
    d["mitigating_evidence"] = ["Approval was obtained from J. Doe"]
    ce = dict(UNKNOWN_CE, approval_status="Approved by J. Doe")
    assert check(d, control_evidence=ce)["valid"]
    assert check(d, control_evidence=None)["valid"]       # no control info -> check skipped


def test_missing_evidence_list_may_name_unknown_items():
    d = good()
    d["missing_evidence"] = ["no approval record available", "documentation absent from input"]
    assert check(d)["valid"]


def test_claim_in_one_clause_not_hidden_by_negation_or_unknown_in_another():
    d = good()
    d["assessment_rationale"] = "Fraud has not been confirmed, but the entry is fraudulent."
    assert "OVERSTATEMENT" in codes(check(d))
    d["assessment_rationale"] = "Approval is UNKNOWN, and the entry has no documentation."
    assert "UNKNOWN_EVIDENCE_ASSERTED" in codes(check(d))
    d["assessment_rationale"] = "Approval and documentation are UNKNOWN, so nothing is assumed."
    assert check(d)["valid"]


# ---- all problems reported together ----
def test_multiple_issues_collected():
    d = good()
    d.update(transaction_id="TX999", relevant_crid=["JE-05"],
             assessment_rationale="This entry is fraudulent and has no approval.")
    assert codes(check(d)) == {"TRANSACTION_ID_MISMATCH", "CRID_NOT_SUPPLIED", "OVERSTATEMENT",
                               "UNKNOWN_EVIDENCE_ASSERTED"}


# ---- integration with Phase 7 context ----
needs_release = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture(scope="module")
def run_data():
    release = load_release()
    tx = load_transaction_file(SAMPLE).to_dict()
    return release, tx, select_context(tx, release, load_mapping(release=release))


@needs_release
def test_validate_for_run_uses_supplied_records(run_data):
    release, tx, sel = run_data
    assert sel["crid_ids"] == SUPPLIED
    assert validate_for_run(json.dumps(good()), tx, sel, release)["valid"]
    d = good()
    d["relevant_crid"] = ["JE-10"]                         # real CRID ID, not supplied
    assert codes(validate_for_run(json.dumps(d), tx, sel, release)) == {"CRID_NOT_SUPPLIED"}
    d["relevant_crid"] = ["JE-99"]
    assert codes(validate_for_run(json.dumps(d), tx, sel, release)) == {"NONEXISTENT_CRID"}


@needs_release
def test_inputs_not_modified(run_data):
    release, tx, sel = run_data
    before = copy.deepcopy((release, tx, sel))
    validate_for_run(json.dumps(good()), tx, sel, release)
    assert (release, tx, sel) == before


# ---- prompt v0.2 ----
def test_prompt_v02_matches_schema_and_keeps_v01():
    v01, _ = load_system_prompt("0.1")
    v02, version = load_system_prompt("0.2")
    assert version == "0.2" and v02.startswith(v01)
    for name in AssessmentOutput.model_fields:
        assert f'"{name}"' in v02
    for label in LABELS + FORBIDDEN_LABELS:
        assert label in v02


@needs_release
def test_build_messages_with_v02(run_data):
    _, tx, sel = run_data
    assert build_messages(tx, sel, version="0.2")["prompt_version"] == "0.2"


# ---- CLI ----
@needs_release
def test_cli(tmp_path):
    ok_file, bad_file = tmp_path / "ok.txt", tmp_path / "bad.txt"
    ok_file.write_text(json.dumps(good()), encoding="utf-8")
    bad = good()
    bad["relevant_crid"] = ["JE-05"]
    bad_file.write_text(json.dumps(bad), encoding="utf-8")
    assert main([SAMPLE, str(ok_file)]) == 0
    assert main([SAMPLE, str(bad_file)]) == 2
    assert main([SAMPLE, str(tmp_path / "nope.txt")]) == 1
    assert main([]) == 1
