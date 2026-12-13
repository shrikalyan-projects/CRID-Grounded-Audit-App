"""Phase 11 tests - development cases and loader. Offline: no Groq or network calls.
Run from project root:  python -m pytest tests"""
import copy
import json
import re
import urllib.request

import pytest

from src.evaluation import case_loader
from src.evaluation.case_loader import (DEV_FILE, CaseError, DevelopmentCase, check_cases,
                                        check_separation, check_type_characteristics,
                                        load_cases, main)
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.reasoning.schemas import load_transaction_file, parse_transaction

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
DRAFT_LABEL_BY_TYPE = {"A": "LIKELY_NON_CONTROL_RELEVANT", "B": "POTENTIALLY_CONTROL_RELEVANT",
                       "C": "INSUFFICIENT_EVIDENCE", "D": "POTENTIALLY_CONTROL_RELEVANT"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted - Phase 11 must stay offline")
    monkeypatch.setattr(urllib.request, "urlopen", boom)


@pytest.fixture(scope="module")
def cases():
    return load_cases()


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


@pytest.fixture
def raw():
    return json.loads(DEV_FILE.read_text(encoding="utf-8"))


def raw_case(raw, case_id="DEV-B01"):
    return copy.deepcopy(next(c for c in raw["cases"] if c["case_id"] == case_id))


def write(tmp_path, cases_list, split="development", name="cases.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"split": split, "cases": cases_list}), encoding="utf-8")
    return path


# ============================ the real cases file ============================
def test_twelve_cases_three_per_type(cases):
    assert len(cases) == 12
    for t in "ABCD":
        assert sum(1 for c in cases if c.case_type == t) == 3
    assert all(c.split == "development" for c in cases)


def test_ids_prefixes_and_uniqueness(cases):
    ids = [c.case_id for c in cases]
    tids = [c.transaction["transaction_id"] for c in cases]
    assert len(set(ids)) == 12 and len(set(tids)) == 12
    assert all(re.fullmatch(r"DEV-[A-D]\d{2}", i) for i in ids)
    assert all(re.fullmatch(r"DEV-TX-[A-D]\d{2}", t) for t in tids)
    assert all(c.case_id[4] == c.case_type for c in cases)
    assert "TX001" not in tids


def test_journal_entries_only_and_phase5_valid(cases):
    for c in cases:
        tx = parse_transaction(c.transaction)
        assert tx.transaction_type == "journal_entry"


def test_all_ground_truth_is_draft_and_unreviewed(cases):
    for c in cases:
        gt = c.ground_truth
        assert gt.status == "DRAFT_NOT_EXPERT_REVIEWED"
        assert gt.label_basis == "protocol_type_inferred"
        assert gt.reviewer is None and gt.review_date is None
        assert gt.expected_crid_expert_confirmed is None


def test_draft_labels_follow_type_policy(cases):
    for c in cases:
        assert c.expected_classification == DRAFT_LABEL_BY_TYPE[c.case_type], c.case_id


def test_no_flat_expected_crid_field_in_file(raw):
    for c in raw["cases"]:
        assert "expected_crid" not in c
        assert "expected_crid_direct" in c and "candidate_crid_unconfirmed" in c
    assert "NOT been reviewed" in raw["ground_truth_notice"]


def test_direct_crid_recomputed_from_active_mappings(cases, release, mapping):
    assert check_cases(cases, release, mapping) == []
    expected = {"DEV-A01": ["JE-02"], "DEV-A02": ["JE-01"], "DEV-A03": ["JE-12"],
                "DEV-B01": ["JE-01", "JE-02", "JE-12"], "DEV-B02": [],
                "DEV-B03": ["JE-01", "JE-12"], "DEV-C01": [], "DEV-C02": [], "DEV-C03": [],
                "DEV-D01": [], "DEV-D02": ["JE-12"], "DEV-D03": []}
    assert {c.case_id: sorted(c.expected_crid_direct) for c in cases} == expected


def test_mapping_file_still_has_3_active_and_2_proposed():
    rows = load_mapping()
    status = {}
    for r in rows:
        status.setdefault(r["status"], set()).add((r["signal"], r["crid_id"]))
    assert len(rows) == 5
    assert status["ACTIVE"] == {("after_hours_posting", "JE-01"), ("period_end_posting", "JE-02"),
                                ("manual_je", "JE-12")}
    assert status["PROPOSED"] == {("sod_conflict", "JE-10"), ("missing_documentation", "JE-16")}


def test_case_signals_are_active_and_never_proposed(cases):
    active = {"after_hours_posting", "period_end_posting", "manual_je"}
    for c in cases:
        signals = set(c.transaction.get("signals", []))
        assert signals <= active, c.case_id
        assert not signals & {"sod_conflict", "missing_documentation"}


def test_candidates_are_well_formed_only(cases, release):
    ids = {r["indicator_id"].strip(): r["indicator_name"].strip() for r in release["records"]}
    for c in cases:
        for cand in c.candidate_crid_unconfirmed:
            assert cand.status == "PROPOSED_UNCONFIRMED" and cand.basis
            assert cand.crid_id in ids and cand.indicator_name == ids[cand.crid_id]
            assert cand.crid_id not in c.expected_crid_direct
            assert "Not an approved mapping" in cand.basis and "not reviewed" in cand.basis


def test_type_characteristics_hold(cases):
    assert [p for c in cases for p in check_type_characteristics(c)] == []


def test_control_evidence_is_synthetic_and_never_bare_no(cases):
    for c in cases:
        for value in c.transaction["available_control_evidence"].values():
            assert value.strip().upper() not in {"NO", "N", "FALSE", "NONE"}
            assert value == "UNKNOWN" or "synthetic" in value.lower(), (c.case_id, value)


def test_no_model_output_or_keys_in_file():
    text = DEV_FILE.read_text(encoding="utf-8")
    assert "raw_model_response" not in text and not re.search(r"gsk_[A-Za-z0-9]", text)


def test_separation_from_sample_and_other_splits(cases):
    assert check_separation(cases) == []
    assert load_transaction_file("data/test_cases/sample_transaction.json").transaction_id == "TX001"


def test_c_cases_have_no_control_risk_signals(cases):
    for c in cases:
        if c.case_type == "C":
            tx = parse_transaction(c.transaction)
            assert not tx.signals and sum(r.triggered for r in tx.rule_evidence) <= 1


# ============================ loader rejections ============================
def test_valid_file_roundtrip(tmp_path, raw):
    assert len(load_cases(write(tmp_path, raw["cases"][:2]))) == 2


@pytest.mark.parametrize("field,value", [
    ("case_id", "DEV-X01"), ("case_id", "VAL-B01"), ("case_type", "A"),
    ("expected_classification", "FRAUD"), ("expected_classification", "MAYBE"),
    ("critical_evidence", []), ("case_purpose", " "), ("split", "validation")])
def test_bad_field_values_rejected(tmp_path, raw, field, value):
    case = raw_case(raw)
    case[field] = value
    with pytest.raises(CaseError):
        load_cases(write(tmp_path, [case]))


def test_flat_expected_crid_field_rejected(tmp_path, raw):
    case = raw_case(raw)
    case["expected_crid"] = ["JE-01"]
    with pytest.raises(CaseError, match="expected_crid"):
        load_cases(write(tmp_path, [case]))


def test_transaction_problems_rejected(tmp_path, raw):
    for mutate, message in [
        (lambda c: c["transaction"].update(amount="a lot"), "amount"),
        (lambda c: c["transaction"].update(transaction_type="vendor_payment"), "journal_entry"),
        (lambda c: c["transaction"].update(transaction_id="TX001"), "DEV-TX-"),
        (lambda c: c["transaction"]["available_control_evidence"].update(approval_status="NO"), "bare"),
        (lambda c: c["transaction"]["available_control_evidence"].update(supporting_documentation="none"), "bare"),
    ]:
        case = raw_case(raw)
        mutate(case)
        with pytest.raises(CaseError, match=message):
            load_cases(write(tmp_path, [case]))


def test_duplicate_ids_rejected(tmp_path, raw):
    a, b = raw_case(raw, "DEV-B01"), raw_case(raw, "DEV-B01")
    with pytest.raises(CaseError, match="Duplicate case_id"):
        load_cases(write(tmp_path, [a, b]))
    b = raw_case(raw, "DEV-B02")
    b["transaction"]["transaction_id"] = a["transaction"]["transaction_id"]
    with pytest.raises(CaseError, match="Duplicate transaction_id"):
        load_cases(write(tmp_path, [a, b]))


def test_candidate_status_must_be_proposed_unconfirmed(tmp_path, raw):
    case = raw_case(raw)
    case["candidate_crid_unconfirmed"][0]["status"] = "CONFIRMED"
    with pytest.raises(CaseError, match="status"):
        load_cases(write(tmp_path, [case]))


# ======================= reviewer metadata rules =======================
def test_draft_case_cannot_carry_review_data(tmp_path, raw):
    for key, value in [("reviewer", "Someone"), ("review_date", "2026-12-09"),
                       ("expected_crid_expert_confirmed", ["JE-01"])]:
        case = raw_case(raw)
        case["ground_truth"][key] = value
        with pytest.raises(CaseError, match="null"):
            load_cases(write(tmp_path, [case]))


def test_confirmed_needs_reviewer_date_and_list(tmp_path, raw):
    case = raw_case(raw)
    case["ground_truth"]["status"] = "EXPERT_CONFIRMED"
    with pytest.raises(CaseError, match="EXPERT_CONFIRMED needs"):
        load_cases(write(tmp_path, [case]))
    case["ground_truth"]["reviewer"] = "Test Reviewer (unit test only)"
    with pytest.raises(CaseError, match="EXPERT_CONFIRMED needs"):    # still no date / list
        load_cases(write(tmp_path, [case]))
    case["ground_truth"].update(review_date="2026-12-09", expected_crid_expert_confirmed=["JE-01"])
    assert load_cases(write(tmp_path, [case]))[0].ground_truth.status == "EXPERT_CONFIRMED"


def test_file_errors(tmp_path):
    with pytest.raises(CaseError, match="not found"):
        load_cases(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(CaseError, match="not valid JSON"):
        load_cases(bad)
    bad.write_text('{"split": "development"}', encoding="utf-8")
    with pytest.raises(CaseError, match="'cases' list"):
        load_cases(bad)
    with pytest.raises(CaseError, match="split must be"):
        load_cases(write(tmp_path, [], split="final"))


# ======================= offline checks catch inconsistencies =======================
def make(raw, case_id="DEV-B01", **changes):
    case = raw_case(raw, case_id)
    for key, value in changes.items():
        case[key] = value
    return DevelopmentCase.model_validate(case)


def test_direct_mismatch_is_reported(raw, release, mapping):
    wrong = make(raw, expected_crid_direct=["JE-01", "JE-02", "JE-12", "JE-10"])
    assert any("differs from the active mappings" in p for p in check_cases([wrong], release, mapping))
    missing = make(raw, expected_crid_direct=["JE-01"])
    assert check_cases([missing], release, mapping)


def test_proposed_or_unknown_signal_in_a_case_is_reported(raw, release, mapping):
    case = raw_case(raw, "DEV-D01")
    case["transaction"]["signals"] = ["sod_conflict"]
    problems = check_cases([DevelopmentCase.model_validate(case)], release, mapping)
    assert any("not an active mapping signal" in p for p in problems)


def test_bad_candidates_are_reported(raw, release, mapping):
    case = raw_case(raw)
    case["candidate_crid_unconfirmed"] = [
        {"crid_id": "JE-99", "indicator_name": "x", "status": "PROPOSED_UNCONFIRMED", "basis": "b"},
        {"crid_id": "JE-12", "indicator_name": "Manual Journal Entries",
         "status": "PROPOSED_UNCONFIRMED", "basis": "b"},
        {"crid_id": "JE-10", "indicator_name": "Wrong name",
         "status": "PROPOSED_UNCONFIRMED", "basis": "b"}]
    problems = "\n".join(check_cases([DevelopmentCase.model_validate(case)], release, mapping))
    assert "JE-99 is not in the CRID release" in problems
    assert "candidate JE-12 duplicates a direct CRID" in problems
    assert "name does not match" in problems


def test_type_characteristic_violations_are_reported(raw):
    a = raw_case(raw, "DEV-A01")
    a["transaction"]["available_control_evidence"]["approval_status"] = "UNKNOWN"
    assert check_type_characteristics(DevelopmentCase.model_validate(a))
    c = raw_case(raw, "DEV-C01")
    c["transaction"]["signals"] = ["manual_je"]
    assert check_type_characteristics(DevelopmentCase.model_validate(c))
    d = raw_case(raw, "DEV-D01")
    d["transaction"]["ml_evidence"]["anomaly_score"] = 0.95
    assert check_type_characteristics(DevelopmentCase.model_validate(d))


def test_separation_detects_collisions(tmp_path, raw, cases):
    (tmp_path / "sample_transaction.json").write_text(
        json.dumps({"transaction_id": "DEV-TX-A01"}), encoding="utf-8")
    (tmp_path / "validation_cases.json").write_text(json.dumps({"split": "validation", "cases": [
        {"case_id": "DEV-B01", "transaction": {"transaction_id": "VAL-TX-B01"}}]}), encoding="utf-8")
    problems = "\n".join(check_separation(cases, tmp_path))
    assert "DEV-TX-A01" in problems and "sample_transaction.json" in problems
    assert "DEV-B01" in problems and "validation_cases.json" in problems


# ======================= CLI and export =======================
def test_cli_summary(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Development cases: 12 (A:3 B:3 C:3 D:3)" in out
    assert "12 DRAFT_NOT_EXPERT_REVIEWED, 0 EXPERT_CONFIRMED" in out
    assert "All checks passed." in out
    assert "overlap" not in out.lower() and "recall" not in out.lower()   # no selection scoring


def test_export_writes_transaction_unchanged_and_runs_in_pipeline_schema(tmp_path, cases, capsys):
    out = tmp_path / "exports" / "b01.json"
    assert main(["--export-transaction", "DEV-B01", str(out)]) == 0
    stored = next(c.transaction for c in cases if c.case_id == "DEV-B01")
    assert json.loads(out.read_text(encoding="utf-8")) == stored
    assert load_transaction_file(out).transaction_id == "DEV-TX-B01"
    assert "no Groq call" in capsys.readouterr().out


def test_export_refuses_overwrite_and_bad_arguments(tmp_path):
    out = tmp_path / "t.json"
    out.write_text("keep me", encoding="utf-8")
    assert main(["--export-transaction", "DEV-A01", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "keep me"
    assert main(["--export-transaction", "DEV-ZZZ", str(tmp_path / "x.json")]) == 1
    assert not (tmp_path / "x.json").exists()
    assert main(["--export-transaction", "DEV-A01"]) == 1
    assert main(["--bogus"]) == 1


def test_loader_never_imports_the_llm_client():
    source = open(case_loader.__file__, encoding="utf-8").read()
    assert "llm_client" not in source and "groq" not in source.lower().replace("no groq", "")
