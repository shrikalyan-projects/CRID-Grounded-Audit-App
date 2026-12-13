"""Phase 12 tests - technical checks. Offline: no Groq or network calls.
Run from project root:  python -m pytest tests"""
import copy
import json
import re
import urllib.request
from datetime import date

import pytest

from src.evaluation import experiment_logger
from src.evaluation import technical_checks as tc
from src.evaluation.case_loader import CandidateCrid, GroundTruth, load_cases
from src.ingestion.load_crid import DEFAULT_INPUT
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.reasoning import llm_client, pipeline

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
needs_workbook = pytest.mark.skipif(not DEFAULT_INPUT.exists(), reason="CRID_MASTER.xlsx missing")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network or Groq call attempted - Phase 12 must stay offline")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(pipeline, "call_llm", boom)
    monkeypatch.setattr(llm_client, "call_llm", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


@pytest.fixture(scope="module")
def cases():
    return load_cases()


def status(checks):
    return {c["check_id"]: c["status"] for c in checks}


def mutated(release, change):
    copy_ = copy.deepcopy(release)
    change(copy_)
    return copy_


# ============================ CRID integrity ============================
def test_integrity_passes_on_real_release(release):
    result = status(tc.crid_integrity_checks(release, DEFAULT_INPUT))
    expected_workbook = "PASS" if DEFAULT_INPUT.exists() else "SKIPPED"
    assert result == {"CRID-01": "PASS", "CRID-02": "PASS", "CRID-03": "PASS", "CRID-04": "PASS",
                      "CRID-05": expected_workbook, "CRID-06": expected_workbook}


def test_integrity_detects_problems_without_modifying_the_input(release):
    before = copy.deepcopy(release)
    dup = mutated(release, lambda r: r["records"][1].update(indicator_id=r["records"][0]["indicator_id"]))
    assert status(tc.crid_integrity_checks(dup))["CRID-01"] == "FAIL"
    bad_id = mutated(release, lambda r: r["records"][0].update(indicator_id="XX-1"))
    assert status(tc.crid_integrity_checks(bad_id))["CRID-01"] == "FAIL"
    blank = mutated(release, lambda r: r["records"][0].update(definition="  "))
    assert status(tc.crid_integrity_checks(blank))["CRID-02"] == "FAIL"
    inactive = mutated(release, lambda r: r["records"][0].update(status="DEPRECATED"))
    assert status(tc.crid_integrity_checks(inactive))["CRID-03"] == "FAIL"
    counts = mutated(release, lambda r: r["counts"].update(total_indicators=99))
    assert status(tc.crid_integrity_checks(counts))["CRID-04"] == "FAIL"
    no_version = mutated(release, lambda r: r.update(crid_version=""))
    assert status(tc.crid_integrity_checks(no_version))["CRID-04"] == "FAIL"
    assert release == before


def test_missing_workbook_is_skipped_not_passed(release, tmp_path):
    result = status(tc.crid_integrity_checks(release, tmp_path / "nope.xlsx"))
    assert result["CRID-05"] == "SKIPPED" and result["CRID-06"] == "SKIPPED"
    assert status(tc.crid_integrity_checks(release, None))["CRID-05"] == "SKIPPED"


def test_unreadable_workbook_fails(release, tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_text("not a workbook", encoding="utf-8")
    assert status(tc.crid_integrity_checks(release, bad))["CRID-05"] == "FAIL"


@needs_workbook
def test_changed_source_value_or_stale_release_is_detected(release):
    changed = mutated(release, lambda r: r["records"][0].update(definition=r["records"][0]["definition"] + "x"))
    assert status(tc.crid_integrity_checks(changed, DEFAULT_INPUT))["CRID-05"] == "FAIL"
    stale = mutated(release, lambda r: r["source"].update(sha256="0" * 64))
    assert status(tc.crid_integrity_checks(stale, DEFAULT_INPUT))["CRID-06"] == "FAIL"
    missing = mutated(release, lambda r: r["records"].pop())
    assert status(tc.crid_integrity_checks(missing, DEFAULT_INPUT))["CRID-05"] == "FAIL"


# ============================ references ============================
def test_find_invalid_references(release):
    assert tc.find_invalid_references(["JE-01", "JE-99", "", None, " JE-02 "], release) == ["JE-99", "", None]
    deprecated = mutated(release, lambda r: r["records"][0].update(status="DEPRECATED"))
    assert tc.find_invalid_references(["JE-01", "JE-02"], deprecated) == ["JE-01"]


def test_reference_checks_pass_on_real_data(release, mapping, cases):
    assert set(status(tc.reference_checks(release, mapping, cases)).values()) == {"PASS"}


def test_reference_checks_detect_invalid_ids(release, mapping, cases):
    bad_mapping = mapping + [{"signal": "x", "crid_id": "JE-99", "status": "PROPOSED", "note": ""}]
    assert status(tc.reference_checks(release, bad_mapping, cases))["REF-01"] == "FAIL"
    bad_case = cases[0].model_copy(update={"expected_crid_direct": ["JE-99"]})
    assert status(tc.reference_checks(release, mapping, [bad_case]))["REF-02"] == "FAIL"
    cand = CandidateCrid(crid_id="JE-99", indicator_name="x", status="PROPOSED_UNCONFIRMED", basis="b")
    bad_cand = cases[0].model_copy(update={"candidate_crid_unconfirmed": [cand]})
    assert status(tc.reference_checks(release, mapping, [bad_cand]))["REF-03"] == "FAIL"


# ============================ knowledge selection ============================
def test_selection_rows_and_checks_pass(release, mapping, cases):
    checks, rows = tc.selection_checks(cases, release, mapping)
    assert len(rows) == 12
    assert all(r["direct_match"] and r["direct_kept_in_all_settings"] and r["all_in_domain"] for r in rows)
    result = status(checks)
    assert result.pop("SEL-04") == "NOT_AVAILABLE"
    assert set(result.values()) == {"PASS"}
    assert not any("candidate" in key for row in rows for key in row)


def test_stored_direct_mismatch_is_detected(release, mapping, cases):
    wrong = [cases[0].model_copy(update={"expected_crid_direct": ["JE-12"]})] + list(cases[1:])
    assert status(tc.selection_checks(wrong, release, mapping)[0])["SEL-01"] == "FAIL"


def test_selection_does_not_depend_on_candidates(release, mapping, cases):
    _, rows = tc.selection_checks(cases, release, mapping)
    decoys = [CandidateCrid(crid_id="JE-16", indicator_name="decoy", status="PROPOSED_UNCONFIRMED", basis="b")]
    altered = [c.model_copy(update={"candidate_crid_unconfirmed": decoys}) for c in cases]
    assert tc.selection_rows(altered, release, mapping) == rows


def test_lost_direct_match_is_detected(monkeypatch, release, mapping, cases):
    original = tc.select_context

    def broken(tx, rel, mp, top_k=3, min_score=0.3):
        result = original(tx, rel, mp, top_k=top_k, min_score=min_score)
        return dict(result, crid_ids=[]) if top_k == 0 else result
    monkeypatch.setattr(tc, "select_context", broken)
    rows = tc.selection_rows(cases, release, mapping)
    checks, _ = tc.selection_checks(cases, release, mapping, rows=rows)
    assert status(checks)["SEL-02"] == "FAIL"


# ============================ probes ============================
@pytest.fixture(scope="module")
def probe_result(release, mapping, cases, tmp_path_factory):
    log = tmp_path_factory.mktemp("probes") / "probe_runs.jsonl"
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(llm_client, "ENV_FILE", log.parent / "no.env")
    try:
        rows = tc.run_probes(cases, release, mapping, log)
    finally:
        monkeypatch.undo()
    return rows, log


def test_all_applicable_probes_behave_as_expected(probe_result):
    rows, _ = probe_result
    summary = tc.probe_summary(rows)
    assert (summary["applicable"], summary["passed"], summary["failed"], summary["not_applicable"]) == \
        (186, 186, 0, 6)
    assert set(summary["by_probe"]) == {
        "P00_conforming", "P01_malformed_json", "P02_prose_wrapped_json", "P03_unapproved_label",
        "P04_forbidden_label", "P05_missing_required_field", "P06_transaction_id_mismatch",
        "P07_crid_not_supplied", "P08_nonexistent_crid", "P09_fraud_claim",
        "P10_control_failure_claim", "P11_unknown_treated_as_absent", "P12_unknown_stated_correctly",
        "P13_hedged_language_allowed", "P14_llm_rate_limit", "P15_secret_in_error"}


def test_unknown_probes_only_apply_to_cases_with_unknown_evidence(probe_result):
    rows, _ = probe_result
    na = {(r["case_id"], r["probe_id"]) for r in rows if r["passed"] is None}
    assert na == {(f"DEV-A0{i}", p) for i in (1, 2, 3)
                  for p in ("P11_unknown_treated_as_absent", "P12_unknown_stated_correctly")}


def test_each_rejection_probe_triggers_its_specific_code(probe_result):
    rows, _ = probe_result
    expected = {"P01_malformed_json": ["UNPARSEABLE_JSON"], "P02_prose_wrapped_json": ["UNPARSEABLE_JSON"],
                "P03_unapproved_label": ["UNAPPROVED_LABEL"], "P04_forbidden_label": ["FORBIDDEN_LABEL"],
                "P05_missing_required_field": ["SCHEMA_ERROR"],
                "P06_transaction_id_mismatch": ["TRANSACTION_ID_MISMATCH"],
                "P07_crid_not_supplied": ["CRID_NOT_SUPPLIED"], "P08_nonexistent_crid": ["NONEXISTENT_CRID"],
                "P09_fraud_claim": ["OVERSTATEMENT"], "P10_control_failure_claim": ["OVERSTATEMENT"],
                "P11_unknown_treated_as_absent": ["UNKNOWN_EVIDENCE_ASSERTED"]}
    for r in rows:
        if r["probe_id"] in expected and r["passed"] is not None:
            assert r["actual_status"] == "INVALID" and r["actual_issue_codes"] == expected[r["probe_id"]]
        if r["probe_id"] in ("P00_conforming", "P12_unknown_stated_correctly",
                             "P13_hedged_language_allowed") and r["passed"] is not None:
            assert r["actual_status"] == "VALID" and r["actual_issue_codes"] == []


def test_probe_runs_are_logged_with_versions_and_mock_model(probe_result):
    rows, log = probe_result
    runs = experiment_logger.read_runs(log)
    assert len(runs) == 186
    counts = {}
    for run in runs:
        counts[run["validation_status"]] = counts.get(run["validation_status"], 0) + 1
        assert run["crid_version"] == "0.1" and run["prompt_version"] == "0.2"
        if run["validation_status"] == "LLM_ERROR":       # no model answered; configured model shown as requested
            assert run["model_name"] is None and run["llm_error"] is not None
        else:
            assert run["model_name"] == tc.MOCK_MODEL
    assert counts == {"VALID": 33, "INVALID": 129, "LLM_ERROR": 24}
    for r in rows:
        if r["passed"] is not None:
            assert r["crid_version"] == "0.1" and r["prompt_version"] == "0.2" and r["run_id"]


def test_key_shaped_string_never_reaches_the_log(probe_result):
    _, log = probe_result
    text = log.read_text(encoding="utf-8")
    assert tc.FAKE_KEY not in text and not re.search(r"gsk_[A-Za-z0-9_\-]{8,}", text)
    assert "[REDACTED]" in text


def test_probes_detect_a_broken_validator(monkeypatch, release, mapping, cases, tmp_path):
    def accept_everything(raw, transaction, selection, release=None):
        return {"valid": True, "output": {}, "issues": [], "error_codes": []}
    monkeypatch.setattr(pipeline, "validate_for_run", accept_everything)
    summary = tc.probe_summary(tc.run_probes(cases[:3], release, mapping, tmp_path / "p.jsonl"))
    assert summary["failed"] > 0 and summary["passed"] < summary["applicable"]


def test_error_code_coverage(probe_result):
    rows, _ = probe_result
    coverage = {e["error_code"]: e for e in tc.error_code_coverage(rows)}
    assert list(coverage) == [f"E{i}" for i in range(1, 11)]
    for code in ("E3", "E4", "E8", "E10"):
        assert coverage[code]["assessment"] == "auto" and coverage[code]["probe_runs_triggering_it"] > 0
    for code in ("E1", "E2", "E5", "E6", "E7", "E9"):
        assert coverage[code]["assessment"] != "auto" and coverage[code]["probe_runs_triggering_it"] == 0


# ============================ logged runs, ground truth ============================
def test_logged_runs_summary_cases(release, tmp_path):
    assert tc.logged_runs_summary(tmp_path / "none.jsonl", release)["status"] == "NO_LOG"
    corrupt = tmp_path / "bad.jsonl"
    corrupt.write_text("{oops\n", encoding="utf-8")
    assert tc.logged_runs_summary(corrupt, release)["status"] == "ERROR"


def test_logged_runs_revalidation(probe_result, release, tmp_path):
    _, log = probe_result
    summary = tc.logged_runs_summary(log, release)
    assert summary["status"] == "OK" and summary["runs"] == 186
    assert summary["revalidation_disagrees"] == 0 and summary["revalidation_agrees"] == 162
    assert summary["by_validation_status"] == {"VALID": 33, "INVALID": 129, "LLM_ERROR": 24}
    tampered = tmp_path / "tampered.jsonl"
    runs = experiment_logger.read_runs(log)
    first_invalid = next(r for r in runs if r["validation_status"] == "INVALID")
    first_invalid["validation_status"] = "VALID"
    tampered.write_text(json.dumps(first_invalid) + "\n", encoding="utf-8")
    assert tc.logged_runs_summary(tampered, release)["revalidation_disagrees"] == 1


def test_ground_truth_status_never_enables_metrics(cases):
    status_ = tc.ground_truth_status(cases)
    assert (status_["cases_total"], status_["draft_not_expert_reviewed"], status_["expert_confirmed"]) == (12, 12, 0)
    assert set(status_["expert_based_metrics"]) == set(tc.EXPERT_METRICS)
    assert all(v.startswith("NOT AVAILABLE") for v in status_["expert_based_metrics"].values())
    confirmed = GroundTruth(status="EXPERT_CONFIRMED", label_basis="protocol_type_inferred",
                            reviewer="Unit test reviewer (not real)", review_date=date(2026, 12, 9),
                            expected_crid_expert_confirmed=[])
    with_one = [cases[0].model_copy(update={"ground_truth": confirmed})] + list(cases[1:])
    later = tc.ground_truth_status(with_one)
    assert later["expert_confirmed"] == 1
    assert all(v.startswith("NOT COMPUTED") for v in later["expert_based_metrics"].values())


# ============================ JE/VP domain controls ============================
def test_vp_domain_controls_pass(release, mapping, tmp_path):
    assert set(status(tc.domain_checks(release, mapping, tmp_path / "d.jsonl")).values()) == {"PASS"}
    assert tc.VP_TRANSACTION["transaction_id"].startswith("SYN-VP-")        # not a development case


def test_vp_domain_control_detects_a_broken_validator(monkeypatch, release, mapping, tmp_path):
    monkeypatch.setattr(pipeline, "validate_for_run",
                        lambda raw, tx, sel, rel=None: {"valid": True, "output": {}, "issues": [], "error_codes": []})
    assert status(tc.domain_checks(release, mapping, tmp_path / "d.jsonl"))["DOM-03"] == "FAIL"
