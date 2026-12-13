"""Phase 14 tests - research evaluation report end to end. Offline: Groq is mocked, no network.
The scenario test uses clearly synthetic unit-test fixtures (labels, cases, responses); none ship as project data."""
import json
import re
import urllib.request
from datetime import datetime, timezone

import pytest

from src.app import auditor_store
from src.app.auditor_store import new_response
from src.evaluation import crid_regression as cr
from src.evaluation import datasets as ds
from src.evaluation import experiment_logger
from src.evaluation import formal_evaluation as fe
from src.evaluation import run_research_evaluation as rr
from src.evaluation.auditor_analysis import fingerprint
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
from src.reasoning import llm_client
from tests.helpers_phase14 import case, je_tx, make_dir, vp_tx
from tests.test_formal_evaluation import answers_llm, cases_by_id

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
P, N = "POTENTIALLY_CONTROL_RELEVANT", "LIKELY_NON_CONTROL_RELEVANT"
METRIC_NAMES = {"accuracy", "precision", "recall", "f1", "sensitivity", "specificity"}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network or Groq call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(fe, "call_llm", boom)
    monkeypatch.setattr(llm_client, "call_llm", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.setattr(experiment_logger, "DEFAULT_LOG_PATH", tmp_path / "ui_runs.jsonl")
    monkeypatch.setattr(auditor_store, "DEFAULT_PATH", tmp_path / "responses.jsonl")
    monkeypatch.setattr(fe, "RUNS_PATH", tmp_path / "formal_runs.jsonl")
    monkeypatch.setattr(fe, "INDEX_PATH", tmp_path / "formal_index.jsonl")
    monkeypatch.setattr(cr, "MANIFEST_PATH", tmp_path / "manifest.json")


def walk(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from walk(v)
    elif isinstance(node, list):
        for item in node:
            yield from walk(item)


# ----------------------------- the shipped project (no experts, no formal runs) -----------------------------
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    base = tmp_path_factory.mktemp("real")
    mp = pytest.MonkeyPatch()
    for target, name in ((urllib.request, "urlopen"), (fe, "call_llm"), (llm_client, "call_llm")):
        mp.setattr(target, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("network attempted")))
    mp.setattr(llm_client, "ENV_FILE", base / "no.env")
    responses = base / "responses.jsonl"
    release_tx = json.loads(ds.SAMPLE_FILE.read_text(encoding="utf-8"))
    rows = [{"response_id": "AR-1", "auditor_id": "TEST_AUDITOR_001", "transaction_id": release_tx["transaction_id"],
             "condition": 1}, {"response_id": "AR-2", "auditor_id": "A-01", "transaction_id": release_tx["transaction_id"],
                               "condition": 1}]
    responses.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    try:
        # the raw rows above are not full responses, so use the real reader on a valid file instead
        responses.write_text("", encoding="utf-8")
        valid = new_response(auditor_id="TEST_AUDITOR_001", transaction=release_tx, transaction_sha256="0" * 64,
                             condition=1, auditor_classification=P, confidence=3, review_time_seconds=5, crid_version="0.1")
        other = new_response(auditor_id="A-01", transaction=release_tx, transaction_sha256="0" * 64, condition=2,
                             auditor_classification=N, confidence=2, review_time_seconds=7, crid_version="0.1")
        for r in (valid, other):
            auditor_store.append_response(r, responses)
        report, paths = rr.run_research_evaluation(
            out_dir=base / "reports", responses_path=responses, ui_runs_path=base / "none.jsonl",
            formal_runs_path=base / "none_f.jsonl", formal_index_path=base / "none_i.jsonl",
            lock_path=base / "none.lock", manifest_path=base / "none_m.json",
            now=datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc))
    finally:
        mp.undo()
    return report, paths


def test_files_and_overall_status(real):
    report, paths = real
    assert paths["folder"].name == "research_evaluation_20261209T100000Z"
    for key in ("json", "markdown", "probe_log"):
        assert paths[key].exists() and paths[key].stat().st_size > 0
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["phase"] == 14
    av = report["automated_validation"]
    assert av["status"] == "PASS" and av["counts"]["FAIL"] == 0 and av["probe_summary"]["failed"] == 0
    assert report["environment"]["model_calls_made"] == 0 and report["environment"]["prompt_version"] == "0.2"


def test_automated_validation_covers_every_area(real):
    sections = real[0]["automated_validation"]["sections"]
    assert set(sections) == {"crid_integrity", "crid_workbook_reconciliation", "crid_references",
                             "knowledge_selection_development", "knowledge_selection_validation_final",
                             "grounding_and_structured_output", "je_vp_domain_controls", "dataset_separation",
                             "crid_release_tracking", "crid_update_regression_self_check", "formal_configuration",
                             "reproducibility"}
    status = {c["check_id"]: c["status"] for cs in sections.values() for c in cs}
    assert status["UI-01"] == "PASS" and status["ENV-01"] == "PASS" and status["GRO-01"] == "PASS"
    assert status["SEL-04"] == "NOT_AVAILABLE" and status["FRZ-01"] == "NOT_AVAILABLE"
    assert status["SPL-01"] == "SKIPPED" and status["LEAK-04"] == "SKIPPED" and status["MAN-01"] == "NOT_AVAILABLE"
    assert status["DOM-01"] == status["DOM-02"] == status["DOM-03"] == "PASS"
    domains = real[0]["automated_validation"]["probes_by_domain"]
    assert domains["vendor_payment"] == {"run": 16, "passed": 16}


def test_expert_dependent_results_are_not_available(real):
    report, paths = real
    ex = report["expert_dependent_evaluation"]
    assert ex["status"] == "NOT_AVAILABLE" and ex["performance_claims_allowed"] is False
    assert any("no expert labels" in r for r in ex["reasons_not_allowed"])
    assert any("no final test set" in r for r in ex["reasons_not_allowed"])
    assert ex["metrics_by_split"]["validation"]["status"] == "NOT_AVAILABLE"
    assert ex["metrics_by_split"]["development"]["status"] == "TUNING_ONLY"
    assert ex["expert_labels"]["adjudicated_cases"] == 0
    for key, value in walk(ex):
        if key.lower() in METRIC_NAMES:
            assert value == "NOT_AVAILABLE", key
    text = paths["markdown"].read_text(encoding="utf-8")
    assert "NOT_AVAILABLE" in text and "Performance claims allowed: **False**" in text


def test_test_auditor_responses_are_excluded(real):
    a = real[0]["auditor_analysis"]
    assert a["excluded"]["test_auditors"] == 1 and a["excluded"]["outside_validation_and_final_sets"] == 1
    assert a["included_in_formal_results"] == 0 and a["by_condition"][1]["responses"] == 0


def test_protocol_coverage_and_unresolved_items_are_reported(real):
    report, paths = real
    cov = {c["protocol"]: c for c in report["protocol_coverage"]}
    assert cov["28.1 Accuracy, sensitivity, specificity, precision, recall, F1, FP dismissal"]["status"] == "NOT_AVAILABLE"
    assert cov["27.1 CRID integrity + workbook reconciliation"]["status"] in ("PASS", "SKIPPED")
    assert cov["27.2 / 19 Expert-identified indicators not omitted; knowledge-selection recall"]["kind"] == "expert-dependent"
    assert cov["28.1 Expert missing-evidence identification"]["status"] == "NOT_AVAILABLE"
    unresolved = " | ".join(report["unresolved_requirements"])
    for needle in ("review flags remain UNRESOLVED", "No validation or final cases", "not frozen", "binary positive label",
                   "vendor-payment cases", "E5, E6, E9", "No formal Groq run"):
        assert needle in unresolved, needle
    assert report["crid"]["unresolved_review_flags"]["count"] == 9
    assert len(report["unresolved_grounding_concerns"]) == 4
    codes = {e["error_code"]: e["assessment"] for e in report["error_code_coverage"]}
    assert codes["E3"] == "auto" and codes["E1"] != "auto"
    md = paths["markdown"].read_text(encoding="utf-8")
    for heading in ("## 1. Automated technical validation", "## 2. Expert-dependent evaluation", "## 5. Protocol coverage",
                    "## 7. Unresolved requirements", "## 8. Unresolved grounding concerns"):
        assert heading in md


def test_no_secrets_in_the_report_files(real):
    for key in ("json", "markdown", "probe_log"):
        assert not re.search(r"gsk_[A-Za-z0-9_\-]{8,}", real[1][key].read_text(encoding="utf-8"))


def test_cli(tmp_path, capsys):
    assert rr.main(["--out-dir", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "Automated technical validation: PASS" in out and "Expert-dependent evaluation: NOT_AVAILABLE" in out
    assert "performance claims allowed: False" in out and "no Groq calls" in out
    assert rr.main(["--bogus"]) == 1 and rr.main(["--out-dir"]) == 1


# ----------------------------- full synthetic scenario (unit-test fixtures only) -----------------------------
def test_end_to_end_scenario_with_labels_runs_and_responses(tmp_path):
    val = [case("validation", 1, je_tx("validation", 1)), case("validation", 2, vp_tx("validation", 2))]
    d = make_dir(tmp_path, validation=val)
    cases_by_id.clear()
    cases_by_id.update({c["case_id"]: c["transaction"] for c in val})

    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"labels": [
        {"case_id": "VAL-001", "expert_id": "E-01", "reviewer_role": "unit-test fixture", "review_date": "2026-12-01",
         "classification": P, "relevant_crid": ["JE-12"]},
        {"case_id": "VAL-002", "expert_id": "E-01", "reviewer_role": "unit-test fixture", "review_date": "2026-12-01",
         "classification": N, "relevant_crid": []}]}), encoding="utf-8")

    cfg_path = tmp_path / "formal.json"
    cfg = json.loads(fe.CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["metric_definitions"]["binary_positive_label"] = P
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    fe.freeze("Unit Test Approver", path=cfg_path)
    frozen = fe.load_formal_config(cfg_path)
    fe.run_formal("validation", frozen, execute=True, llm=answers_llm([], classification=P), directory=d,
                  runs_path=tmp_path / "f_runs.jsonl", index_path=tmp_path / "f_index.jsonl",
                  lock_path=tmp_path / "lock.json")

    resp = tmp_path / "responses.jsonl"
    refs = {r.case_id: r for r in ds.load_split_cases("validation", d)}
    for auditor, ref, cls in (("A-01", "VAL-001", P), ("A-02", "VAL-002", P), ("TEST_AUDITOR_001", "VAL-001", N)):
        auditor_store.append_response(new_response(
            auditor_id=auditor, transaction=refs[ref].transaction, transaction_sha256=fingerprint(refs[ref].transaction),
            condition=1, auditor_classification=cls, confidence=3, review_time_seconds=12, crid_version="0.1"), resp)

    report, _ = rr.run_research_evaluation(
        out_dir=tmp_path / "out", directory=d, expert_path=labels, formal_config_path=cfg_path,
        formal_runs_path=tmp_path / "f_runs.jsonl", formal_index_path=tmp_path / "f_index.jsonl", responses_path=resp,
        ui_runs_path=tmp_path / "none.jsonl", lock_path=tmp_path / "lock.json", manifest_path=tmp_path / "m.json")
    assert report["automated_validation"]["status"] == "PASS"
    sections = report["automated_validation"]["sections"]
    assert {c["check_id"]: c["status"] for c in sections["knowledge_selection_validation_final"]} == {
        "SPL-01": "PASS", "SPL-02": "PASS", "SPL-03": "PASS"}
    assert {c["check_id"]: c["status"] for c in sections["formal_configuration"]}["FRZ-01"] == "PASS"

    m = report["expert_dependent_evaluation"]["metrics_by_split"]["validation"]
    assert m["status"] == "COMPUTED" and (m["cases"], m["expert_labelled"], m["formal_runs"]) == (2, 2, 2)
    c = m["classification"]
    assert c["accuracy_valid_only"] == 0.5 and c["accuracy_strict"] == 0.5 and c["valid_output_rate"] == 1.0
    assert c["per_class"][P] == {"support": 1, "predicted": 2, "precision": 0.5, "recall": 1.0, "f1": 0.6667}
    assert c["sensitivity"] == 1.0 and c["specificity"] == 0.0 and c["confusion"] == {"tp": 1, "fn": 0, "tn": 0, "fp": 1}
    assert m["false_positive_dismissal_accuracy"] == {"n": 1, "value": 0.0}
    assert m["knowledge_selection"]["cases_with_expert_relevant_crid"] == 1 and m["knowledge_selection"]["micro_recall"] == 1.0
    assert m["automated_run_metrics"]["valid_rate"] == 1.0 and m["automated_run_metrics"]["unsupported_claim_rate_E3_E4_E8"] == 0.0
    assert m["expert_missing_evidence_identification"]["status"] == "NOT_AVAILABLE"
    assert m["error_codes_E1_E10"]["E7"] == 1 and m["error_codes_E1_E10"]["E3"] == 0
    assert report["expert_dependent_evaluation"]["metrics_by_split"]["final"]["status"] == "NOT_AVAILABLE"
    ex = report["expert_dependent_evaluation"]
    assert ex["performance_claims_allowed"] is False and any("no final test set" in r for r in ex["reasons_not_allowed"])
    a = report["auditor_analysis"]
    assert a["excluded"]["test_auditors"] == 1 and a["included_in_formal_results"] == 2
    c1 = a["by_condition"][1]
    assert c1["responses"] == 2 and c1["classification_accuracy"] == 0.5
    assert c1["false_positive_dismissal_accuracy"] == {"n": 1, "value": 0.0}
    assert all(k["status"] == "PASS" for k in a["integrity_checks"])
