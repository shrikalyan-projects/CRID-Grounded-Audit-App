"""Phase 14 tests - condition comparison and auditor-response analysis. Offline; fixtures are synthetic."""
import copy
from datetime import date

import pytest

from src.app import app_logic
from src.app.auditor_store import new_response
from src.evaluation import auditor_analysis as aa
from src.evaluation import datasets as ds
from src.evaluation.reasoning_metrics import NOT_AVAILABLE as NA
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
from src.reasoning.schemas import parse_transaction
from tests.helpers_phase14 import case, je_tx, make_dir, vp_tx

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
P, N, I = "POTENTIALLY_CONTROL_RELEVANT", "LIKELY_NON_CONTROL_RELEVANT", "INSUFFICIENT_EVIDENCE"
CFG = {"excluded_auditor_ids": ["TEST_AUDITOR_001"], "excluded_auditor_prefixes": ["TEST_"],
       "metric_definitions": {"reliance_definition_approved": False}}


@pytest.fixture
def refs(tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1)),
                                       case("validation", 2, vp_tx("validation", 2))])
    return ds.load_split_cases("validation", d)


def expert(case_id, cls, expert_id="E-01"):
    return ds.ExpertLabel(case_id=case_id, expert_id=expert_id, reviewer_role="unit-test fixture",
                          review_date=date(2026, 12, 1), classification=cls, relevant_crid=[])


def response(ref, auditor, cond, cls, time_s, conf, ai=None):
    r = new_response(auditor_id=auditor, transaction=ref.transaction, transaction_sha256=aa.fingerprint(ref.transaction),
                     condition=cond, auditor_classification=cls, confidence=conf, review_time_seconds=time_s,
                     ai_record=ai, ai_shown=bool(ai), crid_version="0.1")
    return r.model_dump()


@pytest.fixture
def scenario(refs):
    v1, v2 = refs
    labels = {"VAL-001": expert("VAL-001", P), "VAL-002": expert("VAL-002", N)}
    ai = {"run_id": "RUN1", "validation_status": "VALID"}
    rows = [response(v1, "A-01", 1, P, 10, 2), response(v1, "A-02", 1, N, 30, 4), response(v2, "A-01", 1, N, 20, 3),
            response(v1, "A-03", 2, I, 50, 5), response(v1, "A-04", 3, P, 40, 4, ai=ai)]
    runs = {"RUN1": {"validation_status": "VALID", "parsed_response": {"classification": I}}}
    return refs, labels, rows, runs


def test_condition_statistics_hand_computed(scenario):
    refs, labels, rows, runs = scenario
    out = aa.analyze_responses(rows, refs, labels, CFG, runs)
    c1, c2, c3 = (out["by_condition"][n] for n in (1, 2, 3))
    assert (c1["responses"], c1["auditors"], c1["mean_review_time_s"], c1["median_review_time_s"],
            c1["mean_confidence"]) == (3, 2, 20.0, 20.0, 3.0)
    assert c1["classification_accuracy"] == 0.6667 and c1["expert_labelled_responses"] == 3
    assert c1["false_positive_dismissal_accuracy"] == {"n": 1, "value": 1.0}
    assert c2["classification_accuracy"] == 0.0 and c3["ai_assessment_shown"] == 1
    assert out["comparison_vs_condition_1"][0] == {"condition": 2, "mean_review_time_s_minus_condition_1": 30.0,
                                                   "mean_confidence_minus_condition_1": 2.0,
                                                   "classification_accuracy_minus_condition_1": -0.6667}
    assert all(c["status"] == "PASS" for c in out["integrity_checks"])
    assert "NOT_IMPLEMENTED" in out["inferential_statistics"]


def test_test_auditors_and_non_formal_cases_are_excluded(scenario):
    refs, labels, rows, runs = scenario
    extra = [response(refs[0], "TEST_AUDITOR_001", 1, P, 1, 5), response(refs[0], "test_anything", 2, P, 1, 5),
             dict(rows[0], response_id="AR-x", auditor_id="A-09", transaction_id="TX001", transaction_sha256="0" * 64)]
    out = aa.analyze_responses(rows + extra, refs, labels, CFG, runs)
    assert out["excluded"] == {"test_auditors": 2, "outside_validation_and_final_sets": 1}
    assert out["responses_total"] == 8 and out["included_in_formal_results"] == 5
    assert out["by_condition"][1]["responses"] == 3 and out["by_condition"][2]["responses"] == 1
    assert aa.is_excluded_auditor("test_auditor_001", CFG) and not aa.is_excluded_auditor("A-01", CFG)


def test_reliance_needs_an_approved_definition(scenario):
    refs, labels, rows, runs = scenario
    assert aa.analyze_responses(rows, refs, labels, CFG, runs)["appropriate_reliance"]["status"] == NA
    approved = dict(CFG, metric_definitions={"reliance_definition_approved": True})
    rel = aa.analyze_responses(rows, refs, labels, approved, runs)["appropriate_reliance"]
    assert rel["n"] == 1 and rel["ai_wrong_auditor_disagrees"] == 1
    assert (rel["appropriate_reliance_rate"], rel["overreliance_rate"], rel["underreliance_rate"]) == (1.0, 0.0, 0.0)
    assert aa.analyze_responses(rows, refs, labels, approved, {})["appropriate_reliance"]["status"] == NA


def test_integrity_checks_catch_problems(scenario):
    refs, labels, rows, runs = scenario

    def statuses(rs, lb=labels):
        return {c["check_id"]: c["status"] for c in aa.analyze_responses(rs, refs, lb, CFG, runs)["integrity_checks"]}
    stale = copy.deepcopy(rows)
    stale[0]["transaction_sha256"] = "0" * 64
    assert statuses(stale)["AUD-01"] == "FAIL"
    assert statuses(rows + [rows[0]])["AUD-04"] == "FAIL"
    ai_in_c1 = copy.deepcopy(rows)
    ai_in_c1[0]["ai_assessment_shown"] = True
    assert statuses(ai_in_c1)["AUD-02"] == "FAIL"
    leaky = copy.deepcopy(rows)
    leaky[0]["classification"] = P
    assert statuses(leaky)["AUD-03"] == "FAIL"
    assert statuses(rows, {"VAL-001": expert("VAL-001", P, expert_id="A-01")})["AUD-05"] == "FAIL"


def test_no_labels_means_accuracy_not_available_but_time_still_reported(scenario):
    refs, _, rows, runs = scenario
    c1 = aa.analyze_responses(rows, refs, {}, CFG, runs)["by_condition"][1]
    assert c1["classification_accuracy"] == NA and c1["mean_review_time_s"] == 20.0
    assert c1["false_positive_dismissal_accuracy"] == {"n": 0, "value": NA}


def test_no_responses_gives_not_available_everywhere(refs):
    out = aa.analyze_responses([], refs, {}, CFG)
    assert out["included_in_formal_results"] == 0
    assert all(c["mean_review_time_s"] == NA and c["classification_accuracy"] == NA for c in out["by_condition"].values())
    assert out["comparison_vs_condition_1"][0]["mean_review_time_s_minus_condition_1"] == NA


def test_inputs_are_not_modified(scenario):
    refs, labels, rows, runs = scenario
    before = copy.deepcopy(rows)
    aa.analyze_responses(rows, refs, labels, CFG, runs)
    assert rows == before


def test_fingerprint_matches_the_app(refs):
    raw = refs[0].transaction
    assert aa.fingerprint(raw) == app_logic.fingerprint(parse_transaction(raw).to_dict())
