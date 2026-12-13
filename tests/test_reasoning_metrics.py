"""Phase 14 tests - protocol metrics against hand-computed values. Offline, pure functions."""
from src.evaluation import reasoning_metrics as m

P, N, I = "POTENTIALLY_CONTROL_RELEVANT", "LIKELY_NON_CONTROL_RELEVANT", "INSUFFICIENT_EVIDENCE"
NA = m.NOT_AVAILABLE
PAIRS = [(P, P), (P, P), (P, N), (N, N), (N, P), (I, I), (I, None)]


def test_classification_metrics_hand_computed():
    r = m.classification_metrics(PAIRS, positive_label=P)
    assert (r["n_labelled"], r["n_valid_predictions"], r["valid_output_rate"]) == (7, 6, 0.8571)
    assert r["accuracy_valid_only"] == 0.6667 and r["accuracy_strict"] == 0.5714
    assert r["per_class"][P] == {"support": 3, "predicted": 3, "precision": 0.6667, "recall": 0.6667, "f1": 0.6667}
    assert r["per_class"][N] == {"support": 2, "predicted": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert r["per_class"][I] == {"support": 1, "predicted": 1, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert (r["macro_precision"], r["macro_recall"], r["macro_f1"]) == (0.7222, 0.7222, 0.7222)
    assert r["confusion"] == {"tp": 2, "fn": 1, "tn": 2, "fp": 1}
    assert r["sensitivity"] == 0.6667 and r["specificity"] == 0.6667


def test_binary_metrics_need_an_approved_positive_label():
    r = m.classification_metrics(PAIRS)
    assert r["sensitivity"] == NA and r["specificity"] == NA and "not approved" in r["binary_reason"]
    assert r["accuracy_valid_only"] == 0.6667                         # other metrics still computed


def test_no_pairs_or_no_valid_outputs_are_not_available():
    assert m.classification_metrics([])["status"] == NA
    r = m.classification_metrics([(P, None), (N, None)], positive_label=P)
    assert r["accuracy_valid_only"] == NA and r["accuracy_strict"] == 0.0 and r["valid_output_rate"] == 0.0
    assert r["per_class"][P]["precision"] == NA and r["sensitivity"] == NA and r["macro_f1"] == NA


def test_zero_denominators_are_not_zero():
    r = m.classification_metrics([(P, P)], positive_label=P)
    assert r["per_class"][N]["precision"] == NA and r["per_class"][N]["recall"] == NA
    assert r["specificity"] == NA and r["sensitivity"] == 1.0


def test_false_positive_dismissal():
    assert m.false_positive_dismissal_accuracy(PAIRS) == {"n": 2, "value": 0.5}
    assert m.false_positive_dismissal_accuracy([(P, P)]) == {"n": 0, "value": NA}
    assert m.false_positive_dismissal_accuracy([(N, None)])["value"] == NA


def test_knowledge_selection_recall_and_contamination():
    items = [{"case_id": "a", "relevant": ["JE-01", "JE-02"], "supplied": ["JE-01"], "irrelevant": None},
             {"case_id": "b", "relevant": ["JE-12"], "supplied": ["JE-12", "JE-13"], "irrelevant": ["JE-13"]},
             {"case_id": "c", "relevant": [], "supplied": ["JE-05"], "irrelevant": ["JE-05"]}]
    r = m.knowledge_selection_recall(items)
    assert r["cases_total"] == 3 and r["cases_with_expert_relevant_crid"] == 2
    assert r["micro_recall"] == 0.6667 and r["macro_recall"] == 0.75 and r["cases_with_full_recall"] == 1
    assert r["omissions_E1"] == [{"case_id": "a", "recall": 0.5, "omitted": ["JE-02"]}]
    assert r["contamination_E2"]["cases_with_expert_irrelevant_list"] == 2
    assert [c["case_id"] for c in r["contamination_E2"]["cases_contaminated"]] == ["b", "c"]


def test_knowledge_selection_not_available_without_labels():
    r = m.knowledge_selection_recall([])
    assert r["micro_recall"] == NA and r["macro_recall"] == NA and r["contamination_E2"] == NA
    assert m.knowledge_selection_recall([{"case_id": "x", "relevant": ["JE-01"], "supplied": [],
                                          "irrelevant": None}])["micro_recall"] == 0.0


def run(status, codes=(), parsed=True, missing=(), unknown=("approval_status",)):
    ce = {k: ("UNKNOWN" if k in unknown else "present") for k in
          ("approval_status", "supporting_documentation", "business_rationale")}
    return {"validation_status": status, "error_code_if_any": list(codes),
            "parsed_response": {"missing_evidence": list(missing)} if parsed else None,
            "raw_input": {"available_control_evidence": ce}}


def test_grounding_metrics():
    runs = [run("VALID"), run("INVALID", ["E3"]), run("INVALID", ["E10"], parsed=False),
            run("INVALID", ["E8", "E4"]), run("LLM_ERROR", parsed=False)]
    r = m.grounding_metrics(runs)
    assert r["runs"] == 5 and r["valid_rate"] == 0.2 and r["llm_error_rate"] == 0.2
    assert r["format_error_rate_E10"] == 0.25 and r["runs_with_parsed_output"] == 3
    assert r["unsupported_claim_rate_E3_E4_E8"] == 0.6667
    assert m.grounding_metrics([])["status"] == NA


def test_missing_evidence_coverage_heuristic():
    runs = [run("VALID", missing=["approval record"]), run("VALID", missing=["something else"]),
            run("INVALID", missing=["approval"], unknown=("approval_status",))]
    r = m.missing_evidence_coverage(runs)
    assert (r["unknown_fields_in_valid_runs"], r["named_as_missing"], r["rate"]) == (2, 1, 0.5)
    assert m.missing_evidence_coverage([])["rate"] == NA


def test_error_code_summary_separates_automated_expert_and_manual():
    runs = [run("INVALID", ["E3"]), run("INVALID", ["E3", "E10"]), run("VALID")]
    ks = m.knowledge_selection_recall([{"case_id": "a", "relevant": ["JE-01", "JE-02"], "supplied": ["JE-01"],
                                        "irrelevant": None}])
    s = m.error_code_summary(runs, [(P, P), (N, P)], ks)
    assert s["E3"] == 2 and s["E10"] == 1 and s["E4"] == 0 and s["E8"] == 0
    assert s["E1"] == 1 and s["E7"] == 1 and s["E2"] == NA
    assert all(str(s[c]).startswith("NOT_ASSESSED") for c in ("E5", "E6", "E9"))
    empty = m.error_code_summary([], [], m.knowledge_selection_recall([]))
    assert empty["E1"] == empty["E3"] == empty["E7"] == empty["E10"] == NA
