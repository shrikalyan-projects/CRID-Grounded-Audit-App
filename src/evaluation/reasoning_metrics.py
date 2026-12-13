"""Phase 14 - protocol metrics (Sections 19, 28.1, 30). Pure functions; no I/O, no model calls.

Every metric whose inputs do not exist is the string "NOT_AVAILABLE" (never 0, never a guess).
Expert-dependent metrics need expert-confirmed labels; automated metrics need only run records.
"""

from src.reasoning.output_validator import LABELS

NOT_AVAILABLE = "NOT_AVAILABLE"
NEGATIVE_LABEL = "LIKELY_NON_CONTROL_RELEVANT"
UNSUPPORTED_CODES = {"E3", "E4", "E8"}
CONTROL_KEYWORDS = {"approval_status": ("approv",), "supporting_documentation": ("document",),
                    "business_rationale": ("rationale", "business")}


def ratio(n, d):
    return round(n / d, 4) if d else NOT_AVAILABLE


def _mean(values):
    nums = [v for v in values if v != NOT_AVAILABLE]
    return round(sum(nums) / len(nums), 4) if nums else NOT_AVAILABLE


# ----------------------------- classification (expert-dependent) -----------------------------
def classification_metrics(pairs, positive_label=None):
    """pairs: [(expert_label, predicted_label or None)]. None = no valid output for that case.

    accuracy_strict counts a missing output as wrong; the other metrics use cases with a valid output.
    sensitivity/specificity use positive_label vs all other labels and need an approved definition.
    """
    n = len(pairs)
    if n == 0:
        return {"n_labelled": 0, "status": NOT_AVAILABLE, "reason": "no expert-labelled cases with runs"}
    valid = [(e, p) for e, p in pairs if p is not None]
    correct = sum(e == p for e, p in valid)
    per_class = {}
    for label in LABELS:
        tp = sum(e == label and p == label for e, p in valid)
        fp = sum(e != label and p == label for e, p in valid)
        fn = sum(e == label and p != label for e, p in valid)
        per_class[label] = {"support": tp + fn, "predicted": tp + fp, "precision": ratio(tp, tp + fp),
                            "recall": ratio(tp, tp + fn),
                            "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    out = {"n_labelled": n, "n_valid_predictions": len(valid), "valid_output_rate": ratio(len(valid), n),
           "accuracy_valid_only": ratio(correct, len(valid)), "accuracy_strict": ratio(correct, n),
           "per_class": per_class,
           "macro_precision": _mean([c["precision"] for c in per_class.values() if c["predicted"]]),
           "macro_recall": _mean([c["recall"] for c in per_class.values() if c["support"]]),
           "macro_f1": _mean([c["f1"] for c in per_class.values() if c["support"] or c["predicted"]])}
    if positive_label is None:
        out.update(sensitivity=NOT_AVAILABLE, specificity=NOT_AVAILABLE,
                   binary_reason="binary positive label not approved (formal config binary_positive_label is null)")
    else:
        tp = sum(e == positive_label and p == positive_label for e, p in valid)
        fn = sum(e == positive_label and p != positive_label for e, p in valid)
        tn = sum(e != positive_label and p != positive_label for e, p in valid)
        fp = sum(e != positive_label and p == positive_label for e, p in valid)
        out.update(sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp), positive_label=positive_label,
                   confusion={"tp": tp, "fn": fn, "tn": tn, "fp": fp})
    return out


def false_positive_dismissal_accuracy(pairs):
    """Among cases the expert judged LIKELY_NON_CONTROL_RELEVANT, the share the artifact also dismissed."""
    rows = [(e, p) for e, p in pairs if e == NEGATIVE_LABEL and p is not None]
    return {"n": len(rows), "value": ratio(sum(p == NEGATIVE_LABEL for _, p in rows), len(rows))}


# ----------------------------- knowledge selection (expert-dependent, no LLM) -----------------------------
def knowledge_selection_recall(items):
    """items: [{'case_id', 'relevant': [...expert...], 'supplied': [...], 'irrelevant': [...] or None}]."""
    usable = [i for i in items if i["relevant"]]
    per_case, found_total, relevant_total = [], 0, 0
    for i in usable:
        found = sorted(set(i["relevant"]) & set(i["supplied"]))
        found_total, relevant_total = found_total + len(found), relevant_total + len(set(i["relevant"]))
        per_case.append({"case_id": i["case_id"], "recall": ratio(len(found), len(set(i["relevant"]))),
                         "omitted": sorted(set(i["relevant"]) - set(i["supplied"]))})
    with_irrelevant = [i for i in items if i.get("irrelevant") is not None]
    contaminated = [{"case_id": i["case_id"], "irrelevant_supplied": sorted(set(i["irrelevant"]) & set(i["supplied"]))}
                    for i in with_irrelevant if set(i["irrelevant"]) & set(i["supplied"])]
    return {"cases_total": len(items), "cases_with_expert_relevant_crid": len(usable),
            "micro_recall": ratio(found_total, relevant_total),
            "macro_recall": _mean([c["recall"] for c in per_case]),
            "cases_with_full_recall": sum(c["recall"] == 1.0 for c in per_case),
            "omissions_E1": [c for c in per_case if c["omitted"]],
            "contamination_E2": ({"cases_with_expert_irrelevant_list": len(with_irrelevant),
                                  "cases_contaminated": contaminated} if with_irrelevant else NOT_AVAILABLE)}


# ----------------------------- automated, run-based metrics (no expert needed) -----------------------------
def grounding_metrics(runs):
    n = len(runs)
    if n == 0:
        return {"runs": 0, "status": NOT_AVAILABLE, "reason": "no formal runs"}
    reached = [r for r in runs if r["validation_status"] in ("VALID", "INVALID")]
    parsed = [r for r in reached if r.get("parsed_response") is not None]
    codes = lambda r: set(r.get("error_code_if_any") or [])   # noqa: E731
    return {"runs": n, "valid_rate": ratio(sum(r["validation_status"] == "VALID" for r in runs), n),
            "llm_error_rate": ratio(sum(r["validation_status"] == "LLM_ERROR" for r in runs), n),
            "format_error_rate_E10": ratio(sum("E10" in codes(r) for r in reached), len(reached)),
            "unsupported_claim_rate_E3_E4_E8": ratio(sum(bool(codes(r) & UNSUPPORTED_CODES) for r in parsed),
                                                      len(parsed)),
            "runs_with_parsed_output": len(parsed)}


def missing_evidence_coverage(runs):
    """Automated heuristic: do VALID answers name each UNKNOWN control-evidence field as missing?"""
    hit = total = 0
    for r in runs:
        if r["validation_status"] != "VALID":
            continue
        listed = " ".join(r["parsed_response"]["missing_evidence"]).lower()
        for field, value in r["raw_input"]["available_control_evidence"].items():
            if str(value).strip().upper() == "UNKNOWN":
                total += 1
                hit += any(k in listed for k in CONTROL_KEYWORDS[field])
    return {"unknown_fields_in_valid_runs": total, "named_as_missing": hit, "rate": ratio(hit, total),
            "note": "keyword heuristic on UNKNOWN control fields; not the expert missing-evidence metric"}


def error_code_summary(runs, expert_pairs, ks):
    """Protocol Section 30. E3/E4/E8/E10 from validator codes; E1/E2/E7 need expert labels; E5/E6/E9 manual."""
    counts = {}
    for r in runs:
        for code in set(r.get("error_code_if_any") or []):
            counts[code] = counts.get(code, 0) + 1
    valid_pairs = [(e, p) for e, p in expert_pairs if p is not None]
    manual = "NOT_ASSESSED (needs manual expert error coding)"
    return {
        "E1": len(ks["omissions_E1"]) if ks.get("cases_with_expert_relevant_crid") else NOT_AVAILABLE,
        "E2": (len(ks["contamination_E2"]["cases_contaminated"])
               if isinstance(ks.get("contamination_E2"), dict) else NOT_AVAILABLE),
        "E3": counts.get("E3", 0) if runs else NOT_AVAILABLE,
        "E4": counts.get("E4", 0) if runs else NOT_AVAILABLE,
        "E5": manual, "E6": manual,
        "E7": sum(e != p for e, p in valid_pairs) if valid_pairs else NOT_AVAILABLE,
        "E8": counts.get("E8", 0) if runs else NOT_AVAILABLE,
        "E9": manual,
        "E10": counts.get("E10", 0) if runs else NOT_AVAILABLE}
