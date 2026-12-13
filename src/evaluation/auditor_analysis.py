"""Phase 14 - experimental-condition comparison and auditor-response analysis (protocol Section 28.2).

Descriptive only: counts, means and medians per condition. No significance tests are run (the protocol
specifies none). Accuracy uses EXPERT labels, never AI output and never draft labels.
Excluded from formal results: test auditors (excluded_auditor_ids / prefixes, e.g. TEST_AUDITOR_001) and any
response for a transaction outside the validation/final sets (development, sample and UI test cases).
Auditor responses are read, never modified, and are never shown to experts or fed to the model.
"""

import hashlib
import json
import statistics

from src.evaluation.reasoning_metrics import NEGATIVE_LABEL, NOT_AVAILABLE, ratio
from src.evaluation.technical_checks import FAIL, PASS, make_check
from src.reasoning.schemas import parse_transaction

AI_CONTENT_KEYS = {"classification", "relevant_crid", "assessment_rationale", "supporting_evidence",
                   "raw_model_response", "parsed_response", "ai_classification"}


def fingerprint(tx):
    """Same canonical hash the app stores (src/app/app_logic.fingerprint) over the normalised transaction."""
    data = parse_transaction(tx).to_dict()
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def is_excluded_auditor(auditor_id, cfg):
    a = (auditor_id or "").strip().upper()
    ids = {x.upper() for x in cfg.get("excluded_auditor_ids", [])}
    prefixes = tuple(p.upper() for p in cfg.get("excluded_auditor_prefixes", []))
    return a in ids or bool(prefixes and a.startswith(prefixes))


def _mean(values):
    return round(sum(values) / len(values), 3) if values else NOT_AVAILABLE


def _condition_stats(rows, expert_by_tx):
    labelled = [(expert_by_tx[r["transaction_id"]].classification, r["auditor_classification"])
                for r in rows if r["transaction_id"] in expert_by_tx]
    negatives = [(e, a) for e, a in labelled if e == NEGATIVE_LABEL]
    times = [r["review_time_seconds"] for r in rows]
    return {"responses": len(rows), "auditors": len({r["auditor_id"] for r in rows}),
            "mean_review_time_s": _mean(times), "median_review_time_s": round(statistics.median(times), 3) if times else NOT_AVAILABLE,
            "mean_confidence": _mean([r["confidence"] for r in rows]),
            "expert_labelled_responses": len(labelled),
            "classification_accuracy": ratio(sum(e == a for e, a in labelled), len(labelled)),
            "false_positive_dismissal_accuracy": {"n": len(negatives),
                                                  "value": ratio(sum(a == NEGATIVE_LABEL for _, a in negatives), len(negatives))},
            "ai_assessment_shown": sum(bool(r["ai_assessment_shown"]) for r in rows)}


def _reliance(rows, expert_by_tx, ai_runs, cfg):
    if not cfg.get("metric_definitions", {}).get("reliance_definition_approved"):
        return {"status": NOT_AVAILABLE, "reason": "appropriate-reliance definition not approved by the research team "
                                                   "(formal config metric_definitions.reliance_definition_approved is false)"}
    m = {"ai_correct_auditor_agrees": 0, "ai_correct_auditor_disagrees": 0,
         "ai_wrong_auditor_agrees": 0, "ai_wrong_auditor_disagrees": 0}
    for r in rows:
        run = ai_runs.get(r.get("ai_run_id"))
        exp = expert_by_tx.get(r["transaction_id"])
        if r["condition"] != 3 or not r["ai_assessment_shown"] or not run or run["validation_status"] != "VALID" or not exp:
            continue
        ai = run["parsed_response"]["classification"]
        key = ("ai_correct" if ai == exp.classification else "ai_wrong") + (
            "_auditor_agrees" if r["auditor_classification"] == ai else "_auditor_disagrees")
        m[key] += 1
    n = sum(m.values())
    return {"status": "COMPUTED" if n else NOT_AVAILABLE, "n": n, **m,
            "appropriate_reliance_rate": ratio(m["ai_correct_auditor_agrees"] + m["ai_wrong_auditor_disagrees"], n),
            "overreliance_rate": ratio(m["ai_wrong_auditor_agrees"], n),
            "underreliance_rate": ratio(m["ai_correct_auditor_disagrees"], n),
            "definition": "framework definition: agree with correct AI or disagree with wrong AI = appropriate"}


def analyze_responses(responses, formal_cases, expert_labels, cfg, ai_runs_by_id=None):
    by_tx = {c.transaction["transaction_id"]: c for c in formal_cases}
    expert_by_tx = {t: expert_labels[by_tx[t].case_id] for t in by_tx if by_tx[t].case_id in expert_labels}
    tests = [r for r in responses if is_excluded_auditor(r.get("auditor_id"), cfg)]
    rest = [r for r in responses if r not in tests]
    outside = [r for r in rest if r["transaction_id"] not in by_tx]
    rows = [r for r in rest if r["transaction_id"] in by_tx]

    area = "Auditor-response integrity"
    stale = [r["response_id"] for r in rows if r["transaction_sha256"] != fingerprint(by_tx[r["transaction_id"]].transaction)]
    keys = [(r["auditor_id"], r["transaction_id"], r["condition"]) for r in rows]
    dups = sorted({k for k in keys if keys.count(k) > 1})
    inconsistent = [r["response_id"] for r in rows if r["ai_assessment_shown"] and r["condition"] != 3]
    leaked = [r["response_id"] for r in rows if AI_CONTENT_KEYS & set(r)]
    overlap = sorted({r["auditor_id"] for r in rows} & {l.expert_id for l in expert_labels.values()})
    checks = [
        make_check("AUD-01", area, "Each response's evidence fingerprint equals the current case transaction",
                   PASS if not stale else FAIL, f"mismatched={stale}"),
        make_check("AUD-02", area, "AI assessment recorded as shown only in condition 3",
                   PASS if not inconsistent else FAIL, f"inconsistent={inconsistent}"),
        make_check("AUD-03", area, "Auditor responses contain no AI content (independence preserved)",
                   PASS if not leaked else FAIL, f"responses with AI content={leaked}"),
        make_check("AUD-04", area, "No repeated (auditor, transaction, condition) responses",
                   PASS if not dups else FAIL, f"repeated={dups}"),
        make_check("AUD-05", area, "No pseudonym is used as both an auditor and an expert",
                   PASS if not overlap else FAIL, f"overlap={overlap}"),
    ]
    by_condition = {n: _condition_stats([r for r in rows if r["condition"] == n], expert_by_tx) for n in (1, 2, 3)}
    base = by_condition[1]
    metrics = ("mean_review_time_s", "mean_confidence", "classification_accuracy")
    comparison = [{"condition": n, **{f"{m}_minus_condition_1": (
        round(by_condition[n][m] - base[m], 4) if NOT_AVAILABLE not in (by_condition[n][m], base[m]) else NOT_AVAILABLE)
        for m in metrics}} for n in (2, 3)]
    return {"responses_total": len(responses),
            "excluded": {"test_auditors": len(tests), "outside_validation_and_final_sets": len(outside)},
            "included_in_formal_results": len(rows),
            "integrity_checks": checks, "by_condition": by_condition, "comparison_vs_condition_1": comparison,
            "appropriate_reliance": _reliance(rows, expert_by_tx, ai_runs_by_id or {}, cfg),
            "inferential_statistics": "NOT_IMPLEMENTED (the protocol specifies no test; descriptive results only)",
            "notes": ["Accuracy uses expert labels only; responses without an expert label count towards time and "
                      "confidence only.", "No result here is a research finding until real expert labels and real "
                      "auditor responses exist."]}
