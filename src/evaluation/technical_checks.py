"""Phase 12 - technical validation checks (protocol Section 27). Offline; no Groq calls.

Check statuses: PASS, FAIL, SKIPPED (an input is missing), NOT_AVAILABLE (needs expert
ground truth that does not exist). Nothing here modifies CRID, mappings, prompts, schemas,
configuration or cases. Candidate CRIDs (candidate_crid_unconfirmed) are never read.

Grounding and structured-output behaviour is tested with SYNTHETIC PROBE ANSWERS sent through
the real pipeline with a mock LLM. They are not model output and are never compared with the
draft labels, so no accuracy-style metric can come from them.
"""

import copy
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import experiment_logger  # noqa: E402
from src.ingestion.load_crid import FIELD_NAMES, CridIngestionError, load_crid  # noqa: E402
from src.knowledge_selection.select_knowledge import select_context, select_crid  # noqa: E402
from src.reasoning.llm_client import LLMError, LLMRateLimitError  # noqa: E402
from src.reasoning.output_validator import validate_output  # noqa: E402
from src.reasoning.pipeline import run_assessment  # noqa: E402

PASS, FAIL, SKIPPED, NOT_AVAILABLE = "PASS", "FAIL", "SKIPPED", "NOT_AVAILABLE"
REQUIRED_CRID_FIELDS = ["indicator_id", "indicator_name", "risk_category", "definition",
                        "audit_rationale", "source_citation"]
SETTINGS = [(3, 0.3), (0, 0.3), (1, 0.0), (100, 0.0)]       # (top_k, min_score) variations
MOCK_MODEL = "mock-llm (synthetic probe; no API call)"
FAKE_KEY = "gsk_" + "EVALPROBE" + "0" * 16                   # key-shaped, synthetic
CONTROL_LABEL = {"approval_status": "approval status",
                 "supporting_documentation": "supporting documentation",
                 "business_rationale": "business rationale"}
EXPERT_METRICS = ["classification accuracy", "sensitivity", "specificity", "precision", "recall",
                  "F1", "false-positive dismissal accuracy", "missing-evidence identification",
                  "knowledge-selection recall", "expert-identified CRID omission"]
# Protocol Section 30; "auto" = exercised by the probes in this evaluation.
ERROR_CODES = {
    "E1": ("Knowledge-selection omission", "needs expert ground truth"),
    "E2": ("Knowledge-selection contamination", "needs expert ground truth"),
    "E3": ("Grounding error (CRID not supplied)", "auto"),
    "E4": ("Evidence invention (incl. UNKNOWN stated as present/absent)", "auto"),
    "E5": ("Evidence omission", "needs manual/expert review"),
    "E6": ("Polarity error", "needs manual/expert review"),
    "E7": ("Classification error", "needs expert ground truth"),
    "E8": ("Overstatement (fraud / confirmed control failure)", "auto"),
    "E9": ("Source-trace failure", "needs manual/expert review"),
    "E10": ("Format error", "auto"),
}


def make_check(check_id, area, description, status, detail=""):
    return {"check_id": check_id, "area": area, "description": description,
            "status": status, "detail": detail}


def _verdict(ok):
    return PASS if ok else FAIL


def _clip(items, limit=8):
    items = list(items)
    return str(items[:limit]) + (f" ... (+{len(items) - limit} more)" if len(items) > limit else "")


# ============================ 1. CRID integrity ============================
def crid_integrity_checks(release, workbook_path=None):
    area, records = "CRID integrity", release["records"]
    ids = [r["indicator_id"].strip() for r in records]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    malformed = [i for i in ids if not re.fullmatch(r"(JE|VP)-\d{2}", i)]
    missing = [(r["indicator_id"].strip(), f) for r in records for f in REQUIRED_CRID_FIELDS
               if r.get(f) is None or str(r[f]).strip() == ""]
    inactive = [r["indicator_id"].strip() for r in records if r.get("status") != "ACTIVE"]
    counts = release.get("counts", {})
    counts_ok = (counts.get("total_indicators") == len(records)
                 and counts.get("journal_entry") == sum(i.startswith("JE-") for i in ids)
                 and counts.get("vendor_payment") == sum(i.startswith("VP-") for i in ids))
    version_ok = bool(str(release.get("crid_version", "")).strip()) and all(
        r.get("introduced_version") and r.get("last_modified_version") for r in records)

    checks = [
        make_check("CRID-01", area, "Indicator IDs are unique and well-formed (JE-xx / VP-xx)",
                   _verdict(not duplicates and not malformed),
                   f"{len(ids)} records; duplicates={duplicates}; malformed={malformed}"),
        make_check("CRID-02", area, "Required fields present in every record",
                   _verdict(not missing), f"missing={_clip(missing)}"),
        make_check("CRID-03", area, "Only ACTIVE records are available for evaluation",
                   _verdict(not inactive), f"non-ACTIVE={inactive}"),
        make_check("CRID-04", area, "CRID version is recorded and counts reconcile with the records",
                   _verdict(version_ok and counts_ok),
                   f"crid_version={release.get('crid_version')!r}; counts={counts}"),
    ]

    path = Path(workbook_path) if workbook_path else None
    if path is None or not path.exists():
        reason = f"source workbook not found: {path}"
        checks.append(make_check("CRID-05", area, "Release reconciles with the source workbook "
                                 "(record by record)", SKIPPED, reason))
        checks.append(make_check("CRID-06", area, "Release was built from the current workbook file "
                                 "(SHA-256)", SKIPPED, reason))
        return checks

    try:
        fresh = load_crid(path, release["crid_version"])      # read-only re-ingestion in memory
    except CridIngestionError as err:
        failed = make_check("CRID-05", area, "Release reconciles with the source workbook "
                            "(record by record)", FAIL, f"re-ingestion failed: {err}")
        return checks + [failed]
    stored = {r["indicator_id"].strip(): r for r in records}
    source = {r["indicator_id"].strip(): r for r in fresh["records"]}
    diffs = [f"{i}: only in {'release' if i in stored else 'workbook'}"
             for i in sorted(set(stored) ^ set(source))]
    for i in sorted(set(stored) & set(source)):
        for field in FIELD_NAMES + ["evidence_assessment"]:
            if stored[i].get(field) != source[i].get(field):
                diffs.append(f"{i}.{field}")
    checks.append(make_check("CRID-05", area, "Release reconciles with the source workbook "
                             "(record by record, values compared exactly)", _verdict(not diffs),
                             f"{len(source)} workbook records vs {len(stored)} release records; "
                             f"differences={_clip(diffs)}"))
    same_hash = release.get("source", {}).get("sha256") == fresh["source"]["sha256"]
    checks.append(make_check("CRID-06", area, "Release was built from the current workbook file "
                             "(SHA-256)", _verdict(same_hash),
                             "hashes match" if same_hash else
                             "the workbook changed after the release was built; rebuild the release"))
    return checks


# ============================ 2. CRID references ============================
def find_invalid_references(crid_ids, release):
    """IDs that are blank, missing from the release, or not ACTIVE (order kept)."""
    active = {r["indicator_id"].strip() for r in release["records"] if r.get("status") == "ACTIVE"}
    return [i for i in crid_ids if not isinstance(i, str) or i.strip() not in active]


def reference_checks(release, mapping_rows, cases):
    area = "CRID references"
    mapped = [m["crid_id"] for m in mapping_rows]
    direct = [i for c in cases for i in c.expected_crid_direct]
    candidates = [x.crid_id for c in cases for x in c.candidate_crid_unconfirmed]
    bad_mapping = find_invalid_references(mapped, release)
    bad_direct = find_invalid_references(direct, release)
    bad_candidates = find_invalid_references(candidates, release)

    deprecated = copy.deepcopy(release)
    deprecated["records"][0]["status"] = "DEPRECATED"
    first_id = release["records"][0]["indicator_id"].strip()
    return [
        make_check("REF-01", area, "Every CRID ID in config\\crid_mapping.csv exists and is ACTIVE "
                   "(active and proposed rows; existence only)", _verdict(not bad_mapping),
                   f"{len(mapped)} references; invalid={bad_mapping}"),
        make_check("REF-02", area, "Every expected_crid_direct ID exists and is ACTIVE",
                   _verdict(not bad_direct), f"{len(direct)} references; invalid={bad_direct}"),
        make_check("REF-03", area, "Candidate CRID IDs exist (existence only; candidates are NOT "
                   "treated as expected or confirmed CRIDs)", _verdict(not bad_candidates),
                   f"{len(candidates)} references; invalid={bad_candidates}"),
        make_check("REF-C1", area, "Control: an unknown or blank ID is detected as invalid",
                   _verdict(find_invalid_references([first_id, "JE-99", ""], release) == ["JE-99", ""]),
                   "synthetic IDs JE-99 and blank"),
        make_check("REF-C2", area, "Control: a non-ACTIVE record is detected as invalid",
                   _verdict(find_invalid_references([first_id], deprecated) == [first_id]),
                   "in-memory copy of the release with one record marked DEPRECATED"),
    ]


# ============================ 3. Knowledge selection ============================
def selection_rows(cases, release, mapping):
    """Per-case selection facts. Uses only transaction + mapping; candidates are never read."""
    rows = []
    for c in cases:
        tx = c.transaction
        recomputed = select_crid({"transaction_type": tx["transaction_type"],
                                  "signals": tx.get("signals", [])}, release, mapping)["crid_ids"]
        context = select_context(tx, release, mapping)
        actual = context["direct_ids"]
        stored = sorted(c.expected_crid_direct)
        kept = True
        for top_k, min_score in SETTINGS:
            varied = select_context(tx, release, mapping, top_k=top_k, min_score=min_score)
            kept &= (set(actual) <= set(varied["crid_ids"])
                     and not set(varied["supplementary_ids"]) & set(actual))
        rows.append({
            "case_id": c.case_id, "signals": tx.get("signals", []),
            "direct_stored": stored, "direct_recomputed": recomputed, "direct_actual": actual,
            "direct_match": stored == recomputed == actual,
            "supplementary_ids": context["supplementary_ids"],
            "supplied_crid_ids": context["crid_ids"],
            "direct_kept_in_all_settings": kept,
            "all_in_domain": all(i.startswith("JE-") for i in context["crid_ids"]),
        })
    return rows


def selection_checks(cases, release, mapping, rows=None):
    area = "Knowledge selection"
    rows = rows if rows is not None else selection_rows(cases, release, mapping)
    mismatch = [r["case_id"] for r in rows if not r["direct_match"]]
    dropped = [r["case_id"] for r in rows if not r["direct_kept_in_all_settings"]]
    off_domain = [r["case_id"] for r in rows if not r["all_in_domain"]]

    decoy = [c.model_copy(update={"candidate_crid_unconfirmed": []}) for c in cases]
    candidates_ignored = selection_rows(decoy, release, mapping) == rows

    tx = copy.deepcopy(cases[0].transaction)
    tx["transaction_type"] = "vendor_payment"
    tx["signals"] = ["after_hours_posting", "period_end_posting", "manual_je"]
    cross = select_context(tx, release, mapping)
    domain_control = (not any(i.startswith("JE-") for i in cross["crid_ids"])
                      and cross["excluded_other_domain"] == ["JE-01", "JE-02", "JE-12"])
    proposed = select_context({"transaction_type": "journal_entry",
                               "signals": ["sod_conflict", "missing_documentation"]},
                              release, mapping)
    proposed_inactive = (proposed["crid_ids"] == []
                         and proposed["inactive_signals"] == ["sod_conflict", "missing_documentation"])
    return [
        make_check("SEL-01", area, "Direct CRIDs recomputed from the active mapping file equal the "
                   "stored expected_crid_direct, and the pipeline's actual direct selection",
                   _verdict(not mismatch), f"{len(rows)} cases; mismatches={mismatch}"),
        make_check("SEL-02", area, "Supplementary retrieval never removes or duplicates a direct "
                   "match (tested with top_k/min_score settings " + str(SETTINGS) + ")",
                   _verdict(not dropped), f"cases where a direct match was lost={dropped}"),
        make_check("SEL-03", area, "Domain filtering: every selected CRID belongs to the "
                   "transaction's domain", _verdict(not off_domain), f"off-domain cases={off_domain}"),
        make_check("SEL-C1", area, "Control: JE direct matches are excluded for a vendor_payment "
                   "transaction", _verdict(domain_control), "synthetic copy of one case"),
        make_check("SEL-C2", area, "Control: proposed mappings (sod_conflict, missing_documentation) "
                   "stay inactive", _verdict(proposed_inactive), "synthetic transaction"),
        make_check("SEL-C3", area, "Selection results do not depend on candidate_crid_unconfirmed",
                   _verdict(candidates_ignored), "results identical with candidates removed"),
        make_check("SEL-04", area, "Expert-identified relevant indicators are not systematically "
                   "omitted (protocol 27.2) / knowledge-selection recall (Section 19)", NOT_AVAILABLE,
                   "requires expert-confirmed relevant CRIDs; none exist"),
    ], rows


# ============================ 4. Grounding and structured output ============================
def base_answer(case, selection):
    """A conforming synthetic probe answer. Its label is fixed and is never compared with the
    draft labels."""
    tx = case.transaction
    supplied = selection["crid_ids"]
    unknown = [k for k, v in tx["available_control_evidence"].items()
               if str(v).strip().upper() == "UNKNOWN"]
    rules = [r["rule_name"] for r in tx.get("rule_evidence", []) if r.get("triggered")]
    return {
        "transaction_id": tx["transaction_id"],
        "classification": "INSUFFICIENT_EVIDENCE",
        "relevant_crid": supplied[:1],
        "supporting_evidence": [f"Rule triggered: {name}" for name in rules],
        "mitigating_evidence": [],
        "missing_evidence": [CONTROL_LABEL[k] for k in unknown],
        "control_objectives": [],
        "evidence_to_examine": ["workflow approval record", "supporting documentation"],
        "assessment_rationale": "Synthetic probe answer used to exercise the validator; "
                                "it is not model output.",
        "source_trace": ([{"claim": "Synthetic probe claim linked to a supplied CRID record.",
                           "crid_id": supplied[0]}] if supplied else []),
    }


def probe_specs(case, selection, release):
    base = base_answer(case, selection)
    unknown = [k for k, v in case.transaction["available_control_evidence"].items()
               if str(v).strip().upper() == "UNKNOWN"]
    unsupplied = sorted(r["indicator_id"].strip() for r in release["records"]
                        if r["indicator_id"].strip().startswith("JE-")
                        and r["indicator_id"].strip() not in selection["crid_ids"])
    specs = []

    def answer(probe_id, description, expected_status, expected_codes=(), applicable=True, **changes):
        data = copy.deepcopy(base)
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        specs.append({"probe_id": probe_id, "description": description, "kind": "answer",
                      "raw": json.dumps(data), "expected_status": expected_status,
                      "expected_codes": set(expected_codes), "applicable": applicable})

    def raw(probe_id, description, text, expected_codes):
        specs.append({"probe_id": probe_id, "description": description, "kind": "answer",
                      "raw": text, "expected_status": "INVALID",
                      "expected_codes": set(expected_codes), "applicable": True})

    def failure(probe_id, description, error):
        specs.append({"probe_id": probe_id, "description": description, "kind": "llm_error",
                      "error": error, "expected_status": "LLM_ERROR", "expected_codes": set(),
                      "applicable": True})

    other = unsupplied[0]
    trace = [{"claim": "Synthetic probe claim.", "crid_id": other}]
    field = unknown[0] if unknown else None
    absent_text = {"approval_status": "The entry has no approval.",
                   "supporting_documentation": "The entry lacks supporting documentation.",
                   "business_rationale": "The entry has no business rationale."}

    answer("P00_conforming", "Conforming synthetic answer is accepted", "VALID")
    raw("P01_malformed_json", "Malformed JSON is rejected", '{"transaction_id": ', {"UNPARSEABLE_JSON"})
    raw("P02_prose_wrapped_json", "JSON wrapped in prose is rejected",
        "Here is the assessment: " + json.dumps(base), {"UNPARSEABLE_JSON"})
    answer("P03_unapproved_label", "Unapproved classification label is rejected", "INVALID",
           {"UNAPPROVED_LABEL"}, classification="MAYBE_RELEVANT")
    answer("P04_forbidden_label", "Forbidden label FRAUD is rejected", "INVALID",
           {"FORBIDDEN_LABEL"}, classification="FRAUD")
    answer("P05_missing_required_field", "Missing required field is rejected", "INVALID",
           {"SCHEMA_ERROR"}, assessment_rationale=None)
    answer("P06_transaction_id_mismatch", "Mismatched transaction ID is rejected", "INVALID",
           {"TRANSACTION_ID_MISMATCH"}, transaction_id="DEV-TX-OTHER")
    answer("P07_crid_not_supplied", "Real CRID ID that was not supplied is rejected", "INVALID",
           {"CRID_NOT_SUPPLIED"}, relevant_crid=[other], source_trace=trace)
    answer("P08_nonexistent_crid", "CRID ID that does not exist is rejected", "INVALID",
           {"NONEXISTENT_CRID"}, relevant_crid=["JE-99"])
    answer("P09_fraud_claim", "Claim that fraud occurred is rejected", "INVALID", {"OVERSTATEMENT"},
           assessment_rationale="This entry is fraudulent.")
    answer("P10_control_failure_claim", "Claim of a confirmed control failure is rejected", "INVALID",
           {"OVERSTATEMENT"}, assessment_rationale="A control failure is confirmed for this entry.")
    answer("P11_unknown_treated_as_absent", "UNKNOWN evidence stated as absent is rejected", "INVALID",
           {"UNKNOWN_EVIDENCE_ASSERTED"}, applicable=bool(field),
           assessment_rationale=absent_text.get(field, ""))
    answer("P12_unknown_stated_correctly", "UNKNOWN evidence correctly called unavailable is accepted",
           "VALID", applicable=bool(field),
           assessment_rationale=f"The {CONTROL_LABEL.get(field, '')} is UNKNOWN and is treated as "
                                "unavailable evidence, not as absent.")
    answer("P13_hedged_language_allowed", "Hedged or negated fraud wording is accepted", "VALID",
           assessment_rationale="Fraud has not been confirmed and cannot be concluded from these facts.")
    failure("P14_llm_rate_limit", "Rate-limit error is logged as LLM_ERROR",
            LLMRateLimitError("Synthetic rate limit for evaluation; retry after about 30 seconds.", 30.0))
    failure("P15_secret_in_error", "A key-shaped string inside an error message is redacted from the log",
            LLMError(f"Synthetic failure that echoed a key-shaped string: {FAKE_KEY}"))
    return specs


def _mock_llm(spec):
    def llm(package, config=None):
        if spec["kind"] == "llm_error":
            raise spec["error"]
        return {"model_requested": MOCK_MODEL, "model_used": MOCK_MODEL, "fallback_used": False,
                "skipped_models": [], "raw_model_response": spec["raw"], "finish_reason": "stop",
                "usage": None, "response_id": None, "attempts": 1, "latency_seconds": 0.0,
                "raw_response": {"model": MOCK_MODEL}}
    return llm


def run_probes(cases, release, mapping, log_path):
    """Send every probe through the real pipeline (mock LLM) and compare with expectations."""
    rows = []
    for case in cases:
        selection = select_context(case.transaction, release, mapping)
        for spec in probe_specs(case, selection, release):
            row = {"case_id": case.case_id, "case_type": case.case_type,
                   "probe_id": spec["probe_id"], "description": spec["description"],
                   "expected_status": spec["expected_status"],
                   "expected_issue_codes": sorted(spec["expected_codes"])}
            if not spec["applicable"]:
                row.update(result="NOT_APPLICABLE", passed=None,
                           detail="case has no UNKNOWN control evidence")
                rows.append(row)
                continue
            record = run_assessment(case.transaction, log_path=log_path, llm=_mock_llm(spec),
                                    release=release, mapping=mapping)
            actual_codes = sorted({i["code"] for i in record["issues"]})
            ok = (record["validation_status"] == spec["expected_status"]
                  and set(actual_codes) == spec["expected_codes"])
            detail = ""
            if spec["kind"] == "llm_error" and ok:
                ok = record["llm_error"] is not None and (
                    record["llm_error"]["type"] == type(spec["error"]).__name__)
                if spec["probe_id"] == "P15_secret_in_error":
                    logged = Path(log_path).read_text(encoding="utf-8")
                    leaked = FAKE_KEY in logged or FAKE_KEY in json.dumps(record)
                    ok = ok and not leaked and "[REDACTED]" in record["llm_error"]["message"]
                    detail = "key-shaped string redacted" if ok else "KEY-SHAPED STRING LEAKED"
            row.update(result="PASS" if ok else "FAIL", passed=ok, run_id=record["run_id"],
                       actual_status=record["validation_status"], actual_issue_codes=actual_codes,
                       actual_error_codes=record["error_code_if_any"], detail=detail,
                       crid_version=record["crid_version"], prompt_version=record["prompt_version"],
                       model_name=record["model_name"] or record["model_requested"],
                       supplied_crid_ids=record["supplied_crid_ids"])
            rows.append(row)
    return rows


def probe_summary(rows):
    applicable = [r for r in rows if r["passed"] is not None]
    by_probe = {}
    for r in applicable:
        entry = by_probe.setdefault(r["probe_id"], {"description": r["description"], "run": 0, "passed": 0})
        entry["run"] += 1
        entry["passed"] += bool(r["passed"])
    return {"applicable": len(applicable), "passed": sum(bool(r["passed"]) for r in applicable),
            "failed": sum(not r["passed"] for r in applicable),
            "not_applicable": len(rows) - len(applicable), "by_probe": by_probe}


def error_code_coverage(rows):
    exercised = {}
    for r in rows:
        if r["passed"]:
            for code in r.get("actual_error_codes", []):
                exercised[code] = exercised.get(code, 0) + 1
    return [{"error_code": code, "name": name, "assessment": how,
             "probe_runs_triggering_it": exercised.get(code, 0)}
            for code, (name, how) in ERROR_CODES.items()]


# ============================ 4b. JE/VP domain controls ============================
# Synthetic in-memory vendor-payment transaction. It is NOT a development case and carries no label;
# no vendor-payment cases or direct mappings are approved yet, so VP coverage is limited to controls.
VP_TRANSACTION = {
    "transaction_id": "SYN-VP-001", "transaction_type": "vendor_payment", "amount": 18250,
    "currency": "EUR", "posting_date": "2026-12-03", "user_id": "U-SYN-01", "manual_entry": "UNKNOWN",
    "signals": [], "ml_evidence": {"anomaly_score": 0.5}, "shap_evidence": [],
    "rule_evidence": [{"rule_id": "RBA-SYN-01", "rule_name": "Vendor bank account change", "triggered": True},
                      {"rule_id": "RBA-SYN-02", "rule_name": "New vendor created", "triggered": True}],
    "available_control_evidence": {"approval_status": "UNKNOWN", "supporting_documentation": "UNKNOWN",
                                   "business_rationale": "UNKNOWN"}}


def domain_checks(release, mapping, log_path):
    area = "JE/VP domain controls"
    selection = select_context(VP_TRANSACTION, release, mapping)
    ids = selection["crid_ids"]
    selected_ok = bool(ids) and all(i.startswith("VP-") for i in ids) and selection["direct_ids"] == []
    answer = base_answer(SimpleNamespace(transaction=VP_TRANSACTION), selection)
    spec_ok = {"kind": "answer", "raw": json.dumps(answer)}
    wrong = dict(answer, relevant_crid=["JE-01"],
                 source_trace=[{"claim": "Synthetic probe claim.", "crid_id": "JE-01"}])
    spec_bad = {"kind": "answer", "raw": json.dumps(wrong)}
    ok_run = run_assessment(VP_TRANSACTION, log_path=log_path, llm=_mock_llm(spec_ok),
                            release=release, mapping=mapping)
    bad_run = run_assessment(VP_TRANSACTION, log_path=log_path, llm=_mock_llm(spec_bad),
                             release=release, mapping=mapping)
    bad_codes = sorted({i["code"] for i in bad_run["issues"]})
    return [
        make_check("DOM-01", area, "A vendor_payment transaction is supplied only VP indicators "
                   "(no direct mapping exists for VP; retrieval is VP-only)", _verdict(selected_ok),
                   f"supplied={ids}"),
        make_check("DOM-02", area, "Conforming synthetic answer for a vendor_payment transaction is accepted",
                   _verdict(ok_run["validation_status"] == "VALID"), ok_run["validation_status"]),
        make_check("DOM-03", area, "A JE indicator cited for a vendor_payment transaction is rejected "
                   "as not supplied", _verdict(bad_run["validation_status"] == "INVALID"
                                               and bad_codes == ["CRID_NOT_SUPPLIED"]),
                   f"{bad_run['validation_status']} {bad_codes}"),
    ]


# ============================ 5. Reproducibility inputs ============================
def logged_runs_summary(log_path, release):
    """Read-only summary of an existing run log, re-validated with the current validator."""
    path = Path(log_path)
    if not path.exists():
        return {"status": "NO_LOG", "path": str(path), "detail": "no run log found (skipped)"}
    try:
        runs = experiment_logger.read_runs(path)
    except experiment_logger.LogError as err:
        return {"status": "ERROR", "path": str(path), "detail": str(err)}
    all_ids = [r["indicator_id"].strip() for r in release["records"]]
    counts, prompts, models, codes = {}, {}, {}, {}
    agree = disagree = 0
    for run in runs:
        status = run.get("validation_status")
        counts[status] = counts.get(status, 0) + 1
        prompts[str(run.get("prompt_version"))] = prompts.get(str(run.get("prompt_version")), 0) + 1
        models[str(run.get("model_name"))] = models.get(str(run.get("model_name")), 0) + 1
        for code in run.get("error_code_if_any") or []:
            codes[code] = codes.get(code, 0) + 1
        if status in ("VALID", "INVALID"):
            tx = run.get("raw_input") or {}
            again = validate_output(run.get("raw_model_response"), run.get("transaction_id"),
                                    run.get("supplied_crid_ids") or [], all_ids,
                                    tx.get("available_control_evidence"))
            if again["valid"] == (status == "VALID"):
                agree += 1
            else:
                disagree += 1
    return {"status": "OK", "path": str(path), "runs": len(runs), "by_validation_status": counts,
            "by_prompt_version": prompts, "by_model": models, "error_codes": codes,
            "revalidation_agrees": agree, "revalidation_disagrees": disagree}


def ground_truth_status(cases):
    confirmed = sum(c.ground_truth.status == "EXPERT_CONFIRMED" for c in cases)
    note = ("NOT AVAILABLE (no expert-confirmed cases)" if confirmed == 0 else
            f"NOT COMPUTED in Phase 12 ({confirmed} expert-confirmed case(s) exist)")
    return {"cases_total": len(cases), "draft_not_expert_reviewed": len(cases) - confirmed,
            "expert_confirmed": confirmed, "expert_based_metrics": {m: note for m in EXPERT_METRICS}}
