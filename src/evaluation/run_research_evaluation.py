"""Phase 14 - research evaluation report: technical validation + expert-dependent evaluation, kept apart.

  python src\\evaluation\\run_research_evaluation.py [--out-dir reports]

Offline: no Groq call. Automated validation never needs experts. Every expert-dependent result is
NOT_AVAILABLE until real expert labels (data\\expert_labels\\expert_labels.json) and formal runs exist.
Draft labels of the development cases are never used as ground truth. Writes
reports\\research_evaluation_<UTC time>\\research_evaluation_report.json / .md and probe_runs.jsonl.
"""

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.app import app_logic  # noqa: E402
from src.app.auditor_store import AuditorStoreError, read_responses  # noqa: E402
from src.app import auditor_store  # noqa: E402
from src.evaluation import crid_regression as cr  # noqa: E402
from src.evaluation import experiment_logger  # noqa: E402
from src.evaluation import formal_evaluation as fe  # noqa: E402
from src.evaluation import reasoning_metrics as rm  # noqa: E402
from src.evaluation import technical_checks as tc  # noqa: E402
from src.evaluation.auditor_analysis import analyze_responses  # noqa: E402
from src.evaluation.case_loader import DEV_FILE, CaseError, load_cases  # noqa: E402
from src.evaluation.datasets import (EXPERT_LABELS_FILE, LOCK_FILE, DatasetError, inventory,  # noqa: E402
                                     leakage_checks, load_all_cases, load_expert_labels, sha256_file)
from src.evaluation.technical_checks import FAIL, NOT_AVAILABLE, PASS, SKIPPED, make_check  # noqa: E402
from src.ingestion.load_crid import DEFAULT_INPUT as DEFAULT_WORKBOOK  # noqa: E402
from src.knowledge_selection.direct_mapping import (DEFAULT_MAPPING, DEFAULT_RELEASE,  # noqa: E402
                                                    MappingError, load_mapping, load_release)
from src.knowledge_selection.select_knowledge import select_context, select_crid  # noqa: E402
from src.reasoning.llm_client import LLMError, load_llm_config  # noqa: E402
from src.reasoning.pipeline import PIPELINE_PROMPT_VERSION  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
PREFIX = {"journal_entry": "JE-", "vendor_payment": "VP-"}
GROUNDING_CONCERNS = [
    "The validator checks CRID IDs, labels, schema, transaction ID, fraud/control-failure wording and UNKNOWN "
    "wording with keyword/clause heuristics; it can miss paraphrased claims and cannot verify other facts (E4 only partly).",
    "source_trace links (claim -> CRID) are checked for CRID supply, not for whether the claim is supported (E9 not assessed).",
    "Rejected model output is kept in logs\\runs.jsonl / formal_runs.jsonl for the research team; the UI shows only a "
    "safe message and error codes (checked below on the view model; the rendering itself is covered by the Phase 13 UI tests).",
    "UNKNOWN handling in answers is a heuristic safety net, not proof that no answer treats UNKNOWN as NO."]


def worst(checks):
    states = {c["status"] for c in checks}
    for s in (FAIL, NOT_AVAILABLE, SKIPPED):
        if s in states:
            return s
    return PASS


def split_selection_checks(refs, release, mapping):
    area = "JE/VP selection on validation and final cases"
    if not refs:
        return [make_check(f"SPL-0{i}", area, d, SKIPPED, "no validation or final cases yet") for i, d in
                ((1, "Direct CRIDs recomputed from the active mappings equal the actual direct selection"),
                 (2, "Supplementary retrieval never drops a direct match"),
                 (3, "Every supplied CRID belongs to the transaction's domain (JE or VP)"))], []
    rows = []
    for r in refs:
        tx = r.transaction
        recomputed = select_crid({"transaction_type": tx["transaction_type"], "signals": tx.get("signals", [])},
                                 release, mapping)["crid_ids"]
        ctx = select_context(tx, release, mapping)
        kept = all(set(ctx["direct_ids"]) <= set(select_context(tx, release, mapping, top_k=k, min_score=m)["crid_ids"])
                   for k, m in tc.SETTINGS)
        rows.append({"case_id": r.case_id, "split": r.split, "transaction_type": tx["transaction_type"],
                     "direct_recomputed": recomputed, "direct_actual": ctx["direct_ids"],
                     "direct_match": recomputed == ctx["direct_ids"], "direct_kept": kept,
                     "in_domain": all(i.startswith(PREFIX[tx["transaction_type"]]) for i in ctx["crid_ids"]),
                     "supplied": ctx["crid_ids"]})
    bad = lambda key: [r["case_id"] for r in rows if not r[key]]  # noqa: E731
    ok = lambda key: PASS if not bad(key) else FAIL  # noqa: E731
    return [make_check("SPL-01", area, "Direct CRIDs recomputed from the active mappings equal the actual direct selection",
                       ok("direct_match"), f"{len(rows)} cases; mismatches={bad('direct_match')}"),
            make_check("SPL-02", area, "Supplementary retrieval never drops a direct match",
                       ok("direct_kept"), f"dropped={bad('direct_kept')}"),
            make_check("SPL-03", area, "Every supplied CRID belongs to the transaction's domain (JE or VP)",
                       ok("in_domain"), f"off-domain={bad('in_domain')}")], rows


def ui_exposure_check(probe_log, release):
    """The auditor-facing view of INVALID/LLM_ERROR runs must not contain the rejected model text."""
    area = "Rejected-output exposure"
    leaks, checked = [], 0
    for run in experiment_logger.read_runs(probe_log):
        if run["validation_status"] == "VALID":
            continue
        checked += 1
        view = app_logic.assessment_view(run, release)
        surface = " ".join([view["message"] or "", json.dumps(view["technical"]),
                            *[f"{i['error_code']} {i['code']}" for i in view["issues"]]])
        parsed = run.get("parsed_response") if isinstance(run.get("parsed_response"), dict) else {}
        fragments = [f for f in ((run.get("raw_model_response") or "")[:60], str(parsed.get("assessment_rationale", "")))
                     if f.strip()]
        if view["show"] or "assessment" in view or any(f in surface for f in fragments):
            leaks.append(run["run_id"])
    return make_check("UI-01", area, "Auditor-facing view of rejected or failed runs contains no model text and no assessment",
                      PASS if not leaks else FAIL, f"{checked} non-VALID runs checked; leaks={leaks}")


def _pairs_and_items(refs, labels, runs, release, mapping):
    latest = {r["case_id"]: r for r in runs}
    pairs, items = [], []
    for ref in refs:
        label = labels.get(ref.case_id)
        if not label:
            continue
        run = latest.get(ref.case_id)
        if run is not None:
            pairs.append((label.classification,
                          run["parsed_response"]["classification"] if run["validation_status"] == "VALID" else None))
        items.append({"case_id": ref.case_id, "relevant": label.relevant_crid,
                      "supplied": select_context(ref.transaction, release, mapping)["crid_ids"],
                      "irrelevant": label.clearly_irrelevant_crid})
    return pairs, items


def split_metrics(split, refs, labels, runs, release, mapping, cfg):
    labelled = [r for r in refs if r.case_id in labels]
    attempts = len(runs)
    runs = list({r["case_id"]: r for r in runs}.values())          # latest attempt per case
    out = {"split": split, "cases": len(refs), "expert_labelled": len(labelled), "formal_runs": len(runs),
           "run_attempts": attempts}
    if not labelled:
        reason = "no expert-labelled cases in this split"
        return {**out, "status": NOT_AVAILABLE, "reason": reason,
                "automated_run_metrics": rm.grounding_metrics(runs) if runs else {"status": NOT_AVAILABLE, "reason": "no formal runs"}}
    pairs, items = _pairs_and_items(refs, labels, runs, release, mapping)
    ks = rm.knowledge_selection_recall(items)
    return {**out, "status": "COMPUTED",
            "classification": rm.classification_metrics(pairs, cfg["metric_definitions"].get("binary_positive_label")),
            "false_positive_dismissal_accuracy": rm.false_positive_dismissal_accuracy(pairs),
            "knowledge_selection": ks,
            "automated_run_metrics": rm.grounding_metrics(runs) if runs else {"status": NOT_AVAILABLE, "reason": "no formal runs"},
            "missing_evidence_heuristic": rm.missing_evidence_coverage(runs) if runs else NOT_AVAILABLE,
            "expert_missing_evidence_identification": {"status": NOT_AVAILABLE,
                                                       "reason": "the protocol defines no matching rule between expert and model evidence text"},
            "error_codes_E1_E10": rm.error_code_summary(runs, pairs, ks)}


def run_research_evaluation(out_dir=None, directory=None, release_path=DEFAULT_RELEASE, mapping_path=DEFAULT_MAPPING,
                            workbook_path=DEFAULT_WORKBOOK, expert_path=EXPERT_LABELS_FILE,
                            formal_config_path=None, responses_path=None, ui_runs_path=None,
                            formal_runs_path=None, formal_index_path=None, lock_path=None,
                            manifest_path=None, now=None):
    now = now or datetime.now(timezone.utc)
    directory = Path(directory) if directory else DEV_FILE.parent
    release = load_release(release_path)
    mapping = load_mapping(mapping_path, release)
    cfg = fe.load_formal_config(formal_config_path)
    dev_cases = load_cases(directory / "development_cases.json")
    all_cases = load_all_cases(directory)
    refs_all = [r for cs in all_cases.values() for r in cs]
    formal_refs = all_cases["validation"] + all_cases["final"]
    expert = load_expert_labels(refs_all, release, expert_path)
    labels = expert["labels"]
    watched = [release_path, mapping_path, workbook_path, expert_path, formal_config_path or fe.CONFIG_PATH,
               responses_path or auditor_store.DEFAULT_PATH, ui_runs_path or experiment_logger.DEFAULT_LOG_PATH,
               formal_runs_path or fe.RUNS_PATH, formal_index_path or fe.INDEX_PATH, manifest_path or cr.MANIFEST_PATH,
               *[directory / n for n in ("development_cases.json", "validation_cases.json", "final_test_cases.json")]]
    before = {str(p): sha256_file(p) for p in watched}

    folder = Path(out_dir or REPORTS_DIR) / f"research_evaluation_{now.strftime('%Y%m%dT%H%M%SZ')}"
    folder.mkdir(parents=True, exist_ok=True)
    probe_log = folder / "probe_runs.jsonl"

    # ---------- A. automated technical validation (no experts needed) ----------
    sel_checks, sel_rows = tc.selection_checks(dev_cases, release, mapping)
    split_checks, split_rows = split_selection_checks(formal_refs, release, mapping)
    probe_rows = (tc.run_probes(dev_cases, release, mapping, probe_log) + cr.vp_probe_rows(release, mapping, probe_log)
                  + (tc.run_probes(formal_refs, release, mapping, probe_log) if formal_refs else []))
    probes = tc.probe_summary(probe_rows)
    by_domain = {}
    for r in probe_rows:
        if r["passed"] is not None:
            d = by_domain.setdefault("vendor_payment" if r["case_type"] == "VP" else "journal_entry_or_split",
                                     {"run": 0, "passed": 0})
            d["run"] += 1
            d["passed"] += bool(r["passed"])
    grounding = [make_check("GRO-01", "Grounding and structured output",
                            "All applicable probes accepted/rejected as expected (JSON, schema, labels, transaction ID, "
                            "supplied CRIDs, fraud/control-failure wording, UNKNOWN handling, LLM errors, secret redaction)",
                            PASS if probes["failed"] == 0 else FAIL,
                            f"{probes['passed']}/{probes['applicable']} probes as expected "
                            f"(JE dev cases, VP synthetic transaction, {len(formal_refs)} validation/final cases)"),
                 ui_exposure_check(probe_log, release)]
    domain = tc.domain_checks(release, mapping, probe_log)
    integrity = tc.crid_integrity_checks(release, workbook_path)
    reconciliation = cr.reconcile_workbook(release, workbook_path)
    references = tc.reference_checks(release, mapping, dev_cases)
    leakage = leakage_checks(all_cases, directory, lock_path or LOCK_FILE)
    formal_checks = fe.verify_formal_config(cfg, release_path, mapping_path)
    tracking = [cr.manifest_check(release_path, manifest_path)]
    with tempfile.TemporaryDirectory() as tmp:
        regression, _diff, _chg = cr.regression_checks(release, release, dev_cases, Path(tmp) / "r.jsonl",
                                                       mapping_path, workbook_path)
    after = {str(p): sha256_file(p) for p in watched}
    changed = [Path(p).name for p in watched if before[str(p)] != after[str(p)]]
    safety = [make_check("ENV-01", "Reproducibility", "Evaluation did not modify any input (CRID, mapping, cases, "
                         "labels, config, logs, responses)", PASS if not changed else FAIL, f"changed={changed}")]
    sections = {"crid_integrity": integrity, "crid_workbook_reconciliation": reconciliation,
                "crid_references": references, "knowledge_selection_development": sel_checks,
                "knowledge_selection_validation_final": split_checks, "grounding_and_structured_output": grounding,
                "je_vp_domain_controls": domain, "dataset_separation": leakage,
                "crid_release_tracking": tracking, "crid_update_regression_self_check": regression,
                "formal_configuration": formal_checks, "reproducibility": safety}
    all_checks = [c for cs in sections.values() for c in cs]
    counts = {s: sum(c["status"] == s for c in all_checks) for s in (PASS, FAIL, SKIPPED, NOT_AVAILABLE)}

    # ---------- B. expert-dependent evaluation ----------
    config_sha = fe.config_sha256(cfg)
    ready = fe.formal_ready(formal_checks)
    metrics = {}
    for split in ("validation", "final"):
        runs = fe.load_formal_runs(config_sha, split, formal_runs_path, formal_index_path)
        metrics[split] = split_metrics(split, all_cases[split], labels, runs, release, mapping, cfg)
    metrics["development"] = {"split": "development", "cases": len(all_cases["development"]),
                              "status": "TUNING_ONLY", "reason": "development labels are DRAFT and inferred; no "
                              "performance metric is reported from them"}
    reasons = []
    if not labels:
        reasons.append("no expert labels (data\\expert_labels\\expert_labels.json is empty or invalid)")
    if expert["issues"]:
        reasons.append(f"{len(expert['issues'])} expert-label problem(s)")
    if not all_cases["validation"]:
        reasons.append("no validation cases")
    if not all_cases["final"]:
        reasons.append("no final test set (validation results are not final performance claims)")
    elif metrics["final"]["status"] != "COMPUTED":
        reasons.append("the final set is not evaluated (needs expert labels and formal runs)")
    if not ready:
        reasons.append("formal configuration is not frozen and verified")
    if all_cases["final"] and next(c for c in leakage if c["check_id"] == "LEAK-04")["status"] != PASS:
        reasons.append("final set is not locked")
    if not any(m.get("formal_runs") for m in (metrics["validation"], metrics["final"])):
        reasons.append("no formal runs")

    # ---------- C. auditor responses ----------
    try:
        responses = read_responses(responses_path)
        ui_runs = {r["run_id"]: r for r in (experiment_logger.read_runs(ui_runs_path)
                                            if Path(ui_runs_path or experiment_logger.DEFAULT_LOG_PATH).exists() else [])}
        auditors = analyze_responses(responses, formal_refs, labels, cfg, ui_runs)
    except (AuditorStoreError, experiment_logger.LogError) as err:
        auditors = {"status": "ERROR", "detail": str(err)}

    flags = cr.unresolved_review_flags(release)
    unresolved = [f"Expert ground truth for validation/final cases: {'available' if labels else 'NOT_AVAILABLE'}",
                  *(["No validation or final cases authored (research team must supply them)"] if not formal_refs else []),
                  *(["Formal configuration not frozen (run formal_evaluation.py --freeze after review)"] if not ready else []),
                  f"{flags['count']} CRID review flags remain UNRESOLVED (research-team decision needed)",
                  "binary positive label for sensitivity/specificity not approved" if cfg["metric_definitions"].get("binary_positive_label") is None else "",
                  "appropriate-reliance definition not approved" if not cfg["metric_definitions"].get("reliance_definition_approved") else "",
                  "No vendor-payment cases or VP direct mappings approved (VP covered by synthetic controls only)" if not any(
                      r.transaction["transaction_type"] == "vendor_payment" for r in formal_refs) else "",
                  "E5, E6, E9 and the expert missing-evidence metric need manual expert coding / a matching rule",
                  "No formal Groq run has been executed" if not any(m.get("formal_runs") for m in (metrics['validation'], metrics['final'])) else "",
                  "Inferential statistics for condition comparison are not specified by the protocol"]
    unresolved = [u for u in unresolved if u]
    coverage = [
        {"protocol": "27.1 CRID integrity + workbook reconciliation", "kind": "automated", "status": worst(integrity + reconciliation)},
        {"protocol": "27.2 Direct mapping, domain filter, supplementary never removes direct", "kind": "automated",
         "status": worst(sel_checks[:-1] + split_checks)},
        {"protocol": "27.2 / 19 Expert-identified indicators not omitted; knowledge-selection recall", "kind": "expert-dependent",
         "status": "COMPUTED" if any(isinstance(m.get("knowledge_selection"), dict) for m in metrics.values()) else NOT_AVAILABLE},
        {"protocol": "27.3 Grounding (CRIDs supplied, UNKNOWN, no fraud claims)", "kind": "automated", "status": worst(grounding)},
        {"protocol": "27.4 Structured output", "kind": "automated", "status": worst(grounding)},
        {"protocol": "28.1 Accuracy, sensitivity, specificity, precision, recall, F1, FP dismissal", "kind": "expert-dependent",
         "status": "COMPUTED" if any(m.get("status") == "COMPUTED" for m in metrics.values()) else NOT_AVAILABLE},
        {"protocol": "28.1 Unsupported-claim rate", "kind": "automated (needs formal runs)",
         "status": "COMPUTED" if any(isinstance(m.get("automated_run_metrics"), dict) and m["automated_run_metrics"].get("runs") for m in metrics.values()) else NOT_AVAILABLE},
        {"protocol": "28.1 Expert missing-evidence identification", "kind": "expert-dependent", "status": NOT_AVAILABLE},
        {"protocol": "28.2 Condition comparison and auditor-response analysis", "kind": "framework",
         "status": "FRAMEWORK_READY" if isinstance(auditors, dict) and "by_condition" in auditors else "ERROR"},
        {"protocol": "30 Error codes E1-E10", "kind": "mixed", "status": "PARTIAL (E3, E4, E8, E10 automated; E1, E2, E7 need labels; E5, E6, E9 manual)"},
        {"protocol": "31 Experiment logging", "kind": "automated", "status": "IMPLEMENTED (Phase 10)"},
        {"protocol": "33 CRID update regression", "kind": "automated", "status": worst(regression)},
        {"protocol": "39 Frozen configuration, no model fallback", "kind": "automated", "status": worst(formal_checks)},
        {"protocol": "Dataset separation and leakage prevention", "kind": "automated", "status": worst(leakage)}]

    report = {
        "report_type": "research_evaluation", "phase": 14, "generated_at": now.isoformat(timespec="seconds"),
        "scope_notice": ("Offline. No Groq call. Automated technical validation and expert-dependent evaluation are "
                         "reported separately. Draft development labels are never ground truth. No finding in this "
                         "report is a research result unless real expert labels and formal runs exist."),
        "environment": {"crid_version": release["crid_version"], "prompt_version": PIPELINE_PROMPT_VERSION,
                        "formal_config_sha256": config_sha, "formal_config_frozen": bool(cfg.get("frozen")),
                        "configured_model": load_llm_config()["primary_model"], "model_calls_made": 0},
        "automated_validation": {"status": PASS if counts[FAIL] == 0 else FAIL, "counts": counts, "sections": sections,
                                 "probe_summary": probes, "probes_by_domain": by_domain,
                                 "selection_rows_validation_final": split_rows, "probe_log_file": probe_log.name},
        "expert_dependent_evaluation": {
            "status": "COMPUTED" if any(m.get("status") == "COMPUTED" for m in metrics.values()) else NOT_AVAILABLE,
            "performance_claims_allowed": not reasons, "reasons_not_allowed": reasons,
            "datasets": inventory(all_cases, expert), "expert_labels": {
                "file_found": expert["file_found"], "labels_in_file": expert["raw_count"],
                "adjudicated_cases": len(labels), "unadjudicated_cases": expert["unadjudicated"], "problems": expert["issues"]},
            "metrics_by_split": metrics},
        "auditor_analysis": auditors,
        "crid": {"unresolved_review_flags": flags},
        "error_code_coverage": tc.error_code_coverage(probe_rows),
        "protocol_coverage": coverage, "unresolved_requirements": unresolved,
        "unresolved_grounding_concerns": GROUNDING_CONCERNS}
    paths = {"folder": folder, "json": folder / "research_evaluation_report.json",
             "markdown": folder / "research_evaluation_report.md", "probe_log": probe_log}
    paths["json"].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8")
    return report, paths


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return out + ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]


def render_markdown(r):
    av, ex, env = r["automated_validation"], r["expert_dependent_evaluation"], r["environment"]
    out = ["# CRID research evaluation report (Phase 14)", "", f"> {r['scope_notice']}", "",
           f"- CRID release v{env['crid_version']} | prompt v{env['prompt_version']} | configured model {env['configured_model']} "
           f"| model calls made: {env['model_calls_made']}",
           f"- Formal configuration frozen: {env['formal_config_frozen']} (sha256 {env['formal_config_sha256'][:12]}...)", "",
           f"## 1. Automated technical validation: **{av['status']}**", "",
           f"Checks: {av['counts']['PASS']} PASS, {av['counts']['FAIL']} FAIL, {av['counts']['SKIPPED']} SKIPPED, "
           f"{av['counts']['NOT_AVAILABLE']} NOT_AVAILABLE. Probes: {av['probe_summary']['passed']}/{av['probe_summary']['applicable']} "
           f"as expected.", ""]
    for name, checks in av["sections"].items():
        out += [f"### {name.replace('_', ' ')}", ""] + _table(["Check", "Status", "Description", "Detail"],
                [[c["check_id"], c["status"], c["description"], c["detail"]] for c in checks]) + [""]
    out += ["## 2. Expert-dependent evaluation", "", f"Status: **{ex['status']}**. Performance claims allowed: "
            f"**{ex['performance_claims_allowed']}**.", ""]
    out += [f"- Not allowed because: {x}" for x in ex["reasons_not_allowed"]] + [""]
    out += _table(["Split", "Cases", "Provenance", "Domains", "Expert-labelled", "Ground truth"],
                  [[d["split"], d["cases"], d["provenance"], d["domains"], d["expert_labelled"], d["ground_truth"]]
                   for d in ex["datasets"]]) + [""]
    for split, m in ex["metrics_by_split"].items():
        out += [f"### {split}: {m['status']}", ""]
        if m["status"] == "COMPUTED":
            c = m["classification"]
            out += [f"- Classification: accuracy (valid outputs) {c['accuracy_valid_only']}, strict {c['accuracy_strict']}, "
                    f"macro precision/recall/F1 {c['macro_precision']}/{c['macro_recall']}/{c['macro_f1']}, "
                    f"sensitivity {c['sensitivity']}, specificity {c['specificity']}",
                    f"- False-positive dismissal accuracy: {m['false_positive_dismissal_accuracy']}",
                    f"- Knowledge-selection recall (micro): {m['knowledge_selection']['micro_recall']}",
                    f"- Error codes: {m['error_codes_E1_E10']}", ""]
        else:
            out += [f"- {m.get('reason', '')}", ""]
    out += ["## 3. Auditor-response analysis (descriptive; test auditors excluded)", ""]
    a = r["auditor_analysis"]
    if "by_condition" in a:
        out += [f"Responses: {a['responses_total']} total; excluded {a['excluded']}; included in formal results: "
                f"{a['included_in_formal_results']}.", ""]
        out += _table(["Condition", "Responses", "Auditors", "Mean time (s)", "Mean confidence", "Accuracy vs expert"],
                      [[n, c["responses"], c["auditors"], c["mean_review_time_s"], c["mean_confidence"],
                        c["classification_accuracy"]] for n, c in a["by_condition"].items()])
        out += ["", f"Appropriate reliance: {a['appropriate_reliance']['status']}. {a['inferential_statistics']}", ""]
    else:
        out += [str(a), ""]
    out += ["## 4. CRID review flags (unresolved)", "", f"{r['crid']['unresolved_review_flags']['count']} flags: "
            f"{r['crid']['unresolved_review_flags']['by_type']}. {r['crid']['unresolved_review_flags']['note']}", "",
            "## 5. Protocol coverage", ""]
    out += _table(["Protocol item", "Kind", "Status"], [[c["protocol"], c["kind"], c["status"]] for c in r["protocol_coverage"]])
    out += ["", "## 6. Error-code coverage (Section 30)", ""] + _table(["Code", "Type", "Assessment", "Probe runs"],
            [[e["error_code"], e["name"], e["assessment"], e["probe_runs_triggering_it"]] for e in r["error_code_coverage"]])
    out += ["", "## 7. Unresolved requirements", ""] + [f"- {u}" for u in r["unresolved_requirements"]]
    out += ["", "## 8. Unresolved grounding concerns", ""] + [f"- {g}" for g in r["unresolved_grounding_concerns"]] + [""]
    return "\n".join(out)


def format_terminal_summary(report, paths):
    av, ex = report["automated_validation"], report["expert_dependent_evaluation"]
    c = av["counts"]
    lines = ["CRID research evaluation (Phase 14) - offline, no Groq calls",
             f"Automated technical validation: {av['status']} ({c['PASS']} PASS, {c['FAIL']} FAIL, {c['SKIPPED']} SKIPPED, "
             f"{c['NOT_AVAILABLE']} NOT_AVAILABLE; probes {av['probe_summary']['passed']}/{av['probe_summary']['applicable']})"]
    for checks in av["sections"].values():
        lines += [f"  [{k['status']}] {k['check_id']}: {k['description']} - {k['detail']}" for k in checks if k["status"] == FAIL]
    a = report["auditor_analysis"]
    lines.append(f"Expert-dependent evaluation: {ex['status']} | expert labels: {ex['expert_labels']['adjudicated_cases']} case(s) "
                 f"| performance claims allowed: {ex['performance_claims_allowed']}")
    if "excluded" in a:
        lines.append(f"Auditor responses: {a['responses_total']} read; excluded {a['excluded']}; "
                     f"{a['included_in_formal_results']} in formal results")
    lines.append(f"Unresolved requirements: {len(report['unresolved_requirements'])} (see report)")
    lines.append(f"Report: {paths['markdown']}")
    return lines


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    if args and not (args[0] == "--out-dir" and len(args) == 2):
        print("Usage: python src\\evaluation\\run_research_evaluation.py [--out-dir <folder>]")
        return 1
    try:
        report, paths = run_research_evaluation(out_dir=args[1] if args else None)
    except (CaseError, DatasetError, MappingError, fe.FormalError, LLMError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("\n".join(format_terminal_summary(report, paths)))
    return 0 if report["automated_validation"]["status"] == PASS else 2


if __name__ == "__main__":
    sys.exit(main())
