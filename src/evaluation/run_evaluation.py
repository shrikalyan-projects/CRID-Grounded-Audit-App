"""Phase 12 - technical evaluation runner (offline; no Groq calls, no paid services).

Runs the checks in technical_checks.py against the active CRID release, the mapping file and the
12 DRAFT development cases, then writes a report folder:

    reports\\evaluation_<UTC timestamp>\\evaluation_report.md    (readable summary)
                                         evaluation_report.json  (machine-readable)
                                         probe_runs.jsonl        (experiment-logger records of the probes)

Expert-based metrics (accuracy, sensitivity, specificity, precision, recall, F1) are reported as
NOT AVAILABLE: the cases carry draft, inferred labels only and are never used as ground truth.

Run (project root):  python src\\evaluation\\run_evaluation.py [--out-dir reports]
Exit codes: 0 = no check failed, 2 = at least one check failed, 1 = setup error.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import experiment_logger  # noqa: E402
from src.evaluation import technical_checks as tc  # noqa: E402
from src.evaluation.case_loader import DEV_FILE, CaseError, load_cases  # noqa: E402
from src.ingestion.load_crid import DEFAULT_INPUT as DEFAULT_WORKBOOK  # noqa: E402
from src.knowledge_selection.direct_mapping import (  # noqa: E402
    DEFAULT_MAPPING, DEFAULT_RELEASE, MappingError, load_mapping, load_release)
from src.reasoning.llm_client import LLMError, load_llm_config  # noqa: E402
from src.reasoning.pipeline import PIPELINE_PROMPT_VERSION  # noqa: E402
from src.reasoning.prompt_builder import PROMPT_DIR, PromptError, load_system_prompt  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "config" / "system_config.json"


def _sha256(path):
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display(path):
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def run_evaluation(out_dir=None, release_path=DEFAULT_RELEASE, mapping_path=DEFAULT_MAPPING,
                   cases_path=DEV_FILE, workbook_path=DEFAULT_WORKBOOK, run_log_path=None,
                   prompt_version=PIPELINE_PROMPT_VERSION, now=None):
    """Run the evaluation, write the report files, return (report, paths)."""
    now = now or datetime.now(timezone.utc)
    out_dir = Path(REPORTS_DIR if out_dir is None else out_dir)
    run_log_path = Path(experiment_logger.DEFAULT_LOG_PATH if run_log_path is None else run_log_path)

    release = load_release(release_path)
    mapping = load_mapping(mapping_path, release)
    cases = load_cases(cases_path)
    prompt_path = Path(PROMPT_DIR) / f"system_prompt_v{prompt_version}.txt"
    _, prompt_version = load_system_prompt(prompt_version)
    llm_config = load_llm_config()

    watched = {"CRID release": release_path, "mapping file": mapping_path, "development cases": cases_path,
               "system prompt": prompt_path, "config/system_config.json": CONFIG_PATH,
               "source workbook": workbook_path, "run log (read-only)": run_log_path}
    before = {name: _sha256(p) for name, p in watched.items()}

    folder = out_dir / f"evaluation_{now.strftime('%Y%m%dT%H%M%SZ')}"
    folder.mkdir(parents=True, exist_ok=True)
    probe_log = folder / "probe_runs.jsonl"

    integrity = tc.crid_integrity_checks(release, workbook_path)
    references = tc.reference_checks(release, mapping, cases)
    selection, selection_rows = tc.selection_checks(cases, release, mapping)
    probe_rows = tc.run_probes(cases, release, mapping, probe_log)
    probes = tc.probe_summary(probe_rows)
    domain = tc.domain_checks(release, mapping, probe_log)
    logged = tc.logged_runs_summary(run_log_path, release)

    after = {name: _sha256(p) for name, p in watched.items()}
    changed = [n for n in watched if before[n] != after[n]]
    safety = [tc.make_check("ENV-01", "Reproducibility", "Evaluation did not modify the CRID release, "
                            "mapping file, cases, prompt, config, workbook or run log",
                            tc.PASS if not changed else tc.FAIL, f"changed={changed}")]
    grounding = [tc.make_check("GRO-01", "Grounding and structured output",
                               "Every applicable probe was accepted or rejected as expected "
                               "(valid JSON, schema, approved labels, transaction ID, supplied CRIDs, "
                               "no fraud/control-failure claims, UNKNOWN kept distinct from NO, "
                               "LLM errors logged, secrets redacted)",
                               tc.PASS if probes["failed"] == 0 else tc.FAIL,
                               f"{probes['passed']} of {probes['applicable']} probes as expected; "
                               f"{probes['not_applicable']} not applicable")]

    all_checks = integrity + references + selection + grounding + domain + safety
    totals = {s: sum(c["status"] == s for c in all_checks)
              for s in (tc.PASS, tc.FAIL, tc.SKIPPED, tc.NOT_AVAILABLE)}
    report = {
        "report_type": "technical_evaluation", "phase": 12,
        "generated_at": now.isoformat(timespec="seconds"),
        "overall_status": tc.PASS if totals[tc.FAIL] == 0 else tc.FAIL,
        "scope_notice": ("Offline technical validation only. No Groq or other API calls were made. "
                         "Probe answers are synthetic, not model output. Development cases carry "
                         "DRAFT inferred labels and are NOT used as ground truth."),
        "environment": {
            "crid_version": release["crid_version"],
            "prompt_version": prompt_version,
            "system_prompt_sha256": hashlib.sha256(
                load_system_prompt(prompt_version)[0].encode("utf-8")).hexdigest(),
            "probe_model": tc.MOCK_MODEL,
            "configured_llm": {"provider": "groq", "primary_model": llm_config["primary_model"],
                               "backup_model": llm_config["backup_model"],
                               "temperature": llm_config["temperature"]},
            "model_calls_made": 0},
        "input_fingerprints_sha256": after,
        "summary_counts": totals,
        "ground_truth": tc.ground_truth_status(cases),
        "checks": {"crid_integrity": integrity, "crid_references": references,
                   "knowledge_selection": selection, "grounding_and_structured_output": grounding,
                   "je_vp_domain_controls": domain, "reproducibility": safety},
        "knowledge_selection_cases": selection_rows,
        "probe_summary": probes,
        "probe_runs": probe_rows,
        "error_code_coverage": tc.error_code_coverage(probe_rows),
        "logged_runs": logged,
        "probe_log_file": probe_log.name,
    }
    paths = {"json": folder / "evaluation_report.json", "markdown": folder / "evaluation_report.md",
             "probe_log": probe_log, "folder": folder}
    paths["json"].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8")
    return report, paths


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in row) + " |"
              for row in rows]
    return lines


def render_markdown(report):
    env, gt = report["environment"], report["ground_truth"]
    counts = report["summary_counts"]
    out = ["# CRID technical evaluation report (Phase 12)", "",
           f"**Overall: {report['overall_status']}**  |  generated {report['generated_at']}", "",
           f"> {report['scope_notice']}", "",
           "## Configuration", "",
           f"- CRID release version: {env['crid_version']}",
           f"- Prompt version: {env['prompt_version']} (SHA-256 {env['system_prompt_sha256'][:16]}...)",
           f"- Model used for probes: {env['probe_model']}; model calls made: {env['model_calls_made']}",
           f"- Configured LLM (not called): {env['configured_llm']['primary_model']}, backup "
           f"{env['configured_llm']['backup_model']}, temperature {env['configured_llm']['temperature']}",
           f"- Checks: {counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['SKIPPED']} SKIPPED, "
           f"{counts['NOT_AVAILABLE']} NOT_AVAILABLE", ""]
    titles = {"crid_integrity": "1. CRID integrity", "crid_references": "2. CRID references",
              "knowledge_selection": "3. Knowledge selection",
              "grounding_and_structured_output": "4. Grounding and structured output",
              "je_vp_domain_controls": "4b. JE/VP domain controls (synthetic; not development cases)",
              "reproducibility": "5. Reproducibility"}
    for key, title in titles.items():
        out += [f"## {title}", ""]
        out += _table(["Check", "Status", "Description", "Detail"],
                      [[c["check_id"], c["status"], c["description"], c["detail"]]
                       for c in report["checks"][key]]) + [""]

    ps = report["probe_summary"]
    out += ["## Probe results (synthetic answers through the real pipeline, mock LLM)", "",
            f"{ps['passed']} of {ps['applicable']} applicable probes behaved as expected; "
            f"{ps['not_applicable']} not applicable (case has no UNKNOWN control evidence).", ""]
    out += _table(["Probe", "Description", "Run", "As expected"],
                  [[k, v["description"], v["run"], v["passed"]] for k, v in ps["by_probe"].items()]) + [""]
    failures = [r for r in report["probe_runs"] if r["passed"] is False]
    if failures:
        out += ["### Probes that did not behave as expected", ""]
        out += _table(["Case", "Probe", "Expected", "Actual status", "Actual codes"],
                      [[r["case_id"], r["probe_id"], f"{r['expected_status']} {r['expected_issue_codes']}",
                        r["actual_status"], r["actual_issue_codes"]] for r in failures]) + [""]

    out += ["## Direct CRID selection per case", ""]
    out += _table(["Case", "Signals", "Direct (stored = recomputed = actual)", "Supplementary", "Match"],
                  [[r["case_id"], ", ".join(r["signals"]) or "-", " ".join(r["direct_actual"]) or "-",
                    " ".join(r["supplementary_ids"]) or "-", r["direct_match"]]
                   for r in report["knowledge_selection_cases"]]) + [""]

    out += ["## Error-code coverage (protocol Section 30)", ""]
    out += _table(["Code", "Error type", "Assessment in this evaluation", "Probe runs triggering it"],
                  [[e["error_code"], e["name"], e["assessment"], e["probe_runs_triggering_it"]]
                   for e in report["error_code_coverage"]]) + [""]

    lr = report["logged_runs"]
    out += ["## Logged real runs (read-only)", ""]
    if lr["status"] == "OK":
        out += [f"- Log: {lr['path']}", f"- Runs: {lr['runs']}; by status: {lr['by_validation_status']}",
                f"- Prompt versions: {lr['by_prompt_version']}; models: {lr['by_model']}",
                f"- Re-validation with the current validator agrees with the stored status for "
                f"{lr['revalidation_agrees']} run(s), disagrees for {lr['revalidation_disagrees']}"]
    else:
        out += [f"- {lr['status']}: {lr['detail']}"]
    out += ["", "## Expert-based performance metrics", "",
            f"**NOT AVAILABLE.** {gt['draft_not_expert_reviewed']} of {gt['cases_total']} development "
            f"cases are DRAFT_NOT_EXPERT_REVIEWED; {gt['expert_confirmed']} are expert-confirmed. "
            "Draft labels were not used to compute any of the following:", ""]
    out += [f"- {name}: {value}" for name, value in gt["expert_based_metrics"].items()]
    out += ["", f"Probe-level experiment records: `{report['probe_log_file']}` (synthetic; no secrets).", ""]
    return "\n".join(out)


def format_terminal_summary(report, paths):
    c, ps, gt, lr = (report["summary_counts"], report["probe_summary"], report["ground_truth"],
                     report["logged_runs"])
    env = report["environment"]
    lines = ["CRID technical evaluation (Phase 12) - offline, no Groq calls",
             f"Overall: {report['overall_status']}",
             f"CRID release v{env['crid_version']} | prompt v{env['prompt_version']} | "
             "probes use a mock LLM (no API call)",
             f"Checks: {c['PASS']} PASS, {c['FAIL']} FAIL, {c['SKIPPED']} SKIPPED, "
             f"{c['NOT_AVAILABLE']} NOT_AVAILABLE",
             f"Probes: {ps['passed']}/{ps['applicable']} behaved as expected "
             f"({ps['not_applicable']} not applicable)"]
    for section, checks in report["checks"].items():
        for chk in checks:
            if chk["status"] in (tc.FAIL, tc.SKIPPED):
                lines.append(f"  [{chk['status']}] {chk['check_id']}: {chk['description']} - {chk['detail']}")
    if lr["status"] == "OK":
        lines.append(f"Logged real runs: {lr['runs']} run(s); re-validation agrees for "
                     f"{lr['revalidation_agrees']}, disagrees for {lr['revalidation_disagrees']}")
    else:
        lines.append(f"Logged real runs: {lr['detail']}")
    lines.append(f"Expert-based metrics: NOT AVAILABLE ({gt['expert_confirmed']} of {gt['cases_total']} "
                 "cases expert-confirmed; draft labels are not used for accuracy, precision, recall, "
                 "F1, sensitivity or specificity)")
    lines.append(f"Report: {_display(paths['markdown'])} (+ .json, probe_runs.jsonl)")
    return lines


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    usage = "Usage: python src\\evaluation\\run_evaluation.py [--out-dir <folder>]"
    out_dir = None
    if args[:1] == ["--out-dir"] and len(args) == 2:
        out_dir = args[1]
    elif args:
        print(usage)
        return 1
    try:
        report, paths = run_evaluation(out_dir=out_dir)
    except (CaseError, MappingError, PromptError, LLMError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("\n".join(format_terminal_summary(report, paths)))
    return 0 if report["overall_status"] == tc.PASS else 2


if __name__ == "__main__":
    sys.exit(main())
