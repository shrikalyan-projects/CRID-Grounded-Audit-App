"""Phase 14 - frozen experimental configuration (protocol Section 39) and the formal runner.

Formal evaluation uses ONE fixed model (no backup, no silent fallback), one prompt, one CRID release
and fixed selection settings. The runner makes NO Groq call unless --execute is given, and it only
runs validation/final cases against a frozen, verified configuration.

  python src\\evaluation\\formal_evaluation.py --check
  python src\\evaluation\\formal_evaluation.py --write-fingerprints
  python src\\evaluation\\formal_evaluation.py --freeze --approved-by "<name>"
  python src\\evaluation\\formal_evaluation.py --run --split validation [--execute] [--confirm-final]
"""

import hashlib
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import experiment_logger  # noqa: E402
from src.evaluation.datasets import (DatasetError, leakage_checks, load_all_cases,  # noqa: E402
                                     load_split_cases, sha256_file)
from src.evaluation.technical_checks import FAIL, NOT_AVAILABLE, PASS, SKIPPED, make_check  # noqa: E402
from src.knowledge_selection.direct_mapping import (DEFAULT_MAPPING, DEFAULT_RELEASE,  # noqa: E402
                                                    MappingError, load_mapping, load_release)
from src.knowledge_selection.supplementary_retrieval import MIN_SCORE, TOP_K  # noqa: E402
from src.reasoning.llm_client import LLMError, LLMRateLimitError, call_llm, load_llm_config  # noqa: E402
from src.reasoning.output_validator import AssessmentOutput  # noqa: E402
from src.reasoning.pipeline import run_assessment  # noqa: E402
from src.reasoning.prompt_builder import PROMPT_DIR  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config" / "formal_evaluation.json"
RUNS_PATH = PROJECT_ROOT / "logs" / "formal_runs.jsonl"
INDEX_PATH = PROJECT_ROOT / "logs" / "formal_run_index.jsonl"
FINGERPRINTS = ("crid_release_sha256", "mapping_sha256", "prompt_sha256", "output_schema_sha256")


class FormalError(Exception):
    """Formal evaluation cannot proceed (message is shown to the user)."""


def load_formal_config(path=None):
    path = Path(path or CONFIG_PATH)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise FormalError(f"Cannot read the formal configuration {path}: {err}")


def config_sha256(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def current_fingerprints(cfg, release_path=DEFAULT_RELEASE, mapping_path=DEFAULT_MAPPING):
    prompt = Path(PROMPT_DIR) / f"system_prompt_v{cfg['PROMPT_VERSION']}.txt"
    schema = json.dumps(AssessmentOutput.model_json_schema(), sort_keys=True)
    return {"crid_release_sha256": sha256_file(release_path), "mapping_sha256": sha256_file(mapping_path),
            "prompt_sha256": sha256_file(prompt), "output_schema_sha256": hashlib.sha256(schema.encode()).hexdigest()}


def verify_formal_config(cfg, release_path=DEFAULT_RELEASE, mapping_path=DEFAULT_MAPPING):
    """Checks that the frozen configuration matches the actual project. FRZ-01 is NOT_AVAILABLE until frozen."""
    area, checks = "Formal configuration (Section 39)", []
    release = load_release(release_path)
    llm = load_llm_config()
    frozen = bool(cfg.get("frozen"))
    checks.append(make_check("FRZ-01", area, "Configuration is frozen and approved by a named person",
                             PASS if frozen and cfg.get("approved_by") else NOT_AVAILABLE,
                             f"approved_by={cfg.get('approved_by')!r}" if frozen else
                             "not frozen: formal runs are disabled (run --freeze after review)"))
    active = all(r.get("status") == "ACTIVE" for r in release["records"])
    checks.append(make_check("FRZ-02", area, "CRID_VERSION equals the release and only ACTIVE records exist",
                             PASS if cfg.get("CRID_VERSION") == release["crid_version"] and active else FAIL,
                             f"config={cfg.get('CRID_VERSION')!r}; release={release['crid_version']!r}"))
    prompt = Path(PROMPT_DIR) / f"system_prompt_v{cfg.get('PROMPT_VERSION')}.txt"
    checks.append(make_check("FRZ-03", area, "PROMPT_VERSION refers to an existing prompt file",
                             PASS if prompt.exists() else FAIL, str(prompt.name)))
    checks.append(make_check("FRZ-04", area, "MODEL equals the configured primary model; backup model not allowed",
                             PASS if cfg.get("MODEL") == llm["primary_model"] and cfg.get("ALLOW_MODEL_FALLBACK") is False
                             else FAIL, f"MODEL={cfg.get('MODEL')!r}; system primary={llm['primary_model']!r}; "
                                        f"ALLOW_MODEL_FALLBACK={cfg.get('ALLOW_MODEL_FALLBACK')!r}"))
    checks.append(make_check("FRZ-05", area, "MODEL_RANDOMNESS (temperature) equals the system configuration",
                             PASS if cfg.get("MODEL_RANDOMNESS", {}).get("temperature") == llm["temperature"] else FAIL,
                             f"config={cfg.get('MODEL_RANDOMNESS')}; system={llm['temperature']}"))
    sel = cfg.get("KNOWLEDGE_SELECTION", {})
    checks.append(make_check("FRZ-06", area, "KNOWLEDGE_SELECTION settings equal the implementation (top_k, min_score)",
                             PASS if sel.get("top_k") == TOP_K and sel.get("min_score") == MIN_SCORE else FAIL,
                             f"config={sel}; code=top_k {TOP_K}, min_score {MIN_SCORE}"))
    recorded, actual = cfg.get("fingerprints", {}), current_fingerprints(cfg, release_path, mapping_path)
    if not all(recorded.get(k) for k in FINGERPRINTS):
        checks.append(make_check("FRZ-07", area, "Release, mapping, prompt and output-schema fingerprints match",
                                 SKIPPED, "fingerprints not recorded yet (run --write-fingerprints or --freeze)"))
    else:
        bad = [k for k in FINGERPRINTS if recorded[k] != actual[k]]
        checks.append(make_check("FRZ-07", area, "Release, mapping, prompt and output-schema fingerprints match",
                                 PASS if not bad else FAIL, f"changed since freezing: {bad}"))
    return checks


def formal_ready(checks):
    return all(c["status"] == PASS for c in checks)


def write_fingerprints(path=None, **kw):
    path = Path(path or CONFIG_PATH)
    cfg = load_formal_config(path)
    if cfg.get("frozen"):
        raise FormalError("The configuration is frozen; fingerprints are never rewritten. "
                          "Create a new SYSTEM_VERSION to change it.")
    cfg["fingerprints"] = current_fingerprints(cfg, **kw)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def freeze(approved_by, path=None, **kw):
    """Freeze after review. The name is the person's own assertion; nothing is inferred."""
    path = Path(path or CONFIG_PATH)
    cfg = load_formal_config(path)
    if cfg.get("frozen"):
        raise FormalError("Already frozen. A change requires a new SYSTEM_VERSION and re-evaluation (Section 39).")
    if not (approved_by or "").strip():
        raise FormalError("--approved-by needs a name.")
    cfg["fingerprints"] = current_fingerprints(cfg, **kw)
    problems = [c for c in verify_formal_config(cfg, **kw) if c["status"] == FAIL]
    if problems:
        raise FormalError("Cannot freeze: " + "; ".join(f"{c['check_id']} {c['detail']}" for c in problems))
    cfg.update(frozen=True, approved_by=approved_by.strip(), approval_date=date.today().isoformat())
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


# ----------------------------- formal runner -----------------------------
def explicit_model_llm(model):
    """LLM function that uses exactly one model. A different or fallback model is an error, never silent."""
    def llm(package, config=None):
        result = call_llm(package, config=config, model=model)
        if result["fallback_used"] or result["model_used"] != model:
            raise LLMError(f"Formal evaluation requires {model}; the response came from {result['model_used']}.")
        return result
    return llm


def _read_index(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_formal_runs(config_sha=None, split=None, runs_path=None, index_path=None):
    """Formal pipeline records joined with case_id/split from the index (oldest first)."""
    index = {e["run_id"]: e for e in _read_index(index_path or INDEX_PATH)}
    path = Path(runs_path or RUNS_PATH)
    runs = experiment_logger.read_runs(path) if path.exists() else []
    joined = []
    for run in runs:
        entry = index.get(run["run_id"])
        if entry and (config_sha is None or entry["formal_config_sha256"] == config_sha) \
                and (split is None or entry["split"] == split):
            joined.append(dict(run, case_id=entry["case_id"], split=entry["split"],
                               system_version=entry["system_version"]))
    return joined


def run_formal(split, cfg=None, execute=False, confirm_final=False, llm=None, directory=None,
               runs_path=None, index_path=None, lock_path=None, release_path=DEFAULT_RELEASE,
               mapping_path=DEFAULT_MAPPING):
    """Plan (default) or execute formal runs. One Groq call per pending case; no retry; stops on rate limit."""
    cfg = cfg or load_formal_config()
    if split not in ("validation", "final"):
        raise FormalError("Formal runs use only the validation or final split (never development).")
    checks = verify_formal_config(cfg, release_path, mapping_path)
    if not formal_ready(checks):
        raise FormalError("Formal configuration is not ready: " + "; ".join(
            f"{c['check_id']} {c['status']} ({c['detail']})" for c in checks if c["status"] != PASS))
    kwargs = {"directory": directory} if directory else {}
    cases = load_split_cases(split, **kwargs)
    if not cases:
        raise FormalError(f"The {split} set has no cases.")
    sha = config_sha256(cfg)
    index = _read_index(index_path or INDEX_PATH)
    if split == "final":
        if not confirm_final:
            raise FormalError("Running the final set requires --confirm-final.")
        lock = [c for c in leakage_checks(load_all_cases(directory) if directory else load_all_cases(),
                                          **({"directory": directory} if directory else {}),
                                          lock_path=lock_path) if c["check_id"] == "LEAK-04"][0]
        if lock["status"] != PASS:
            raise FormalError(f"The final set must be locked first ({lock['detail']}).")
        earlier = [e for e in index if e["split"] == "final" and e["system_version"] == cfg["SYSTEM_VERSION"]
                   and e["formal_config_sha256"] != sha]
        if earlier:
            raise FormalError("Final-set runs already exist under this SYSTEM_VERSION with a different "
                              "configuration; a changed artifact needs a new SYSTEM_VERSION (Section 39).")
    done = {e["case_id"] for e in index if e["split"] == split and e["formal_config_sha256"] == sha
            and e.get("validation_status") != "LLM_ERROR"}      # failed attempts are retried on resume
    pending = [c for c in cases if c.case_id not in done]
    plan = {"split": split, "formal_config_sha256": sha, "cases": len(cases),
            "already_run": len(cases) - len(pending), "pending": [c.case_id for c in pending],
            "executed": [], "stopped_early": None}
    if not execute or not pending:
        return plan
    release = load_release(release_path)
    mapping = load_mapping(mapping_path, release)
    llm = llm or explicit_model_llm(cfg["MODEL"])
    for case in pending:
        record = run_assessment(case.transaction, cfg["PROMPT_VERSION"], log_path=runs_path or RUNS_PATH,
                                llm=llm, release=release, mapping=mapping)
        entry = {"run_id": record["run_id"], "case_id": case.case_id, "split": split, "formal_config_sha256": sha,
                 "system_version": cfg["SYSTEM_VERSION"], "validation_status": record["validation_status"], "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(index_path or INDEX_PATH, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")
        plan["executed"].append({"case_id": case.case_id, "status": record["validation_status"]})
        if record["validation_status"] == "LLM_ERROR" and record["llm_error"]["type"] == LLMRateLimitError.__name__:
            plan["stopped_early"] = "rate limit reached; rerun later to resume (completed cases are skipped)"
            break
    return plan


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    opt = lambda name: args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None  # noqa: E731
    try:
        if "--check" in args:
            checks = verify_formal_config(load_formal_config())
            for c in checks:
                print(f"[{c['status']}] {c['check_id']} {c['description']} - {c['detail']}")
            print("READY for formal runs" if formal_ready(checks) else "NOT READY for formal runs")
            return 0 if not any(c["status"] == FAIL for c in checks) else 2
        if "--write-fingerprints" in args:
            write_fingerprints()
            print("Fingerprints written (not frozen).")
            return 0
        if "--freeze" in args:
            cfg = freeze(opt("--approved-by"))
            print(f"Frozen by {cfg['approved_by']} on {cfg['approval_date']}.")
            return 0
        if "--run" in args:
            plan = run_formal(opt("--split") or "", execute="--execute" in args, confirm_final="--confirm-final" in args)
            print(json.dumps(plan, indent=2))
            if "--execute" not in args:
                print("Plan only: no Groq call was made. Add --execute to run the pending cases.")
            return 0
        print(__doc__)
        return 1
    except (FormalError, DatasetError, MappingError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
