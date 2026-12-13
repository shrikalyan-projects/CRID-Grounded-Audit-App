"""Phase 13 - UI-independent logic for the Streamlit app (all testable offline).

Reuses the validated backend: Phase 5 schema, Phase 3-6 selection, Phase 10 pipeline.
No mapping is created here: signal choices come only from ACTIVE rows of config/crid_mapping.csv.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.experiment_logger import LogError, scrub  # noqa: E402
from src.knowledge_selection.direct_mapping import MappingError  # noqa: E402
from src.knowledge_selection.select_knowledge import SelectionError  # noqa: E402
from src.reasoning.context_builder import ContextError  # noqa: E402
from src.reasoning.llm_client import get_api_key, LLMError, load_llm_config  # noqa: E402
from src.reasoning.pipeline import PIPELINE_PROMPT_VERSION, run_assessment  # noqa: E402
from src.reasoning.prompt_builder import PromptError  # noqa: E402
from src.reasoning.schemas import TransactionError, parse_transaction  # noqa: E402

MAX_UPLOAD_BYTES = 1_000_000
DOMAIN_PREFIX = {"journal_entry": "JE", "vendor_payment": "VP"}

# Protocol Section 28.2: what each experimental condition shows (the evidence itself never changes).
CONDITIONS = {
    1: {"label": "Condition 1: RBA + ML outputs",
        "rule_evidence": False, "shap": False, "assessment": False},
    2: {"label": "Condition 2: RBA + ML + rule evidence + SHAP",
        "rule_evidence": True, "shap": True, "assessment": False},
    3: {"label": "Condition 3: RBA + ML + rule evidence + SHAP + CRID-grounded LLM reasoning",
        "rule_evidence": True, "shap": True, "assessment": True},
}


class InputError(Exception):
    """Invalid user input (message is shown to the user)."""


# ----------------------------- input handling -----------------------------
def active_signal_options(mapping, transaction_type):
    """Signals from ACTIVE mappings whose CRID belongs to the transaction's domain. Nothing else."""
    prefix = DOMAIN_PREFIX.get(transaction_type, "") + "-"
    return sorted({m["signal"] for m in mapping
                   if m["status"] == "ACTIVE" and m["crid_id"].startswith(prefix)})


def parse_rule_lines(text):
    """One rule per line: 'rule_id | rule name | triggered' (or 'not triggered')."""
    rules = []
    for number, line in enumerate((text or "").splitlines(), start=1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3 or not parts[0] or not parts[1]:
            raise InputError(f"Rule line {number}: use 'rule_id | rule name | triggered' "
                             "(or 'not triggered').")
        state = parts[2].lower()
        if state in ("triggered", "yes", "true"):
            triggered = True
        elif state in ("not triggered", "no", "false"):
            triggered = False
        else:
            raise InputError(f"Rule line {number}: the last field must be 'triggered' or 'not triggered'.")
        rules.append({"rule_id": parts[0], "rule_name": parts[1], "triggered": triggered})
    return rules


def parse_shap_lines(text):
    """One driver per line: 'feature | importance' (a colon also works)."""
    rows = []
    for number, line in enumerate((text or "").splitlines(), start=1):
        if not line.strip():
            continue
        parts = [p.strip() for p in re.split(r"[|:]", line)]
        try:
            if len(parts) != 2 or not parts[0]:
                raise ValueError
            rows.append({"feature": parts[0], "importance": float(parts[1])})
        except ValueError:
            raise InputError(f"SHAP line {number}: use 'feature | importance' with a number.")
    return rows


def build_transaction(v):
    """Manual form values -> validated transaction dict (Phase 5 schema). Raises InputError."""
    manual = {"Yes": True, "No": False}.get(v.get("manual_entry"), "UNKNOWN")
    data = {
        "transaction_id": (v.get("transaction_id") or "").strip(),
        "transaction_type": v.get("transaction_type"),
        "amount": v.get("amount"), "currency": (v.get("currency") or "").strip().upper(),
        "posting_date": str(v.get("posting_date") or ""), "user_id": (v.get("user_id") or "").strip(),
        "manual_entry": manual, "signals": list(v.get("signals") or []),
        "rule_evidence": parse_rule_lines(v.get("rules_text")),
        "shap_evidence": parse_shap_lines(v.get("shap_text")),
        "available_control_evidence": {
            "approval_status": v.get("approval_status"),
            "supporting_documentation": v.get("supporting_documentation"),
            "business_rationale": v.get("business_rationale")},
    }
    if (v.get("posting_time") or "").strip():
        data["posting_time"] = v["posting_time"].strip()
    if v.get("anomaly_score") is not None:
        data["ml_evidence"] = {"anomaly_score": v["anomaly_score"]}
    return validate_transaction(data)


BARE_NO = {"NO", "N", "FALSE", "NONE"}


def validate_transaction(data):
    try:
        tx = parse_transaction(data).to_dict()
    except TransactionError as err:
        raise InputError(str(err))
    for name, value in tx["available_control_evidence"].items():
        if value.strip().upper() in BARE_NO:
            raise InputError(f"{name}: use UNKNOWN if the evidence is unavailable, or a short description "
                             f"(for example 'No approval record exists ...'). A bare '{value}' is not accepted.")
    return tx


def parse_transaction_json(raw):
    """Uploaded bytes or pasted text -> validated transaction dict. Raises InputError."""
    if isinstance(raw, bytes):
        if len(raw) > MAX_UPLOAD_BYTES:
            raise InputError("File is too large (limit 1 MB).")
        try:
            raw = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise InputError("File is not UTF-8 text.")
    if not isinstance(raw, str) or not raw.strip():
        raise InputError("No JSON provided.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise InputError("Input is too large (limit 1 MB).")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as err:
        raise InputError(f"Not valid JSON: {err}")
    if not isinstance(data, dict):
        raise InputError("The JSON must be one transaction object, not a list or value.")
    return validate_transaction(data)


def fingerprint(tx):
    """SHA-256 of the transaction content: proves the evidence is identical across conditions."""
    return hashlib.sha256(json.dumps(tx, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ----------------------------- panel view models -----------------------------
def panel1_view(tx):
    manual = tx.get("manual_entry")
    return {"facts": [
        ("Transaction ID", tx["transaction_id"]),
        ("Type", tx["transaction_type"].replace("_", " ")),
        ("Amount", f"{tx['currency']} {tx['amount']:,.2f}"),
        ("Posting date", tx["posting_date"]),
        ("Posting time", (tx.get("posting_time") or "UNKNOWN")[:5]),
        ("User ID", tx["user_id"]),
        ("Manual entry", {True: "Yes", False: "No"}.get(manual, "UNKNOWN"))],
        "control": [("Approval status", tx["available_control_evidence"]["approval_status"]),
                    ("Supporting documentation", tx["available_control_evidence"]["supporting_documentation"]),
                    ("Business rationale", tx["available_control_evidence"]["business_rationale"])]}


def panel2_view(tx, condition):
    """Condition 1: RBA triggers + anomaly score. Condition 2/3 add rule evidence and SHAP."""
    flags = CONDITIONS[condition]
    rules = tx.get("rule_evidence") or []
    ml = tx.get("ml_evidence")
    return {
        "triggers": [r["rule_name"] for r in rules if r["triggered"]],
        "has_rules": bool(rules),
        "anomaly_score": ml["anomaly_score"] if ml else None,
        "rule_table": ([{"Rule ID": r["rule_id"], "Rule": r["rule_name"],
                         "Status": "Triggered" if r["triggered"] else "Not triggered"} for r in rules]
                       if flags["rule_evidence"] else None),
        "shap": (list(tx.get("shap_evidence") or []) if flags["shap"] else None)}


# ----------------------------- AI assessment -----------------------------
def api_key_configured():
    """True/False only; the key itself is never returned or shown."""
    try:
        get_api_key(load_llm_config()["api_key_env_var"])
        return True
    except LLMError:
        return False


def generate_assessment(tx, **kwargs):
    """Run the validated pipeline. Never raises: returns {'ok', 'record', 'error'}."""
    try:
        return {"ok": True, "record": run_assessment(tx, PIPELINE_PROMPT_VERSION, **kwargs), "error": None}
    except (TransactionError, MappingError, SelectionError, ContextError, PromptError, LogError) as err:
        return {"ok": False, "record": None, "error": scrub(str(err))}
    except Exception as err:   # last resort: no traceback or secrets reach the screen
        return {"ok": False, "record": None,
                "error": scrub(f"Unexpected error ({type(err).__name__}). The case was not assessed.")}


def assessment_view(record, release):
    """What the auditor may see. Only a VALID assessment is shown; others show a safe message."""
    by_id = {r["indicator_id"].strip(): r for r in release["records"]}
    base = {"status": record["validation_status"], "run_id": record["run_id"],
            "technical": {"model": record["model_name"] or record["model_requested"],
                          "prompt_version": record["prompt_version"], "crid_version": record["crid_version"],
                          "supplied_crid_ids": record["supplied_crid_ids"],
                          "error_codes": record["error_code_if_any"]},
            "show": False, "message": None, "issues": []}
    if record["validation_status"] == "VALID":
        out = record["parsed_response"]
        refs = []
        for cid in out["relevant_crid"]:
            rec = by_id.get(cid, {})
            refs.append({"id": cid, "name": (rec.get("indicator_name") or "").strip(),
                         "category": (rec.get("risk_category") or "").strip(),
                         "definition": (rec.get("definition") or "").strip(),
                         "audit_rationale": (rec.get("audit_rationale") or "").strip(),
                         "source": (rec.get("source_citation") or "").strip()})
        base.update(show=True, assessment=out, crid_refs=refs)
    elif record["validation_status"] == "INVALID":
        base.update(message="The AI output failed validation and is hidden. No AI assessment is available "
                            "for this case.", issues=[{"code": i["code"], "error_code": i["error_code"],
                                                       "message": i["message"]} for i in record["issues"]])
    else:
        err = record["llm_error"] or {}
        hint = {"MissingApiKeyError": "Set the GROQ_API_KEY environment variable (Groq Free plan key) "
                                      "before starting the app.",
                "LLMRateLimitError": "The free-plan limit was reached. Wait for it to reset, then try again.",
                "LLMAuthError": "Groq rejected the API key. Check that it is correct and active."
                }.get(err.get("type"), "The AI service could not be reached. You can retry.")
        base.update(message=f"{hint} ({err.get('message', '')})".strip())
    return base
