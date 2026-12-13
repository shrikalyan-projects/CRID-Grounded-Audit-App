"""Shared fixtures for Phase 14 tests. Everything here is a UNIT-TEST fixture, never project data."""
import json
import shutil
from pathlib import Path

from src.evaluation.case_loader import DEV_FILE, SAMPLE_FILE

PFX = {"validation": "VAL", "final": "FIN"}


def je_tx(split, n, signals=("manual_je",), amount=1000.0, rule="Manual journal entry"):
    return {"transaction_id": f"{PFX[split]}-TX-{n:03d}", "transaction_type": "journal_entry", "amount": amount,
            "currency": "EUR", "posting_date": "2026-12-01", "posting_time": "10:00", "user_id": f"U{n}",
            "manual_entry": True, "signals": list(signals),
            "rule_evidence": [{"rule_id": "R1", "rule_name": rule, "triggered": True}],
            "ml_evidence": {"anomaly_score": 0.5}, "shap_evidence": [{"feature": "amount", "importance": 0.2}],
            "available_control_evidence": {"approval_status": "UNKNOWN", "supporting_documentation": "UNKNOWN",
                                          "business_rationale": "UNKNOWN"}}


def vp_tx(split, n, amount=2500.0):
    tx = je_tx(split, n, signals=(), amount=amount, rule="New vendor created")
    tx.update(transaction_type="vendor_payment", manual_entry="UNKNOWN")
    return tx


def case(split, n, tx):
    return {"case_id": f"{PFX[split]}-{n:03d}", "split": split, "provenance": "synthetic",
            "description": "unit-test fixture", "transaction": tx}


def make_dir(tmp_path, validation=(), final=()):
    d = Path(tmp_path) / "cases"
    d.mkdir(exist_ok=True)
    shutil.copy(DEV_FILE, d / "development_cases.json")
    shutil.copy(SAMPLE_FILE, d / "sample_transaction.json")
    for split, name, cases in (("validation", "validation_cases.json", validation),
                               ("final", "final_test_cases.json", final)):
        (d / name).write_text(json.dumps({"split": split, "cases": list(cases)}), encoding="utf-8")
    return d
