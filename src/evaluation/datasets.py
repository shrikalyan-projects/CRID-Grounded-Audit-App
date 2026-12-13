"""Phase 14 - dataset splits, leakage prevention and expert ground-truth integration.

  * development_cases.json : synthetic, DRAFT labels, used for tuning only (Phase 11)
  * validation_cases.json / final_test_cases.json : transactions only - NO labels inside the case files
  * data/expert_labels/expert_labels.json : the ONLY source of ground truth; written by real experts

No labels are ever created here. An empty expert-label file means expert-based metrics are NOT_AVAILABLE.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.case_loader import (SAMPLE_FILE, SPLIT_FILE, TEST_CASES_DIR,  # noqa: E402
                                        CaseError, load_cases)
from src.evaluation.technical_checks import FAIL, PASS, SKIPPED, make_check  # noqa: E402
from src.reasoning.output_validator import Label  # noqa: E402
from src.reasoning.schemas import TransactionError, parse_transaction  # noqa: E402

EXPERT_LABELS_FILE = PROJECT_ROOT / "data" / "expert_labels" / "expert_labels.json"
LOCK_FILE = TEST_CASES_DIR / "final_test_cases.lock.json"
PREFIX = {"development": "DEV", "validation": "VAL", "final": "FIN"}
BARE_NO = {"NO", "N", "FALSE", "NONE"}
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DatasetError(Exception):
    """Dataset or expert-label problem (message is shown to the user)."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SplitCase(_Base):
    """A validation/final case: transaction evidence only. Labels live in the expert-label file."""
    case_id: str = Field(pattern=r"^(VAL|FIN)-\d{3}$")
    split: Literal["validation", "final"]
    provenance: Literal["synthetic", "approved_non_confidential"]
    description: Text
    transaction: dict

    @model_validator(mode="after")
    def _consistent(self):
        prefix = PREFIX[self.split]
        if not self.case_id.startswith(prefix + "-"):
            raise ValueError(f"case_id must start with '{prefix}-' for split '{self.split}'")
        try:
            tx = parse_transaction(self.transaction)
        except TransactionError as err:
            raise ValueError(str(err))
        if not tx.transaction_id.startswith(prefix + "-TX-"):
            raise ValueError(f"transaction_id must start with '{prefix}-TX-'")
        for name, value in tx.available_control_evidence.model_dump().items():
            if value.strip().upper() in BARE_NO:
                raise ValueError(f"{name}: use UNKNOWN or descriptive text, never a bare '{value}'")
        return self


@dataclass
class CaseRef:
    """Uniform view of a case from any split."""
    case_id: str
    split: str
    provenance: str
    transaction: dict
    case_type: str = "-"


def _fingerprint(tx, drop_ids=False):
    data = parse_transaction(tx).to_dict()
    if drop_ids:
        data.pop("transaction_id", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def load_split_cases(split, directory=TEST_CASES_DIR):
    """Cases of one split. An absent file means no cases for that split."""
    path = Path(directory) / SPLIT_FILE[split]
    if split == "development":
        return [CaseRef(c.case_id, "development", "synthetic", c.transaction, c.case_type)
                for c in load_cases(path)] if path.exists() else []
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise DatasetError(f"{path.name} is not valid JSON: {err}")
    if not isinstance(data, dict) or data.get("split") != split or not isinstance(data.get("cases"), list):
        raise DatasetError(f"{path.name} must be an object with split '{split}' and a 'cases' list.")
    refs = []
    for number, raw in enumerate(data["cases"], start=1):
        try:
            case = SplitCase.model_validate(raw)
        except ValidationError as err:
            name = raw.get("case_id", "?") if isinstance(raw, dict) else "?"
            lines = [f"  {'.'.join(str(p) for p in e['loc']) or '(case)'}: {e['msg']}" for e in err.errors()]
            raise DatasetError(f"{path.name} case #{number} ({name}) is invalid:\n" + "\n".join(lines))
        if case.split != split:
            raise DatasetError(f"{case.case_id}: split must be '{split}'.")
        refs.append(CaseRef(case.case_id, split, case.provenance, case.transaction))
    return refs


def load_all_cases(directory=TEST_CASES_DIR):
    try:
        return {s: load_split_cases(s, directory) for s in PREFIX}
    except CaseError as err:
        raise DatasetError(str(err))


# ----------------------------- leakage prevention -----------------------------
def lock_final(locked_by, directory=TEST_CASES_DIR, lock_path=None):
    """Freeze the final test set (SHA-256). Never re-locks silently."""
    path = Path(directory) / SPLIT_FILE["final"]
    lock = Path(lock_path or LOCK_FILE)
    cases = load_split_cases("final", directory)
    if not cases:
        raise DatasetError("The final set has no cases; nothing to lock.")
    if lock.exists():
        raise DatasetError(f"{lock.name} already exists; a locked final set is never re-locked silently.")
    lock.write_text(json.dumps({"final_file": path.name, "sha256": sha256_file(path),
                                "case_count": len(cases), "locked_by": locked_by,
                                "locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                               indent=2) + "\n", encoding="utf-8")
    return lock


def leakage_checks(all_cases, directory=TEST_CASES_DIR, lock_path=None):
    area = "Dataset separation"
    refs = [r for cases in all_cases.values() for r in cases]
    ids = [r.case_id for r in refs]
    dup_ids = sorted({i for i in ids if ids.count(i) > 1})
    tids = [r.transaction["transaction_id"] for r in refs]
    reserved = []
    sample = Path(directory) / "sample_transaction.json"
    if sample.exists():
        reserved.append(json.loads(sample.read_text(encoding="utf-8"))["transaction_id"])
    dup_tids = sorted({t for t in tids if tids.count(t) > 1} | (set(tids) & set(reserved)))
    seen, copies = {}, []
    for r in refs:
        key = _fingerprint(r.transaction, drop_ids=True)
        if key in seen and seen[key].split != r.split:
            copies.append(f"{seen[key].case_id} ~ {r.case_id}")
        seen.setdefault(key, r)
    checks = [
        make_check("LEAK-01", area, "Case IDs are unique across development, validation and final sets",
                   PASS if not dup_ids else FAIL, f"duplicates={dup_ids}"),
        make_check("LEAK-02", area, "Transaction IDs are unique across all sets and differ from the sample (TX001)",
                   PASS if not dup_tids else FAIL, f"duplicates={dup_tids}"),
        make_check("LEAK-03", area, "No identical transaction evidence (ignoring IDs) appears in two different sets",
                   PASS if not copies else FAIL, f"copies={copies}"),
    ]
    lock = Path(lock_path or LOCK_FILE)
    final = all_cases.get("final", [])
    if not final:
        checks.append(make_check("LEAK-04", area, "Final set is locked (SHA-256) before any formal use", SKIPPED,
                                 "the final set has no cases yet"))
    elif not lock.exists():
        checks.append(make_check("LEAK-04", area, "Final set is locked (SHA-256) before any formal use", FAIL,
                                 "final set has cases but is not locked; run datasets.py --lock-final"))
    else:
        recorded = json.loads(lock.read_text(encoding="utf-8")).get("sha256")
        same = recorded == sha256_file(Path(directory) / SPLIT_FILE["final"])
        checks.append(make_check("LEAK-04", area, "Final set is locked (SHA-256) before any formal use",
                                 PASS if same else FAIL, "unchanged since locking" if same else
                                 "the final set changed after it was locked"))
    return checks


# ----------------------------- expert ground truth -----------------------------
class ExpertLabel(_Base):
    case_id: Text
    expert_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    reviewer_role: Text
    review_date: date
    classification: Label
    relevant_crid: list[Text]
    clearly_irrelevant_crid: Optional[list[Text]] = None
    critical_evidence: Optional[list[Text]] = None
    notes: Annotated[str, StringConstraints(max_length=2000)] = ""

    @model_validator(mode="after")
    def _rules(self):
        if self.review_date > date.today():
            raise ValueError("review_date cannot be in the future")
        if set(self.relevant_crid) & set(self.clearly_irrelevant_crid or []):
            raise ValueError("a CRID cannot be both relevant and clearly irrelevant")
        return self


def load_expert_labels(refs, release, path=EXPERT_LABELS_FILE):
    """Returns {'labels': {case_id: ExpertLabel}, 'unadjudicated': [case_id], 'issues': [str], 'raw_count': n}.

    Only cases with exactly one expert label get ground truth. Nothing is inferred or filled in.
    """
    path = Path(path)
    if not path.exists():
        return {"labels": {}, "unadjudicated": [], "issues": [], "raw_count": 0, "file_found": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise DatasetError(f"{path.name} is not valid JSON: {err}")
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        raise DatasetError(f"{path.name} must be an object with a 'labels' list.")
    by_case = {r.case_id: r for r in refs}
    active = {r["indicator_id"].strip() for r in release["records"] if r.get("status") == "ACTIVE"}
    issues, parsed = [], []
    for number, raw in enumerate(data["labels"], start=1):
        try:
            label = ExpertLabel.model_validate(raw)
        except ValidationError as err:
            issues.append(f"label #{number}: " + "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()))
            continue
        ref = by_case.get(label.case_id)
        if ref is None:
            issues.append(f"{label.case_id}: no such case in any split")
            continue
        prefix = {"journal_entry": "JE-", "vendor_payment": "VP-"}[ref.transaction["transaction_type"]]
        for cid in label.relevant_crid + (label.clearly_irrelevant_crid or []):
            if cid not in active or not cid.startswith(prefix):
                issues.append(f"{label.case_id}: CRID {cid} is not an ACTIVE {prefix}* indicator")
        parsed.append(label)
    pairs = [(l.case_id, l.expert_id) for l in parsed]
    for pair in sorted({p for p in pairs if pairs.count(p) > 1}):
        issues.append(f"{pair[0]}: expert {pair[1]} labelled the case more than once")
    by_label = {}
    for l in parsed:
        by_label.setdefault(l.case_id, []).append(l)
    labels = {c: ls[0] for c, ls in by_label.items() if len(ls) == 1}
    return {"labels": labels if not issues else {},    # any problem blocks use of the whole file
            "unadjudicated": sorted(c for c, ls in by_label.items() if len({l.expert_id for l in ls}) > 1),
            "issues": issues, "raw_count": len(data["labels"]), "file_found": True}


def export_expert_template(refs, out_path, splits=("validation", "final")):
    """Blank review sheet: evidence only. No draft labels, candidates or AI output (avoids anchoring)."""
    out_path = Path(out_path)
    if out_path.exists():
        raise DatasetError(f"{out_path} already exists; nothing was overwritten.")
    entries = []
    for r in refs:
        if r.split not in splits:
            continue
        tx = parse_transaction(r.transaction).to_dict()
        entries.append({"case_id": r.case_id, "split": r.split, "evidence": tx,
                        "label_to_complete": {"case_id": r.case_id, "expert_id": None, "reviewer_role": None,
                                              "review_date": None, "classification": None, "relevant_crid": [],
                                              "clearly_irrelevant_crid": [], "critical_evidence": [], "notes": ""}})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"instructions": "Complete each label_to_complete; copy the completed "
                                    "objects into data/expert_labels/expert_labels.json under 'labels'.",
                                    "cases": entries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(entries)


def inventory(all_cases, expert):
    rows = []
    for split, refs in all_cases.items():
        labelled = sum(r.case_id in expert["labels"] for r in refs)
        rows.append({"split": split, "cases": len(refs),
                     "provenance": {p: sum(r.provenance == p for r in refs)
                                    for p in sorted({r.provenance for r in refs})},
                     "domains": {d: sum(r.transaction["transaction_type"] == d for r in refs)
                                 for d in ("journal_entry", "vendor_payment")},
                     "expert_labelled": labelled,
                     "ground_truth": ("DRAFT labels only (tuning; never performance evidence)"
                                      if split == "development" else
                                      f"{labelled} expert-labelled" if labelled else "none: NOT_AVAILABLE")})
    return rows


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    usage = ("Usage: python src\\evaluation\\datasets.py --lock-final --locked-by <name> | "
             "--export-expert-template <new_file.json>")
    try:
        if args[:1] == ["--lock-final"] and len(args) == 3 and args[1] == "--locked-by":
            print(f"Locked: {lock_final(args[2])}")
            return 0
        if args[:1] == ["--export-expert-template"] and len(args) == 2:
            n = export_expert_template([r for cs in load_all_cases().values() for r in cs], args[1])
            print(f"Wrote {n} blank review entries to {args[1]} (evidence only; no labels).")
            return 0
        print(usage)
        return 1
    except (DatasetError, CaseError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
