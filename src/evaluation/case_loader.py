"""Phase 11 - development cases: loader, validator and offline checks (no Groq calls).

Ground-truth policy
  * expected_classification / critical_evidence are DRAFT labels (protocol_type_inferred).
  * expected_crid_direct holds ONLY IDs from the active mappings in config/crid_mapping.csv and
    is recomputed from each case's transaction; a mismatch is reported as a problem.
  * candidate_crid_unconfirmed holds assistant proposals. They are never treated as ground truth
    and nothing here checks that they are correct or that they are selected.
  * ground_truth.expected_crid_expert_confirmed stays null until a real reviewer completes it.

Commands (project root):
    python src\\evaluation\\case_loader.py
    python src\\evaluation\\case_loader.py --export-transaction DEV-B01 out.json
"""

import json
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import (BaseModel, ConfigDict, Field, StringConstraints, ValidationError,
                      model_validator)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_selection.direct_mapping import (  # noqa: E402
    MappingError, load_mapping, load_release)
from src.knowledge_selection.select_knowledge import select_context, select_crid  # noqa: E402
from src.reasoning.output_validator import Label  # noqa: E402
from src.reasoning.schemas import TransactionError, parse_transaction  # noqa: E402

TEST_CASES_DIR = PROJECT_ROOT / "data" / "test_cases"
SAMPLE_FILE = TEST_CASES_DIR / "sample_transaction.json"
SPLIT_PREFIX = {"development": "DEV", "validation": "VAL", "final": "FIN"}
SPLIT_FILE = {"development": "development_cases.json", "validation": "validation_cases.json",
              "final": "final_test_cases.json"}
DEV_FILE = TEST_CASES_DIR / SPLIT_FILE["development"]
BARE_NO = {"NO", "N", "FALSE", "NONE"}   # UNKNOWN must never be rewritten as NO

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CaseError(Exception):
    """Problem with a cases file (message is shown to the user)."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")      # rejects e.g. a flat "expected_crid" field


class CandidateCrid(_Base):
    crid_id: Text
    indicator_name: Text
    status: Literal["PROPOSED_UNCONFIRMED"]
    basis: Text


class GroundTruth(_Base):
    status: Literal["DRAFT_NOT_EXPERT_REVIEWED", "EXPERT_CONFIRMED"]
    label_basis: Literal["protocol_type_inferred"]
    reviewer: Optional[Text] = None
    review_date: Optional[date] = None
    expected_crid_expert_confirmed: Optional[list[Text]] = None

    @model_validator(mode="after")
    def _review_rules(self):
        values = (self.reviewer, self.review_date, self.expected_crid_expert_confirmed)
        if self.status == "DRAFT_NOT_EXPERT_REVIEWED":
            if any(v is not None for v in values):
                raise ValueError("a DRAFT case must keep reviewer, review_date and "
                                 "expected_crid_expert_confirmed as null")
        elif any(v is None for v in values):
            raise ValueError("EXPERT_CONFIRMED needs reviewer, review_date and "
                             "expected_crid_expert_confirmed")
        return self


class DevelopmentCase(_Base):
    case_id: str = Field(pattern=r"^[A-Z]{3}-[A-D]\d{2}$")
    split: Literal["development", "validation", "final"]
    case_type: Literal["A", "B", "C", "D"]
    case_purpose: Text
    transaction: dict
    expected_crid_direct: list[Text]
    candidate_crid_unconfirmed: list[CandidateCrid]
    expected_classification: Label
    critical_evidence: Annotated[list[Text], Field(min_length=1)]
    ground_truth: GroundTruth

    @model_validator(mode="after")
    def _consistency(self):
        prefix = SPLIT_PREFIX[self.split]
        if not self.case_id.startswith(prefix + "-"):
            raise ValueError(f"case_id must start with '{prefix}-' for split '{self.split}'")
        if self.case_id[4] != self.case_type:
            raise ValueError("case_type must match the letter in case_id")
        try:
            tx = parse_transaction(self.transaction)        # the Phase 5 schema
        except TransactionError as err:
            raise ValueError(str(err))
        if tx.transaction_type != "journal_entry":
            raise ValueError("only journal_entry cases are supported in this phase")
        if not tx.transaction_id.startswith(prefix + "-TX-"):
            raise ValueError(f"transaction_id must start with '{prefix}-TX-'")
        for name, value in tx.available_control_evidence.model_dump().items():
            if value.strip().upper() in BARE_NO:
                raise ValueError(f"{name}: use UNKNOWN or descriptive text, never a bare "
                                 f"'{value}'")
        return self


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_cases(path=DEV_FILE, split="development"):
    path = Path(path)
    if not path.exists():
        raise CaseError(f"Cases file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise CaseError(f"{path.name} is not valid JSON: {err}")
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise CaseError(f"{path.name} must be an object with a 'cases' list.")
    if data.get("split") != split:
        raise CaseError(f"{path.name}: split must be '{split}', got {data.get('split')!r}.")

    cases = []
    for number, raw in enumerate(data["cases"], start=1):
        try:
            case = DevelopmentCase.model_validate(raw)
        except ValidationError as err:
            name = raw.get("case_id", "?") if isinstance(raw, dict) else "?"
            lines = [f"  {'.'.join(str(p) for p in e['loc']) or '(case)'}: {e['msg']}"
                     for e in err.errors()]
            raise CaseError(f"Case #{number} ({name}) is invalid:\n" + "\n".join(lines))
        if case.split != split:
            raise CaseError(f"{case.case_id}: split must be '{split}'.")
        cases.append(case)

    for label, values in (("case_id", [c.case_id for c in cases]),
                          ("transaction_id", [c.transaction["transaction_id"] for c in cases])):
        duplicates = sorted({v for v in values if values.count(v) > 1})
        if duplicates:
            raise CaseError(f"Duplicate {label}: {duplicates}")
    return cases


# ----------------------------------------------------------------------------
# Offline checks (each returns a list of problem strings; empty = OK)
# ----------------------------------------------------------------------------
def check_cases(cases, release, mapping):
    """Mapping and CRID checks. Candidates are only checked for being well-formed."""
    issues = []
    active_signals = {m["signal"] for m in mapping if m["status"] == "ACTIVE"}
    records = {r["indicator_id"].strip(): r for r in release["records"]}
    for c in cases:
        tx = c.transaction
        signals = tx.get("signals", [])
        for s in signals:
            if s.strip().lower() not in active_signals:
                issues.append(f"{c.case_id}: signal '{s}' is not an active mapping signal")
        recomputed = select_crid({"transaction_type": tx["transaction_type"],
                                  "signals": signals}, release, mapping)["crid_ids"]
        if sorted(c.expected_crid_direct) != recomputed:
            issues.append(f"{c.case_id}: expected_crid_direct {sorted(c.expected_crid_direct)} "
                          f"differs from the active mappings {recomputed}")
        selected = select_context(tx, release, mapping)["direct_ids"]
        if selected != recomputed:
            issues.append(f"{c.case_id}: pipeline direct selection {selected} differs from {recomputed}")

        seen = set()
        for cand in c.candidate_crid_unconfirmed:
            record = records.get(cand.crid_id)
            if record is None:
                issues.append(f"{c.case_id}: candidate {cand.crid_id} is not in the CRID release")
                continue
            if not cand.crid_id.startswith("JE-"):
                issues.append(f"{c.case_id}: candidate {cand.crid_id} is not a journal-entry indicator")
            if record["indicator_name"].strip() != cand.indicator_name:
                issues.append(f"{c.case_id}: candidate {cand.crid_id} name does not match the release")
            if cand.crid_id in c.expected_crid_direct:
                issues.append(f"{c.case_id}: candidate {cand.crid_id} duplicates a direct CRID")
            if cand.crid_id in seen:
                issues.append(f"{c.case_id}: candidate {cand.crid_id} listed twice")
            seen.add(cand.crid_id)
    return issues


def _is_absent(value):
    return value.startswith("No ")           # convention: known-absent evidence starts with "No "


def check_type_characteristics(case):
    """Draft checks that a case matches its protocol Section 25 type description."""
    tx = parse_transaction(case.transaction)
    values = list(tx.available_control_evidence.model_dump().values())
    unknown = [v == "UNKNOWN" for v in values]
    absent = [_is_absent(v) for v in values]
    triggered = [r for r in tx.rule_evidence if r.triggered]
    score = tx.ml_evidence.anomaly_score if tx.ml_evidence else None
    problems = []
    if case.case_type == "A":
        if score is None or score < 0.9:
            problems.append("type A needs a high anomaly score (>= 0.9)")
        if any(unknown) or any(absent):
            problems.append("type A needs approval, documentation and rationale known and present")
    elif case.case_type == "B":
        if len(triggered) < 2:
            problems.append("type B needs at least 2 triggered control-risk rules")
        if not (any(unknown) or any(absent)):
            problems.append("type B needs some control evidence UNKNOWN or known absent")
    elif case.case_type == "C":
        if not all(unknown):
            problems.append("type C needs approval, documentation and rationale all UNKNOWN")
        if tx.signals or len(triggered) > 1:
            problems.append("type C must not carry control-risk signals (no signals, at most 1 rule)")
    elif case.case_type == "D":
        if score is None or score > 0.5:
            problems.append("type D needs a low anomaly score (<= 0.5)")
        if not triggered:
            problems.append("type D needs a triggered control-risk rule")
        if not any(absent):
            problems.append("type D needs approval or documentation known absent")
    return [f"{case.case_id}: {p}" for p in problems]


def check_separation(cases, test_cases_dir=TEST_CASES_DIR):
    """Case and transaction IDs must not collide with the sample or other splits' files."""
    reserved = {}                                  # id -> where it is used
    sample = Path(test_cases_dir) / "sample_transaction.json"
    try:
        if sample.exists():
            reserved[json.loads(sample.read_text(encoding="utf-8"))["transaction_id"]] = sample.name
        for split, filename in SPLIT_FILE.items():
            path = Path(test_cases_dir) / filename
            if split != "development" and path.exists():
                for raw in json.loads(path.read_text(encoding="utf-8")).get("cases", []):
                    reserved[raw["case_id"]] = filename
                    reserved[raw["transaction"]["transaction_id"]] = filename
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise CaseError(f"Cannot read the other test-case files: {err}")
    issues = []
    for c in cases:
        for value in (c.case_id, c.transaction["transaction_id"]):
            if value in reserved:
                issues.append(f"{c.case_id}: id '{value}' is also used in {reserved[value]}")
    return issues


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _export(case_id, out_path):
    cases = load_cases()
    case = next((c for c in cases if c.case_id == case_id), None)
    if case is None:
        raise CaseError(f"Unknown case '{case_id}'. Known: {', '.join(c.case_id for c in cases)}")
    out_path = Path(out_path)
    if out_path.exists():
        raise CaseError(f"{out_path} already exists; choose a new file name (nothing was overwritten).")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(case.transaction, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    except OSError as err:
        raise CaseError(f"Could not write {out_path}: {err}")
    print(f"Exported the transaction of {case_id} to {out_path} (unchanged; no Groq call made).")
    print(f"Run it with: python src\\reasoning\\pipeline.py {out_path}")


def _summary():
    cases = load_cases()
    release = load_release()
    mapping = load_mapping(release=release)
    counts = {t: sum(1 for c in cases if c.case_type == t) for t in "ABCD"}
    drafts = sum(1 for c in cases if c.ground_truth.status == "DRAFT_NOT_EXPERT_REVIEWED")
    print(f"Development cases: {len(cases)} (" + " ".join(f"{t}:{n}" for t, n in counts.items())
          + ") | split: development")
    print(f"Ground truth: {drafts} DRAFT_NOT_EXPERT_REVIEWED, {len(cases) - drafts} EXPERT_CONFIRMED "
          "(draft labels are protocol_type_inferred)")
    print(f"\n{'Case':<9}{'Type':<6}{'Draft classification':<30}{'Direct CRID (approved mappings)':<34}"
          "Candidate CRID (unconfirmed)")
    for c in cases:
        direct = " ".join(c.expected_crid_direct) or "-"
        cands = " ".join(x.crid_id for x in c.candidate_crid_unconfirmed) or "-"
        print(f"{c.case_id:<9}{c.case_type:<6}{c.expected_classification:<30}{direct:<34}{cands}")

    problems = (check_cases(cases, release, mapping)
                + [p for c in cases for p in check_type_characteristics(c)]
                + check_separation(cases))
    print("\nChecks (offline, no Groq call): direct CRID recomputed from config\\crid_mapping.csv, "
          "type characteristics, separation from the sample and other splits")
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 2
    print("All checks passed.")
    return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    usage = ("Usage: python src\\evaluation\\case_loader.py "
             "[--export-transaction <case_id> <new_file.json>]")
    try:
        if not args:
            return _summary()
        if args[0] == "--export-transaction" and len(args) == 3:
            _export(args[1], args[2])
            return 0
        print(usage)
        return 1
    except (CaseError, MappingError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
