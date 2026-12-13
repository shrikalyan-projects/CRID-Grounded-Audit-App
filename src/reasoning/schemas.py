"""Phase 5 - transaction input schema (Pydantic), aligned with the protocol example.

Rules
  * Unavailable control evidence is "UNKNOWN" (the default). It is never turned into "NO".
  * "signals" are CRID signal names supplied with the input (see config/crid_mapping.csv).
    Nothing here derives signals from RBA rule IDs or from manual_entry.
  * Unexpected fields are rejected so typos are caught early.

Check a file (project root):  python src\\reasoning\\schemas.py data\\test_cases\\sample_transaction.json
"""

import json
import sys
from datetime import date, time
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

from pydantic import (BaseModel, BeforeValidator, ConfigDict, Field, StrictBool,
                      ValidationError, field_validator)

UNKNOWN = "UNKNOWN"
Num = Annotated[float, Field(strict=True, allow_inf_nan=False)]  # rejects "123" and True


class TransactionError(Exception):
    """Invalid transaction input (message lists each problem)."""


def _evidence_text(value):
    """None/blank/'unknown' -> 'UNKNOWN'. Any other value must be text and is kept as given."""
    if value is None:
        return UNKNOWN
    if not isinstance(value, str):
        raise ValueError("must be text; use 'UNKNOWN' if the evidence is unavailable")
    value = value.strip()
    return UNKNOWN if value == "" or value.upper() == UNKNOWN else value


EvidenceText = Annotated[str, BeforeValidator(_evidence_text)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RuleEvidence(_Base):
    rule_id: str = Field(min_length=1)
    rule_name: str = Field(min_length=1)
    triggered: StrictBool


class MLEvidence(_Base):
    anomaly_score: Num = Field(ge=0, le=1)


class ShapEvidence(_Base):
    feature: str = Field(min_length=1)
    importance: Num  # sign = direction of contribution


class ControlEvidence(_Base):
    approval_status: EvidenceText = UNKNOWN
    supporting_documentation: EvidenceText = UNKNOWN
    business_rationale: EvidenceText = UNKNOWN


class Transaction(_Base):
    transaction_id: str = Field(min_length=1)
    transaction_type: Literal["journal_entry", "vendor_payment"]
    amount: Num
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    posting_date: date
    posting_time: Optional[time] = None
    user_id: str = Field(min_length=1)
    manual_entry: Union[StrictBool, Literal["UNKNOWN"]] = UNKNOWN
    signals: list[str] = []
    rule_evidence: list[RuleEvidence] = []
    ml_evidence: Optional[MLEvidence] = None
    shap_evidence: list[ShapEvidence] = []
    available_control_evidence: ControlEvidence = Field(default_factory=ControlEvidence)

    @field_validator("signals")
    @classmethod
    def _clean_signals(cls, value):
        cleaned = [s.strip().lower() for s in value]
        if any(s == "" for s in cleaned):
            raise ValueError("signal names must not be blank")
        return cleaned

    def to_dict(self):
        """Plain JSON-friendly dictionary (dates/times as text)."""
        return self.model_dump(mode="json")

    def to_selection_input(self):
        """The three fields Phase 4 (select_crid) needs."""
        return {"transaction_id": self.transaction_id,
                "transaction_type": self.transaction_type,
                "signals": list(self.signals)}


def parse_transaction(data):
    """Validate a dictionary and return a Transaction, or raise TransactionError."""
    try:
        return Transaction.model_validate(data)
    except ValidationError as err:
        lines = [f"  {'.'.join(str(p) for p in e['loc']) or '(input)'}: {e['msg']}"
                 for e in err.errors()]
        raise TransactionError("Invalid transaction:\n" + "\n".join(lines))


def load_transaction_file(path):
    """Read one transaction from a JSON file and validate it."""
    path = Path(path)
    if not path.exists():
        raise TransactionError(f"Transaction file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as err:
        raise TransactionError(f"{path.name} is not valid JSON: {err}")
    return parse_transaction(data)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: python src\\reasoning\\schemas.py <transaction.json>")
        return 1
    try:
        tx = load_transaction_file(args[0])
    except TransactionError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {tx.transaction_id} ({tx.transaction_type})")
    print("Control evidence:", tx.available_control_evidence.model_dump())
    print("Selection input:", tx.to_selection_input())
    return 0


if __name__ == "__main__":
    sys.exit(main())
