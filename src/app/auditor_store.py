"""Phase 13 - auditor response storage (protocol Section 38, Panel 4).

Auditor responses are stored SEPARATELY from AI output: one JSON line per response in
logs/auditor_responses.jsonl (git-ignored). A response only links to the AI run by run_id; it never
contains the AI classification or text. Use synthetic or approved non-confidential data only.
"""

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import (BaseModel, ConfigDict, Field, StringConstraints, ValidationError,
                      model_validator)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.experiment_logger import scrub  # noqa: E402
from src.reasoning.output_validator import Label  # noqa: E402

DEFAULT_PATH = PROJECT_ROOT / "logs" / "auditor_responses.jsonl"
CONDITION_LABELS = {1: "Condition 1: RBA + ML outputs",
                    2: "Condition 2: RBA + ML + rule evidence + SHAP",
                    3: "Condition 3: RBA + ML + rule evidence + SHAP + CRID-grounded LLM reasoning"}
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AuditorStoreError(Exception):
    """Invalid response or storage problem (message is shown to the user)."""


class AuditorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    response_id: Text
    timestamp: Text
    auditor_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    transaction_id: Text
    transaction_type: Literal["journal_entry", "vendor_payment"]
    transaction_sha256: Annotated[str, StringConstraints(min_length=64, max_length=64)]
    condition: Literal[1, 2, 3]
    condition_label: Text
    auditor_classification: Label
    confidence: int = Field(ge=1, le=5)
    review_time_seconds: float = Field(ge=0)
    comments: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""
    ai_assessment_shown: bool
    ai_run_id: Optional[Text] = None
    ai_validation_status: Optional[Literal["VALID", "INVALID", "LLM_ERROR"]] = None
    crid_version: Text

    @model_validator(mode="after")
    def _ai_fields(self):
        if self.condition != 3 and (self.ai_assessment_shown or self.ai_run_id):
            raise ValueError("the AI assessment may only be shown in condition 3")
        if self.ai_assessment_shown and (not self.ai_run_id or self.ai_validation_status != "VALID"):
            raise ValueError("only a VALID AI assessment (with its run_id) can have been shown")
        return self


def new_response(*, auditor_id, transaction, transaction_sha256, condition, auditor_classification,
                 confidence, review_time_seconds, comments="", ai_record=None, ai_shown=False,
                 crid_version, now=None):
    """Build and validate a response. Raises AuditorStoreError with readable messages."""
    now = now or datetime.now(timezone.utc)
    try:
        return AuditorResponse(
            response_id=f"AR-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
            timestamp=now.isoformat(timespec="seconds"), auditor_id=auditor_id or "",
            transaction_id=transaction["transaction_id"], transaction_type=transaction["transaction_type"],
            transaction_sha256=transaction_sha256, condition=condition,
            condition_label=CONDITION_LABELS.get(condition, "?"),
            auditor_classification=auditor_classification, confidence=confidence,
            review_time_seconds=round(float(review_time_seconds), 1), comments=scrub(comments or ""),
            ai_assessment_shown=bool(ai_shown), ai_run_id=ai_record["run_id"] if ai_record else None,
            ai_validation_status=ai_record["validation_status"] if ai_record else None,
            crid_version=crid_version)
    except ValidationError as err:
        lines = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        raise AuditorStoreError("Invalid response - " + "; ".join(lines))


def append_response(response, path=None):
    path = Path(DEFAULT_PATH if path is None else path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(response.model_dump(), ensure_ascii=False) + "\n")
    except OSError as err:
        raise AuditorStoreError(f"Could not save the response to {path}: {err}")
    return path


def read_responses(path=None):
    path = Path(DEFAULT_PATH if path is None else path)
    if not path.exists():
        return []
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as err:
        raise AuditorStoreError(f"Could not read {path}: {err}")
