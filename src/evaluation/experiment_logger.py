"""Phase 10 - experiment logger: one JSON line per run in logs/runs.jsonl.

  * Append-only JSON Lines (existing lines are never rewritten).
  * Fields follow protocol Section 31, plus the actual settings used.
  * API keys are redacted from every line before it is written.
  * Use synthetic data only: each line holds the full input and the raw model response.
"""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "runs.jsonl"

REQUIRED_FIELDS = [
    "run_id", "timestamp", "transaction_id", "transaction_type",
    "crid_version", "prompt_version", "system_prompt_sha256",
    "model_requested", "model_name", "model_version_if_available", "fallback_used",
    "model_randomness_setting",
    "knowledge_selection_method", "retrieval_settings", "supplied_crid_ids", "selection_trace",
    "raw_input", "raw_model_response", "parsed_response",
    "validation_status", "error_code_if_any", "issues", "llm_error",
    "latency", "token_usage",
]
VALID_STATUS = {"VALID", "INVALID", "LLM_ERROR"}
_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]{8,}")  # Groq key shape
REDACTED = "[REDACTED]"


class LogError(Exception):
    """The run log could not be written or read."""


def new_run_id(now=None):
    now = now or datetime.now(timezone.utc)
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


def scrub(text, secrets=()):
    """Replace known secret values and anything shaped like a Groq key."""
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, REDACTED)
    return _KEY_PATTERN.sub(REDACTED, text)


def validate_record(record):
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise LogError(f"Run record is missing fields: {missing}")
    if record["validation_status"] not in VALID_STATUS:
        raise LogError(f"validation_status must be one of {sorted(VALID_STATUS)}, "
                       f"got {record['validation_status']!r}")


def append_record(record, path=None, secrets=()):
    """Append one run as a single JSON line. Returns the log path."""
    validate_record(record)
    path = Path(DEFAULT_LOG_PATH if path is None else path)
    line = scrub(json.dumps(record, ensure_ascii=False, default=str), secrets)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    except OSError as err:
        raise LogError(f"Could not write the run log {path}: {err}")
    return path


def read_runs(path=None):
    """Read all runs back as a list of dicts (oldest first)."""
    path = Path(DEFAULT_LOG_PATH if path is None else path)
    if not path.exists():
        raise LogError(f"Run log not found: {path}")
    runs = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise LogError(f"{path.name} line {number} is not valid JSON: {err}")
    return runs
