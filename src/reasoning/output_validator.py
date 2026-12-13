"""Phase 9 - structured output schema and validator (Pydantic).

validate_output() checks one raw LLM answer and returns ALL problems found:
  1. parse   : must be one JSON object (a single ```json fence is tolerated)
  2. schema  : required fields, types, approved classification label
  3. ids     : transaction_id must match; CRID IDs must be among the records supplied
  4. text    : no claim that fraud occurred / a control failure is established (E8);
               no statement that UNKNOWN control evidence is present or absent (E4)

The checks in step 4 are keyword/sentence heuristics - a safety net, not a guarantee.
Nothing is repaired or rewritten: an invalid answer stays invalid.

Check a saved answer (project root):
    python src\\reasoning\\output_validator.py data\\test_cases\\sample_transaction.json answer.txt
"""

import json
import re
import sys
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

Label = Literal["POTENTIALLY_CONTROL_RELEVANT", "LIKELY_NON_CONTROL_RELEVANT",
                "INSUFFICIENT_EVIDENCE"]
LABELS = get_args(Label)
FORBIDDEN_LABELS = ("FRAUD", "NO_FRAUD", "CONTROL_FAILURE_CONFIRMED")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceTraceItem(_Base):
    claim: Text
    crid_id: Text


class AssessmentOutput(_Base):
    transaction_id: Text
    classification: Label
    relevant_crid: list[Text]
    supporting_evidence: list[Text]
    mitigating_evidence: list[Text]
    missing_evidence: list[Text]
    control_objectives: list[Text]
    evidence_to_examine: list[Text]
    assessment_rationale: Text
    source_trace: list[SourceTraceItem]


class OutputParseError(Exception):
    """The answer is not a single JSON object."""


def _issue(code, error_code, field, message):
    return {"code": code, "error_code": error_code, "field": field, "message": message}


# ----------------------------------------------------------------------------
# 1. parse
# ----------------------------------------------------------------------------
def parse_json(raw_text):
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise OutputParseError("The model returned an empty answer.")
    text = raw_text.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n?```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        raise OutputParseError(f"Answer is not valid JSON ({err}).")
    if not isinstance(data, dict):
        raise OutputParseError("Answer must be a single JSON object, not a list or value.")
    return data


# ----------------------------------------------------------------------------
# 2. schema
# ----------------------------------------------------------------------------
def _schema_check(data):
    try:
        return AssessmentOutput.model_validate(data), []
    except ValidationError as err:
        issues = []
        for e in err.errors():
            field = ".".join(str(p) for p in e["loc"]) or "(output)"
            if e["loc"] == ("classification",) and e["type"] == "literal_error":
                value = e.get("input")
                if isinstance(value, str) and value in FORBIDDEN_LABELS:
                    issues.append(_issue("FORBIDDEN_LABEL", "E8", field,
                                         f"Label '{value}' is forbidden; use one of {list(LABELS)}."))
                else:
                    issues.append(_issue("UNAPPROVED_LABEL", "E10", field,
                                         f"Label {value!r} is not approved; use one of {list(LABELS)}."))
            else:
                issues.append(_issue("SCHEMA_ERROR", "E10", field, e["msg"]))
        return None, issues


# ----------------------------------------------------------------------------
# 3. ids
# ----------------------------------------------------------------------------
def _crid_issues(output, supplied, all_ids):
    refs = [("relevant_crid", c) for c in output.relevant_crid]
    refs += [(f"source_trace[{i}].crid_id", t.crid_id) for i, t in enumerate(output.source_trace)]
    issues = []
    for field, cid in refs:
        if cid in supplied:
            continue
        if all_ids is not None and cid not in all_ids:
            issues.append(_issue("NONEXISTENT_CRID", "E3", field,
                                 f"{cid} does not exist in the CRID release."))
        else:
            issues.append(_issue("CRID_NOT_SUPPLIED", "E3", field,
                                 f"{cid} was not supplied to the model in this context."))
    return issues


# ----------------------------------------------------------------------------
# 4. text heuristics
# ----------------------------------------------------------------------------
_CLAUSE_SPLIT = re.compile(
    r"[,;]|\bbut\b|\bwhile\b|\band\s+(?=(?:the|this|it|they|there|has|have|is|are|was|were)\b)", re.I)


def _statements(output):
    """(field, clause) pairs from every free-text part of the output.

    Text is split into sentences and then clauses, so a negation or 'UNKNOWN' in one
    clause cannot hide a claim made in another ('Approval is UNKNOWN, and it has no ...').
    """
    parts = [("assessment_rationale", output.assessment_rationale)]
    for name in ("supporting_evidence", "mitigating_evidence", "missing_evidence",
                 "control_objectives", "evidence_to_examine"):
        parts += [(name, t) for t in getattr(output, name)]
    parts += [("source_trace.claim", t.claim) for t in output.source_trace]
    return [(f, c.strip()) for f, text in parts
            for sentence in re.split(r"(?<=[.;!?])\s+|\n", text)
            for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


_SKIP_OVERSTATEMENT = re.compile(
    r"\b(not|no|never|cannot|neither|nor|without|unable|may|might|could|possible|possibly|"
    r"potential|potentially|whether|if|would)\b|n't", re.I)
_OVERSTATEMENT = [re.compile(p, re.I) for p in (
    r"\b(?:fraud|fraudulent)\b[^.;]{0,40}\b(?:occurred|committed|confirmed|established|proven|proved|detected|took place)\b",
    r"\b(?:confirmed|established|proven|proved|committed)\s+(?:a\s+|the\s+)?(?:fraud|fraudulent|control failure)",
    r"\b(?:is|was|are|were)\s+(?:a\s+|an\s+)?(?:fraud|fraudulent)\b",
    r"\bcontrol (?:failure|breakdown)\b[^.;]{0,40}\b(?:occurred|confirmed|established|proven|exists|has failed)\b",
    r"\bcontrols?\s+(?:has|have)\s+failed\b")]


def _overstatement_issues(statements):
    issues = []
    for field, sentence in statements:
        if _SKIP_OVERSTATEMENT.search(sentence):
            continue
        if any(p.search(sentence) for p in _OVERSTATEMENT):
            issues.append(_issue("OVERSTATEMENT", "E8", field,
                                 f"Claims fraud or a control failure as established: '{sentence[:100]}'"))
    return issues


_CONTROL_TOPICS = {
    "approval_status": (re.compile(r"\bapprov\w*", re.I), "approval"),
    "supporting_documentation": (re.compile(r"\bdocument\w*", re.I), "documentation"),
    "business_rationale": (re.compile(r"\bbusiness (?:rationale|justification|purpose|reason)", re.I),
                           "business rationale"),
}
_UNAVAILABLE = re.compile(
    r"\b(unknown|unavailable|missing|undetermined|no information|cannot be determined|"
    r"unable to|not (?:been )?(?:provided|available|supplied|given|known|specified))\b", re.I)
_HEDGE = re.compile(r"\b(should|would|could|may|might|must|need|needs|needed|require|requires|"
                    r"required|whether|if|unless|confirm|verify|examine|check|review)\b", re.I)
_CLAIM = re.compile(
    r"\b(no|not|without|lack|lacks|lacking|absent|absence|undocumented|unapproved|never|none|"
    r"bypass\w*|approved|authori[sz]ed|granted|obtained|present|attached|provided|documented|"
    r"exists?|existed|valid|justified|available)\b", re.I)
_CHECKED_FIELDS = ("assessment_rationale", "supporting_evidence", "mitigating_evidence",
                   "source_trace.claim")


def _unknown_issues(statements, control_evidence):
    unknown = [k for k, v in (control_evidence or {}).items()
               if k in _CONTROL_TOPICS and str(v).strip().upper() == "UNKNOWN"]
    issues = []
    for field, sentence in statements:
        if field not in _CHECKED_FIELDS or _UNAVAILABLE.search(sentence) or _HEDGE.search(sentence):
            continue
        for key in unknown:
            pattern, label = _CONTROL_TOPICS[key]
            if pattern.search(sentence) and _CLAIM.search(sentence):
                issues.append(_issue(
                    "UNKNOWN_EVIDENCE_ASSERTED", "E4", field,
                    f"Says {label} is present or absent, but {label} is UNKNOWN in the input "
                    f"(unavailable, not NO): '{sentence[:100]}'"))
    return issues


# ----------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------
def validate_output(raw_text, expected_transaction_id, supplied_crid_ids,
                    all_crid_ids=None, control_evidence=None):
    """Validate one raw answer.

    supplied_crid_ids: CRID IDs of the records given to the model (the Phase 7 context).
    all_crid_ids:      optional, every ID in the release (separates 'not supplied' from 'does not exist').
    control_evidence:  optional dict (available_control_evidence) for the UNKNOWN check.
    Returns {"valid", "output", "issues", "error_codes"}.
    """
    result = {"valid": False, "output": None, "issues": [], "error_codes": []}
    try:
        data = parse_json(raw_text)
    except OutputParseError as err:
        result["issues"].append(_issue("UNPARSEABLE_JSON", "E10", "(output)", str(err)))
        result["error_codes"] = ["E10"]
        return result

    output, issues = _schema_check(data)
    given_id = data.get("transaction_id")
    if isinstance(given_id, str) and given_id.strip() != expected_transaction_id:
        issues.append(_issue("TRANSACTION_ID_MISMATCH", "E10", "transaction_id",
                             f"Answer is for '{given_id}', expected '{expected_transaction_id}'."))
    if output is not None:
        issues += _crid_issues(output, set(supplied_crid_ids),
                               None if all_crid_ids is None else set(all_crid_ids))
        statements = _statements(output)
        issues += _overstatement_issues(statements)
        issues += _unknown_issues(statements, control_evidence)

    result["issues"] = issues
    result["error_codes"] = sorted({i["error_code"] for i in issues})
    result["valid"] = not issues
    if not issues:
        result["output"] = output.model_dump()
    return result


def validate_for_run(raw_text, transaction, selection, release=None):
    """Validate against what was actually supplied: the selection's records (Phase 7 context)."""
    supplied = [r["indicator_id"].strip() for r in selection["records"]]
    all_ids = [r["indicator_id"].strip() for r in release["records"]] if release else None
    return validate_output(raw_text, transaction["transaction_id"], supplied, all_ids,
                           transaction.get("available_control_evidence"))


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: python src\\reasoning\\output_validator.py <transaction.json> <answer.txt>")
        return 1
    from src.knowledge_selection.direct_mapping import MappingError, load_release
    from src.knowledge_selection.select_knowledge import SelectionError, select_context
    from src.reasoning.schemas import TransactionError, load_transaction_file
    try:
        raw = Path(args[1]).read_text(encoding="utf-8-sig")
        transaction = load_transaction_file(args[0]).to_dict()
        release = load_release()
        result = validate_for_run(raw, transaction, select_context(transaction, release), release)
    except (OSError, TransactionError, MappingError, SelectionError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if result["valid"]:
        print(f"VALID: {result['output']['classification']} "
              f"(CRID: {', '.join(result['output']['relevant_crid']) or 'none'})")
        return 0
    print(f"INVALID ({', '.join(result['error_codes'])}):")
    for i in result["issues"]:
        print(f"  [{i['error_code']}] {i['code']} - {i['field']}: {i['message']}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
