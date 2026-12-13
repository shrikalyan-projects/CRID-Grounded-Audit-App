"""Phase 7 - context builder: the controlled evidence package given to the LLM.

Sections (protocol Phase 8): TRANSACTION FACTS, RULE EVIDENCE, ML / SHAP EVIDENCE,
SELECTED CRID, AVAILABLE CONTROL EVIDENCE.

  * CRID records are shown as stored (only surrounding spaces are trimmed for display);
    the records themselves are never modified.
  * UNKNOWN stays UNKNOWN. Nothing is converted to a yes/no.
  * Selection trace, signals and rule-to-CRID links are NOT shown to the model.
"""

UNKNOWN = "UNKNOWN"


class ContextError(Exception):
    """The transaction and the CRID selection cannot be combined."""


def _show(value):
    """Display text for a possibly-missing value."""
    return UNKNOWN if value is None or str(value).strip() == "" else str(value).strip()


def _amount(value):
    value = float(value)
    return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"


def _yes_no(value):
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return UNKNOWN


def _facts(tx):
    time_text = _show(tx.get("posting_time"))
    if time_text != UNKNOWN:
        time_text = time_text[:5]  # HH:MM
    return ["TRANSACTION FACTS",
            f"Transaction ID: {tx['transaction_id']}",
            f"Transaction type: {tx['transaction_type']}",
            f"Amount: {_show(tx.get('currency'))} {_amount(tx['amount'])}",
            f"Posting date: {_show(tx.get('posting_date'))}",
            f"Posting time: {time_text}",
            f"User ID: {_show(tx.get('user_id'))}",
            f"Manual entry: {_yes_no(tx.get('manual_entry'))}"]


def _rules(tx):
    lines = ["RULE EVIDENCE"]
    for r in tx.get("rule_evidence") or []:
        state = "TRIGGERED" if r.get("triggered") is True else "NOT TRIGGERED"
        lines.append(f"- {r['rule_name']} ({r['rule_id']}): {state}")
    if len(lines) == 1:
        lines.append("No rule evidence provided.")
    return lines


def _ml_shap(tx):
    lines = ["ML / SHAP EVIDENCE"]
    ml = tx.get("ml_evidence")
    lines.append(f"Anomaly score: {ml['anomaly_score']} (scale 0 to 1)" if ml
                 else "No ML evidence provided.")
    shap = tx.get("shap_evidence") or []
    if shap:
        lines.append("SHAP feature contributions (sign shows direction):")
        lines += [f"- {s['feature']}: {s['importance']:+g}" for s in shap]
    else:
        lines.append("No SHAP evidence provided.")
    return lines


def _crid(selection):
    lines = ["SELECTED CRID"]
    for r in selection["records"]:
        lines.append(f"{r['indicator_id'].strip()}: {_show(r['indicator_name'])}")
        lines.append(f"  Risk category: {_show(r['risk_category'])}")
        lines.append(f"  Definition: {_show(r['definition'])}")
        lines.append(f"  Audit rationale: {_show(r['audit_rationale'])}")
        if r.get("fraud_rationale") and str(r["fraud_rationale"]).strip():
            lines.append(f"  Fraud rationale: {str(r['fraud_rationale']).strip()}")
        lines.append(f"  Source: {_show(r['source_citation'])}")
    if len(lines) == 1:
        lines.append("No CRID indicators were selected for this transaction.")
    return lines


def _control(tx):
    ce = tx.get("available_control_evidence") or {}
    return ["AVAILABLE CONTROL EVIDENCE",
            f"Approval status: {_show(ce.get('approval_status'))}",
            f"Documentation: {_show(ce.get('supporting_documentation'))}",
            f"Business rationale: {_show(ce.get('business_rationale'))}"]


def build_context(transaction, selection):
    """Return the evidence package as text.

    transaction: dict (e.g. Transaction.to_dict() from Phase 5).
    selection:   result of select_context() (Phase 6) or select_crid() (Phase 4).
    """
    for key in ("transaction_id", "transaction_type", "amount"):
        if key not in transaction:
            raise ContextError(f"Transaction is missing '{key}'.")
    if "records" not in selection:
        raise ContextError("Selection result has no 'records'.")
    if selection.get("transaction_id") != transaction["transaction_id"]:
        raise ContextError(
            f"Selection is for transaction '{selection.get('transaction_id')}', "
            f"not '{transaction['transaction_id']}'.")

    blocks = [_facts(transaction), _rules(transaction), _ml_shap(transaction),
              _crid(selection), _control(transaction)]
    return "\n\n".join("\n".join(b) for b in blocks) + "\n"
