"""CRID knowledge selection.

select_crid()    Phase 4: domain filter + direct mappings only.
select_context() Phase 6: direct mappings (mandatory) + supplementary keyword retrieval
                 (Top-K applies to supplementary only), with a trace for every record.

Input : a transaction dict with "transaction_type", "signals" and (for retrieval)
        "rule_evidence" / "shap_evidence" (as in the Phase 5 schema).

Quick checks (project root):
    python src\\knowledge_selection\\select_knowledge.py journal_entry after_hours_posting manual_je
    python src\\knowledge_selection\\select_knowledge.py data\\test_cases\\sample_transaction.json
"""

import json
import sys
from pathlib import Path

# Works both as "python src\knowledge_selection\select_knowledge.py" and via imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.knowledge_selection.direct_mapping import (  # noqa: E402
    MappingError, load_mapping, load_release, select_direct)
from src.knowledge_selection.supplementary_retrieval import (  # noqa: E402
    MIN_SCORE, TOP_K, build_query_terms, retrieve_supplementary)

DOMAIN_PREFIX = {"journal_entry": "JE", "vendor_payment": "VP"}


class SelectionError(Exception):
    """Invalid transaction input (message is shown to the user)."""


def select_crid(transaction, release=None, mapping=None):
    """Return the CRID context for one transaction (direct mappings only)."""
    if not isinstance(transaction, dict):
        raise SelectionError("Transaction must be a dictionary.")
    tx_type = transaction.get("transaction_type")
    if tx_type not in DOMAIN_PREFIX:
        raise SelectionError(f"Unsupported transaction_type '{tx_type}'. "
                             f"Use one of {sorted(DOMAIN_PREFIX)}.")
    signals = transaction.get("signals", [])
    if not isinstance(signals, list) or not all(isinstance(s, str) for s in signals):
        raise SelectionError("'signals' must be a list of signal names (strings).")

    if release is None:
        release = load_release()
    if mapping is None:
        mapping = load_mapping(release=release)

    direct = select_direct(signals, release, mapping)

    # Step 1 (domain filter): keep only indicators of this transaction's domain.
    prefix = DOMAIN_PREFIX[tx_type] + "-"
    in_domain = [i for i in direct["crid_ids"] if i.startswith(prefix)]
    excluded = [i for i in direct["crid_ids"] if not i.startswith(prefix)]

    return {
        "transaction_id": transaction.get("transaction_id"),
        "domain": tx_type,
        "crid_version": release["crid_version"],
        "selection_method": "direct_mapping",
        "crid_ids": in_domain,
        "records": [r for r in direct["records"] if r["indicator_id"].strip() in in_domain],
        "matched": [m for m in direct["matched"] if m["crid_id"] in in_domain],
        "inactive_signals": direct["inactive_signals"],
        "unknown_signals": direct["unknown_signals"],
        "excluded_other_domain": excluded,
    }


def select_context(transaction, release=None, mapping=None, top_k=TOP_K, min_score=MIN_SCORE):
    """CRID context = direct mappings + supplementary retrieval, with a per-record trace."""
    if release is None:
        release = load_release()
    if mapping is None:
        mapping = load_mapping(release=release)

    direct = select_crid(transaction, release, mapping)
    prefix = DOMAIN_PREFIX[direct["domain"]]
    query_terms = build_query_terms(transaction)
    try:
        supplementary = retrieve_supplementary(query_terms, release, prefix,
                                               direct["crid_ids"], top_k, min_score)
    except ValueError as err:
        raise SelectionError(str(err))

    trace = [{"crid_id": i, "selected_by": "direct_mapping",
              "signals": [m["signal"] for m in direct["matched"] if m["crid_id"] == i]}
             for i in direct["crid_ids"]]
    trace += [{"crid_id": s["crid_id"], "selected_by": "supplementary_keyword",
               "score": s["score"], "matched_terms": s["matched_terms"]} for s in supplementary]
    trace.sort(key=lambda t: t["crid_id"])

    ids = [t["crid_id"] for t in trace]
    by_id = {r["indicator_id"].strip(): r for r in release["records"]
             if r.get("status") == "ACTIVE"}
    return {
        "transaction_id": direct["transaction_id"],
        "domain": direct["domain"],
        "crid_version": direct["crid_version"],
        "selection_method": "direct_mapping+supplementary_keyword",
        "direct_ids": direct["crid_ids"],
        "supplementary_ids": [s["crid_id"] for s in supplementary],
        "crid_ids": ids,
        "records": [by_id[i] for i in ids],      # original records, unchanged
        "trace": trace,
        "query_terms": query_terms,
        "retrieval_settings": {"method": "idf_weighted_keyword_overlap",
                               "top_k": top_k, "min_score": min_score},
        "inactive_signals": direct["inactive_signals"],
        "unknown_signals": direct["unknown_signals"],
        "excluded_other_domain": direct["excluded_other_domain"],
    }


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python src\\knowledge_selection\\select_knowledge.py "
              "<transaction_type> [<signal> ...]  |  <transaction.json>")
        return 1
    try:
        if args[0].lower().endswith(".json"):          # full transaction file (Phase 5 schema)
            from src.reasoning.schemas import TransactionError, load_transaction_file
            try:
                transaction = load_transaction_file(args[0]).to_dict()
            except TransactionError as err:
                print(f"ERROR: {err}", file=sys.stderr)
                return 1
            result = select_context(transaction)
        else:                                          # Phase 4 behaviour (direct only)
            result = select_crid({"transaction_type": args[0], "signals": args[1:]})
    except (SelectionError, MappingError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    summary = {k: v for k, v in result.items() if k != "records"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

