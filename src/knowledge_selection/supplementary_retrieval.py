"""Phase 6 - lightweight supplementary retrieval (one transparent method).

Method: IDF-weighted keyword overlap. Query words come ONLY from the transaction's
triggered rule names and SHAP feature names (never from signals, rule IDs or flags).
Each CRID record is scored by the share of query words (weighted by how rare the word
is across the domain's records) that appear in its name, definition or audit rationale.

    score = sum(idf of query words found in the record) / sum(idf of all query words)

Records are returned unchanged elsewhere; here we only return IDs with a score and the
matched words so every selection can be explained. No audit content is created.
"""

import math
import re

TOP_K = 3          # applies to supplementary records only (direct matches are never cut)
MIN_SCORE = 0.3    # share of query weight that must be matched
TEXT_FIELDS = ("indicator_name", "definition", "audit_rationale")
STOPWORDS = set(
    "the and for with that this from are was may can not any has have been their its into "
    "such other than also between which when where who use used via would should could more "
    "most only often these those they them there here being both each very over under after "
    "before within without about while".split())


def _stem(word):
    """Very small stemmer so 'posting', 'postings', 'posted' all match."""
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def _words(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower())
            if len(w) >= 3 and w not in STOPWORDS]


def build_query_terms(transaction):
    """Query words from triggered rule names and SHAP feature names (de-duplicated)."""
    texts = [r.get("rule_name", "") for r in transaction.get("rule_evidence", [])
             if r.get("triggered") is True]
    texts += [s.get("feature", "") for s in transaction.get("shap_evidence", [])]
    return list(dict.fromkeys(w for t in texts for w in _words(t)))


def retrieve_supplementary(query_terms, release, domain_prefix, exclude_ids=(),
                           top_k=TOP_K, min_score=MIN_SCORE):
    """Return [{crid_id, score, matched_terms}] sorted by score (high to low), then ID.

    domain_prefix: "JE" or "VP". exclude_ids: direct matches (already included).
    """
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a whole number >= 0")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1")

    prefix = domain_prefix + "-"
    records = [r for r in release["records"]
               if r.get("status") == "ACTIVE" and r["indicator_id"].strip().startswith(prefix)]
    query = {_stem(w): w for w in query_terms}          # stem -> original word
    if not records or not query or top_k == 0:
        return []

    doc_stems = {r["indicator_id"].strip():
                 {_stem(w) for w in _words(" ".join(str(r.get(f) or "") for f in TEXT_FIELDS))}
                 for r in records}
    n = len(doc_stems)
    df = {}
    for stems in doc_stems.values():
        for s in stems:
            df[s] = df.get(s, 0) + 1
    idf = {s: math.log((n + 1) / (df.get(s, 0) + 1)) + 1 for s in query}
    total = sum(idf.values())

    results = []
    for crid_id, stems in doc_stems.items():
        if crid_id in exclude_ids:
            continue
        hits = [s for s in query if s in stems]
        score = round(sum(idf[s] for s in hits) / total, 3)
        if hits and score >= min_score:
            results.append({"crid_id": crid_id, "score": score,
                            "matched_terms": [query[s] for s in hits]})
    results.sort(key=lambda r: (-r["score"], r["crid_id"]))
    return results[:top_k]
