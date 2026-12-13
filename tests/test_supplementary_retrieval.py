"""Phase 6 tests. Run from project root:  python -m pytest tests"""
import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import SelectionError, main, select_context
from src.knowledge_selection.supplementary_retrieval import build_query_terms, retrieve_supplementary

SAMPLE = "data/test_cases/sample_transaction.json"


def rec(rid, name, definition="", rationale=""):
    return {"indicator_id": rid, "indicator_name": name, "definition": definition,
            "audit_rationale": rationale, "status": "ACTIVE"}


TINY = {"crid_version": "t", "records": [
    rec("JE-01", "Weekend postings", "entries posted on weekends"),
    rec("JE-02", "Round amounts", "round dollar amounts"),
    rec("JE-03", "Backdated entries", "entries dated before posting"),
    rec("VP-01", "Weekend vendors", "weekend vendor creation"),
]}


def tx(rules=(), shap=(), signals=(), tx_type="journal_entry"):
    return {"transaction_type": tx_type, "signals": list(signals),
            "rule_evidence": [{"rule_id": f"R{i}", "rule_name": n, "triggered": t}
                              for i, (n, t) in enumerate(rules)],
            "shap_evidence": [{"feature": f, "importance": 0.1} for f in shap]}


# ---- query building ----
def test_query_uses_only_triggered_rules_and_shap_features():
    q = build_query_terms(tx(rules=[("Weekend posting", True), ("Round amount", False)],
                             shap=["posting_hour"], signals=["sod_conflict"]))
    assert q == ["weekend", "posting", "hour"]


def test_signals_never_feed_the_query():
    assert build_query_terms(tx(signals=["sod_conflict", "missing_documentation"])) == []


# ---- retrieval ----
def test_retrieval_scores_domain_and_exclusions():
    out = retrieve_supplementary(["weekend", "postings"], TINY, "JE", min_score=0.1)
    assert [r["crid_id"] for r in out][0] == "JE-01"           # best match first
    assert all(r["crid_id"].startswith("JE-") for r in out)    # VP-01 filtered by domain
    assert out[0]["matched_terms"] == ["weekend", "postings"]
    out2 = retrieve_supplementary(["weekend", "postings"], TINY, "JE", ["JE-01"], min_score=0.1)
    assert "JE-01" not in [r["crid_id"] for r in out2]


def test_top_k_min_score_and_empty():
    q = ["weekend", "postings", "entries"]
    assert len(retrieve_supplementary(q, TINY, "JE", top_k=1, min_score=0)) == 1
    assert retrieve_supplementary(q, TINY, "JE", top_k=0) == []
    assert retrieve_supplementary([], TINY, "JE") == []
    assert retrieve_supplementary(["weekend"], TINY, "JE", min_score=1.0)[0]["score"] == 1.0
    assert retrieve_supplementary(["zebra"], TINY, "JE", min_score=0) == []


def test_stemming_and_determinism():
    a = retrieve_supplementary(["posted"], TINY, "JE", min_score=0)
    assert [r["crid_id"] for r in a] == ["JE-01", "JE-03"]      # 'posted' ~ 'posting'/'posted'
    assert a == retrieve_supplementary(["posted"], TINY, "JE", min_score=0)


def test_bad_parameters():
    with pytest.raises(ValueError):
        retrieve_supplementary(["a"], TINY, "JE", top_k=-1)
    with pytest.raises(ValueError):
        retrieve_supplementary(["a"], TINY, "JE", min_score=2)


# ---- full context on the real release ----
needs_release = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


@needs_release
def test_context_for_sample_transaction(release, mapping):
    from src.reasoning.schemas import load_transaction_file
    out = select_context(load_transaction_file(SAMPLE).to_dict(), release, mapping)
    assert out["direct_ids"] == ["JE-01", "JE-02", "JE-12"]
    assert out["supplementary_ids"] and not set(out["supplementary_ids"]) & set(out["direct_ids"])
    assert out["crid_ids"] == sorted(out["direct_ids"] + out["supplementary_ids"])
    assert len(out["supplementary_ids"]) <= 3
    by_id = {r["indicator_id"]: r for r in release["records"]}
    assert out["records"] == [by_id[i] for i in out["crid_ids"]]  # originals unchanged
    assert [t["crid_id"] for t in out["trace"]] == out["crid_ids"]
    for t in out["trace"]:
        if t["selected_by"] == "direct_mapping":
            assert t["signals"]
        else:
            assert t["selected_by"] == "supplementary_keyword"
            assert t["score"] >= 0.3 and t["matched_terms"]
    assert out["selection_method"] == "direct_mapping+supplementary_keyword"
    assert out["crid_version"] == release["crid_version"]


@needs_release
def test_direct_matches_never_cut_by_top_k(release, mapping):
    out = select_context(tx(signals=["after_hours_posting", "period_end_posting", "manual_je"],
                            rules=[("Period-end posting", True)]), release, mapping, top_k=0)
    assert out["crid_ids"] == ["JE-01", "JE-02", "JE-12"] and out["supplementary_ids"] == []


@needs_release
def test_proposed_mappings_stay_inactive(release, mapping):
    out = select_context(tx(signals=["sod_conflict", "missing_documentation"]), release, mapping)
    assert out["crid_ids"] == [] and out["inactive_signals"] == ["sod_conflict", "missing_documentation"]


@needs_release
def test_vendor_payment_domain_only(release, mapping):
    out = select_context(tx(rules=[("New vendor created", True)], tx_type="vendor_payment"),
                         release, mapping)
    assert out["supplementary_ids"] and all(i.startswith("VP-") for i in out["crid_ids"])


@needs_release
def test_invalid_settings_and_cli(release, mapping):
    with pytest.raises(SelectionError):
        select_context(tx(rules=[("Weekend posting", True)]), release, mapping, min_score=5)
    assert main([SAMPLE]) == 0
    assert main(["journal_entry", "manual_je"]) == 0          # Phase 4 CLI unchanged
