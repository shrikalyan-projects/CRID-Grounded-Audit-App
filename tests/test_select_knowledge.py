"""Phase 4 tests. Run from project root:  python -m pytest tests"""
import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import SelectionError, main, select_crid

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(),
                                reason="Run Phase 2 ingestion first (crid_v0.1.json missing)")

THREE = ["after_hours_posting", "period_end_posting", "manual_je"]


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


def tx(tx_type="journal_entry", signals=THREE):
    return {"transaction_id": "TX001", "transaction_type": tx_type, "signals": signals}


def test_journal_entry_selects_expected_records(release, mapping):
    out = select_crid(tx(), release, mapping)
    assert out["crid_ids"] == ["JE-01", "JE-02", "JE-12"]
    assert out["transaction_id"] == "TX001" and out["domain"] == "journal_entry"
    assert out["crid_version"] == release["crid_version"]
    assert out["selection_method"] == "direct_mapping"
    by_id = {r["indicator_id"]: r for r in release["records"]}
    assert out["records"] == [by_id[i] for i in out["crid_ids"]]  # unchanged records


def test_trace_of_matches(release, mapping):
    out = select_crid(tx(signals=["manual_je"]), release, mapping)
    assert out["matched"] == [{"signal": "manual_je", "crid_id": "JE-12"}]


def test_vendor_payment_gets_no_je_records(release, mapping):
    out = select_crid(tx("vendor_payment"), release, mapping)
    assert out["crid_ids"] == [] and out["records"] == []
    assert out["excluded_other_domain"] == ["JE-01", "JE-02", "JE-12"]


def test_domain_filter_with_custom_mapping(release):
    custom = [{"signal": "x", "crid_id": "VP-01", "status": "ACTIVE", "note": ""}]
    assert select_crid(tx(signals=["x"]), release, custom)["excluded_other_domain"] == ["VP-01"]
    assert select_crid(tx("vendor_payment", ["x"]), release, custom)["crid_ids"] == ["VP-01"]


def test_proposed_and_unknown_signals_not_selected(release, mapping):
    out = select_crid(tx(signals=["sod_conflict", "missing_documentation", "foo"]),
                      release, mapping)
    assert out["crid_ids"] == []
    assert out["inactive_signals"] == ["sod_conflict", "missing_documentation"]
    assert out["unknown_signals"] == ["foo"]


def test_no_signals_gives_empty_context(release, mapping):
    assert select_crid({"transaction_type": "journal_entry"}, release, mapping)["crid_ids"] == []


def test_invalid_input_rejected(release, mapping):
    with pytest.raises(SelectionError, match="transaction_type"):
        select_crid({"transaction_type": "payroll", "signals": []}, release, mapping)
    with pytest.raises(SelectionError, match="signals"):
        select_crid({"transaction_type": "journal_entry", "signals": "manual_je"}, release, mapping)
    with pytest.raises(SelectionError, match="dictionary"):
        select_crid("TX001", release, mapping)


def test_cli():
    assert main(["journal_entry", "after_hours_posting", "manual_je"]) == 0
    assert main(["payroll"]) == 1
    assert main([]) == 1
