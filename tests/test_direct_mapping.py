"""Phase 3 tests. Run from project root:  python -m pytest tests"""
import pytest

from src.knowledge_selection.direct_mapping import (DEFAULT_MAPPING, DEFAULT_RELEASE,
                                                    MappingError, load_mapping,
                                                    load_release, main, select_direct)

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(),
                                reason="Run Phase 2 ingestion first (crid_v0.1.json missing)")


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(DEFAULT_MAPPING, release)


def test_only_three_approved_mappings_active(mapping):
    active = {(m["signal"], m["crid_id"]) for m in mapping if m["status"] == "ACTIVE"}
    assert active == {("after_hours_posting", "JE-01"),
                      ("period_end_posting", "JE-02"),
                      ("manual_je", "JE-12")}


def test_proposed_mappings_inactive(mapping):
    proposed = {(m["signal"], m["crid_id"]) for m in mapping if m["status"] == "PROPOSED"}
    assert proposed == {("sod_conflict", "JE-10"), ("missing_documentation", "JE-16")}


def test_three_signals_supply_expected_records(release, mapping):
    out = select_direct(["after_hours_posting", "period_end_posting", "manual_je"],
                        release, mapping)
    assert out["crid_ids"] == ["JE-01", "JE-02", "JE-12"]
    by_id = {r["indicator_id"]: r for r in release["records"]}
    assert out["records"] == [by_id[i] for i in out["crid_ids"]]  # unchanged records
    assert out["inactive_signals"] == [] and out["unknown_signals"] == []


def test_each_signal_maps_alone(release, mapping):
    for signal, crid in [("after_hours_posting", "JE-01"), ("period_end_posting", "JE-02"),
                         ("manual_je", "JE-12")]:
        assert select_direct([signal], release, mapping)["crid_ids"] == [crid]


def test_proposed_signals_not_supplied(release, mapping):
    out = select_direct(["sod_conflict", "missing_documentation"], release, mapping)
    assert out["crid_ids"] == [] and out["records"] == []
    assert out["inactive_signals"] == ["sod_conflict", "missing_documentation"]


def test_unknown_signal_and_case_insensitive(release, mapping):
    out = select_direct(["Manual_JE", "weekend_unicorn", "manual_je"], release, mapping)
    assert out["crid_ids"] == ["JE-12"] and len(out["matched"]) == 1  # de-duplicated
    assert out["unknown_signals"] == ["weekend_unicorn"]


def test_no_signals_gives_empty(release, mapping):
    assert select_direct([], release, mapping)["crid_ids"] == []


def _write(tmp_path, text):
    p = tmp_path / "m.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_bad_status_rejected(tmp_path, release):
    p = _write(tmp_path, "signal,crid_id,status,note\nx,JE-01,MAYBE,\n")
    with pytest.raises(MappingError, match="status"):
        load_mapping(p, release)


def test_unknown_crid_id_rejected(tmp_path, release):
    p = _write(tmp_path, "signal,crid_id,status,note\nx,JE-99,ACTIVE,\n")
    with pytest.raises(MappingError, match="not in the CRID release"):
        load_mapping(p, release)


def test_bad_columns_and_missing_file(tmp_path, release):
    with pytest.raises(MappingError, match="Unexpected columns"):
        load_mapping(_write(tmp_path, "a,b\n1,2\n"), release)
    with pytest.raises(MappingError, match="not found"):
        load_mapping(tmp_path / "nope.csv", release)


def test_cli_runs():
    assert main(["after_hours_posting", "manual_je"]) == 0
