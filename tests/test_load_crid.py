"""Phase 2 tests for CRID ingestion. Run from project root:  python -m pytest tests"""
import json
import re

import pytest
from openpyxl import Workbook, load_workbook

from src.ingestion.load_crid import (DEFAULT_INPUT, FIELD_NAMES, CridIngestionError,
                                     load_crid, main, write_release)

needs_crid = pytest.mark.skipif(not DEFAULT_INPUT.exists(),
                                reason="data/raw/CRID_MASTER.xlsx not found")


@pytest.fixture(scope="module")
def release():
    return load_crid(DEFAULT_INPUT, "0.1")


@needs_crid
def test_counts_and_no_errors(release):
    c = release["counts"]
    assert (c["total_indicators"], c["journal_entry"], c["vendor_payment"]) == (35, 16, 19)
    assert c["evidence_rows"] == 35
    assert not [f for f in release["review_flags"] if f["severity"] == "error"]


@needs_crid
def test_ids_unique_and_complete(release):
    ids = [r["indicator_id"].strip() for r in release["records"]]
    assert len(ids) == len(set(ids))
    assert ids == [f"JE-{i:02d}" for i in range(1, 17)] + [f"VP-{i:02d}" for i in range(1, 20)]


@needs_crid
def test_source_values_preserved_exactly(release):
    ws = load_workbook(DEFAULT_INPUT, data_only=True)["Sheet2"]
    source = {}
    for row in ws.iter_rows(values_only=True):
        if row[0] and re.match(r"^(JE|VP)-\d+$", str(row[0]).strip()):
            source[str(row[0]).strip()] = list(row[:8])
    for rec in release["records"]:
        assert [rec[f] for f in FIELD_NAMES] == source[rec["indicator_id"].strip()]


@needs_crid
def test_evidence_flags_and_values_preserved(release):
    by_id = {r["indicator_id"]: r for r in release["records"]}
    je01 = by_id["JE-01"]["evidence_assessment"]
    assert [e["evidence_strength"] for e in je01] == [4, 3]
    assert by_id["JE-06"]["evidence_assessment"][0]["evidence_strength"] == \
        by_id["JE-08"]["evidence_assessment"][0]["evidence_strength"]
    types = {(f["type"], tuple(f["indicator_ids"])) for f in release["review_flags"]}
    assert ("MULTIPLE_EVIDENCE_ROWS", ("JE-01",)) in types
    assert ("SHARED_EVIDENCE_ROW", ("JE-06", "JE-08")) in types
    assert all(len(by_id[i]["evidence_assessment"]) >= 1 for i in by_id)  # all linked


@needs_crid
def test_empty_audit_fields_and_status(release):
    for r in release["records"]:
        for f in ("control_objective", "risk_increasing_context",
                  "risk_reducing_context", "evidence_to_examine"):
            assert r[f] == []
        assert r["status"] == "ACTIVE" and r["introduced_version"] == "0.1"


@needs_crid
def test_write_release_roundtrip(release, tmp_path):
    path = write_release(release, tmp_path)
    assert path.name == "crid_v0.1.json"
    assert json.loads(path.read_text(encoding="utf-8"))["counts"]["total_indicators"] == 35


def test_missing_file(tmp_path):
    with pytest.raises(CridIngestionError, match="not found"):
        load_crid(tmp_path / "nope.xlsx")


def test_missing_sheet(tmp_path):
    p = tmp_path / "x.xlsx"
    wb = Workbook(); wb.active.title = "Other"; wb.save(p)
    with pytest.raises(CridIngestionError, match="Sheet 'Sheet2' not found"):
        load_crid(p)


def test_unexpected_columns(tmp_path):
    p = tmp_path / "x.xlsx"
    wb = Workbook(); ws = wb.active; ws.title = "Sheet2"
    ws.append(["Indicator ID", "Name", "Risk Category", "Definition",
               "Audit Rationale", "Fraud Rationale", "Source/Citation", "Notes"])
    wb.save(p)
    with pytest.raises(CridIngestionError, match="Unexpected columns"):
        load_crid(p)


def test_cli_returns_error_code_for_missing_file(tmp_path):
    assert main(["--input", str(tmp_path / "nope.xlsx")]) == 1
