"""Phase 14 tests - workbook reconciliation, release tracking and Section 33 regression. Offline."""
import copy
import json
import urllib.request

import pytest

from src.evaluation import crid_regression as cr
from src.evaluation.case_loader import load_cases
from src.ingestion.load_crid import DEFAULT_INPUT
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_release

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
needs_workbook = pytest.mark.skipif(not DEFAULT_INPUT.exists(), reason="CRID_MASTER.xlsx missing")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)


@pytest.fixture(scope="module")
def release():
    return load_release()


def status(checks):
    return {c["check_id"]: c["status"] for c in checks}


def bump(release, version="0.2", **record_changes):
    new = copy.deepcopy(release)
    new["crid_version"] = version
    new["records"][0].update(record_changes)
    return new


# ----------------------------- reconciliation -----------------------------
@needs_workbook
def test_reconciliation_passes_on_the_real_release(release):
    assert set(status(cr.reconcile_workbook(release, DEFAULT_INPUT)).values()) == {"PASS"}


def test_missing_workbook_is_skipped(release, tmp_path):
    assert status(cr.reconcile_workbook(release, tmp_path / "x.xlsx")) == {"REC-00": "SKIPPED"}
    assert status(cr.reconcile_workbook(release, None)) == {"REC-00": "SKIPPED"}


@needs_workbook
@pytest.mark.parametrize("mutate,check", [
    (lambda r: r["records"][0].update(definition=r["records"][0]["definition"] + " "), "REC-02"),
    (lambda r: r["records"][0].update(indicator_name="Renamed"), "REC-02"),
    (lambda r: r["records"][0]["evidence_assessment"][0].update(evidence_strength=1), "REC-03"),
    (lambda r: r.update(evidence_strength_scale={}), "REC-04"),
    (lambda r: r["review_flags"].pop(), "REC-05"),
    (lambda r: r["counts"].update(evidence_rows=1), "REC-06"),
    (lambda r: r["source"].update(sha256="0" * 64), "REC-07"),
    (lambda r: r["records"][0].update(control_objective=["invented"]), "REC-08"),
    (lambda r: r["records"].pop(), "REC-01")])
def test_every_kind_of_drift_is_detected(release, mutate, check):
    broken = copy.deepcopy(release)
    mutate(broken)
    assert status(cr.reconcile_workbook(broken, DEFAULT_INPUT))[check] == "FAIL"


def test_unresolved_flags_are_reported_not_resolved(release):
    flags = cr.unresolved_review_flags(release)
    assert flags["status"] == "UNRESOLVED" and flags["count"] == len(flags["flags"]) == 9
    assert flags["by_type"] == {"MANUAL_EVIDENCE_LINK": 7, "SHARED_EVIDENCE_ROW": 1, "MULTIPLE_EVIDENCE_ROWS": 1}
    assert "research-team decision" in flags["note"]
    assert cr.unresolved_review_flags({"review_flags": []})["status"] == "NONE"


# ----------------------------- diff and manifest -----------------------------
def test_diff_releases(release):
    new = bump(release, definition="changed")
    new["records"][1]["status"] = "DEPRECATED"
    removed_id = new["records"].pop()["indicator_id"].strip()
    d = cr.diff_releases(release, new)
    assert d["added"] == [] and [m["indicator_id"] for m in d["modified"]] == [release["records"][0]["indicator_id"].strip(),
                                                                              release["records"][1]["indicator_id"].strip()]
    assert d["modified"][0]["fields"] == ["definition"] and set(d["deprecated"]) == {
        release["records"][1]["indicator_id"].strip(), removed_id}
    added = copy.deepcopy(release)
    added["records"].append(dict(added["records"][0], indicator_id="JE-17"))
    assert cr.diff_releases(release, added)["added"] == ["JE-17"]
    assert cr.diff_releases(release, release) == dict(cr.diff_releases(release, release), added=[], modified=[],
                                                      deprecated=[], unchanged=35)


def write_release(path, release):
    path.write_text(json.dumps(release), encoding="utf-8")
    return path


def test_manifest_lifecycle(release, tmp_path):
    manifest = tmp_path / "manifest.json"
    v1 = write_release(tmp_path / "crid_v0.1.json", release)
    data, state = cr.update_manifest(v1, "Initial release", manifest_path=manifest)
    entry = data["releases"][0]
    assert state == "recorded" and entry["version"] == "0.1" and len(entry["records_added"]) == 35
    assert entry["records_modified"] == [] and entry["reason"] == "Initial release" and len(entry["sha256"]) == 64
    assert cr.update_manifest(v1, "again", manifest_path=manifest)[1] == "already recorded"
    assert cr.manifest_check(v1, manifest)["status"] == "PASS"
    v2_release = bump(release, "0.2", definition="updated text")
    v2 = write_release(tmp_path / "crid_v0.2.json", v2_release)
    with pytest.raises(cr.RegressionError, match="--previous"):
        cr.update_manifest(v2, "change", manifest_path=manifest)
    data, _ = cr.update_manifest(v2, "Corrected a definition", previous_release_path=v1, manifest_path=manifest)
    assert [r["version"] for r in data["releases"]] == ["0.1", "0.2"]
    assert data["releases"][1]["records_modified"] == [release["records"][0]["indicator_id"].strip()]
    assert cr.manifest_check(v1, manifest)["status"] == "PASS"


def test_manifest_protections(release, tmp_path):
    manifest = tmp_path / "m.json"
    v1 = write_release(tmp_path / "r.json", release)
    with pytest.raises(cr.RegressionError, match="--reason"):
        cr.update_manifest(v1, " ", manifest_path=manifest)
    cr.update_manifest(v1, "Initial", manifest_path=manifest)
    write_release(v1, bump(release, "0.1", definition="edited after release"))            # same version, new content
    with pytest.raises(cr.RegressionError, match="immutable"):
        cr.update_manifest(v1, "x", manifest_path=manifest)
    assert cr.manifest_check(v1, manifest)["status"] == "FAIL"
    lower = write_release(tmp_path / "low.json", bump(release, "0.0"))
    with pytest.raises(cr.RegressionError, match="higher"):
        cr.update_manifest(lower, "x", previous_release_path=v1, manifest_path=manifest)
    assert cr.manifest_check(v1, tmp_path / "none.json")["status"] == "NOT_AVAILABLE"
    with pytest.raises(cr.RegressionError):
        cr._vkey("abc")


# ----------------------------- Section 33 regression -----------------------------
def test_self_check_regression(release, tmp_path):
    checks, diff, changes = cr.regression_checks(release, release, load_cases(), tmp_path / "p.jsonl")
    res = status(checks)
    assert res.pop("REG-01") == "SKIPPED" and set(res.values()) == {"PASS"}
    assert diff["modified"] == [] and changes == []


def test_a_correct_new_version_passes(release, tmp_path):
    new = bump(release, "0.2", definition="updated text")
    checks, diff, _ = cr.regression_checks(release, new, load_cases(), tmp_path / "p.jsonl")
    assert set(status(checks).values()) == {"PASS"} and len(diff["modified"]) == 1
    assert "1 modified" in next(c for c in checks if c["check_id"] == "REG-07")["detail"]


def test_version_rules(release, tmp_path):
    same_version = bump(release, "0.1", definition="changed without a new version")
    assert status(cr.regression_checks(release, same_version, load_cases(), tmp_path / "a.jsonl")[0])["REG-01"] == "FAIL"
    lower = bump(release, "0.0")
    assert status(cr.regression_checks(release, lower, load_cases(), tmp_path / "b.jsonl")[0])["REG-01"] == "FAIL"


def test_removed_mapped_indicator_breaks_the_regression(release, tmp_path):
    new = copy.deepcopy(release)
    new["crid_version"] = "0.2"
    new["records"] = [r for r in new["records"] if r["indicator_id"].strip() != "JE-12"]
    new["counts"]["total_indicators"] -= 1
    new["counts"]["journal_entry"] -= 1
    checks, diff, _ = cr.regression_checks(release, new, load_cases(), tmp_path / "p.jsonl")
    res = status(checks)
    assert res["REG-03"] == "FAIL" and res["REG-04"] == res["REG-05"] == res["REG-06"] == "SKIPPED"
    assert diff["deprecated"] == ["JE-12"] and res["REG-07"] == "PASS"


def test_deprecating_a_mapped_indicator_is_caught(release, tmp_path):
    new = copy.deepcopy(release)
    new["crid_version"] = "0.2"
    next(r for r in new["records"] if r["indicator_id"].strip() == "JE-01")["status"] = "DEPRECATED"
    checks, _, _ = cr.regression_checks(release, new, load_cases(), tmp_path / "p.jsonl")
    assert "FAIL" in {c["status"] for c in checks if c["check_id"] in ("REG-02", "REG-03", "REG-04", "REG-05")}


@needs_workbook
def test_regression_with_workbook_flags_unreconciled_new_release(release, tmp_path):
    new = bump(release, "0.2", definition="not in the workbook")
    checks, _, _ = cr.regression_checks(release, new, load_cases(), tmp_path / "p.jsonl", workbook_path=DEFAULT_INPUT)
    assert status(checks)["REG-02"] == "FAIL"


def test_vp_probe_rows_all_pass(release, tmp_path):
    from src.knowledge_selection.direct_mapping import load_mapping
    from src.evaluation import technical_checks as tc
    rows = cr.vp_probe_rows(release, load_mapping(release=release), tmp_path / "p.jsonl")
    assert tc.probe_summary(rows)["failed"] == 0 and tc.probe_summary(rows)["applicable"] == 16
    assert {r["case_type"] for r in rows} == {"VP"}


def test_cli(release, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cr, "MANIFEST_PATH", tmp_path / "manifest.json")
    assert cr.main(["--update-manifest", "--reason", "Initial release"]) == 0
    assert (tmp_path / "manifest.json").exists() and cr.main(["--update-manifest"]) == 1       # reason required
    old = write_release(tmp_path / "old.json", release)
    assert cr.main(["--regress", "--old", str(old), "--new", str(old)]) == 0
    assert "unchanged" in capsys.readouterr().out
    bad = write_release(tmp_path / "new.json", bump(release, "0.2", definition="x"))
    assert cr.main(["--regress", "--old", str(old), "--new", str(bad)]) in (0, 2)
    assert cr.main([]) == 1
