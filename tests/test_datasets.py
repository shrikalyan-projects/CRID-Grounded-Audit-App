"""Phase 14 tests - dataset splits, leakage prevention, locking, expert labels. Offline."""
import copy
import json
from datetime import date, timedelta

import pytest

from src.evaluation import datasets as ds
from src.evaluation.technical_checks import FAIL, PASS, SKIPPED
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_release
from tests.helpers_phase14 import case, je_tx, make_dir, vp_tx

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture(scope="module")
def release():
    return load_release()


def status(checks):
    return {c["check_id"]: c["status"] for c in checks}


def refs_of(all_cases):
    return [r for cs in all_cases.values() for r in cs]


# ----------------------------- shipped files -----------------------------
def test_shipped_split_and_label_files_are_empty_and_unlabelled():
    root = ds.TEST_CASES_DIR
    for name, split in (("validation_cases.json", "validation"), ("final_test_cases.json", "final")):
        data = json.loads((root / name).read_text(encoding="utf-8"))
        assert data["split"] == split and data["cases"] == []
    labels = json.loads(ds.EXPERT_LABELS_FILE.read_text(encoding="utf-8"))
    assert labels["labels"] == [] and "real auditor or research-team expert" in labels["notice"]
    all_cases = ds.load_all_cases()
    assert {k: len(v) for k, v in all_cases.items()} == {"development": 12, "validation": 0, "final": 0}
    assert status(ds.leakage_checks(all_cases)) == {"LEAK-01": PASS, "LEAK-02": PASS, "LEAK-03": PASS, "LEAK-04": SKIPPED}


def test_missing_split_files_mean_no_cases(tmp_path):
    assert ds.load_split_cases("validation", tmp_path) == [] and ds.load_split_cases("final", tmp_path) == []


# ----------------------------- split cases -----------------------------
def test_valid_je_and_vp_split_cases_load(tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1)),
                                       case("validation", 2, vp_tx("validation", 2))])
    refs = ds.load_split_cases("validation", d)
    assert [r.case_id for r in refs] == ["VAL-001", "VAL-002"]
    assert [r.transaction["transaction_type"] for r in refs] == ["journal_entry", "vendor_payment"]


@pytest.mark.parametrize("mutate,message", [
    (lambda c: c.update(case_id="DEV-001"), "case_id"),
    (lambda c: c.update(case_id="FIN-001"), "must start with 'VAL-'"),
    (lambda c: c.update(split="final"), "FIN"),
    (lambda c: c.update(expected_classification="POTENTIALLY_CONTROL_RELEVANT"), "expected_classification"),
    (lambda c: c.update(label="x"), "label"),
    (lambda c: c.update(provenance="real_client_data"), "provenance"),
    (lambda c: c["transaction"].update(transaction_id="TX-9"), "VAL-TX-"),
    (lambda c: c["transaction"]["available_control_evidence"].update(approval_status="NO"), "bare"),
    (lambda c: c["transaction"].update(amount="x"), "amount")])
def test_invalid_split_cases_rejected(tmp_path, mutate, message):
    bad = case("validation", 1, je_tx("validation", 1))
    mutate(bad)
    d = make_dir(tmp_path, validation=[bad])
    with pytest.raises(ds.DatasetError, match=message):
        ds.load_split_cases("validation", d)


def test_wrong_split_header_or_json(tmp_path):
    d = make_dir(tmp_path)
    (d / "validation_cases.json").write_text(json.dumps({"split": "final", "cases": []}), encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="split 'validation'"):
        ds.load_split_cases("validation", d)
    (d / "validation_cases.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="not valid JSON"):
        ds.load_split_cases("validation", d)


# ----------------------------- leakage -----------------------------
def test_leakage_detects_duplicates_and_copies(tmp_path):
    a = case("validation", 1, je_tx("validation", 1))
    dup_id = case("validation", 1, je_tx("validation", 2))
    d = make_dir(tmp_path, validation=[a, dup_id])
    assert status(ds.leakage_checks(ds.load_all_cases(d), d))["LEAK-01"] == FAIL

    same_tx = case("validation", 2, je_tx("validation", 2))
    same_tx["transaction"]["transaction_id"] = a["transaction"]["transaction_id"]
    d = make_dir(tmp_path, validation=[a, same_tx])
    assert status(ds.leakage_checks(ds.load_all_cases(d), d))["LEAK-02"] == FAIL

    copy_in_final = je_tx("final", 1)                       # same evidence as VAL-001 under a different ID
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1, amount=777.0))],
                 final=[case("final", 1, dict(je_tx("validation", 1, amount=777.0),
                                                 transaction_id="FIN-TX-001", user_id="U1"))])
    res = status(ds.leakage_checks(ds.load_all_cases(d), d))
    assert res["LEAK-03"] == FAIL and copy_in_final["transaction_id"] == "FIN-TX-001"


def test_sample_transaction_id_is_reserved(tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1))])
    sample = json.loads((d / "sample_transaction.json").read_text(encoding="utf-8"))
    refs = ds.load_all_cases(d)
    refs["validation"][0].transaction["transaction_id"] = sample["transaction_id"]
    assert status(ds.leakage_checks(refs, d))["LEAK-02"] == FAIL


def test_final_lock_lifecycle(tmp_path):
    d = make_dir(tmp_path, final=[case("final", 1, je_tx("final", 1))])
    lock = tmp_path / "final.lock.json"
    all_cases = ds.load_all_cases(d)
    assert status(ds.leakage_checks(all_cases, d, lock))["LEAK-04"] == FAIL            # cases but no lock
    ds.lock_final("Test Locker", d, lock)
    assert status(ds.leakage_checks(all_cases, d, lock))["LEAK-04"] == PASS
    with pytest.raises(ds.DatasetError, match="already exists"):
        ds.lock_final("Someone Else", d, lock)                                          # never re-locks silently
    data = json.loads((d / "final_test_cases.json").read_text(encoding="utf-8"))
    data["cases"][0]["transaction"]["amount"] = 1.0
    (d / "final_test_cases.json").write_text(json.dumps(data), encoding="utf-8")        # edited after locking
    assert status(ds.leakage_checks(ds.load_all_cases(d), d, lock))["LEAK-04"] == FAIL


def test_cannot_lock_an_empty_final_set(tmp_path):
    with pytest.raises(ds.DatasetError, match="no cases"):
        ds.lock_final("x", make_dir(tmp_path), tmp_path / "l.json")


# ----------------------------- expert labels -----------------------------
def label(case_id="VAL-001", expert="E-01", cls="POTENTIALLY_CONTROL_RELEVANT", relevant=("JE-12",), **over):
    data = {"case_id": case_id, "expert_id": expert, "reviewer_role": "unit-test fixture",
            "review_date": "2026-12-01", "classification": cls, "relevant_crid": list(relevant)}
    data.update(over)
    return data


def write_labels(tmp_path, labels):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"labels": labels}), encoding="utf-8")
    return path


@pytest.fixture
def refs(tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1)),
                                       case("validation", 2, vp_tx("validation", 2))])
    return refs_of(ds.load_all_cases(d))


def test_missing_label_file_gives_no_ground_truth(refs, release, tmp_path):
    out = ds.load_expert_labels(refs, release, tmp_path / "none.json")
    assert out["labels"] == {} and out["file_found"] is False


def test_valid_labels_are_loaded_as_given(refs, release, tmp_path):
    path = write_labels(tmp_path, [label(), label("VAL-002", cls="LIKELY_NON_CONTROL_RELEVANT", relevant=[])])
    out = ds.load_expert_labels(refs, release, path)
    assert out["issues"] == [] and set(out["labels"]) == {"VAL-001", "VAL-002"}
    assert out["labels"]["VAL-001"].classification == "POTENTIALLY_CONTROL_RELEVANT"


@pytest.mark.parametrize("bad,needle", [
    (label(cls="FRAUD"), "classification"), (label("VAL-099"), "no such case"),
    (label(relevant=["JE-99"]), "not an ACTIVE"), (label(relevant=["VP-01"]), "not an ACTIVE JE-"),
    (label(review_date=(date.today() + timedelta(days=3)).isoformat()), "future"),
    (label(clearly_irrelevant_crid=["JE-12"]), "both relevant"), (label(expert=" "), "expert_id"),
    (dict(label(), extra=1), "extra")])
def test_invalid_labels_block_the_whole_file(refs, release, tmp_path, bad, needle):
    out = ds.load_expert_labels(refs, release, write_labels(tmp_path, [label("VAL-002", relevant=[]), bad]))
    assert any(needle in issue for issue in out["issues"]) and out["labels"] == {}


def test_duplicate_and_multiple_experts(refs, release, tmp_path):
    dup = ds.load_expert_labels(refs, release, write_labels(tmp_path, [label(), label()]))
    assert any("more than once" in i for i in dup["issues"])
    two = ds.load_expert_labels(refs, release, write_labels(tmp_path, [label(), label(expert="E-02"),
                                                                       label("VAL-002", relevant=[])]))
    assert two["unadjudicated"] == ["VAL-001"] and set(two["labels"]) == {"VAL-002"}


def test_label_file_errors(refs, release, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="not valid JSON"):
        ds.load_expert_labels(refs, release, bad)
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="'labels' list"):
        ds.load_expert_labels(refs, release, bad)


# ----------------------------- review template and inventory -----------------------------
def test_template_has_evidence_only_and_refuses_overwrite(tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1))])
    refs = refs_of(ds.load_all_cases(d))
    out = tmp_path / "template.json"
    assert ds.export_expert_template(refs, out) == 1                  # development cases excluded by default
    text = out.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["cases"][0]["case_id"] == "VAL-001" and data["cases"][0]["label_to_complete"]["classification"] is None
    for banned in ("expected_classification", "candidate_crid", "DRAFT", "draft", "ground_truth", "raw_model_response"):
        assert banned not in text
    with pytest.raises(ds.DatasetError, match="already exists"):
        ds.export_expert_template(refs, out)


def test_inventory_marks_development_as_draft(refs, release, tmp_path):
    d = make_dir(tmp_path, validation=[case("validation", 1, je_tx("validation", 1))])
    all_cases = ds.load_all_cases(d)
    expert = ds.load_expert_labels(refs_of(all_cases), release, tmp_path / "none.json")
    rows = {r["split"]: r for r in ds.inventory(all_cases, expert)}
    assert "DRAFT" in rows["development"]["ground_truth"] and rows["validation"]["ground_truth"].startswith("none")
    assert rows["validation"]["domains"] == {"journal_entry": 1, "vendor_payment": 0}


def test_cli(tmp_path, capsys):
    assert ds.main([]) == 1
    out = tmp_path / "t.json"
    assert ds.main(["--export-expert-template", str(out)]) == 0 and out.exists()
    assert ds.main(["--export-expert-template", str(out)]) == 1                       # refuses overwrite
    assert ds.main(["--lock-final", "--locked-by", "x"]) == 1                         # final set is empty
