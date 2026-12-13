"""Phase 12 tests - evaluation runner and report. Offline: no Groq or network calls.
Run from project root:  python -m pytest tests"""
import copy
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone

import pytest

from src.evaluation import experiment_logger
from src.evaluation import run_evaluation as ev
from src.evaluation import technical_checks as tc
from src.evaluation.case_loader import DEV_FILE
from src.knowledge_selection.direct_mapping import DEFAULT_MAPPING, DEFAULT_RELEASE
from src.reasoning import llm_client, pipeline

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
METRIC_KEYS = {"accuracy", "precision", "recall", "f1", "sensitivity", "specificity"}


def _boom(*a, **k):
    raise AssertionError("network or Groq call attempted - Phase 12 must stay offline")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(pipeline, "call_llm", _boom)
    monkeypatch.setattr(llm_client, "call_llm", _boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.setattr(experiment_logger, "DEFAULT_LOG_PATH", tmp_path / "no_runs.jsonl")


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    base = tmp_path_factory.mktemp("eval")
    mp = pytest.MonkeyPatch()
    for target, name in ((urllib.request, "urlopen"), (pipeline, "call_llm"), (llm_client, "call_llm")):
        mp.setattr(target, name, _boom)
    mp.setattr(llm_client, "ENV_FILE", base / "no.env")
    try:
        report, paths = ev.run_evaluation(out_dir=base / "reports", run_log_path=base / "no_runs.jsonl",
                                          now=datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc))
    finally:
        mp.undo()
    return report, paths


def walk_items(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from walk_items(value)
    elif isinstance(node, list):
        for item in node:
            yield from walk_items(item)


def test_report_files_are_written(evaluation):
    report, paths = evaluation
    assert paths["folder"].name == "evaluation_20261209T100000Z"
    for key in ("json", "markdown", "probe_log"):
        assert paths[key].exists() and paths[key].stat().st_size > 0
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["overall_status"] == report["overall_status"]


def test_real_data_evaluation_passes(evaluation):
    report, _ = evaluation
    assert report["overall_status"] == "PASS"
    counts = report["summary_counts"]
    assert counts["FAIL"] == 0 and counts["NOT_AVAILABLE"] == 1
    assert counts["PASS"] + counts["SKIPPED"] == 22
    assert report["probe_summary"]["applicable"] == 186 and report["probe_summary"]["failed"] == 0


def test_vp_domain_controls_are_in_the_report(evaluation):
    dom = evaluation[0]["checks"]["je_vp_domain_controls"]
    assert [c["check_id"] for c in dom] == ["DOM-01", "DOM-02", "DOM-03"]
    assert all(c["status"] == "PASS" for c in dom)
    assert "je_vp_domain_controls" in evaluation[1]["markdown"].read_text(encoding="utf-8") or \
        "4b. JE/VP domain controls" in evaluation[1]["markdown"].read_text(encoding="utf-8")


def test_report_records_versions_and_model_information(evaluation):
    env = evaluation[0]["environment"]
    assert env["crid_version"] == "0.1" and env["prompt_version"] == "0.2"
    assert len(env["system_prompt_sha256"]) == 64 and env["model_calls_made"] == 0
    assert "mock" in env["probe_model"]
    assert env["configured_llm"]["primary_model"] == "openai/gpt-oss-120b"
    rows = [r for r in evaluation[0]["probe_runs"] if r["passed"] is not None]
    assert all(r["case_id"] and r["actual_status"] and r["crid_version"] == "0.1"
               and r["prompt_version"] == "0.2" and r["model_name"] for r in rows)
    assert set(evaluation[0]["input_fingerprints_sha256"]) >= {"CRID release", "mapping file",
                                                               "development cases", "system prompt"}


def test_expert_metrics_are_not_available_and_not_computed(evaluation):
    report, paths = evaluation
    gt = report["ground_truth"]
    assert (gt["cases_total"], gt["draft_not_expert_reviewed"], gt["expert_confirmed"]) == (12, 12, 0)
    assert all(v.startswith("NOT AVAILABLE") for v in gt["expert_based_metrics"].values())
    for key, value in walk_items(report):                 # metric NAMES may appear, never values
        if key.lower() in METRIC_KEYS or "accuracy" in key.lower():
            assert isinstance(value, str) and value.startswith("NOT AVAILABLE"), key
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert "NOT AVAILABLE" in markdown and "DRAFT" in markdown


def test_candidates_are_not_used_as_expected_crids(evaluation):
    report, _ = evaluation
    assert not any("candidate" in key for row in report["knowledge_selection_cases"] for key in row)
    ref03 = next(c for c in report["checks"]["crid_references"] if c["check_id"] == "REF-03")
    assert "NOT treated as expected" in ref03["description"]


def test_no_secrets_in_any_output_file(evaluation):
    _, paths = evaluation
    for key in ("json", "markdown", "probe_log"):
        text = paths[key].read_text(encoding="utf-8")
        assert tc.FAKE_KEY not in text and not re.search(r"gsk_[A-Za-z0-9_\-]{8,}", text)


def test_evaluation_is_reproducible(tmp_path):
    def normalised(offset):
        report, _ = ev.run_evaluation(out_dir=tmp_path / f"r{offset}", run_log_path=tmp_path / "none.jsonl",
                                      now=datetime(2026, 12, 9, 10, 0, offset, tzinfo=timezone.utc))
        rows = [{k: v for k, v in r.items() if k != "run_id"} for r in report["probe_runs"]]
        return (report["checks"], report["summary_counts"], report["knowledge_selection_cases"],
                report["probe_summary"], rows, report["environment"], report["input_fingerprints_sha256"])
    assert normalised(1) == normalised(2)


def test_inputs_are_not_modified(evaluation, tmp_path):
    tracked = [DEFAULT_RELEASE, DEFAULT_MAPPING, DEV_FILE, ev.CONFIG_PATH]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    before = [digest(p) for p in tracked]
    report, _ = ev.run_evaluation(out_dir=tmp_path / "again", run_log_path=tmp_path / "none.jsonl")
    assert [digest(p) for p in tracked] == before
    env01 = next(c for c in report["checks"]["reproducibility"] if c["check_id"] == "ENV-01")
    assert env01["status"] == "PASS"


def test_tampered_cases_file_makes_the_evaluation_fail(tmp_path):
    data = json.loads(DEV_FILE.read_text(encoding="utf-8"))
    data["cases"][0]["expected_crid_direct"] = ["JE-12"]
    tampered = tmp_path / "development_cases.json"
    tampered.write_text(json.dumps(data), encoding="utf-8")
    report, paths = ev.run_evaluation(out_dir=tmp_path / "out", cases_path=tampered,
                                      run_log_path=tmp_path / "none.jsonl")
    assert report["overall_status"] == "FAIL"
    sel01 = next(c for c in report["checks"]["knowledge_selection"] if c["check_id"] == "SEL-01")
    assert sel01["status"] == "FAIL" and "DEV-A01" in sel01["detail"]
    assert any("[FAIL]" in line for line in ev.format_terminal_summary(report, paths))


def test_tampered_release_makes_the_evaluation_fail(tmp_path):
    release = json.loads(DEFAULT_RELEASE.read_text(encoding="utf-8"))
    release["records"][0]["definition"] += " (edited)"
    path = tmp_path / "crid_v0.1.json"
    path.write_text(json.dumps(release), encoding="utf-8")
    report, _ = ev.run_evaluation(out_dir=tmp_path / "out", release_path=path,
                                  run_log_path=tmp_path / "none.jsonl")
    assert report["overall_status"] == "FAIL"
    if ev.DEFAULT_WORKBOOK.exists():
        crid05 = next(c for c in report["checks"]["crid_integrity"] if c["check_id"] == "CRID-05")
        assert crid05["status"] == "FAIL" and "definition" in crid05["detail"]


def test_missing_inputs_raise_clear_errors(tmp_path):
    with pytest.raises(Exception, match="not found"):
        ev.run_evaluation(out_dir=tmp_path, release_path=tmp_path / "nope.json")
    with pytest.raises(Exception, match="not found"):
        ev.run_evaluation(out_dir=tmp_path, cases_path=tmp_path / "nope.json")


def test_existing_real_run_log_is_summarised_read_only(tmp_path):
    log = tmp_path / "runs.jsonl"
    from src.evaluation.case_loader import load_cases
    from src.knowledge_selection.direct_mapping import load_mapping, load_release
    release = load_release()
    case = load_cases()[3]
    spec = next(s for s in tc.probe_specs(case, pipeline.select_context(case.transaction, release,
                load_mapping(release=release)), release) if s["probe_id"] == "P00_conforming")
    pipeline.run_assessment(case.transaction, log_path=log, llm=tc._mock_llm(spec),
                            release=release, mapping=load_mapping(release=release))
    before = log.read_bytes()
    report, _ = ev.run_evaluation(out_dir=tmp_path / "out", run_log_path=log)
    assert report["logged_runs"]["runs"] == 1 and report["logged_runs"]["revalidation_agrees"] == 1
    assert log.read_bytes() == before


def test_cli_summary_and_exit_codes(tmp_path, capsys):
    assert ev.main(["--out-dir", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "Overall: PASS" in out and "no Groq calls" in out and "NOT AVAILABLE" in out
    assert "186/186" in out and "Report:" in out
    assert ev.main(["--bogus"]) == 1 and ev.main(["--out-dir"]) == 1
