"""Phase 14 tests - frozen configuration and formal runner. Offline: Groq is mocked, no network."""
import json
import re
import shutil
import urllib.request
from types import SimpleNamespace

import pytest

from src.evaluation import formal_evaluation as fe
from src.evaluation import technical_checks as tc
from src.evaluation.datasets import lock_final
from src.knowledge_selection.direct_mapping import DEFAULT_MAPPING, DEFAULT_RELEASE, load_release, load_mapping
from src.knowledge_selection.select_knowledge import select_context
from src.reasoning import llm_client
from src.reasoning.llm_client import LLMRateLimitError
from tests.helpers_phase14 import case, je_tx, make_dir, vp_tx

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
MODEL = "openai/gpt-oss-120b"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network or Groq call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(fe, "call_llm", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")


def status(checks):
    return {c["check_id"]: c["status"] for c in checks}


def new_cfg(tmp_path, frozen=True, **changes):
    path = tmp_path / "formal.json"
    shutil.copy(fe.CONFIG_PATH, path)
    if changes:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg.update(changes)
        path.write_text(json.dumps(cfg), encoding="utf-8")
    if frozen:
        fe.freeze("Unit Test Approver", path=path)
    return path, fe.load_formal_config(path)


def answers_llm(calls, classification="POTENTIALLY_CONTROL_RELEVANT", fail_after=None):
    release, mapping = load_release(), load_mapping(release=load_release())

    def llm(package, config=None):
        text = package["messages"][1]["content"]
        tx_id = re.search(r"Transaction ID: (\S+)", text).group(1)
        if fail_after is not None and len(calls) >= fail_after:
            calls.append(tx_id)
            raise LLMRateLimitError("limit", 30)
        calls.append(tx_id)
        tx = next(c for c in cases_by_id.values() if c["transaction_id"] == tx_id)
        sel = select_context(tx, release, mapping)
        data = tc.base_answer(SimpleNamespace(transaction=tx), sel)
        data["classification"] = classification
        return {"model_requested": MODEL, "model_used": MODEL, "fallback_used": False, "skipped_models": [],
                "raw_model_response": json.dumps(data), "finish_reason": "stop", "usage": None, "response_id": None,
                "attempts": 1, "latency_seconds": 0.0, "raw_response": {"model": MODEL}}
    return llm


cases_by_id = {}


@pytest.fixture
def setup(tmp_path):
    val = [case("validation", 1, je_tx("validation", 1)), case("validation", 2, vp_tx("validation", 2)),
           case("validation", 3, je_tx("validation", 3, signals=("period_end_posting",), amount=55.0))]
    fin = [case("final", 1, je_tx("final", 1, amount=999.0))]
    d = make_dir(tmp_path, validation=val, final=fin)
    cases_by_id.clear()
    cases_by_id.update({c["case_id"]: c["transaction"] for c in val + fin})
    _, cfg = new_cfg(tmp_path)
    paths = dict(directory=d, runs_path=tmp_path / "runs.jsonl", index_path=tmp_path / "index.jsonl",
                 lock_path=tmp_path / "final.lock.json")
    return cfg, paths, d


# ----------------------------- configuration -----------------------------
def test_shipped_config_is_unfrozen_and_matches_the_project():
    cfg = fe.load_formal_config()
    assert cfg["frozen"] is False and cfg["approved_by"] is None and cfg["MODEL"] == MODEL
    assert cfg["ALLOW_MODEL_FALLBACK"] is False and cfg["metric_definitions"]["binary_positive_label"] is None
    assert "TEST_AUDITOR_001" in cfg["excluded_auditor_ids"] and not any(cfg["fingerprints"].values())
    res = status(fe.verify_formal_config(cfg))
    assert res == {"FRZ-01": "NOT_AVAILABLE", "FRZ-02": "PASS", "FRZ-03": "PASS", "FRZ-04": "PASS",
                   "FRZ-05": "PASS", "FRZ-06": "PASS", "FRZ-07": "SKIPPED"}


def test_freeze_records_fingerprints_and_approver(tmp_path):
    path, cfg = new_cfg(tmp_path)
    assert cfg["frozen"] and cfg["approved_by"] == "Unit Test Approver" and cfg["approval_date"]
    assert all(len(v) == 64 for v in cfg["fingerprints"].values())
    assert fe.formal_ready(fe.verify_formal_config(cfg))


def test_freeze_refusals(tmp_path):
    path, _ = new_cfg(tmp_path, frozen=False)
    with pytest.raises(fe.FormalError, match="needs a name"):
        fe.freeze("  ", path=path)
    bad, _ = new_cfg(tmp_path, frozen=False, MODEL="some/other-model")
    with pytest.raises(fe.FormalError, match="FRZ-04"):
        fe.freeze("Approver", path=bad)
    ok, _ = new_cfg(tmp_path, frozen=False)
    fe.freeze("Approver", path=ok)
    with pytest.raises(fe.FormalError, match="Already frozen"):
        fe.freeze("Approver", path=ok)
    with pytest.raises(fe.FormalError, match="never rewritten"):
        fe.write_fingerprints(ok)


@pytest.mark.parametrize("change", [{"ALLOW_MODEL_FALLBACK": True}, {"MODEL_RANDOMNESS": {"temperature": 0.9}},
                                    {"KNOWLEDGE_SELECTION": {"top_k": 9, "min_score": 0.3}},
                                    {"CRID_VERSION": "9.9"}, {"PROMPT_VERSION": "9.9"}])
def test_mismatching_settings_fail_verification(tmp_path, change):
    _, cfg = new_cfg(tmp_path, frozen=False, **change)
    res = fe.verify_formal_config(cfg)
    assert FAIL_ in status(res).values() and not fe.formal_ready(res)


FAIL_ = "FAIL"


def test_changed_inputs_after_freezing_are_detected(tmp_path):
    mapping = tmp_path / "crid_mapping.csv"
    shutil.copy(DEFAULT_MAPPING, mapping)
    path = tmp_path / "f.json"
    shutil.copy(fe.CONFIG_PATH, path)
    fe.freeze("Approver", path=path, mapping_path=mapping)
    cfg = fe.load_formal_config(path)
    assert status(fe.verify_formal_config(cfg, mapping_path=mapping))["FRZ-07"] == "PASS"
    mapping.write_text(mapping.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert status(fe.verify_formal_config(cfg, mapping_path=mapping))["FRZ-07"] == "FAIL"
    assert fe.config_sha256(cfg) != fe.config_sha256(dict(cfg, SYSTEM_VERSION="x"))


# ----------------------------- model fallback -----------------------------
def test_explicit_model_llm_blocks_fallback(monkeypatch):
    seen = {}

    def fake_call(package, config=None, model=None):
        seen["model"] = model
        return {"fallback_used": seen.get("fb", False), "model_used": seen.get("used", model), "raw_model_response": "x"}
    monkeypatch.setattr(fe, "call_llm", fake_call)
    llm = fe.explicit_model_llm(MODEL)
    assert llm({}, config={})["raw_model_response"] == "x" and seen["model"] == MODEL      # explicit model => no backup
    seen.update(fb=True)
    with pytest.raises(llm_client.LLMError, match="requires"):
        llm({}, config={})
    seen.update(fb=False, used="openai/gpt-oss-20b")
    with pytest.raises(llm_client.LLMError, match="requires"):
        llm({}, config={})


# ----------------------------- formal runner -----------------------------
def test_runner_refuses_when_not_ready_or_wrong_split(tmp_path, setup):
    _, paths, _ = setup
    _, unfrozen = new_cfg(tmp_path, frozen=False)
    with pytest.raises(fe.FormalError, match="not ready"):
        fe.run_formal("validation", unfrozen, **paths)
    cfg = setup[0]
    with pytest.raises(fe.FormalError, match="never development"):
        fe.run_formal("development", cfg, **paths)
    (tmp_path / "e").mkdir()
    empty = make_dir(tmp_path / "e")
    with pytest.raises(fe.FormalError, match="no cases"):
        fe.run_formal("validation", cfg, **dict(paths, directory=empty))


def test_plan_mode_makes_no_call_and_writes_nothing(setup):
    cfg, paths, _ = setup
    plan = fe.run_formal("validation", cfg, **paths)
    assert plan["pending"] == ["VAL-001", "VAL-002", "VAL-003"] and plan["executed"] == []
    assert not paths["runs_path"].exists() and not paths["index_path"].exists()


def test_execute_logs_runs_and_resumes_without_repeating_calls(setup):
    cfg, paths, _ = setup
    calls = []
    plan = fe.run_formal("validation", cfg, execute=True, llm=answers_llm(calls, fail_after=2), **paths)
    assert calls == ["VAL-TX-001", "VAL-TX-002", "VAL-TX-003"] and plan["stopped_early"]
    assert [e["status"] for e in plan["executed"]] == ["VALID", "VALID", "LLM_ERROR"]
    again = []
    plan2 = fe.run_formal("validation", cfg, execute=True, llm=answers_llm(again), **paths)
    assert again == ["VAL-TX-003"] and plan2["already_run"] == 2          # resumes; earlier cases not repeated
    assert fe.run_formal("validation", cfg, execute=True, llm=answers_llm(again), **paths)["pending"] == []
    assert again == ["VAL-TX-003"]
    runs = fe.load_formal_runs(fe.config_sha256(cfg), "validation", paths["runs_path"], paths["index_path"])
    assert [r["case_id"] for r in runs] == ["VAL-001", "VAL-002", "VAL-003", "VAL-003"]
    assert runs[0]["prompt_version"] == "0.2" and runs[0]["model_name"] == MODEL
    assert fe.load_formal_runs("other-sha", None, paths["runs_path"], paths["index_path"]) == []
    assert fe.load_formal_runs(None, "final", paths["runs_path"], paths["index_path"]) == []


def test_final_set_needs_confirmation_and_lock(setup):
    cfg, paths, d = setup
    with pytest.raises(fe.FormalError, match="--confirm-final"):
        fe.run_formal("final", cfg, **paths)
    with pytest.raises(fe.FormalError, match="locked first"):
        fe.run_formal("final", cfg, confirm_final=True, **paths)
    lock_final("Test Locker", d, paths["lock_path"])
    calls = []
    plan = fe.run_formal("final", cfg, execute=True, confirm_final=True, llm=answers_llm(calls), **paths)
    assert calls == ["FIN-TX-001"] and plan["executed"][0]["status"] == "VALID"


def test_changed_configuration_needs_a_new_system_version(tmp_path, setup):
    cfg, paths, d = setup
    lock_final("Test Locker", d, paths["lock_path"])
    fe.run_formal("final", cfg, execute=True, confirm_final=True, llm=answers_llm([]), **paths)
    changed = dict(cfg, metric_definitions={"binary_positive_label": "POTENTIALLY_CONTROL_RELEVANT",
                                            "reliance_definition_approved": False})
    with pytest.raises(fe.FormalError, match="new SYSTEM_VERSION"):
        fe.run_formal("final", changed, confirm_final=True, **paths)
    renamed = dict(changed, SYSTEM_VERSION="0.2-candidate")
    assert fe.run_formal("final", renamed, confirm_final=True, **paths)["pending"] == ["FIN-001"]


def test_cli(tmp_path, capsys):
    assert fe.main(["--check"]) == 0
    assert "NOT READY" in capsys.readouterr().out
    assert fe.main(["--run", "--split", "validation"]) == 1               # shipped config is not frozen
    assert fe.main(["--freeze", "--approved-by", " "]) == 1
    assert fe.main([]) == 1
