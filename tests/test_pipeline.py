"""Phase 10 tests - pipeline (Groq mocked, no real API calls). Run: python -m pytest tests"""
import copy
import hashlib
import json
import urllib.request

import pytest

from src.evaluation import experiment_logger as logger
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
from src.reasoning import llm_client, pipeline
from src.reasoning.llm_client import LLMError, LLMRateLimitError, load_llm_config
from src.reasoning.pipeline import PIPELINE_PROMPT_VERSION, format_summary, main, run_assessment
from src.reasoning.prompt_builder import PromptError, load_system_prompt
from src.reasoning.schemas import TransactionError

SAMPLE = "data/test_cases/sample_transaction.json"
SUPPLIED = ["JE-01", "JE-02", "JE-04", "JE-12", "JE-13"]
pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("real network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(logger, "DEFAULT_LOG_PATH", tmp_path / "default_runs.jsonl")


@pytest.fixture
def tx():
    with open(SAMPLE, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def log(tmp_path):
    return tmp_path / "runs.jsonl"


def good():
    return {
        "transaction_id": "TX001", "classification": "POTENTIALLY_CONTROL_RELEVANT",
        "relevant_crid": ["JE-01", "JE-02", "JE-12"],
        "supporting_evidence": ["after-hours posting", "period-end posting"],
        "mitigating_evidence": [],
        "missing_evidence": ["approval record", "supporting documentation"],
        "control_objectives": [], "evidence_to_examine": ["workflow approval"],
        "assessment_rationale": "Timing and manual-entry traits may warrant review; "
                                "approval and documentation are UNKNOWN.",
        "source_trace": [{"claim": "after-hours posting may warrant review", "crid_id": "JE-01"}]}


def fake_llm(answer, calls):
    def llm(package, config=None):
        calls.append((package, config))
        return {"model_requested": "openai/gpt-oss-120b", "model_used": "openai/gpt-oss-120b",
                "fallback_used": False, "skipped_models": [],
                "raw_model_response": answer if isinstance(answer, str) else json.dumps(answer),
                "finish_reason": "stop", "usage": {"total_tokens": 99}, "response_id": "r1",
                "attempts": 1, "latency_seconds": 0.5,
                "raw_response": {"model": "openai/gpt-oss-120b", "system_fingerprint": "fp_1"}}
    return llm


def failing_llm(error, calls):
    def llm(package, config=None):
        calls.append(package)
        raise error
    return llm


# ---- valid run + record contents ----
def test_valid_run_is_logged_with_actual_settings(tx, log):
    calls = []
    record = run_assessment(tx, log_path=log, llm=fake_llm(good(), calls))
    assert record["validation_status"] == "VALID" and record["error_code_if_any"] == []
    assert record["parsed_response"]["classification"] == "POTENTIALLY_CONTROL_RELEVANT"
    assert len(calls) == 1
    prompt_text, _ = load_system_prompt(PIPELINE_PROMPT_VERSION)
    cfg = load_llm_config()
    expected = {
        "transaction_id": "TX001", "transaction_type": "journal_entry", "crid_version": "0.1",
        "prompt_version": "0.2",
        "system_prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "model_requested": cfg["primary_model"], "model_name": "openai/gpt-oss-120b",
        "model_version_if_available": "fp_1", "fallback_used": False,
        "model_randomness_setting": {"temperature": cfg["temperature"]},
        "knowledge_selection_method": "direct_mapping+supplementary_keyword",
        "supplied_crid_ids": SUPPLIED, "latency": 0.5, "token_usage": {"total_tokens": 99}}
    for key, value in expected.items():
        assert record[key] == value, key
    assert record["retrieval_settings"]["top_k"] == 3
    assert {t["crid_id"] for t in record["selection_trace"]} == set(SUPPLIED)
    assert calls[0][1] == cfg                     # the config recorded is the config used
    logged = logger.read_runs(log)
    assert len(logged) == 1 and logged[0]["run_id"] == record["run_id"]
    assert logged[0]["raw_model_response"] == json.dumps(good())


def test_config_value_is_what_gets_recorded(tx, log):
    cfg = dict(load_llm_config(), temperature=0.7)
    record = run_assessment(tx, log_path=log, llm=fake_llm(good(), []), config=cfg)
    assert record["model_randomness_setting"] == {"temperature": 0.7}


# ---- prompt version ----
def test_default_prompt_is_v02_and_v01_selectable(tx, log):
    calls = []
    run_assessment(tx, log_path=log, llm=fake_llm(good(), calls))
    run_assessment(tx, prompt_version="0.1", log_path=log, llm=fake_llm(good(), calls))
    assert [c[0]["prompt_version"] for c in calls] == ["0.2", "0.1"]
    assert [r["prompt_version"] for r in logger.read_runs(log)] == ["0.2", "0.1"]
    assert "OUTPUT FORMAT" in calls[0][0]["messages"][0]["content"]


# ---- INVALID runs are logged, one call, no repair ----
def test_unsupplied_crid_is_invalid_e3_single_call(tx, log):
    answer = dict(good(), relevant_crid=["JE-10"])
    calls = []
    record = run_assessment(tx, log_path=log, llm=fake_llm(answer, calls))
    assert record["validation_status"] == "INVALID" and record["error_code_if_any"] == ["E3"]
    assert record["parsed_response"]["relevant_crid"] == ["JE-10"]   # kept as-is, not repaired
    assert len(calls) == 1                                           # no retry
    assert logger.read_runs(log)[0]["validation_status"] == "INVALID"


def test_malformed_and_overstated_answers_are_invalid(tx, log):
    bad = run_assessment(tx, log_path=log, llm=fake_llm("Sure! Here is my analysis...", []))
    assert bad["validation_status"] == "INVALID" and bad["error_code_if_any"] == ["E10"]
    assert bad["parsed_response"] is None and bad["raw_model_response"].startswith("Sure!")
    fraud = run_assessment(tx, log_path=log, llm=fake_llm(
        dict(good(), assessment_rationale="This entry is fraudulent."), []))
    assert fraud["error_code_if_any"] == ["E8"]
    assert len(logger.read_runs(log)) == 2


# ---- LLM_ERROR runs are logged ----
def test_rate_limit_is_logged_as_llm_error(tx, log):
    err = LLMRateLimitError("limit reached, retry after about 30 seconds", 30.0)
    record = run_assessment(tx, log_path=log, llm=failing_llm(err, []))
    assert record["validation_status"] == "LLM_ERROR"
    assert record["llm_error"] == {"type": "LLMRateLimitError", "message": str(err),
                                   "retry_after_seconds": 30.0}
    assert record["raw_model_response"] is None and record["parsed_response"] is None
    assert record["model_name"] is None and record["model_requested"] == "openai/gpt-oss-120b"
    assert logger.read_runs(log)[0]["validation_status"] == "LLM_ERROR"


def test_missing_api_key_is_logged_without_network(tx, log):
    record = run_assessment(tx, log_path=log)           # real call_llm; stops at the key check
    assert record["validation_status"] == "LLM_ERROR"
    assert record["llm_error"]["type"] == "MissingApiKeyError"
    assert "GROQ_API_KEY" in record["llm_error"]["message"]


def test_api_key_never_logged_even_inside_error_messages(tx, log, monkeypatch):
    key = "gsk_" "SECRETSECRET1234567890"
    monkeypatch.setenv("GROQ_API_KEY", key)
    err = LLMError(f"request failed for key {key} on host")
    record = run_assessment(tx, log_path=log, llm=failing_llm(err, []))
    assert key not in json.dumps(record) and "[REDACTED]" in record["llm_error"]["message"]
    assert key not in log.read_text(encoding="utf-8")


# ---- inputs that are not runs ----
def test_invalid_transaction_is_rejected_and_not_logged(tx, log):
    calls = []
    with pytest.raises(TransactionError):
        run_assessment(dict(tx, amount="a lot"), log_path=log, llm=fake_llm(good(), calls))
    assert calls == [] and not log.exists()


def test_unknown_prompt_version_makes_no_call_and_no_log(tx, log):
    calls = []
    with pytest.raises(PromptError):
        run_assessment(tx, prompt_version="9.9", log_path=log, llm=fake_llm(good(), calls))
    assert calls == [] and not log.exists()


# ---- misc ----
def test_input_not_modified_and_runs_get_distinct_ids(tx, log):
    before = copy.deepcopy(tx)
    r1 = run_assessment(tx, log_path=log, llm=fake_llm(good(), []))
    r2 = run_assessment(tx, log_path=log, llm=fake_llm(good(), []))
    assert tx == before and r1["run_id"] != r2["run_id"]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_summary_lines(tx, log):
    ok = run_assessment(tx, log_path=log, llm=fake_llm(good(), []))
    text = "\n".join(format_summary(ok, log))
    assert "Status: VALID | Classification: POTENTIALLY_CONTROL_RELEVANT" in text
    assert "CRID: JE-01, JE-02, JE-12" in text and "prompt v0.2" in text and str(log) in text
    bad = run_assessment(tx, log_path=log, llm=fake_llm(dict(good(), relevant_crid=["JE-10"]), []))
    assert "Status: INVALID (E3)" in "\n".join(format_summary(bad, log))


# ---- CLI (call_llm mocked; log redirected to tmp by the autouse fixture) ----
def test_cli_exit_codes_and_logging(monkeypatch, capsys):
    default_log = logger.DEFAULT_LOG_PATH
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(good(), []))
    assert main([SAMPLE]) == 0
    assert "Status: VALID" in capsys.readouterr().out
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(dict(good(), relevant_crid=["JE-10"]), []))
    assert main([SAMPLE]) == 2
    monkeypatch.setattr(pipeline, "call_llm",
                        failing_llm(LLMRateLimitError("limit hit", 30), []))
    assert main([SAMPLE]) == 1 and "RATE LIMIT" in capsys.readouterr().err
    assert [r["validation_status"] for r in logger.read_runs(default_log)] == \
        ["VALID", "INVALID", "LLM_ERROR"]


def test_cli_input_errors_are_not_logged(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(good(), calls))
    bad = tmp_path / "bad.json"
    bad.write_text('{"transaction_id": "T1"}', encoding="utf-8")
    assert main([str(bad)]) == 1 and main(["nope.json"]) == 1
    assert main([SAMPLE, "--prompt-version", "9.9"]) == 1
    assert main([SAMPLE, "--prompt-version"]) == 1 and main([]) == 1
    assert calls == [] and not logger.DEFAULT_LOG_PATH.exists()


def test_cli_prompt_version_option(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(good(), calls))
    assert main([SAMPLE, "--prompt-version", "0.1"]) == 0
    assert calls[0][0]["prompt_version"] == "0.1"
