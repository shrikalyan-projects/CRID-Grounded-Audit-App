"""Phase 13 tests - Streamlit app flows via streamlit.testing (AppTest). Offline; Groq is mocked.
Not covered by AppTest: st.file_uploader (its parsing is tested in test_app_logic.py).
Run from project root:  python -m pytest tests"""
import json
import time
import urllib.request
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.app import auditor_store as store
from src.evaluation import experiment_logger, technical_checks as tc
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
from src.reasoning import llm_client, pipeline
from src.reasoning.llm_client import LLMError, LLMRateLimitError

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
APP = str(Path(__file__).resolve().parents[1] / "src" / "app" / "main.py")
SAMPLE = "data/test_cases/sample_transaction.json"


def good_answer(**over):
    data = {"transaction_id": "TX001", "classification": "POTENTIALLY_CONTROL_RELEVANT",
            "relevant_crid": ["JE-01", "JE-02", "JE-12"], "supporting_evidence": ["after-hours posting"],
            "mitigating_evidence": [], "missing_evidence": ["approval record"], "control_objectives": [],
            "evidence_to_examine": ["workflow approval"], "assessment_rationale": "May warrant further review.",
            "source_trace": [{"claim": "after-hours posting may warrant review", "crid_id": "JE-01"}]}
    data.update(over)
    return json.dumps(data)


def fake_llm(raw=None, error=None, calls=None):
    def llm(package, config=None):
        if calls is not None:
            calls.append(package["prompt_version"])
        if error:
            raise error
        return {"model_requested": "m", "model_used": "mock", "fallback_used": False, "skipped_models": [],
                "raw_model_response": raw or good_answer(), "finish_reason": "stop", "usage": None,
                "response_id": None, "attempts": 1, "latency_seconds": 0.1, "raw_response": {}}
    return llm


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("real network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(llm_client, "call_llm", boom)
    monkeypatch.setattr(pipeline, "call_llm", fake_llm())
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.setattr(experiment_logger, "DEFAULT_LOG_PATH", tmp_path / "runs.jsonl")
    monkeypatch.setattr(store, "DEFAULT_PATH", tmp_path / "auditor_responses.jsonl")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return tmp_path


def start():
    return AppTest.from_file(APP, default_timeout=30).run()


def loaded(condition=1):
    at = start()
    at.button(key="m_example").click().run()
    if condition != 1:
        at.sidebar.radio(key="condition").set_value(condition).run()
    return at


def texts(at):
    out = []
    for kind in ("markdown", "caption", "warning", "error", "info", "success", "text"):
        out += [str(e.value) for e in at.get(kind)] if hasattr(at, "get") else []
    return "\n".join(out)


def subheaders(at):
    return [s.value for s in at.subheader]


def submit(at, label="Submit response"):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def fill_response(at, auditor="A-01", label="INSUFFICIENT_EVIDENCE", conf=4, comments="ok"):
    at.text_input(key="a_id").input(auditor)
    at.radio(key="a_class").set_value(label)
    at.radio(key="a_conf").set_value(conf)
    at.text_area(key="a_comments").input(comments)
    return at


# ============================ start and loading ============================
def test_initial_page_has_no_panels_and_no_errors():
    at = start()
    assert not at.exception and "Load a transaction to begin." in [i.value for i in at.info]
    assert subheaders(at) == []


def test_protocol_example_loads_with_panels_1_2_4():
    at = loaded()
    assert not at.exception
    assert subheaders(at) == ["1 · Transaction evidence", "2 · Detection and explanation evidence",
                              "4 · Auditor response"]
    assert at.session_state["tx"]["transaction_id"] == "TX001"


def test_manual_entry_valid_and_invalid():
    at = start()
    at.text_input(key="m_id").input("TX-M1")
    at.text_input(key="m_user").input("U9")
    at.number_input(key="m_amount").set_value(2500.0)
    at.text_area(key="m_rules").input("R1 | Manual journal entry | triggered")
    at.text_area(key="m_shap").input("amount | 0.3")
    at.multiselect(key="m_signals").select("manual_je")
    submit(at, "Load transaction")
    tx = at.session_state["tx"]
    assert not at.exception and tx["transaction_id"] == "TX-M1" and tx["signals"] == ["manual_je"]
    assert tx["available_control_evidence"]["approval_status"] == "UNKNOWN"

    at = start()
    submit(at, "Load transaction")                             # blank transaction ID
    assert at.session_state["tx"] is None and any("transaction_id" in e.value for e in at.error)
    at.text_input(key="m_id").input("T2")
    at.text_input(key="m_user").input("U1")
    at.text_area(key="m_rules").input("not a valid line")
    submit(at, "Load transaction")
    assert at.session_state["tx"] is None and any("Rule line 1" in e.value for e in at.error)
    at.text_area(key="m_rules").input("")
    at.text_input(key="m_appr").input("NO")
    submit(at, "Load transaction")
    assert at.session_state["tx"] is None and any("bare" in e.value for e in at.error)


def test_signal_options_follow_domain_and_active_mappings_only():
    at = start()
    assert at.multiselect(key="m_signals").options == ["after_hours_posting", "manual_je", "period_end_posting"]
    at.selectbox(key="m_type").set_value("vendor_payment").run()
    assert at.multiselect(key="m_signals").options == []


def test_vendor_payment_manual_transaction_loads():
    at = start()
    at.selectbox(key="m_type").set_value("vendor_payment").run()
    at.text_input(key="m_id").input("VP-1")
    at.text_input(key="m_user").input("U2")
    submit(at, "Load transaction")
    assert not at.exception and at.session_state["tx"]["transaction_type"] == "vendor_payment"


def test_paste_json_valid_and_invalid():
    at = start()
    at.radio(key="method").set_value("Paste JSON").run()
    at.text_area(key="m_paste").input("{oops")
    at.button(key="m_load_paste").click().run()
    assert at.session_state["tx"] is None and any("Not valid JSON" in e.value for e in at.error)
    at.text_area(key="m_paste").input(open(SAMPLE, encoding="utf-8").read())
    at.button(key="m_load_paste").click().run()
    assert at.session_state["tx"]["transaction_id"] == "TX001" and not at.error


# ============================ conditions ============================
def test_condition_1_shows_triggers_and_score_only():
    at = loaded(1)
    body = texts(at)
    assert "RBA triggers" in body and "Period-end posting" in body
    assert [m.value for m in at.metric] == ["0.996"]
    assert "Rule evidence" not in body and "SHAP drivers" not in body
    assert "3 · CRID-grounded assessment" not in subheaders(at)
    assert len(at.dataframe) == 2                                   # facts + control evidence


def test_condition_2_adds_rule_evidence_and_shap_but_no_assessment():
    at = loaded(2)
    body = texts(at)
    assert "Rule evidence" in body and "SHAP drivers" in body
    assert len(at.dataframe) == 3 and (len(at.get("arrow_bar_chart")) + len(at.get("vega_lite_chart"))) == 1
    assert "3 · CRID-grounded assessment" not in subheaders(at)
    assert not any(b.label.startswith("Generate") for b in at.button)


def test_condition_3_shows_panel_3_and_generate_button():
    at = loaded(3)
    assert subheaders(at) == ["1 · Transaction evidence", "2 · Detection and explanation evidence",
                              "3 · CRID-grounded assessment", "4 · Auditor response"]
    assert any(b.label == "Generate CRID-grounded assessment" for b in at.button)
    assert any("No API key" in w.value for w in at.warning)          # key status shown, value never shown


def test_evidence_is_identical_across_conditions():
    at = loaded(1)
    fingerprint, tx = at.session_state["tx_hash"], dict(at.session_state["tx"])
    for n in (2, 3, 1):
        at.sidebar.radio(key="condition").set_value(n).run()
        assert at.session_state["tx_hash"] == fingerprint and at.session_state["tx"] == tx


# ============================ condition 3 assessment ============================
def generate(at):
    at.button(key="gen").click().run()
    return at


def test_valid_assessment_is_displayed_with_crid_references():
    at = generate(loaded(3))
    body = texts(at)
    assert not at.exception and "Potentially control-relevant" in body
    assert "Decision support only" in body and "not a finding of fraud" in body
    assert any(e.label.startswith("JE-01 ·") for e in at.expander)           # CRID reference with name
    for heading in ("Supporting evidence", "Mitigating evidence", "Missing evidence", "Control objectives",
                    "Evidence to examine", "Assessment rationale", "Source trace"):
        assert heading in body
    assert "None identified" in body                                           # empty lists are explicit
    assert not any(b.label in ("Generate again", "Generate CRID-grounded assessment") for b in at.button)
    runs = experiment_logger.read_runs(experiment_logger.DEFAULT_LOG_PATH)
    assert len(runs) == 1 and runs[0]["validation_status"] == "VALID" and runs[0]["prompt_version"] == "0.2"


@pytest.mark.parametrize("raw", [good_answer(relevant_crid=["JE-10"]),
                                 good_answer(assessment_rationale="This entry is fraudulent."),
                                 good_answer(classification="FRAUD"), "plain text answer"])
def test_invalid_output_is_hidden_and_regeneration_offered(monkeypatch, raw):
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(raw))
    at = generate(loaded(3))
    body = texts(at)
    assert not at.exception and "failed validation and is hidden" in body
    assert "Potentially control-relevant" not in body and "fraudulent" not in body
    assert any(b.label == "Generate again" for b in at.button)


def test_llm_errors_are_shown_safely(monkeypatch):
    key = "gsk_" "XXXXXXXXXXXXXXXXXXXX"
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(error=LLMRateLimitError(f"limit {key}", 30)))
    at = generate(loaded(3))
    body = texts(at)
    assert not at.exception and "free-plan limit" in body and key not in body
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(error=LLMError(f"down {key}")))
    at.button(key="gen").click().run()
    assert not at.exception and key not in texts(at) and "could not be reached" in texts(at)


def test_missing_api_key_shows_guidance_not_a_crash(monkeypatch):
    monkeypatch.setattr(pipeline, "call_llm", llm_client.call_llm)       # real client; network is blocked
    at = generate(loaded(3))
    assert not at.exception and "GROQ_API_KEY" in texts(at)


def test_unexpected_backend_error_is_contained(monkeypatch):
    def explode(package, config=None):
        raise RuntimeError("kaboom gsk_" "XXXXXXXXXXXXXXXXXXXX")
    monkeypatch.setattr(pipeline, "call_llm", explode)
    at = generate(loaded(3))
    assert not at.exception and "gsk_" not in texts(at)


def test_assessment_is_generated_only_on_request(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(calls=calls))
    at = loaded(3)
    assert calls == []                                                         # no automatic call
    generate(at)
    assert calls == ["0.2"]


# ============================ auditor response ============================
def responses():
    return store.read_responses()


def test_condition_1_response_is_saved_separately_without_ai_data():
    at = loaded(1)
    at.session_state["timer_start"] = time.time() - 42
    fill_response(at, comments="looks routine")
    submit(at)
    assert not at.exception and any("Response saved" in s.value for s in at.success)
    (row,) = responses()
    assert row["condition"] == 1 and row["auditor_id"] == "A-01" and row["confidence"] == 4
    assert row["auditor_classification"] == "INSUFFICIENT_EVIDENCE" and row["comments"] == "looks routine"
    assert 41 <= row["review_time_seconds"] <= 60
    assert row["ai_assessment_shown"] is False and row["ai_run_id"] is None
    assert row["transaction_sha256"] == at.session_state["tx_hash"] and row["crid_version"] == "0.1"
    assert not experiment_logger.DEFAULT_LOG_PATH.exists()                    # AI log untouched


def test_response_validation_messages_and_nothing_saved():
    at = loaded(1)
    submit(at)
    assert any("Choose a classification" in e.value for e in at.error) and responses() == []
    at.radio(key="a_class").set_value("LIKELY_NON_CONTROL_RELEVANT")
    at.radio(key="a_conf").set_value(2)
    submit(at)
    assert any("auditor_id" in e.value for e in at.error) and responses() == []


def test_condition_3_requires_the_assessment_first():
    at = loaded(3)
    fill_response(at)
    submit(at)
    assert any("Generate the CRID-grounded assessment" in e.value for e in at.error) and responses() == []


def test_condition_3_response_links_to_the_ai_run_only_by_id():
    at = generate(loaded(3))
    run_id = at.session_state["assessment"]["run_id"]
    fill_response(at, label="LIKELY_NON_CONTROL_RELEVANT", conf=2)
    submit(at)
    (row,) = responses()
    assert row["ai_assessment_shown"] is True and row["ai_run_id"] == run_id
    assert row["ai_validation_status"] == "VALID" and row["auditor_classification"] == "LIKELY_NON_CONTROL_RELEVANT"
    assert not {"classification", "relevant_crid", "assessment_rationale"} & set(row)


def test_condition_3_response_after_failed_ai_records_it_was_not_shown(monkeypatch):
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(error=LLMError("down")))
    at = generate(loaded(3))
    fill_response(at)
    submit(at)
    (row,) = responses()
    assert row["ai_assessment_shown"] is False and row["ai_validation_status"] == "LLM_ERROR"


def test_same_evidence_fingerprint_across_conditions_and_new_trial_resets_form():
    at = loaded(1)
    fill_response(at)
    submit(at)
    at.sidebar.radio(key="condition").set_value(2).run()                      # new trial for the same case
    assert not any("Response saved" in s.value for s in at.success)
    fill_response(at, auditor="A-01", label="POTENTIALLY_CONTROL_RELEVANT", conf=5)
    submit(at)
    rows = responses()
    assert [r["condition"] for r in rows] == [1, 2] and rows[0]["transaction_sha256"] == rows[1]["transaction_sha256"]


def test_load_another_transaction_returns_to_the_start():
    at = loaded(1)
    fill_response(at)
    submit(at)
    at.button(key="another").click().run()
    assert at.session_state["tx"] is None and "Load a transaction to begin." in [i.value for i in at.info]
