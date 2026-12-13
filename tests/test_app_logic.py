"""Phase 13 tests - UI-independent app logic. Offline. Run: python -m pytest tests"""
import copy
import json
import urllib.request

import pytest

from src.app import app_logic as logic
from src.evaluation import experiment_logger
from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.reasoning import llm_client, pipeline
from src.reasoning.llm_client import LLMError, LLMRateLimitError

pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
SAMPLE = "data/test_cases/sample_transaction.json"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.setattr(experiment_logger, "DEFAULT_LOG_PATH", tmp_path / "runs.jsonl")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture(scope="module")
def mapping(release):
    return load_mapping(release=release)


@pytest.fixture
def tx():
    return logic.parse_transaction_json(open(SAMPLE, "rb").read())


def form(**over):
    values = {"transaction_id": "T1", "transaction_type": "journal_entry", "amount": 1500.5,
              "currency": "eur", "posting_date": "2026-12-01", "posting_time": "", "user_id": "U1",
              "manual_entry": "UNKNOWN", "signals": [], "rules_text": "", "shap_text": "",
              "anomaly_score": None, "approval_status": "UNKNOWN", "supporting_documentation": "UNKNOWN",
              "business_rationale": "UNKNOWN"}
    values.update(over)
    return values


# ------------------------------ conditions (protocol 28.2) ------------------------------
def test_conditions_match_the_protocol():
    c = logic.CONDITIONS
    assert [(c[n]["rule_evidence"], c[n]["shap"], c[n]["assessment"]) for n in (1, 2, 3)] == \
        [(False, False, False), (True, True, False), (True, True, True)]
    assert "RBA + ML outputs" in c[1]["label"] and "CRID-grounded LLM" in c[3]["label"]


def test_panel2_by_condition_and_same_underlying_evidence(tx):
    p1, p2, p3 = (logic.panel2_view(tx, n) for n in (1, 2, 3))
    assert p1["rule_table"] is None and p1["shap"] is None
    assert p1["triggers"] == p2["triggers"] == p3["triggers"] == ["Period-end posting"]
    assert p1["anomaly_score"] == p2["anomaly_score"] == 0.996
    assert p2["rule_table"] == p3["rule_table"] and p2["rule_table"][0]["Status"] == "Triggered"
    assert [s["feature"] for s in p2["shap"]] == ["amount", "posting_hour"]
    assert logic.panel1_view(tx) == logic.panel1_view(tx)          # panel 1 does not depend on condition


def test_panel1_keeps_unknown(tx):
    view = logic.panel1_view(tx)
    assert dict(view["control"]) == {"Approval status": "UNKNOWN", "Supporting documentation": "UNKNOWN",
                                     "Business rationale": "UNKNOWN"}
    assert dict(view["facts"])["Amount"] == "EUR 487,500.00" and dict(view["facts"])["Manual entry"] == "Yes"


# ------------------------------ domains and mappings ------------------------------
def test_signal_options_use_only_active_mappings(mapping):
    assert logic.active_signal_options(mapping, "journal_entry") == [
        "after_hours_posting", "manual_je", "period_end_posting"]
    assert logic.active_signal_options(mapping, "vendor_payment") == []
    all_options = logic.active_signal_options(mapping, "journal_entry")
    assert "sod_conflict" not in all_options and "missing_documentation" not in all_options


def test_vendor_payment_transaction_is_supported(release, mapping):
    vp = logic.build_transaction(form(transaction_type="vendor_payment", rules_text="R1 | New vendor created | triggered"))
    assert vp["transaction_type"] == "vendor_payment" and vp["signals"] == []
    out = logic.generate_assessment(vp, llm=lambda package, config=None: (_ for _ in ()).throw(LLMError("x")),
                                    release=release, mapping=mapping)
    assert out["ok"] and out["record"]["validation_status"] == "LLM_ERROR"
    assert all(i.startswith("VP-") for i in out["record"]["supplied_crid_ids"])


# ------------------------------ manual input ------------------------------
def test_parse_rule_lines():
    rules = logic.parse_rule_lines("R1 | Period-end posting | triggered\n\nR2 | After hours | not triggered\nR3 | X | yes")
    assert [(r["rule_id"], r["triggered"]) for r in rules] == [("R1", True), ("R2", False), ("R3", True)]
    for bad in ("R1 | only two", "R1 | name | maybe", " | name | triggered", "a|b|c|d"):
        with pytest.raises(logic.InputError, match="Rule line 1"):
            logic.parse_rule_lines(bad)
    assert logic.parse_rule_lines("") == [] and logic.parse_rule_lines(None) == []


def test_parse_shap_lines():
    assert logic.parse_shap_lines("amount | 0.31\nposting_hour: -0.2") == [
        {"feature": "amount", "importance": 0.31}, {"feature": "posting_hour", "importance": -0.2}]
    for bad in ("amount", "amount | high", " | 0.3"):
        with pytest.raises(logic.InputError, match="SHAP line 1"):
            logic.parse_shap_lines(bad)


def test_build_transaction_valid_and_normalised():
    tx = logic.build_transaction(form(manual_entry="Yes", signals=["manual_je"], posting_time="09:30",
                                      rules_text="R1 | Manual journal entry | triggered",
                                      shap_text="amount | 0.3", anomaly_score=0.4))
    assert tx["currency"] == "EUR" and tx["manual_entry"] is True and tx["signals"] == ["manual_je"]
    assert tx["posting_time"] == "09:30:00" and tx["ml_evidence"]["anomaly_score"] == 0.4
    assert logic.build_transaction(form(manual_entry="No"))["manual_entry"] is False
    assert logic.build_transaction(form())["manual_entry"] == "UNKNOWN"


@pytest.mark.parametrize("change,message", [
    ({"transaction_id": ""}, "transaction_id"), ({"currency": "EU"}, "currency"),
    ({"user_id": " "}, "user_id"), ({"posting_time": "25:99"}, "posting_time"),
    ({"anomaly_score": 1.5}, "anomaly_score"), ({"signals": ["unknown_signal_x"]}, None)])
def test_build_transaction_errors(change, message):
    if message is None:                  # unknown signals are passed through the schema and rejected later by selection
        assert logic.build_transaction(form(**change))["signals"] == ["unknown_signal_x"]
        return
    with pytest.raises(logic.InputError, match=message):
        logic.build_transaction(form(**change))


def test_unknown_is_never_turned_into_no():
    tx = logic.build_transaction(form(approval_status="", supporting_documentation=None))
    assert tx["available_control_evidence"]["approval_status"] == "UNKNOWN"
    assert tx["available_control_evidence"]["supporting_documentation"] == "UNKNOWN"
    for bad in ("NO", "no", "None", "false", "N"):
        with pytest.raises(logic.InputError, match="bare"):
            logic.build_transaction(form(approval_status=bad))
    ok = logic.build_transaction(form(approval_status="No approval record exists (synthetic)"))
    assert ok["available_control_evidence"]["approval_status"].startswith("No approval record")


# ------------------------------ JSON input ------------------------------
def test_parse_json_bytes_text_and_errors():
    raw = open(SAMPLE, "rb").read()
    assert logic.parse_transaction_json(raw)["transaction_id"] == "TX001"
    assert logic.parse_transaction_json(b"\xef\xbb\xbf" + raw)["transaction_id"] == "TX001"   # BOM
    assert logic.parse_transaction_json(raw.decode("utf-8"))["transaction_id"] == "TX001"
    for bad, message in [(b"", "No JSON"), ("  ", "No JSON"), ("{oops", "Not valid JSON"), ("[]", "one transaction"),
                         (b"\xff\xfe\x00", "UTF-8"), (b"x" * 1_000_001, "too large"),
                         ('{"transaction_id": "T"}', "Invalid transaction")]:
        with pytest.raises(logic.InputError, match=message):
            logic.parse_transaction_json(bad)
    data = json.loads(raw)
    data["rogue_field"] = 1
    with pytest.raises(logic.InputError, match="rogue_field"):
        logic.parse_transaction_json(json.dumps(data))
    data = json.loads(raw)
    data["available_control_evidence"]["approval_status"] = "NO"
    with pytest.raises(logic.InputError, match="bare"):
        logic.parse_transaction_json(json.dumps(data))


def test_fingerprint(tx):
    other = copy.deepcopy(tx)
    assert logic.fingerprint(tx) == logic.fingerprint(dict(reversed(list(other.items()))))
    other["amount"] += 1
    assert logic.fingerprint(tx) != logic.fingerprint(other) and len(logic.fingerprint(tx)) == 64


# ------------------------------ assessment handling ------------------------------
def answer(**over):
    base = {"transaction_id": "TX001", "classification": "POTENTIALLY_CONTROL_RELEVANT",
            "relevant_crid": ["JE-01", "JE-02"], "supporting_evidence": ["period-end posting"],
            "mitigating_evidence": [], "missing_evidence": ["approval record"], "control_objectives": [],
            "evidence_to_examine": ["workflow approval"], "assessment_rationale": "May warrant review.",
            "source_trace": [{"claim": "period-end posting may warrant review", "crid_id": "JE-02"}]}
    base.update(over)
    return json.dumps(base)


def fake(raw):
    def llm(package, config=None):
        return {"model_requested": "m", "model_used": "m", "fallback_used": False, "skipped_models": [],
                "raw_model_response": raw, "finish_reason": "stop", "usage": None, "response_id": None,
                "attempts": 1, "latency_seconds": 0.1, "raw_response": {}}
    return llm


def run(tx, llm, release, mapping):
    return logic.generate_assessment(tx, llm=llm, release=release, mapping=mapping)


def test_valid_assessment_view_preserves_crid_text(tx, release, mapping):
    result = run(tx, fake(answer()), release, mapping)
    assert result["ok"]
    view = logic.assessment_view(result["record"], release)
    assert view["show"] and view["assessment"]["classification"] == "POTENTIALLY_CONTROL_RELEVANT"
    by_id = {r["indicator_id"].strip(): r for r in release["records"]}
    for ref in view["crid_refs"]:
        rec = by_id[ref["id"]]
        assert ref["definition"] == rec["definition"].strip() and ref["source"] == rec["source_citation"].strip()
    assert view["technical"]["prompt_version"] == "0.2" and view["technical"]["crid_version"] == "0.1"


def test_invalid_output_is_hidden(tx, release, mapping):
    bad = run(tx, fake(answer(relevant_crid=["JE-10"])), release, mapping)["record"]
    view = logic.assessment_view(bad, release)
    assert view["status"] == "INVALID" and not view["show"] and "assessment" not in view
    assert view["issues"][0]["error_code"] == "E3" and "hidden" in view["message"]
    fraud = run(tx, fake(answer(assessment_rationale="This entry is fraudulent.")), release, mapping)["record"]
    assert not logic.assessment_view(fraud, release)["show"]
    prose = run(tx, fake("Sure, here you go"), release, mapping)["record"]
    assert logic.assessment_view(prose, release)["issues"][0]["code"] == "UNPARSEABLE_JSON"


@pytest.mark.parametrize("error,needle", [
    (LLMRateLimitError("limit", 30), "free-plan limit"), (LLMError("down"), "could not be reached")])
def test_llm_errors_get_safe_messages(tx, release, mapping, error, needle):
    def failing(package, config=None):
        raise error
    view = logic.assessment_view(run(tx, failing, release, mapping)["record"], release)
    assert view["status"] == "LLM_ERROR" and not view["show"] and needle in view["message"]


def test_missing_key_message_without_network(tx, release, mapping):
    result = logic.generate_assessment(tx, release=release, mapping=mapping)   # real client, no key
    view = logic.assessment_view(result["record"], release)
    assert "GROQ_API_KEY" in view["message"] and not view["show"]


def test_generate_assessment_never_raises_or_leaks(tx, release, mapping, tmp_path):
    secret = "gsk_" "XXXXXXXXXXXXXXXXXXXX"

    def explode(package, config=None):
        raise RuntimeError(f"boom {secret}")
    out = logic.generate_assessment(tx, llm=explode, release=release, mapping=mapping)
    assert not out["ok"] and secret not in out["error"] and "RuntimeError" in out["error"]
    assert not logic.generate_assessment({"transaction_id": "x"})["ok"]                  # invalid transaction
    out = logic.generate_assessment(tx, llm=fake(answer()), release=release, mapping=mapping, log_path=tmp_path)
    assert not out["ok"] and "Could not write" in out["error"]                           # log problem


def test_api_key_configured_reports_only_a_boolean(monkeypatch):
    assert logic.api_key_configured() is False
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" "XXXXXXXXXXXXXXXX")
    assert logic.api_key_configured() is True
