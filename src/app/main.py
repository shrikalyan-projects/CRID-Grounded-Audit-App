"""Phase 13 - Streamlit audit dashboard (protocol Sections 28.2 and 38).

Four panels: 1 Transaction evidence | 2 Detection and explanation evidence |
3 CRID-grounded assessment (condition 3 only) | 4 Auditor response (stored separately).
Decision support only: the auditor makes the final judgment.

Run (project root):  python -m streamlit run src\\app\\main.py
Set the Groq Free plan key first (same window):  set GROQ_API_KEY=your_key
"""

import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.app import app_logic as logic  # noqa: E402
from src.app import auditor_store as store  # noqa: E402
from src.knowledge_selection.direct_mapping import MappingError, load_mapping, load_release  # noqa: E402
from src.reasoning.llm_client import LLMError, load_llm_config  # noqa: E402
from src.reasoning.output_validator import LABELS  # noqa: E402

SAMPLE_FILE = PROJECT_ROOT / "data" / "test_cases" / "sample_transaction.json"
BADGE = {"POTENTIALLY_CONTROL_RELEVANT": ("#b45309", "Potentially control-relevant"),
         "LIKELY_NON_CONTROL_RELEVANT": ("#15803d", "Likely non-control-relevant"),
         "INSUFFICIENT_EVIDENCE": ("#475569", "Insufficient evidence")}

st.set_page_config(page_title="CRID Audit Decision Support", page_icon="🧾", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1400px}
.hdr{background:linear-gradient(90deg,#1f4e79,#2e6da4);color:#fff;padding:.9rem 1.2rem;border-radius:10px;margin-bottom:.6rem}
.hdr h2{margin:0;color:#fff;font-size:1.5rem}.hdr p{margin:.2rem 0 0;opacity:.9;font-size:.9rem}
.badge{display:inline-block;color:#fff;padding:.35rem .8rem;border-radius:999px;font-weight:600;font-size:.95rem}
.notice{background:#f3f6fa;border-left:4px solid #1f4e79;padding:.5rem .8rem;border-radius:4px;font-size:.85rem}
@media (max-width:640px){.hdr h2{font-size:1.2rem}.block-container{padding:1rem .6rem}}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hdr"><h2>CRID Audit Decision Support</h2><p>Control-relevance support for '
            'transaction alerts. Decision support only: the auditor makes the final judgment.</p></div>',
            unsafe_allow_html=True)
st.caption("Use synthetic or approved non-confidential data only (protocol Section 37).")


@st.cache_resource
def load_resources():
    release = load_release()
    return release, load_mapping(release=release), load_llm_config()


try:
    release, mapping, llm_cfg = load_resources()
except (MappingError, LLMError) as err:
    st.error(f"Setup problem: {err}")
    st.stop()

ss = st.session_state
for key, default in {"tx": None, "tx_hash": None, "assessment": None, "trial_key": None,
                     "timer_start": None, "saved": None, "load_error": None, "gen_error": None,
                     "form_error": None}.items():
    ss.setdefault(key, default)


def load_tx(tx):
    ss.update(tx=tx, tx_hash=logic.fingerprint(tx), assessment=None, saved=None, trial_key=None,
              load_error=None, gen_error=None, form_error=None)


def try_load(fn, *args):
    try:
        load_tx(fn(*args))
    except logic.InputError as err:
        ss.load_error = str(err)


# ------------------------------- sidebar -------------------------------
with st.sidebar:
    st.header("Study setup")
    condition = st.radio("Experimental condition", [1, 2, 3], key="condition",
                         format_func=lambda n: logic.CONDITIONS[n]["label"])
    st.caption("The transaction evidence is identical in every condition; only the support shown changes.")
    st.divider()
    st.caption(f"CRID release v{release['crid_version']} · {release['counts']['total_indicators']} indicators")
    st.caption(f"Prompt v{logic.PIPELINE_PROMPT_VERSION} · Groq Free plan · {llm_cfg['primary_model']}")
    st.caption("API key: " + ("configured" if logic.api_key_configured() else "NOT set (needed for condition 3)"))

# ------------------------------- input -------------------------------
with st.expander("Load a transaction", expanded=ss.tx is None):
    method = st.radio("Input method", ["Manual entry", "Upload JSON file", "Paste JSON"],
                      horizontal=True, key="method")
    if method == "Manual entry":
        tx_type = st.selectbox("Transaction type", ["journal_entry", "vendor_payment"], key="m_type")
        options = logic.active_signal_options(mapping, tx_type)
        with st.form("manual_form"):
            c1, c2, c3 = st.columns(3)
            tid = c1.text_input("Transaction ID", placeholder="e.g. TX-001", key="m_id")
            amount = c2.number_input("Amount", value=0.0, step=100.0, format="%.2f", key="m_amount")
            currency = c3.text_input("Currency (3 letters)", value="EUR", key="m_cur")
            c4, c5, c6 = st.columns(3)
            pdate = c4.date_input("Posting date", value=date.today(), key="m_date")
            ptime = c5.text_input("Posting time HH:MM (optional)", key="m_time")
            user = c6.text_input("User ID", key="m_user")
            c7, c8 = st.columns(2)
            manual = c7.selectbox("Evidence present", ["UNKNOWN", "Yes", "No"], key="m_manual")
            score = c8.number_input("ML anomaly score 0-1 (optional)", min_value=0.0, max_value=1.0,
                                    value=None, step=0.01, key="m_score")
            signals = st.multiselect(
                "RBA signals (approved mappings only)", options, key="m_signals",
                help="Only signals with an ACTIVE mapping are offered. None are approved for vendor payments."
                if options else "No approved mapping exists for this transaction type; "
                                "CRID knowledge comes from supplementary retrieval only.")
            rules = st.text_area("Rule evidence (one per line: rule_id | rule name | triggered / not triggered)",
                                 key="m_rules", height=90)
            shap = st.text_area("SHAP drivers (one per line: feature | importance)", key="m_shap", height=70)
            a1, a2, a3 = st.columns(3)
            appr = a1.text_input("Approval status", value="UNKNOWN", key="m_appr")
            docs = a2.text_input("Supporting documentation", value="UNKNOWN", key="m_docs")
            rat = a3.text_input("Business rationale", value="UNKNOWN", key="m_rat")
            st.caption("Keep UNKNOWN when evidence is unavailable; UNKNOWN is never treated as NO.")
            if st.form_submit_button("Load transaction"):
                try_load(logic.build_transaction, {
                    "transaction_id": tid, "transaction_type": tx_type, "amount": amount,
                    "currency": currency, "posting_date": pdate, "posting_time": ptime, "user_id": user,
                    "manual_entry": manual, "signals": signals, "rules_text": rules, "shap_text": shap,
                    "anomaly_score": score, "approval_status": appr, "supporting_documentation": docs,
                    "business_rationale": rat})
    elif method == "Upload JSON file":
        uploaded = st.file_uploader("Transaction JSON (Phase 5 format)", type=["json"], key="m_upload")
        if uploaded is not None and st.button("Load file", key="m_load_file"):
            try_load(logic.parse_transaction_json, uploaded.getvalue())
    else:
        pasted = st.text_area("Paste one transaction as JSON", height=160, key="m_paste")
        if st.button("Load pasted JSON", key="m_load_paste"):
            try_load(logic.parse_transaction_json, pasted)
    if st.button("Load the protocol example (TX001)", key="m_example"):
        try_load(logic.parse_transaction_json, SAMPLE_FILE.read_bytes())
    if ss.load_error:
        st.error(ss.load_error)

tx = ss.tx
if tx is None:
    st.info("Load a transaction to begin.")
    st.stop()

# ------------------------------- trial / timer -------------------------------
view = logic.CONDITIONS[condition]
trial = f"{ss.tx_hash}:{condition}"
if ss.trial_key != trial:           # new case or new condition: new trial, fresh timer and form
    ss.trial_key, ss.saved, ss.form_error = trial, None, None
    ss.timer_start = time.time() if (not view["assessment"] or ss.assessment is not None) else None
st.caption(f"{view['label']} · evidence fingerprint {ss.tx_hash[:12]}")

# ------------------------------- panels 1 and 2 -------------------------------
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("1 · Transaction evidence")
    p1 = logic.panel1_view(tx)
    st.dataframe(pd.DataFrame(p1["facts"], columns=["Field", "Value"]), hide_index=True)
    st.markdown("**Available control evidence**")
    st.dataframe(pd.DataFrame(p1["control"], columns=["Evidence", "Status"]), hide_index=True)
    st.caption("UNKNOWN means the evidence is unavailable. It does not mean 'No'.")

with right, st.container(border=True):
    st.subheader("2 · Detection and explanation evidence")
    p2 = logic.panel2_view(tx, condition)
    st.markdown("**RBA triggers**")
    if p2["triggers"]:
        for name in p2["triggers"]:
            st.markdown(f"- {name}")
    else:
        st.caption("No rule triggered." if p2["has_rules"] else "No rule evidence provided.")
    if p2["anomaly_score"] is not None:
        st.metric("ML anomaly score", f"{p2['anomaly_score']:.3f}")
        st.progress(min(max(p2["anomaly_score"], 0.0), 1.0))
    else:
        st.caption("No ML evidence provided.")
    if p2["rule_table"] is not None:
        st.markdown("**Rule evidence**")
        if p2["rule_table"]:
            st.dataframe(pd.DataFrame(p2["rule_table"]), hide_index=True)
        else:
            st.caption("No rule evidence provided.")
    if p2["shap"] is not None:
        st.markdown("**SHAP drivers**")
        if p2["shap"]:
            st.bar_chart(pd.DataFrame(p2["shap"]).set_index("feature")["importance"])
        else:
            st.caption("No SHAP evidence provided.")
    if not view["rule_evidence"]:
        st.caption("Statistical unusualness is not a control conclusion.")

# ------------------------------- panel 3 (condition 3 only) -------------------------------
if view["assessment"]:
    with st.container(border=True):
        st.subheader("3 · CRID-grounded assessment")
        record = ss.assessment
        can_generate = record is None or record["validation_status"] != "VALID"
        if can_generate:
            if not logic.api_key_configured():
                st.warning("No API key found. Set GROQ_API_KEY (Groq Free plan) before starting the app.")
            label = "Generate CRID-grounded assessment" if record is None else "Generate again"
            if st.button(label, key="gen"):
                with st.spinner("Contacting Groq and validating the answer..."):
                    result = logic.generate_assessment(tx)
                ss.gen_error = result["error"]
                if result["ok"]:
                    ss.assessment = record = result["record"]
                    ss.timer_start = time.time()
                st.rerun()
        if ss.gen_error:
            st.error(ss.gen_error)
        if record is None:
            st.info("The assessment is generated on request (one Groq call). It supports, and does not "
                    "replace, your judgment.")
        else:
            a = logic.assessment_view(record, release)
            if a["show"]:
                out = a["assessment"]
                color, text = BADGE[out["classification"]]
                st.markdown(f'<span class="badge" style="background:{color}">{text}</span>',
                            unsafe_allow_html=True)
                st.markdown('<div class="notice">Decision support only. This is not a finding of fraud or of '
                            'a control failure. The auditor makes the final judgment.</div>',
                            unsafe_allow_html=True)
                st.markdown("**Relevant CRID indicators**")
                if a["crid_refs"]:
                    for ref in a["crid_refs"]:
                        with st.expander(f"{ref['id']} · {ref['name']}"):
                            st.write(f"**Risk category:** {ref['category']}")
                            st.write(f"**Definition:** {ref['definition']}")
                            st.write(f"**Audit rationale:** {ref['audit_rationale']}")
                            st.write(f"**Source:** {ref['source']}")
                else:
                    st.caption("None identified.")
                cols = st.columns(2)
                for i, (title, key) in enumerate([
                        ("Supporting evidence", "supporting_evidence"),
                        ("Mitigating evidence", "mitigating_evidence"),
                        ("Missing evidence", "missing_evidence"),
                        ("Control objectives", "control_objectives"),
                        ("Evidence to examine", "evidence_to_examine")]):
                    with cols[i % 2]:
                        st.markdown(f"**{title}**")
                        if out[key]:
                            for item in out[key]:
                                st.markdown(f"- {item}")
                        else:
                            st.caption("None identified.")
                st.markdown("**Assessment rationale**")
                st.write(out["assessment_rationale"])
                if out["source_trace"]:
                    st.markdown("**Source trace**")
                    st.dataframe(pd.DataFrame(out["source_trace"]).rename(
                        columns={"claim": "Claim", "crid_id": "CRID ID"}), hide_index=True)
            else:
                st.warning(a["message"])
                for issue in a["issues"]:
                    st.caption(f"[{issue['error_code']}] {issue['code']}")
            with st.expander("Technical details (research team)"):
                st.json({"run_id": a["run_id"], "status": a["status"], **a["technical"]})

# ------------------------------- panel 4 -------------------------------
with st.container(border=True):
    st.subheader("4 · Auditor response")
    if ss.saved:
        st.success(f"Response saved ({ss.saved}). It is stored separately from the AI output.")
        if st.button("Load another transaction", key="another"):
            ss.update(tx=None, tx_hash=None, assessment=None, trial_key=None, saved=None)
            st.rerun()
    else:
        with st.form("auditor_form"):
            auditor_id = st.text_input("Auditor ID (pseudonym)", key="a_id", max_chars=64)
            choice = st.radio("Your classification", list(LABELS), index=None, key="a_class",
                              format_func=lambda x: BADGE[x][1])
            confidence = st.radio("Confidence (1 = low, 5 = high)", [1, 2, 3, 4, 5], index=None,
                                  horizontal=True, key="a_conf")
            comments = st.text_area("Comments (optional)", key="a_comments", max_chars=2000)
            st.caption("Review time is recorded automatically from when the evidence is shown.")
            submitted = st.form_submit_button("Submit response")
        if submitted:
            record = ss.assessment if view["assessment"] else None
            problem = None
            if view["assessment"] and record is None:
                problem = "Generate the CRID-grounded assessment before responding."
            elif choice is None or confidence is None:
                problem = "Choose a classification and a confidence level."
            elif ss.timer_start is None:
                problem = "The review timer has not started."
            if problem is None:
                try:
                    response = store.new_response(
                        auditor_id=auditor_id, transaction=tx, transaction_sha256=ss.tx_hash,
                        condition=condition, auditor_classification=choice, confidence=confidence,
                        review_time_seconds=time.time() - ss.timer_start, comments=comments,
                        ai_record=record, ai_shown=bool(record and record["validation_status"] == "VALID"),
                        crid_version=release["crid_version"])
                    store.append_response(response)
                    ss.saved, ss.form_error = response.response_id, None
                    st.rerun()
                except store.AuditorStoreError as err:
                    problem = str(err)
            ss.form_error = problem
        if ss.form_error:
            st.error(ss.form_error)
