# DSR iteration log (protocol Section 34 / Appendix D)

Each row is a real design iteration. "Result" states what was observed, not what is expected.

| # | Phase | Problem observed | Objective affected | Design change | Evaluation | Result / decision |
|---|---|---|---|---|---|---|
| 1 | 2 | Evidence-strength rows do not map 1:1 to indicators (JE-01 has two rows, 4 and 3; JE-06/JE-08 share one) | 2, 6 | Source values preserved exactly; ambiguities written as review flags instead of being resolved | Reconciliation checks (REC-01..08) | 9 flags remain **unresolved**; decision: research-team review needed |
| 2 | 2 | An empty placeholder file was not replaced on the user's machine (OneDrive copy) | 8 | Delivered the module as a standalone file with a size check instruction | Local run succeeded | Closed (operational) |
| 3 | 3 | Only 3 signal→CRID mappings are approved; SoD and missing-documentation are proposals | 2 | Mappings moved to `config/crid_mapping.csv` with `ACTIVE`/`PROPOSED`; proposed rows never used | Tests assert exactly 3 active, 2 proposed | Retained |
| 4 | 6 | Direct mappings alone miss relevant CRID knowledge | 2 | Single transparent supplementary method (IDF keyword overlap; top 3; min 0.3); direct matches never cut | Offline tests; keyword hits (e.g. JE-13, JE-04 on the sample) flagged as loosely relevant | Retained; relevance of hits needs expert review |
| 5 | 9 | With prompt v0.1 a real Groq answer was plain text → validator E10 | 3, 8 | Prompt v0.2 adds JSON output instructions; v0.1 kept unchanged | Real run validated as VALID (reported by the user) | Retained; pipeline defaults to v0.2 |
| 6 | 9 | A sentence mixing a fraud claim with "no approval" escaped the whole-sentence negation check | 7 | Checks run per clause | Regression test added | Retained; heuristic limits remain (see compliance matrix) |
| 7 | 11 | Draft labels and proposed CRIDs could be mistaken for ground truth | 8 | Separate `expected_crid_direct` (recomputed from active mappings) and `candidate_crid_unconfirmed`; reviewer fields null; no flat `expected_crid` | Loader rejects the old field; tests | Retained |
| 8 | 12 | No vendor-payment cases exist, so VP behaviour was untested | 2, 3 | Synthetic in-memory VP transaction with the full probe suite | 16/16 probes | Partial: VP cases and mappings still unresolved |
| 9 | 13 | Rejected model text could appear in validation captions; stale button state after generation | 7 | Show codes only; `st.rerun()` after generation (user also fixed the Streamlit 1.65 chart test) | UI tests | Retained |
| 10 | 14 | A rate-limited case was marked "done" and would not be retried | 8 | Failed attempts are retried on resume; metrics use each case's latest attempt | Regression test | Retained |
| 11 | 14 | Performance numbers could be computed from draft labels | 8 | Ground truth only from `expert_labels.json`; no labels → `NOT_AVAILABLE`; final set locked by SHA-256 | Tests with hand-computed values | Retained |
| 12 | 15 | Fake key-shaped test strings could trip secret scanners | Security | Literals split at run time; `tools/release_safety_check.py` | Checker passes | Retained |

## Method notes
* Every iteration was checked by automated tests before moving on; the user ran each phase locally.
* Design knowledge gained: (a) keep expert-dependent claims separate from automated validation; (b) preserve source
  values and flag, rather than fix, ambiguity; (c) enforce grounding by structure (supplied CRID IDs) before wording heuristics.
* Open DSR questions: does the artifact change auditor performance (needs the Section 28.2 human study)?
  Does keyword retrieval supply enough relevant CRID knowledge (needs expert-identified relevant CRIDs)?
