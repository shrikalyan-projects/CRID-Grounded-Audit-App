# Protocol compliance matrix (CRID_LLM_DSR Protocol V2.0)

Status legend:
* **VERIFIED** – implemented and covered by automated tests that pass in the author's local environment
  (448 passing reported after Phase 14). Phase 15 additions count as verified only after you run the acceptance checklist.
* **MOCK-TESTED** – implemented; exercised only with mocks or synthetic data (no real Groq/expert data).
* **EXPERT-DEPENDENT** – needs real expert or auditor data; results are `NOT_AVAILABLE` today.
* **UNRESOLVED** – an open decision or missing work.
* **DEVIATION** – implemented differently from the protocol text; documented.
* **INFO / N/A** – descriptive or explicitly out of scope.

"Verified" never means the research question is answered: no research finding exists yet.

| § | Protocol item | Status | Evidence / note |
|---|---|---|---|
| 1 | Purpose; priorities (CRID representation, traceability, grounding, reproducibility, validation) | VERIFIED | Phases 2–12 |
| 2 | Detect / Explain / Contextualize / Judge separation | VERIFIED | Pipeline + UI; auditor decides |
| 3 | DSR positioning | INFO | `docs/dsr_iteration_log.md` |
| 4.1 | Anomaly ≠ control relevance | MOCK-TESTED | Prompt rule, dev case types A–D; real-model behaviour not evaluated |
| 4.2 | Connect signals to CRID | VERIFIED | `test_direct_mapping`, `test_supplementary_retrieval`, `test_select_knowledge` |
| 4.3 | Grounded assessment | VERIFIED (validator) / EXPERT-DEPENDENT (quality) | Validator tests; no expert quality metric yet |
| 4.4–4.5 | Supporting/mitigating/missing evidence; UNKNOWN | VERIFIED | Schema, validator heuristics, probes |
| 4.6 | Traceability | VERIFIED (CRID IDs, logs) / UNRESOLVED (claim support, E9) | `source_trace` checked for supply only |
| 4.7 | Auditor authority | VERIFIED | UI notices; responses stored separately |
| 4.8 | Reproducible evaluation | MOCK-TESTED | Versions/hashes logged; formal config **not frozen** |
| 5 | Target artifact (outputs listed) | VERIFIED | `AssessmentOutput` |
| 6 | Scope in/out | VERIFIED | No fine-tuning, agents, ERP, vector DB |
| 7 | Collaborative working | INFO | Single integrated repository |
| 8 | CRID knowledge base | VERIFIED | 35 indicators (JE 16, VP 19) |
| 9 | CRID external to the LLM | VERIFIED | Context builder supplies selected records only |
| 10 | Technology stack | VERIFIED | Python, pandas, openpyxl, Pydantic, Streamlit; Groq as the LLM API |
| 11 | Repository structure | DEVIATION | Config is JSON not YAML; no `output_schema.json`/`allowed_labels.json` (in code); no separate `validate_crid.py`/`build_crid_release.py` (in `load_crid.py` and technical checks) |
| 12 | CRID versioning | VERIFIED (mechanism) | Release JSON + manifest; only v0.1 exists; DRAFT/DEPRECATED states not exercised on real data |
| 13 | Understand the research logic | INFO | `docs/architecture.md` |
| 14.1 | Data dictionary | VERIFIED | `docs/data_dictionary.md` (checked by tests) |
| 14.2 | Additional machine fields | UNRESOLVED | `control_objective`, `risk_*_context`, `evidence_to_examine` empty (approved content needed); `machine_trigger`, `retrieval_keywords` not implemented (mapping CSV used) |
| 15 | CRID quality review | MOCK-TESTED / UNRESOLVED | Technical checks automated; substantive consistency review and 9 review flags need the research team |
| 16 | Conversion and reconciliation | VERIFIED | `REC-01..08`, `CRID-05/06` |
| 17 | Structured transaction input | VERIFIED | Phase 5 schema |
| 18 | Knowledge selection | VERIFIED | Domain filter, direct mappings, one retrieval method |
| 19 | Selection validation / recall | EXPERT-DEPENDENT | Metric implemented; `NOT_AVAILABLE` without expert-identified CRIDs |
| 20 | Context builder | VERIFIED | `test_context_builder` |
| 21 | Prompt (version controlled) | VERIFIED | v0.1, v0.2 |
| 22–23 | Required output and schema | VERIFIED | `AssessmentOutput` in `output_validator.py`; 3 approved labels, forbidden labels rejected; `test_output_validator` |
| 24 | Output validation | VERIFIED | Heuristics for wording; see limits below |
| 25 | Development cases A–D | VERIFIED (JE) / UNRESOLVED (VP) | 12 synthetic JE cases; VP cases not authored |
| 26 | Expert ground truth | EXPERT-DEPENDENT | Mechanism and empty file only; no labels |
| 27.1–27.4 | Technical validation | VERIFIED | `run_evaluation.py`, 202 probes (offline) |
| 28.1 | Efficacy metrics (accuracy, sensitivity, specificity, FP dismissal, missing evidence, unsupported claims) | EXPERT-DEPENDENT | Implemented and hand-checked; unsupported-claim rate also needs formal runs; expert missing-evidence metric lacks a protocol matching rule |
| 28.2 | Conditions and auditor outcomes | MOCK-TESTED / EXPERT-DEPENDENT | App and analysis framework exist; no human study run; reliance definition not approved |
| 29 | Not-required items | VERIFIED | No BM25/vector DB comparison, etc. |
| 30 | Error classification E1–E10 | VERIFIED (E3, E4, E8, E10) / EXPERT-DEPENDENT (E1, E2, E7) / UNRESOLVED (E5, E6, E9: manual coding) | Validator codes in `output_validator.py`; per-code coverage in the research evaluation report |
| 31 | Experiment logging | VERIFIED | Run record fields (`docs/data_dictionary.md`) |
| 32 | Prompt/config versioning | VERIFIED | `docs/decisions.md`, prompt files, hashes |
| 33 | CRID update testing | MOCK-TESTED | Exercised on synthetic v0.2 only |
| 34 | DSR iteration log | VERIFIED | `docs/dsr_iteration_log.md` |
| 35 | Milestone questions | VERIFIED | Answered in `docs/architecture.md` |
| 36 | Items requiring review | UNRESOLVED (process) | Tracked in the decision log; research team must act |
| 37 | Security and data handling | VERIFIED (controls) / UNRESOLVED (governance) | `docs/security_review.md`; real-data governance review not done |
| 38 | Interface and panels | VERIFIED | `test_app_ui`; live Streamlit run reported by the user |
| 39 | Formal evaluation configuration | MOCK-TESTED / UNRESOLVED | Mechanism and runner tested with mocks; configuration is **NOT frozen** (needs a named approver); no formal Groq run |
| 40 | Expected project outputs (13 items) | VERIFIED | Repository, ingestion/versioning, release, selection, context builder, LLM integration, validator, cases, validation results, logging, interface, architecture docs, DSR log |
| A–D | Change-request, case, error-log, DSR templates | INFO | DSR log follows Appendix D; no CRID change request has been needed yet |

## Known limits of the automated checks
Wording checks for fraud claims and UNKNOWN handling are keyword/clause heuristics and can miss paraphrases;
claim-to-CRID support is not verified; keyword retrieval relevance is unvalidated against experts.

## What must happen before any research claim
Real expert labels · authored validation and final cases · locked final set · approved metric definitions ·
frozen configuration with a named approver · formal Groq runs · (for RQ2) a human study with real auditors.
