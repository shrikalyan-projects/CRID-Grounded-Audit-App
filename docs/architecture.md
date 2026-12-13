# System architecture and data flow

## Pipeline

```mermaid
flowchart LR
  W[CRID_MASTER.xlsx Sheet2] -->|load_crid.py| R[(crid_v0.1.json)]
  T[Transaction JSON / form] -->|schemas.py| V[Validated transaction]
  M[crid_mapping.csv ACTIVE rows] --> S
  R --> S[select_knowledge.py<br/>domain filter + direct mapping<br/>+ keyword retrieval]
  V --> S
  S --> C[context_builder.py]
  P[system_prompt_v0.2.txt] --> B[prompt_builder.py]
  C --> B --> L[llm_client.py<br/>Groq, 1 call]
  L --> O[output_validator.py]
  O -->|VALID| UI[Streamlit panel 3]
  O -->|INVALID / error| H[hidden: safe message + codes]
  O --> LOG[(logs/runs.jsonl)]
  UI --> A[Auditor response panel 4]
  A --> AR[(logs/auditor_responses.jsonl)]
```

The AI log and the auditor log are separate stores; a response links to an AI run only by `run_id`.

## Modules

| Area | Module | Responsibility |
|---|---|---|
| Ingestion | `src/ingestion/load_crid.py` | Reads `Sheet2`, preserves source text exactly, links evidence rows, records review flags, writes the JSON release |
| Selection | `direct_mapping.py`, `supplementary_retrieval.py`, `select_knowledge.py` | Approved signal→CRID mappings (mandatory) + IDF keyword overlap (top 3, min score 0.3); trace of why each record was chosen |
| Reasoning | `schemas.py`, `context_builder.py`, `prompt_builder.py`, `llm_client.py`, `output_validator.py`, `pipeline.py` | Transaction schema; evidence package; versioned prompt; Groq client (stdlib `urllib`); validation; end-to-end run |
| Logging | `src/evaluation/experiment_logger.py` | Append-only JSONL, key redaction |
| Technical evaluation | `technical_checks.py`, `run_evaluation.py` | 27.1–27.4 checks, 202 synthetic probes, offline |
| Research evaluation | `datasets.py`, `reasoning_metrics.py`, `formal_evaluation.py`, `crid_regression.py`, `auditor_analysis.py`, `run_research_evaluation.py` | Splits, leakage, expert labels, metrics, frozen config, Section 33 regression, condition comparison, reports |
| App | `src/app/main.py`, `app_logic.py`, `auditor_store.py`; `streamlit_app.py` | Dashboard, UI-independent logic, auditor storage, cloud entry |
| Tools | `tools/release_safety_check.py` | Pre-publication scan |

## Stores and trust boundaries

| Store | Content | Sensitivity | Git |
|---|---|---|---|
| `data/raw/CRID_MASTER.xlsx`, `data/processed/crid_v0.1.json`, `crid_release_manifest.json` | CRID knowledge, release SHA-256 | Research IP: confirm before publishing | tracked (your decision) |
| `data/test_cases/*.json` | Synthetic cases (dev) / empty validation, final | Private once populated | dev tracked; populated validation/final blocked by the safety check |
| `data/expert_labels/expert_labels.json` | Expert ground truth (empty) | Private | blocked when non-empty |
| `logs/*.jsonl` | Full inputs, raw model output, auditor responses | Private | ignored |
| `reports/` | Evaluation outputs | Private by default | ignored |
| `.env`, `.streamlit/secrets.toml` | API key | Secret | ignored |

External network use: only `https://api.groq.com/openai/v1/chat/completions` (HTTPS, Bearer key from the environment).

## Controls that enforce the protocol's rules

* UNKNOWN stays UNKNOWN: Phase 5 schema, bare NO/N/FALSE/NONE rejected, validator heuristic `UNKNOWN_EVIDENCE_ASSERTED`.
* No fraud or control-failure claims: prompt rule + validator `OVERSTATEMENT` (E8) + forbidden labels.
* Grounding: cited CRID IDs must be among the records supplied in that context (E3).
* Auditor independence: UI hides AI output in conditions 1–2; responses hold no AI content; analysis uses expert labels only.
* Formal evaluation: frozen configuration, one explicit model (`call_llm(model=...)`, so no backup), SHA-256 fingerprints, locked final set.

## Answers to the protocol's milestone questions (Section 35)

| Question | Where answered |
|---|---|
| What is the input? | `raw_input` in each run record |
| What knowledge was supplied and why? | `supplied_crid_ids`, `selection_trace` (direct mapping signal or keyword score and matched terms) |
| What did the LLM return? | `raw_model_response`, `parsed_response` |
| Can claims be traced? | `source_trace`, validator E3 check (E9 needs manual review) |
| What if evidence is missing? | `UNKNOWN` kept; `missing_evidence` field; validator heuristic |
| Reproducible? Which CRID/prompt version? | `crid_version`, `prompt_version`, `system_prompt_sha256`, model, temperature, retrieval settings in every record; release manifest |
| Objectives still met? | `python src\evaluation\run_research_evaluation.py` |
