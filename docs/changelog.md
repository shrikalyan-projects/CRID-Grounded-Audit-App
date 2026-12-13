# Changelog

## Version identifiers (current)
| Item | Value |
|---|---|
| CRID release | 0.1 (35 ACTIVE records; manifest created with `crid_regression.py --update-manifest`) |
| Prompts | `system_prompt_v0.1.txt` (protocol template), `system_prompt_v0.2.txt` (adds JSON output instructions; used by pipeline and app) |
| `config/system_config.json` | `prompt_version` "0.1" (unchanged; pipeline default is a constant 0.2) |
| Formal configuration | schema 1.0, SYSTEM_VERSION `0.1-unfrozen`, **not frozen** |

## By phase
* **1** Project structure, `.env.example`, configuration, decision log.
* **2** CRID ingestion: `Sheet2` → `crid_v0.1.json` (35 indicators), exact source values, review flags.
* **3** Direct mappings in `config/crid_mapping.csv` (3 active, 2 proposed).
* **4** Knowledge selection with domain filter.
* **5** Transaction schema (UNKNOWN handling).
* **6** Supplementary keyword retrieval.
* **7** Context builder, prompt builder, prompt v0.1.
* **8** Groq client (free plan, configurable models, rate-limit handling).
* **9** Output schema and validator; prompt v0.2.
* **10** End-to-end pipeline and run logging.
* **11** 12 synthetic development cases (draft labels), case loader, offline export helper.
* **12** Offline technical evaluation (CRID integrity, selection, grounding, structured output, 202 probes).
* **13** Streamlit dashboard (4 panels, 3 conditions, separate auditor responses).
* **14** Dataset splits and leakage checks, expert-label integration, protocol metrics, frozen configuration and
  formal runner, CRID reconciliation/manifest/regression, auditor analysis, research evaluation report.
* **15** Documentation set, compliance matrix, security review, release safety checker, dependency files,
  cloud entry point (`streamlit_app.py`), `.gitignore` hardening. Changed existing files: `README.md`,
  `.gitignore`, `requirements.txt` (pytest moved to `requirements-dev.txt`), and two earlier test files
  (fake key literals split; assertions unchanged).

## Test counts reported
Phase 13: 351 passing (local). Phase 14: 448 passing (local). Phase 15: see the acceptance checklist.
