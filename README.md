# CRID-Grounded LLM Audit Decision-Support

A research artifact (Design Science Research) that turns machine-generated transaction alerts into
**control-relevance decision support**. It connects transaction evidence to the *Control Risk Indicator
Database* (CRID), asks a grounded LLM for a structured assessment, validates that assessment, and leaves the
**auditor as the final decision-maker**. It never concludes fraud or a confirmed control failure.

> Statistical unusualness ≠ control relevance ≠ final audit judgment.

**Status (honest summary).** The software is implemented and its automated tests pass on the author's machine
(448 tests reported after Phase 14; Phase 15 additions are verified only once you run the commands below).
No expert-confirmed ground truth, validation/final cases or formal Groq evaluation exist yet, so **every
expert-based performance metric is `NOT_AVAILABLE`**. See [the compliance matrix](docs/protocol_compliance_matrix.md).

## How it works

```
Transaction + RBA rules + ML/SHAP ─► CRID selection ─► Context builder ─► Groq LLM ─► Validator ─► Auditor
                                     (direct mappings    (controlled       (one fixed   (schema, CRID IDs,
                                      + keyword retrieval) evidence package)  model)      UNKNOWN, no fraud claims)
```

* **CRID stays external** to the model (35 indicators: JE-01..16, VP-01..19, from `data/raw/CRID_MASTER.xlsx`).
* **Direct mappings** (approved only: after-hours → JE-01, period-end → JE-02, manual → JE-12) are mandatory;
  supplementary keyword retrieval adds context but never removes a direct match. Proposed mappings stay inactive.
* **UNKNOWN is unavailable evidence, never "NO".** Output with unsupplied CRID IDs, fraud/control-failure claims,
  or bad format is rejected and hidden from the auditor.
* Details: [architecture](docs/architecture.md), [data dictionary](docs/data_dictionary.md).

## Install (Windows, Python 3.11+)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest tests
```
Runtime only: `pip install -r requirements.txt`. For an exact snapshot of your environment:
`pip freeze > requirements-lock.txt`.

## Configure

| What | Where | Notes |
|---|---|---|
| Groq **Free plan** key | `.env` (`GROQ_API_KEY=...`) or environment variable | Never commit it. `.env` is git-ignored; template: `.env.example`. Do not enable billing. |
| Models, temperature | `config/system_config.json` | Primary `openai/gpt-oss-120b`; backup `openai/gpt-oss-20b` (normal pipeline only). |
| Signal → CRID mappings | `config/crid_mapping.csv` | 3 `ACTIVE`, 2 `PROPOSED` (inactive until the research team approves). |
| Prompt | `prompts/system_prompt_v0.1.txt`, `v0.2.txt` | The pipeline and app use v0.2 (JSON output instructions). |
| Formal evaluation | `config/formal_evaluation.json` | Shipped **unfrozen**; freezing needs a named approver (see below). |

## Use

| Task | Command |
|---|---|
| Rebuild the CRID release from the workbook | `python src\ingestion\load_crid.py` |
| Run one transaction (1 Groq call) | `python src\reasoning\pipeline.py data\test_cases\sample_transaction.json` |
| Start the web app | `python -m streamlit run src\app\main.py` |
| Check development cases (offline) | `python src\evaluation\case_loader.py` |
| Technical evaluation (offline) | `python src\evaluation\run_evaluation.py` |
| Research evaluation report (offline) | `python src\evaluation\run_research_evaluation.py` |
| Formal configuration status | `python src\evaluation\formal_evaluation.py --check` |
| Record the CRID release version | `python src\evaluation\crid_regression.py --update-manifest --reason "Initial release"` |
| Pre-publication safety check | `python tools\release_safety_check.py` |

The web app has four panels (transaction evidence; detection and explanation evidence; CRID-grounded
assessment; auditor response) and three experimental conditions; auditor responses are stored separately from
AI output in `logs\auditor_responses.jsonl`.

## Research workflow (what a researcher still has to do)

1. Author validation/final cases (synthetic or approved non-confidential) — `data/test_cases/`.
2. Have a **real expert** label them (`python src\evaluation\datasets.py --export-expert-template review.json`,
   then fill `data/expert_labels/expert_labels.json`). Nothing in this repository creates expert labels.
3. Lock the final set (`datasets.py --lock-final --locked-by "<name>"`), approve the metric definitions in
   `config/formal_evaluation.json`, then freeze: `formal_evaluation.py --freeze --approved-by "<name>"`.
4. Plan, then run formal evaluation (one Groq call per case, fixed model, no fallback):
   `formal_evaluation.py --run --split validation` (plan only) → add `--execute`.
5. Regenerate the research evaluation report.

## Layout

```
config/  data/{raw,processed,test_cases,expert_labels}/  prompts/  logs/  reports/ (git-ignored outputs)
src/{ingestion,knowledge_selection,reasoning,evaluation,app}/  tools/  tests/  docs/
streamlit_app.py   (cloud entry point)   .streamlit/   requirements*.txt
```

## Security and data

Use **synthetic or approved non-confidential data only** (protocol Section 37). Logs hold full inputs and raw model
responses; they are git-ignored. Read the [security review](docs/security_review.md) and run
`python tools\release_safety_check.py` before pushing anywhere. Free cloud hosting is **demo-only**:
[deployment guide](docs/deployment_streamlit_cloud.md).

## Documentation

[Architecture](docs/architecture.md) · [Data dictionary](docs/data_dictionary.md) ·
[DSR iteration log](docs/dsr_iteration_log.md) · [Changelog](docs/changelog.md) ·
[Protocol compliance matrix](docs/protocol_compliance_matrix.md) · [Security review](docs/security_review.md) ·
[Streamlit Cloud deployment](docs/deployment_streamlit_cloud.md) · [Acceptance checklist](docs/acceptance_checklist.md) ·
[Decision log](docs/decisions.md)

## Limitations

Keyword/clause heuristics in the validator can miss paraphrased claims; retrieval is keyword-based; the CRID
contains 9 unresolved review flags; vendor-payment support is covered by synthetic controls only; no licence has
been chosen yet (deferred pending research-team approval; keep the repository private until decided).
