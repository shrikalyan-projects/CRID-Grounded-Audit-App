# CRID-Grounded LLM Audit Decision-Support Application

Decision-support only. The auditor makes the final judgment. UNKNOWN evidence is unavailable evidence, never "NO".
Protocol: `docs/CRID_LLM_DSR_protocol.pdf`. CRID source: `data/raw/CRID_MASTER.xlsx` (sheet `Sheet2`).

Setup: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

LLM: Groq Free plan only (model IDs in `config/system_config.json`; key in `.env` as `GROQ_API_KEY`, see `.env.example`). No paid services.

Layout: `data/` (raw CRID, processed releases, test cases) · `src/` (ingestion, knowledge_selection, reasoning, evaluation, app) · `config/` · `prompts/` · `tests/` · `logs/` · `docs/` (protocol, decisions).
