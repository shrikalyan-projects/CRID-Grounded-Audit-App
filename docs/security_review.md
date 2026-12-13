# Security review

Scope: this repository as shipped (local Windows use and optional free Streamlit Community Cloud demo).
Reviewer note: this is a self-review of the code and configuration, not an external audit or penetration test.

## Assets and trust boundaries
| Asset | Where | Risk if exposed |
|---|---|---|
| Groq API key (Free plan) | `.env`, environment variable, Streamlit Secrets | Quota abuse, account misuse |
| Run logs (full inputs, raw model output) | `logs/*.jsonl` | Leak of case data |
| Auditor responses (pseudonymous) | `logs/auditor_responses.jsonl` | Re-identification of participants |
| Expert labels, validation/final cases | `data/expert_labels/`, `data/test_cases/` | Contaminates evaluation if published |
| CRID content | `data/raw/`, `data/processed/` | Unpublished research IP |

The only outbound connection is `https://api.groq.com/openai/v1/chat/completions` (HTTPS, key in the `Authorization`
header, 60 s timeout). No telemetry: Streamlit usage statistics are disabled in `.streamlit/config.toml`.

## Controls
| Area | Control | Evidence |
|---|---|---|
| API key | Read from the environment (or a git-ignored `.env`); never hardcoded; UI shows only "configured / not set" | `llm_client.get_api_key`, `app_logic.api_key_configured`, `test_llm_client`, `test_app_ui` |
| Key leakage | Error messages and every log line are scrubbed of the key value and `gsk_...` strings; key-shaped text in auditor comments is redacted | `experiment_logger.scrub`, `test_pipeline`, `test_auditor_store`, probe P15 |
| Git hygiene | `.gitignore` blocks `.env*`, `secrets.toml`, logs, reports, auditor data; examples stay tracked | `tools/release_safety_check.py` (SEC-01..04), `test_release_safety` |
| Secrets in cloud | Streamlit Secrets bridged to an environment variable; never displayed | `streamlit_app.py`, `test_deployment` |
| Input handling | Uploaded JSON limited to 1 MB; strict schema (unknown fields rejected); bare NO for control evidence rejected | `app_logic.parse_transaction_json`, `test_app_logic` |
| Code safety | No `eval`, `exec`, `pickle`, `subprocess` or `shell=True` in `src/` (grep-checked during Phase 15) | `docs/dsr_iteration_log.md` #12 |
| HTML rendering | `unsafe_allow_html` is used 4 times, only for static CSS/header/notice text and a badge built from three fixed labels; model output and user text are rendered as Markdown | `src/app/main.py` |
| Model-output safety | Output must pass schema, label, transaction-ID, supplied-CRID, fraud-wording and UNKNOWN checks; rejected text is never shown to the auditor | `output_validator.py`, UI-01 check, `test_app_ui` |
| Reproducibility | Versions, SHA-256 hashes and settings logged; frozen configuration mechanism; locked final set | `formal_evaluation.py`, `datasets.py` |
| Dependencies | Bounded ranges in `requirements.txt`; dev tools separate; exact snapshot via `pip freeze > requirements-lock.txt` | `test_deployment` |
| Pre-publication | `python tools\release_safety_check.py` must report READY | `tools/` |

## Residual risks
| Risk | Why it remains | Mitigation / owner |
|---|---|---|
| Prompt injection through free-text fields (rule names, control-evidence text, comments) | Text enters the prompt | Output validation limits what is accepted; the auditor decides; never automate actions on the output |
| Validator heuristics miss paraphrased claims | Keyword/clause checks | Disclosed in the compliance matrix; expert review in formal evaluation |
| Logs hold full inputs | Needed for reproducibility | Synthetic/approved data only; keep `logs/` local and ignored |
| Cloud disk is ephemeral and shared infrastructure | Free hosting | Demo mode with synthetic data only; do not collect real research data in the cloud |
| Dependency vulnerabilities | Third-party packages | Run `pip install pip-audit` then `pip-audit -r requirements.txt` (free). **Not run during Phase 15.** |
| No authentication in the app | Out of scope | Local use, or private/invite-only cloud sharing |
| Licence not chosen | Deferred pending research-team approval | Keep the repository private until decided |
| Real-data governance (protocol Section 37) | Organisational decision | Data-governance review before any real data |

## Incident response (key exposed or committed)
1. Revoke the key in the Groq console and create a new Free-plan key.
2. Update `.env` and the Streamlit Secrets.
3. Find commits: `git log -p -S"gsk_"`; if found, remove it from history (for example `git filter-repo`) and force-push, then treat the key as compromised regardless.
4. Re-run `python tools\release_safety_check.py`.

## Not covered by this review
The Windows desktop launcher and custom icon (user-configured, untouched), the live Streamlit Cloud deployment
(not performed here), and the contents of your local `.env`.
