# Project acceptance checklist

Run from the project root in Command Prompt. Tick a box only after you ran the command yourself.

## A. Automated checks
| # | Check | Command | Expected | Done |
|---|---|---|---|---|
| A1 | Install | `pip install -r requirements-dev.txt` | no errors | [ ] |
| A2 | Full regression | `python -m pytest tests` | all tests pass (448 from Phase 14 plus the Phase 15 tests) | [ ] |
| A3 | Publication safety | `python tools\release_safety_check.py` | `READY` (one WARN: licence deferred) | [ ] |
| A4 | Research evaluation (offline) | `python src\evaluation\run_research_evaluation.py` | `Automated technical validation: PASS`; expert-dependent `NOT_AVAILABLE` until real labels exist | [ ] |
| A5 | Formal configuration status | `python src\evaluation\formal_evaluation.py --check` | `NOT READY` until the research team freezes it | [ ] |
| A6 | CRID release tracked | `python src\evaluation\crid_regression.py --update-manifest --reason "Initial release"` | `already recorded` if done before | [ ] |

## B. Manual checks
| # | Check | How | Done |
|---|---|---|---|
| B1 | App starts | `python -m streamlit run src\app\main.py`; load the example; try conditions 1–3 (condition 3 = one Groq call) | [ ] |
| B2 | Cloud entry works locally | `python -m streamlit run streamlit_app.py` | [ ] |
| B3 | Desktop launcher and icon still work | Use your existing launcher | [ ] |
| B4 | `.env` is not tracked | `git status` shows no `.env`, `logs`, `reports` | [ ] |
| B5 | Documentation read | README and `docs\` open and make sense | [ ] |

## C. Decisions still open (not done by the software)
* [ ] Licence (deferred pending research-team approval)
* [ ] Permission to host or publish CRID content
* [ ] Real expert labels, validation and final cases (none exist)
* [ ] Metric definitions: binary positive label, appropriate reliance
* [ ] Freeze `config\formal_evaluation.json` with a named approver (not frozen)
* [ ] Resolve or accept the 9 CRID review flags
* [ ] Vendor-payment cases and mappings
* [ ] Data-governance review before any real data (Section 37)

## D. Sign-off (left blank on purpose)
Reviewed by: __________________  Role: ______________  Date: __________
