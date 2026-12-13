# Free Streamlit Community Cloud deployment (demo only)

Cloud hosting here is for **demonstration with synthetic data**. Do not collect real research data, real auditor
responses or confidential transactions in the cloud (see the security review). Check Streamlit's current documentation
and terms; the exact menus and limits can change. This guide was written without performing a deployment.

## Before you push
1. `python -m pytest tests`
2. `python tools\release_safety_check.py` – must say READY. A WARN for the missing licence is expected (decision deferred).
3. Decide: may the CRID content (`data/processed/crid_v0.1.json`, citations and notes) be hosted? Use a **private**
   GitHub repository until the research team decides on publication and a licence.
4. Make sure `.env`, `logs\`, `reports\` and `.streamlit\secrets.toml` are not tracked (the checker verifies this).

## Push to GitHub (free account)
```
git init
git add .
git status
git commit -m "CRID-grounded audit decision support"
git branch -M main
git remote add origin https://github.com/<you>/<private-repo>.git
git push -u origin main
```
Read `git status` before committing: no `.env`, no `logs`, no `reports`.

## Deploy
1. share.streamlit.io → sign in with GitHub → **New app**.
2. Repository and branch: your repo, `main`. **Main file path: `streamlit_app.py`.**
3. Advanced settings → Python 3.11 (or newer).
4. Advanced settings → **Secrets** (TOML):
   ```
   GROQ_API_KEY = "your Groq Free-plan key"
   CRID_DEMO_MODE = "1"
   ```
   `CRID_DEMO_MODE = "1"` sends run logs and auditor responses to temporary storage, never into the project folder.
5. Deploy. Set the app's sharing to private/invite-only if the option is available for your account.

## Verify the deployed app
* "Load the protocol example (TX001)" → conditions 1 and 2 work without a key.
* Condition 3 → "Generate CRID-grounded assessment" (**one Groq call**; keep tests minimal on the free plan).
* Confirm the sidebar shows "API key: configured" and that no key appears anywhere on the page.

## Research-data protection in the cloud
| Topic | Behaviour |
|---|---|
| Storage | Container disk is temporary; demo-mode files are lost on restart and are not research data |
| Auditor responses | Not durable in the cloud; real studies run locally where `logs\` stays on your machine |
| Secrets | Only in Streamlit Secrets; the app never prints them; rotate if shared by mistake |
| Visibility | Private/invite-only where available; the code itself has no login |
| Rate limits | Groq Free plan limits apply; the app shows reset guidance and never retries automatically beyond 60 s |

## Local fallback
`python -m streamlit run src\app\main.py` (research use) or `python -m streamlit run streamlit_app.py` (same entry as cloud).
For local secrets copy `.streamlit\secrets.toml.example` to `.streamlit\secrets.toml` (git-ignored) or keep using `.env`.

## Roll back
Delete the app in the Streamlit dashboard, revoke the Groq key, and make the repository private or delete it.
