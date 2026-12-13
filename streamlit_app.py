"""Entry point for Streamlit Community Cloud (and any host that expects a root-level app file).

It only prepares the environment, then runs the unchanged app in src/app/main.py:
  * GROQ_API_KEY from Streamlit secrets is exposed to the Groq client as an environment variable (never displayed)
  * CRID_DEMO_MODE=1 sends logs and auditor responses to temporary storage instead of the project folder
Locally you can keep using:  python -m streamlit run src\\app\\main.py
"""

import os
import runpy
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _secret(name):
    try:
        value = st.secrets.get(name)
    except Exception:          # no secrets configured
        return None
    return None if value is None else str(value)


key = _secret("GROQ_API_KEY")
if key and not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = key

if (os.environ.get("CRID_DEMO_MODE") or _secret("CRID_DEMO_MODE")) == "1":
    from src.app import auditor_store
    from src.evaluation import experiment_logger
    demo_dir = Path(tempfile.gettempdir()) / "crid_demo"
    auditor_store.DEFAULT_PATH = demo_dir / "auditor_responses.jsonl"
    experiment_logger.DEFAULT_LOG_PATH = demo_dir / "runs.jsonl"

runpy.run_path(str(ROOT / "src" / "app" / "main.py"), run_name="__main__")
