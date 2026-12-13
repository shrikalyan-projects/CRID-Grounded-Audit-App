"""Phase 15 tests - cloud entry point, dependency files and secrets handling. Offline; no Groq calls."""
import os
import re
import urllib.request
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.app import auditor_store
from src.evaluation import experiment_logger

ROOT = Path(__file__).resolve().parents[1]
ENTRY = str(ROOT / "streamlit_app.py")
SECRET = "test-secret-value-" + "12345"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setenv("GROQ_API_KEY", "")                 # restored automatically after each test
    monkeypatch.delenv("CRID_DEMO_MODE", raising=False)
    monkeypatch.setattr(auditor_store, "DEFAULT_PATH", auditor_store.DEFAULT_PATH)
    monkeypatch.setattr(experiment_logger, "DEFAULT_LOG_PATH", experiment_logger.DEFAULT_LOG_PATH)


def page_text(at):
    out = []
    for kind in ("markdown", "caption", "warning", "error", "info", "success", "text"):
        out += [str(e.value) for e in at.get(kind)]
    return "\n".join(out)


def test_entry_point_runs_the_unchanged_app():
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    assert not at.exception and "Load a transaction to begin." in [i.value for i in at.info]


def test_secret_becomes_environment_variable_and_is_never_displayed():
    at = AppTest.from_file(ENTRY, default_timeout=30)
    at.secrets["GROQ_API_KEY"] = SECRET
    at.run()
    assert not at.exception and os.environ.get("GROQ_API_KEY") == SECRET
    at.button(key="m_example").click().run()
    at.sidebar.radio(key="condition").set_value(3).run()
    assert SECRET not in page_text(at) and "configured" in " ".join(c.value for c in at.sidebar.caption)


def test_existing_environment_key_is_not_overwritten(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "already-set-value")
    at = AppTest.from_file(ENTRY, default_timeout=30)
    at.secrets["GROQ_API_KEY"] = SECRET
    at.run()
    assert os.environ["GROQ_API_KEY"] == "already-set-value"


def test_demo_mode_redirects_storage_to_temporary_files(monkeypatch):
    monkeypatch.setenv("CRID_DEMO_MODE", "1")
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    assert not at.exception
    for path in (auditor_store.DEFAULT_PATH, experiment_logger.DEFAULT_LOG_PATH):
        assert "crid_demo" in str(path) and ROOT not in Path(path).parents
    assert auditor_store.DEFAULT_PATH != ROOT / "logs" / "auditor_responses.jsonl"


def test_normal_mode_keeps_project_log_locations():
    AppTest.from_file(ENTRY, default_timeout=30).run()
    assert Path(auditor_store.DEFAULT_PATH) == ROOT / "logs" / "auditor_responses.jsonl"


# ----------------------------- dependency and config files -----------------------------
def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_runtime_requirements_are_bounded_and_free_of_dev_tools():
    lines = [l.strip() for l in read("requirements.txt").splitlines() if l.strip() and not l.startswith("#")]
    names = {re.split(r"[<>=~]", l)[0] for l in lines}
    assert names == {"pandas", "openpyxl", "pydantic", "streamlit"}
    assert all(re.search(r"(>=|==)", l) and "<" in l for l in lines)


def test_dev_requirements_extend_runtime_and_add_pytest():
    text = read("requirements-dev.txt")
    assert "-r requirements.txt" in text and re.search(r"^pytest>=", text, flags=re.M)


def test_secrets_example_contains_only_a_placeholder():
    text = read(".streamlit/secrets.toml.example")
    assert "paste-your-groq-free-plan-key-here" in text and not re.search(r"gsk_[A-Za-z0-9]{8,}", text)
    assert not (ROOT / ".streamlit" / "secrets.toml").exists() or "secrets.toml" in read(".gitignore")
    assert read(".env.example").strip().splitlines()[-1] == "GROQ_API_KEY="


def test_streamlit_config_disables_telemetry():
    assert re.search(r"gatherUsageStats\s*=\s*false", read(".streamlit/config.toml"))
