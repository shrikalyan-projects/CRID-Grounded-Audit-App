"""Prompt-version selection in the llm_client command (mocked; no real API calls)."""
import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
from src.reasoning import llm_client
from src.reasoning.llm_client import main

SAMPLE = "data/test_cases/sample_transaction.json"
pytestmark = pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")


@pytest.fixture
def seen(monkeypatch):
    packages = []

    def fake_call(package, **kw):
        packages.append(package)
        return {"model_used": "m", "fallback_used": False, "usage": None,
                "raw_model_response": '{"raw": "answer"}'}
    monkeypatch.setattr(llm_client, "call_llm", fake_call)
    return packages


def test_default_prompt_is_still_v01(seen):
    assert main([SAMPLE]) == 0
    assert seen[0]["prompt_version"] == "0.1"
    assert "OUTPUT FORMAT" not in seen[0]["messages"][0]["content"]


def test_prompt_version_02_selected(seen):
    assert main([SAMPLE, "--prompt-version", "0.2"]) == 0
    assert seen[0]["prompt_version"] == "0.2"
    assert "OUTPUT FORMAT" in seen[0]["messages"][0]["content"]


def test_out_file_gets_only_the_raw_response(seen, tmp_path):
    out = tmp_path / "answer.txt"
    assert main([SAMPLE, "--prompt-version", "0.2", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == '{"raw": "answer"}'


def test_bad_version_and_missing_option_value(seen):
    assert main([SAMPLE, "--prompt-version", "9.9"]) == 1 and seen == []   # no call made
    assert main([SAMPLE, "--prompt-version"]) == 1
    assert main(["--out", "x.txt"]) == 1
