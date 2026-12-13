"""Phase 7 tests (prompt builder). Run from project root:  python -m pytest tests"""
import pytest

from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE, load_mapping, load_release
from src.knowledge_selection.select_knowledge import select_context
from src.reasoning.context_builder import build_context
from src.reasoning.prompt_builder import (PromptError, build_messages, default_prompt_version,
                                          load_system_prompt, main)
from src.reasoning.schemas import load_transaction_file

SAMPLE = "data/test_cases/sample_transaction.json"


def test_default_version_comes_from_config():
    assert default_prompt_version() == "0.1"


def test_prompt_has_protocol_rules():
    text, version = load_system_prompt()
    assert version == "0.1"
    for phrase in ["control-relevance decision-support component",
                   "statistical unusualness", "infer missing facts",
                   "claim that fraud occurred",
                   "claim that a control failure has been established",
                   "introduce CRID indicators that were not supplied",
                   "UNKNOWN means unavailable evidence and must not be interpreted as NO",
                   "Final professional judgment belongs to the auditor"]:
        assert phrase in text


def test_missing_and_empty_prompt(tmp_path):
    with pytest.raises(PromptError, match="not found"):
        load_system_prompt("9.9", tmp_path)
    (tmp_path / "system_prompt_v1.0.txt").write_text("  \n", encoding="utf-8")
    with pytest.raises(PromptError, match="empty"):
        load_system_prompt("1.0", tmp_path)


@pytest.mark.skipif(not DEFAULT_RELEASE.exists(), reason="crid_v0.1.json missing")
def test_build_messages_and_cli(tmp_path):
    release = load_release()
    tx = load_transaction_file(SAMPLE).to_dict()
    sel = select_context(tx, release, load_mapping(release=release))
    pkg = build_messages(tx, sel)
    assert pkg["prompt_version"] == "0.1" and len(pkg["system_prompt_sha256"]) == 64
    assert [m["role"] for m in pkg["messages"]] == ["system", "user"]
    assert pkg["messages"][0]["content"] == load_system_prompt()[0]
    assert pkg["messages"][1]["content"] == build_context(tx, sel)
    assert main([SAMPLE]) == 0
    assert main([str(tmp_path / "nope.json")]) == 1
    assert main([]) == 1
