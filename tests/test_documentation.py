"""Phase 15 tests - documentation stays consistent with the code, and makes no unsupported claims."""
import json
import re
from pathlib import Path

import pytest

from src.app.auditor_store import AuditorResponse
from src.evaluation.case_loader import CandidateCrid, DevelopmentCase, GroundTruth
from src.evaluation.datasets import ExpertLabel, SplitCase
from src.evaluation.experiment_logger import REQUIRED_FIELDS
from src.reasoning.output_validator import AssessmentOutput, SourceTraceItem
from src.reasoning.schemas import ControlEvidence, MLEvidence, RuleEvidence, ShapEvidence, Transaction

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["architecture.md", "data_dictionary.md", "dsr_iteration_log.md", "changelog.md",
        "protocol_compliance_matrix.md", "security_review.md", "deployment_streamlit_cloud.md", "acceptance_checklist.md"]
MACHINE_PATH = re.compile(r"[A-Za-z]:\\+Users\\|/home/\w+/|/mnt/" + "user-data")   # built at run time on purpose
ALLOWED = ("VERIFIED", "MOCK-TESTED", "EXPERT-DEPENDENT", "UNRESOLVED", "DEVIATION", "INFO")


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def all_docs():
    return {"README.md": read("README.md"), **{f"docs/{d}": read(f"docs/{d}") for d in DOCS}}


def test_all_documents_exist_and_are_substantial():
    for name, text in all_docs().items():
        assert len(text) > 800, name


def test_relative_links_resolve():
    for name, text in all_docs().items():
        base = (ROOT / name).parent
        for target in re.findall(r"\]\((?!http|#)([^)#]+)\)", text):
            assert (base / target).exists(), f"{name} -> {target}"


def test_commands_refer_to_existing_files():
    pattern = re.compile(r"python(?: -m streamlit run)? ((?:src|tools)\\[\w\\]+\.py|streamlit_app\.py)")
    found = 0
    for name, text in all_docs().items():
        for path in pattern.findall(text):
            found += 1
            assert (ROOT / path.replace("\\", "/")).exists(), f"{name}: {path}"
    assert found >= 15


def test_data_dictionary_covers_every_model_field():
    text = read("docs/data_dictionary.md")
    models = (Transaction, RuleEvidence, MLEvidence, ShapEvidence, ControlEvidence, AssessmentOutput, SourceTraceItem,
              AuditorResponse, ExpertLabel, SplitCase, DevelopmentCase, CandidateCrid, GroundTruth)
    missing = [f"{m.__name__}.{f}" for m in models for f in m.model_fields if f"`{f}`" not in text]
    assert not missing, missing
    assert not [f for f in REQUIRED_FIELDS if f"`{f}`" not in text]
    release = ROOT / "data" / "processed" / "crid_v0.1.json"
    if release.exists():
        keys = set(json.loads(release.read_text(encoding="utf-8"))["records"][0]) | set(
            json.loads(release.read_text(encoding="utf-8")))
        assert not [k for k in keys if f"`{k}`" not in text], keys


def test_formal_config_keys_are_documented():
    text = read("docs/data_dictionary.md")
    cfg = json.loads(read("config/formal_evaluation.json"))
    nested = [k for v in cfg.values() if isinstance(v, dict) for k in v]
    assert not [k for k in list(cfg) + nested if f"`{k}`" not in text]


def matrix_rows():
    rows = []
    for line in read("docs/protocol_compliance_matrix.md").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.match(r"^(\d|A)", cells[0]):
            rows.append(cells)
    return rows


def test_compliance_matrix_covers_every_protocol_section_with_valid_statuses():
    rows = matrix_rows()
    sections = {int(n) for cells in rows for n in re.findall(r"(\d+)(?:\.\d+)?", cells[0]) if cells[0][0].isdigit()}
    assert set(range(1, 41)) <= sections
    for section, item, status, evidence in rows:
        assert status.startswith(ALLOWED), (section, status)
        assert evidence, f"row {section} has no evidence/note"


def test_compliance_matrix_makes_no_overclaims():
    text = read("docs/protocol_compliance_matrix.md")
    assert "**NOT frozen**" in text and "NOT_AVAILABLE" in text and "no research finding exists yet" in text
    by_section = {cells[0]: cells[2] for cells in matrix_rows()}
    for expert_row in ("26", "19"):
        assert by_section[expert_row].startswith("EXPERT-DEPENDENT")
    assert by_section["28.1"].startswith("EXPERT-DEPENDENT") and by_section["39"].startswith("MOCK-TESTED")
    assert by_section["14.2"].startswith("UNRESOLVED")


def test_documents_state_the_key_honesty_points():
    readme = read("README.md")
    for needle in ("NOT_AVAILABLE", "synthetic", "never concludes fraud", "deferred pending research-team approval"):
        assert needle in readme
    sec = read("docs/security_review.md")
    for needle in ("release_safety_check", "GROQ_API_KEY" if False else "Groq API key", "Revoke", "Not run during Phase 15"):
        assert needle in sec
    dep = read("docs/deployment_streamlit_cloud.md")
    for needle in ("streamlit_app.py", "Secrets", "CRID_DEMO_MODE", "synthetic", "without performing a deployment"):
        assert needle in dep
    assert "Sign-off (left blank on purpose)" in read("docs/acceptance_checklist.md")


def test_changelog_and_dsr_log_cover_the_project_history():
    changelog = read("docs/changelog.md")
    for n in range(1, 16):
        assert re.search(rf"\*\*{n}\*\*", changelog), f"phase {n}"
    rows = [l for l in read("docs/dsr_iteration_log.md").splitlines() if re.match(r"^\| \d+ \|", l)]
    assert len(rows) >= 10 and all(len(r.split("|")) == 9 for r in rows)      # 7 columns


def test_no_secrets_or_machine_paths_in_documents():
    for name, text in all_docs().items():
        assert not re.search(r"gsk_[A-Za-z0-9_\-]{8,}", text), name
        assert not MACHINE_PATH.search(text), name
