"""Phase 15 tests - GitHub readiness checker. Offline; every key-shaped value is built at run time."""
import json
from pathlib import Path

import pytest

from tools import release_safety_check as rsc

ROOT = Path(__file__).resolve().parents[1]
FAKE_KEY = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2"          # key-shaped, synthetic, built at run time


def tree(tmp_path, files):
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path


GOOD = {".gitignore": (ROOT / ".gitignore").read_text(encoding="utf-8"),
        "requirements.txt": "pandas>=2.0,<4\n", ".streamlit/config.toml": "[browser]\ngatherUsageStats = false\n",
        "LICENSE": "x", "src/app.py": "print('hi')\n", "logs/.gitkeep": "", ".env.example": "GROQ_API_KEY=\n"}


def status(findings):
    return {f["id"]: f["status"] for f in findings}


def test_real_project_is_ready_to_publish():
    res = status(rsc.scan(ROOT))
    assert not [k for k, v in res.items() if v == "FAIL"], res
    assert res["SEC-01"] == res["SEC-02"] == res["SEC-03"] == res["SEC-04"] == "PASS"


def test_clean_tree_passes(tmp_path):
    res = status(rsc.scan(tree(tmp_path, GOOD)))
    assert set(res.values()) == {"PASS", "INFO"}


def test_ignore_matcher_behaviour():
    rules = rsc.load_ignore_rules(ROOT)
    for ignored in (".env", ".env.local", ".streamlit/secrets.toml", "logs/runs.jsonl", "reports/a/b.md",
                    "data/auditor_responses/x.jsonl", "x/__pycache__/m.pyc", "key.pem", "data/expert_labels/expert_labels.json", "data/raw/CRID_MASTER.xlsx", "data/test_cases/validation_cases.json", "data/test_cases/final_test_cases.json"):
        assert rsc.is_ignored(ignored, rules), ignored
    for kept in (".env.example", ".streamlit/secrets.toml.example", "logs/.gitkeep", "src/app/main.py",
                 "config/formal_evaluation.json"):
        assert not rsc.is_ignored(kept, rules), kept


def test_secrets_and_keys_are_detected_without_printing_values(tmp_path, capsys):
    files = dict(GOOD, **{".gitignore": "logs/*\n", "src/config.py": f'KEY = "{FAKE_KEY}"\n'})
    root = tree(tmp_path, files)
    (root / ".env").write_text(f"GROQ_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    res = status(rsc.scan(root))
    assert res["SEC-01"] == "FAIL" and res["SEC-02"] == "FAIL" and res["SEC-03"] == "FAIL"
    assert rsc.main(["--root", str(root)]) == 2
    out = capsys.readouterr().out
    assert FAKE_KEY not in out and "NOT READY" in out


def test_ignored_env_file_is_allowed(tmp_path):
    root = tree(tmp_path, GOOD)
    (root / ".env").write_text(f"GROQ_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    (root / "logs" / "runs.jsonl").write_text("{}\n", encoding="utf-8")
    res = status(rsc.scan(root))
    assert res["SEC-02"] == res["SEC-03"] == res["SEC-04"] == "PASS"


def test_private_research_data_is_blocked(tmp_path):
    files = dict(GOOD, **{
        "data/expert_labels/expert_labels.json": json.dumps({"labels": [{"case_id": "VAL-001"}]}),
        "data/test_cases/final_test_cases.json": json.dumps({"cases": [{"case_id": "FIN-001"}]}),
        "data/auditor_responses/r.jsonl": "{}\n"})
    root = tree(tmp_path, dict(files, **{".gitignore": "logs/*\n!logs/.gitkeep\n.env\n.env.*\n!.env.example\n"
                                         ".streamlit/secrets.toml\nreports/\n"}))
    detail = next(f for f in rsc.scan(root) if f["id"] == "SEC-04")
    assert detail["status"] == "FAIL"
    for needle in ("expert_labels", "final_test_cases", "auditor_responses"):
        assert needle in detail["detail"]


def test_empty_label_and_case_files_are_fine(tmp_path):
    files = dict(GOOD, **{"data/expert_labels/expert_labels.json": json.dumps({"labels": []}),
                          "data/test_cases/validation_cases.json": json.dumps({"cases": []})})
    assert status(rsc.scan(tree(tmp_path, files)))["SEC-04"] == "PASS"


def test_warnings_for_paths_requirements_telemetry_and_licence(tmp_path):
    files = dict(GOOD, **{"README.md": "run C:\\" + "Users\\someone\\project\n", "requirements.txt": "pandas\n",
                          ".streamlit/config.toml": "[browser]\n"})
    root = tree(tmp_path, files)
    (root / "LICENSE").unlink()
    res = status(rsc.scan(root))
    assert res["SEC-05"] == res["SEC-06"] == res["SEC-07"] == res["SEC-08"] == "WARN"
    assert rsc.main(["--root", str(root)]) == 0                       # warnings do not block


def test_cli_usage(capsys):
    assert rsc.main(["--bogus"]) == 1
