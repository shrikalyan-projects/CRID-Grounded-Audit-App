"""GitHub / deployment readiness check. Free, offline, standard library only. Never prints secret values.

  python tools\\release_safety_check.py [--root <project folder>]

Looks at the files that WOULD be published (everything not matched by .gitignore) and reports:
FAIL  = must be fixed before pushing (exit code 2); WARN = review; PASS.
"""

import fnmatch
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".csv", ".bat", ".cmd", ".ps1", ".sh", ".yaml",
            ".yml", ".cfg", ".ini", ".example", ""}
KEY_PATTERN = re.compile(rb"gsk_[A-Za-z0-9_\-]{16,}")
PATH_PATTERN = re.compile(rb"[A-Za-z]:\\+Users\\+|/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/|/mnt/user-data")
SELF_FILES = {"tools/release_safety_check.py", "tests/test_release_safety.py", "tests/test_deployment.py"}
SECRET_FILE_PATTERNS = (".env", ".env.*", "secrets.toml", "*.pem", "*.key", "id_rsa*")
SECRET_FILE_EXEMPT = {".env.example", "secrets.toml.example"}
MUST_BE_IGNORED = [".env", ".env.local", ".streamlit/secrets.toml", "logs/runs.jsonl", "logs/auditor_responses.jsonl",
                   "logs/formal_runs.jsonl", "reports/x/report.json", "data/auditor_responses/a.jsonl"]
MUST_NOT_BE_IGNORED = [".env.example", ".streamlit/secrets.toml.example", "logs/.gitkeep", "src/app/main.py"]


def load_ignore_rules(root):
    path = Path(root) / ".gitignore"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def is_ignored(rel, rules):
    """Minimal .gitignore matcher (enough for this project): *, dir/, anchored paths, ! negation, in order."""
    parts = rel.split("/")
    ignored = False
    for rule in rules:
        negate = rule.startswith("!")
        pattern = rule[1:] if negate else rule
        directory = pattern.endswith("/")
        pattern = pattern.rstrip("/")
        if "/" in pattern:
            hit = fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern + "/*")
        elif directory:
            hit = any(fnmatch.fnmatch(p, pattern) for p in parts[:-1])
        else:
            hit = any(fnmatch.fnmatch(p, pattern) for p in parts)
        if hit:
            ignored = not negate
    return ignored


def iter_files(root):
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and not (set(path.relative_to(root).parts[:-1]) & SKIP_DIRS):
            yield path.relative_to(root).as_posix(), path


def _non_empty_json_list(path, key):
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")).get(key))
    except (OSError, ValueError, AttributeError):
        return False


def scan(root=PROJECT_ROOT):
    root = Path(root)
    rules = load_ignore_rules(root)
    publishable, ignored_present = [], []
    for rel, path in iter_files(root):
        (ignored_present if is_ignored(rel, rules) else publishable).append((rel, path))
    findings = []

    def add(check_id, severity, passed, description, detail=""):
        findings.append({"id": check_id, "severity": severity, "status": "PASS" if passed else severity,
                         "description": description, "detail": detail})

    missing = [p for p in MUST_BE_IGNORED if not is_ignored(p, rules)]
    wrongly = [p for p in MUST_NOT_BE_IGNORED if is_ignored(p, rules)]
    add("SEC-01", "FAIL", not missing and not wrongly, ".gitignore protects secrets and private data (and keeps examples)",
        f"not ignored: {missing}; wrongly ignored: {wrongly}")
    secret_files = [rel for rel, _ in publishable if rel.split("/")[-1] not in SECRET_FILE_EXEMPT and
                    any(fnmatch.fnmatch(rel.split("/")[-1], pat) for pat in SECRET_FILE_PATTERNS)]
    add("SEC-02", "FAIL", not secret_files, "No secret-bearing files would be published (.env, secrets.toml, keys)",
        f"files={secret_files}")
    key_hits = []
    for rel, path in publishable:
        if path.stat().st_size <= 5_000_000 and KEY_PATTERN.search(path.read_bytes()):
            key_hits.append(rel)
    add("SEC-03", "FAIL", not key_hits, "No Groq-key-shaped strings in publishable files (values are never printed)",
        f"files={key_hits}")
    private = []
    for rel, path in publishable:
        name = rel.split("/")[-1]
        if (rel.startswith("logs/") and name != ".gitkeep") or "auditor_responses" in rel:
            private.append(rel)
        elif rel.startswith("data/expert_labels/") and _non_empty_json_list(path, "labels"):
            private.append(rel)
        elif name in ("validation_cases.json", "final_test_cases.json") and _non_empty_json_list(path, "cases"):
            private.append(rel)
    add("SEC-04", "FAIL", not private, "No private research data would be published (logs, auditor responses, "
        "expert labels, validation/final cases)", f"files={private}")
    path_hits = []
    for rel, path in publishable:
        if rel in SELF_FILES or path.suffix.lower() not in TEXT_EXT or path.stat().st_size > 2_000_000:
            continue
        if PATH_PATTERN.search(path.read_bytes()):
            path_hits.append(rel)
    add("SEC-05", "WARN", not path_hits, "No machine-specific absolute paths in publishable files", f"files={path_hits}")
    req = root / "requirements.txt"
    loose = []
    if req.exists():
        loose = [l.strip() for l in req.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith(("#", "-")) and not re.search(r"(>=|==|<|~=)", l)]
    add("SEC-06", "WARN", req.exists() and not loose, "Runtime dependencies have version bounds", f"unbounded={loose}")
    cfg = root / ".streamlit" / "config.toml"
    off = cfg.exists() and re.search(r"gatherUsageStats\s*=\s*false", cfg.read_text(encoding="utf-8")) is not None
    add("SEC-07", "WARN", off, "Streamlit usage statistics are disabled (.streamlit/config.toml)")
    add("SEC-08", "WARN", any(rel.upper().startswith("LICENSE") for rel, _ in publishable),
        "A licence file exists (no licence has been chosen for this project yet)")
    findings.append({"id": "INFO-01", "severity": "INFO", "status": "INFO",
                     "description": "Local files kept out of the repository by .gitignore",
                     "detail": f"{len(ignored_present)} file(s) (for example .env, logs, reports)"})
    return findings


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[1]) if args[:1] == ["--root"] and len(args) == 2 else PROJECT_ROOT
    if args and args[:1] != ["--root"]:
        print("Usage: python tools\\release_safety_check.py [--root <project folder>]")
        return 1
    findings = scan(root)
    for f in findings:
        print(f"[{f['status']}] {f['id']} {f['description']}" + (f" - {f['detail']}" if f["status"] != "PASS" and f["detail"] else ""))
    fails = sum(f["status"] == "FAIL" for f in findings)
    warns = sum(f["status"] == "WARN" for f in findings)
    print(f"Result: {'NOT READY' if fails else 'READY'} to publish ({fails} FAIL, {warns} WARN)")
    return 2 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
