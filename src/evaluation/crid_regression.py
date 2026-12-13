"""Phase 14 - CRID reconciliation, release tracking and update regression testing (protocol Section 33).

  python src\\evaluation\\crid_regression.py --update-manifest --reason "<why>" [--previous <old release.json>]
  python src\\evaluation\\crid_regression.py --regress --old <old.json> --new <new.json>

Nothing here edits a CRID release or the workbook. Review flags from ingestion stay UNRESOLVED:
resolving one needs a research-team decision and a CRID change request (Appendix A).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import technical_checks as tc  # noqa: E402
from src.evaluation.case_loader import CaseError, load_cases  # noqa: E402
from src.evaluation.datasets import sha256_file  # noqa: E402
from src.evaluation.technical_checks import FAIL, PASS, SKIPPED, make_check  # noqa: E402
from src.ingestion.load_crid import DEFAULT_INPUT, FIELD_NAMES, CridIngestionError, load_crid  # noqa: E402
from src.knowledge_selection.direct_mapping import (DEFAULT_MAPPING, MappingError,  # noqa: E402
                                                    load_mapping)
from src.knowledge_selection.select_knowledge import select_context  # noqa: E402

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "crid_release_manifest.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
COMPARED = FIELD_NAMES + ["evidence_assessment", "control_objective", "risk_increasing_context",
                          "risk_reducing_context", "evidence_to_examine", "status", "domain"]
AUDIT_FIELDS = ["control_objective", "risk_increasing_context", "risk_reducing_context", "evidence_to_examine"]


class RegressionError(Exception):
    """Release tracking or regression problem (message is shown to the user)."""


def _vkey(version):
    try:
        return tuple(int(p) for p in str(version).split("."))
    except ValueError:
        raise RegressionError(f"Version '{version}' must look like 0.1 or 1.0.")


def _by_id(release):
    return {r["indicator_id"].strip(): r for r in release["records"]}


# ----------------------------- workbook reconciliation -----------------------------
def reconcile_workbook(release, workbook_path):
    area = "CRID workbook reconciliation"
    path = Path(workbook_path) if workbook_path else None
    if path is None or not path.exists():
        return [make_check("REC-00", area, "Workbook-to-JSON reconciliation", SKIPPED,
                           f"source workbook not found: {path}")]
    try:
        fresh = load_crid(path, release["crid_version"])
    except CridIngestionError as err:
        return [make_check("REC-00", area, "Workbook-to-JSON reconciliation", FAIL, f"re-ingestion failed: {err}")]
    stored, source = _by_id(release), _by_id(fresh)
    only = sorted(set(stored) ^ set(source))
    common = sorted(set(stored) & set(source))
    field_diffs = [f"{i}.{f}" for i in common for f in FIELD_NAMES if stored[i].get(f) != source[i].get(f)]
    evidence_diffs = [i for i in common if stored[i].get("evidence_assessment") != source[i]["evidence_assessment"]]
    flag_key = lambda f: json.dumps([f["severity"], f["type"], f["indicator_ids"], f["sheet_rows"], f["detail"]])  # noqa: E731
    flags_equal = sorted(map(flag_key, release.get("review_flags", []))) == sorted(map(flag_key, fresh["review_flags"]))
    invented = [i for i, r in stored.items() for f in AUDIT_FIELDS if r.get(f)]
    ok = lambda cond: PASS if cond else FAIL  # noqa: E731
    return [
        make_check("REC-01", area, "Indicator ID sets are identical (workbook vs release)", ok(not only),
                   f"{len(source)} workbook / {len(stored)} release records; differing IDs={only}"),
        make_check("REC-02", area, "All 8 source fields are identical, exact text incl. whitespace", ok(not field_diffs),
                   f"{len(common) * len(FIELD_NAMES)} values compared; differences={field_diffs[:8]}"),
        make_check("REC-03", area, "Evidence-assessment rows are identical (values and source row names)",
                   ok(not evidence_diffs), f"differences={evidence_diffs}"),
        make_check("REC-04", area, "Evidence-strength scale legend is identical",
                   ok(release.get("evidence_strength_scale") == fresh["evidence_strength_scale"]), ""),
        make_check("REC-05", area, "Review flags are identical to a fresh ingestion (none dropped or resolved silently)",
                   ok(flags_equal), f"{len(release.get('review_flags', []))} flags in release"),
        make_check("REC-06", area, "Record and evidence-row counts reconcile", ok(release.get("counts") == fresh["counts"]),
                   f"release={release.get('counts')}; workbook={fresh['counts']}"),
        make_check("REC-07", area, "Release was built from the current workbook file (SHA-256)",
                   ok(release.get("source", {}).get("sha256") == fresh["source"]["sha256"]), ""),
        make_check("REC-08", area, "No audit content was invented (control_objective, contexts, evidence_to_examine empty)",
                   ok(not invented), f"records with content={invented}"),
    ]


def unresolved_review_flags(release):
    flags = [f for f in release.get("review_flags", []) if f.get("severity") == "review"]
    by_type = {}
    for f in flags:
        by_type[f["type"]] = by_type.get(f["type"], 0) + 1
    return {"status": "UNRESOLVED" if flags else "NONE", "count": len(flags), "by_type": by_type,
            "flags": [{"type": f["type"], "indicator_ids": f["indicator_ids"], "detail": f["detail"]} for f in flags],
            "note": "No resolution is recorded or implied; resolving a flag needs a research-team decision "
                    "and a CRID change request (Appendix A)."}


# ----------------------------- release diff and manifest -----------------------------
def diff_releases(old, new):
    a, b = _by_id(old), _by_id(new)
    modified = [{"indicator_id": i, "fields": [f for f in COMPARED if a[i].get(f) != b[i].get(f)]}
                for i in sorted(set(a) & set(b)) if any(a[i].get(f) != b[i].get(f) for f in COMPARED)]
    deprecated = sorted({i for i in set(a) - set(b)} | {i for i in set(a) & set(b)
                         if b[i].get("status") == "DEPRECATED" and a[i].get("status") != "DEPRECATED"})
    return {"old_version": old["crid_version"], "new_version": new["crid_version"],
            "added": sorted(set(b) - set(a)), "modified": modified, "deprecated": deprecated,
            "unchanged": len(set(a) & set(b)) - len(modified)}


def update_manifest(release_path, reason, previous_release_path=None, manifest_path=None, now=None):
    manifest_path = Path(manifest_path or MANIFEST_PATH)
    if not (reason or "").strip():
        raise RegressionError("--reason is required (protocol Section 12.2: reason for the change).")
    release = json.loads(Path(release_path).read_text(encoding="utf-8"))
    sha, version = sha256_file(release_path), release["crid_version"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"releases": []}
    same = [r for r in manifest["releases"] if r["version"] == version]
    if same:
        if same[0]["sha256"] == sha:
            return manifest, "already recorded"
        raise RegressionError(f"Version {version} is already recorded with a different file. Released versions "
                              "are immutable: create a new version.")
    if manifest["releases"] and _vkey(version) <= _vkey(manifest["releases"][-1]["version"]):
        raise RegressionError(f"Version {version} must be higher than {manifest['releases'][-1]['version']}.")
    if previous_release_path:
        diff = diff_releases(json.loads(Path(previous_release_path).read_text(encoding="utf-8")), release)
    elif not manifest["releases"]:
        diff = {"added": sorted(_by_id(release)), "modified": [], "deprecated": []}
    else:
        raise RegressionError("--previous <old release.json> is required to document the changes.")
    now = now or datetime.now(timezone.utc)
    manifest["releases"].append({
        "version": version, "file": Path(release_path).name, "sha256": sha, "date": now.date().isoformat(),
        "counts": release["counts"], "records_added": diff["added"],
        "records_modified": [m["indicator_id"] for m in diff["modified"]],
        "records_deprecated": diff["deprecated"], "reason": reason.strip()})
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, "recorded"


def manifest_check(release_path, manifest_path=None):
    area = "CRID version tracking"
    manifest_path = Path(manifest_path or MANIFEST_PATH)
    if not manifest_path.exists():
        return make_check("MAN-01", area, "Current release is recorded in the release manifest", tc.NOT_AVAILABLE,
                          "no manifest yet; run crid_regression.py --update-manifest --reason ...")
    release = json.loads(Path(release_path).read_text(encoding="utf-8"))
    entry = next((r for r in json.loads(manifest_path.read_text(encoding="utf-8"))["releases"]
                  if r["version"] == release["crid_version"]), None)
    ok = entry is not None and entry["sha256"] == sha256_file(release_path)
    return make_check("MAN-01", area, "Current release is recorded in the release manifest with a matching SHA-256",
                      PASS if ok else FAIL, f"version {release['crid_version']}: " +
                      ("matches" if ok else "not recorded, or the file changed after it was recorded"))


# ----------------------------- Section 33 regression -----------------------------
def vp_probe_rows(release, mapping, log_path):
    """Full probe suite on the synthetic vendor-payment transaction (not a case; no label)."""
    pseudo = SimpleNamespace(case_id=tc.VP_TRANSACTION["transaction_id"], case_type="VP",
                             transaction=tc.VP_TRANSACTION)
    return tc.run_probes([pseudo], release, mapping, log_path)


def regression_checks(old, new, cases, log_path, mapping_path=DEFAULT_MAPPING, workbook_path=None):
    area = "CRID update regression (Section 33)"
    same_file = old == new
    if same_file:
        c1 = make_check("REG-01", area, "New release has a higher version than the old release", SKIPPED,
                        "old and new are identical (self-check)")
    elif old["crid_version"] == new["crid_version"] or _vkey(new["crid_version"]) < _vkey(old["crid_version"]):
        c1 = make_check("REG-01", area, "New release has a higher version than the old release", FAIL,
                        f"old={old['crid_version']}; new={new['crid_version']}")
    else:
        c1 = make_check("REG-01", area, "New release has a higher version than the old release", PASS,
                        f"{old['crid_version']} -> {new['crid_version']}")
    integrity = tc.crid_integrity_checks(new, workbook_path)
    bad = [c["check_id"] for c in integrity if c["status"] == FAIL]
    checks = [c1, make_check("REG-02", area, "New release passes CRID integrity checks", PASS if not bad else FAIL,
                             f"failed={bad}")]
    try:
        mapping = load_mapping(mapping_path, new)
    except MappingError as err:
        checks.append(make_check("REG-03", area, "Mapping IDs exist and are ACTIVE in the new release", FAIL, str(err)))
        for cid in ("REG-04", "REG-05", "REG-06"):
            checks.append(make_check(cid, area, "Skipped: mapping invalid for the new release", SKIPPED, ""))
        diff = diff_releases(old, new)
        checks.append(make_check("REG-07", area, "Material changes are documented", PASS, _diff_text(diff)))
        return checks, diff, []
    ref = {c["check_id"]: c for c in tc.reference_checks(new, mapping, cases)}
    checks.append(make_check("REG-03", area, "Mapping IDs exist and are ACTIVE in the new release",
                             ref["REF-01"]["status"], ref["REF-01"]["detail"]))
    sel, rows = tc.selection_checks(cases, new, mapping)
    sel = {c["check_id"]: c for c in sel}
    checks.append(make_check("REG-04", area, "Direct mappings still work (recomputed = stored = actual)",
                             sel["SEL-01"]["status"], sel["SEL-01"]["detail"]))
    checks.append(make_check("REG-05", area, "Expected direct CRID knowledge is still supplied",
                             sel["SEL-02"]["status"], sel["SEL-02"]["detail"]))
    probes = tc.run_probes(cases, new, mapping, log_path) + vp_probe_rows(new, mapping, log_path)
    summary = tc.probe_summary(probes)
    checks.append(make_check("REG-06", area, "Structured output validation still behaves as expected (JE cases + VP control)",
                             PASS if summary["failed"] == 0 else FAIL,
                             f"{summary['passed']}/{summary['applicable']} probes as expected"))
    diff = diff_releases(old, new)
    checks.append(make_check("REG-07", area, "Material changes are documented", PASS, _diff_text(diff)))
    changes = []
    try:
        old_map = load_mapping(mapping_path, old)
        for c in cases:
            before = select_context(c.transaction, old, old_map)["crid_ids"]
            after = select_context(c.transaction, new, mapping)["crid_ids"]
            if before != after:
                changes.append({"case_id": c.case_id, "supplied_before": before, "supplied_after": after})
    except MappingError:
        pass
    return checks, diff, changes


def _diff_text(d):
    return (f"{len(d['added'])} added, {len(d['modified'])} modified, {len(d['deprecated'])} deprecated, "
            f"{d['unchanged']} unchanged")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    opt = lambda name: args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None  # noqa: E731
    from src.knowledge_selection.direct_mapping import DEFAULT_RELEASE
    try:
        if "--update-manifest" in args:
            _, state = update_manifest(DEFAULT_RELEASE, opt("--reason"), opt("--previous"))
            print(f"Release manifest: {state} ({MANIFEST_PATH})")
            return 0
        if "--regress" in args:
            old = json.loads(Path(opt("--old")).read_text(encoding="utf-8"))
            new = json.loads(Path(opt("--new")).read_text(encoding="utf-8"))
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                checks, diff, changes = regression_checks(old, new, load_cases(), Path(tmp) / "p.jsonl",
                                                          workbook_path=DEFAULT_INPUT)
            for c in checks:
                print(f"[{c['status']}] {c['check_id']} {c['description']} - {c['detail']}")
            print(f"Changes: {_diff_text(diff)}; cases whose supplied CRID set changed: {len(changes)}")
            return 2 if any(c["status"] == FAIL for c in checks) else 0
        print(__doc__)
        return 1
    except (RegressionError, CaseError, OSError, TypeError, json.JSONDecodeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
