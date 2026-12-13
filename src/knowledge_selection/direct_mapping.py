"""Phase 3 - direct deterministic mapping: transaction signal -> CRID record.

Mappings live in config/crid_mapping.csv (not in code). Only rows with
status ACTIVE are used; PROPOSED rows are ignored until approved by the research team.
Direct matches are mandatory inclusions (no ranking, no Top-K).

Quick check (project root):
    python src\\knowledge_selection\\direct_mapping.py after_hours_posting manual_je
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAPPING = PROJECT_ROOT / "config" / "crid_mapping.csv"
DEFAULT_RELEASE = PROJECT_ROOT / "data" / "processed" / "crid_v0.1.json"
MAPPING_COLUMNS = ["signal", "crid_id", "status", "note"]
VALID_STATUS = {"ACTIVE", "PROPOSED"}


class MappingError(Exception):
    """A problem with the mapping file or CRID release (message shown to user)."""


def load_release(path=DEFAULT_RELEASE):
    """Return the CRID release JSON as a dict."""
    path = Path(path)
    if not path.exists():
        raise MappingError(f"CRID release not found: {path}. Run Phase 2 ingestion first.")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as err:
        raise MappingError(f"CRID release is not valid JSON: {err}")


def load_mapping(path=DEFAULT_MAPPING, release=None):
    """Read and validate the mapping CSV. Returns a list of row dicts."""
    path = Path(path)
    if not path.exists():
        raise MappingError(f"Mapping file not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MAPPING_COLUMNS:
            raise MappingError(f"Unexpected columns in {path.name}: expected "
                               f"{MAPPING_COLUMNS}, found {reader.fieldnames}")
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in reader]

    known_ids = {r["indicator_id"].strip() for r in release["records"]} if release else None
    seen = set()
    for n, row in enumerate(rows, start=2):  # line 1 is the header
        row["signal"] = row["signal"].lower()
        if not row["signal"] or not row["crid_id"]:
            raise MappingError(f"{path.name} line {n}: signal and crid_id are required.")
        if row["status"] not in VALID_STATUS:
            raise MappingError(f"{path.name} line {n}: status must be one of "
                               f"{sorted(VALID_STATUS)}, got '{row['status']}'.")
        if known_ids is not None and row["crid_id"] not in known_ids:
            raise MappingError(f"{path.name} line {n}: {row['crid_id']} is not in the CRID release.")
        pair = (row["signal"], row["crid_id"])
        if pair in seen:
            raise MappingError(f"{path.name} line {n}: duplicate mapping {pair}.")
        seen.add(pair)
    return rows


def select_direct(signals, release, mapping):
    """Return the CRID records directly mapped from the given signal names.

    Result keys:
      crid_ids          sorted, de-duplicated IDs from ACTIVE mappings
      records           the full CRID records for those IDs (unchanged)
      matched           [{signal, crid_id}] for ACTIVE mappings used
      inactive_signals  signals that only have PROPOSED (inactive) mappings
      unknown_signals   signals with no mapping at all
    """
    by_id = {r["indicator_id"].strip(): r for r in release["records"]
             if r.get("status") == "ACTIVE"}
    matched, inactive, unknown, ids = [], [], [], set()

    for signal in dict.fromkeys(s.strip().lower() for s in signals):  # unique, keep order
        rows = [m for m in mapping if m["signal"] == signal]
        active = [m for m in rows if m["status"] == "ACTIVE" and m["crid_id"] in by_id]
        if active:
            for m in active:
                matched.append({"signal": signal, "crid_id": m["crid_id"]})
                ids.add(m["crid_id"])
        elif rows:
            inactive.append(signal)
        else:
            unknown.append(signal)

    return {"crid_ids": sorted(ids), "records": [by_id[i] for i in sorted(ids)],
            "matched": matched, "inactive_signals": inactive, "unknown_signals": unknown}


def main(argv=None):
    signals = sys.argv[1:] if argv is None else argv
    if not signals:
        print("Usage: python src\\knowledge_selection\\direct_mapping.py <signal> [<signal> ...]")
        return 1
    try:
        release = load_release()
        result = select_direct(signals, release, load_mapping(release=release))
    except MappingError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("CRID IDs:", result["crid_ids"])
    print("Matched:", result["matched"])
    print("Inactive (proposed only):", result["inactive_signals"])
    print("Unknown:", result["unknown_signals"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
