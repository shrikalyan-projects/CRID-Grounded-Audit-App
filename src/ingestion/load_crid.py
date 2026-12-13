"""Phase 2 - CRID ingestion.

Reads the CRID workbook (sheet "Sheet2") and writes data/processed/crid_v<version>.json.
  * extracts ONLY the indicator tables (JE-xx, VP-xx rows)
  * keeps every source value EXACTLY as written (no trimming, no rewording)
  * reads the "Evidence Assessment JE / VP" tables separately and attaches them to
    indicators (they are never treated as indicators)
  * flags anything inconsistent/ambiguous for review without changing it

Run from the project root (Windows):  python src\\ingestion\\load_crid.py
Options: --version 0.1   --input data\\raw\\CRID_MASTER.xlsx
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "CRID_MASTER.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
SHEET_NAME = "Sheet2"

INDICATOR_HEADERS = ["Indicator ID", "Indicator Name", "Risk Category", "Definition",
                     "Audit Rationale", "Fraud Rationale", "Source/Citation", "Notes"]
EVIDENCE_HEADERS = ["Indicator", "Evidence Strength", "Source Type"]
FIELD_NAMES = ["indicator_id", "indicator_name", "risk_category", "definition",
               "audit_rationale", "fraud_rationale", "source_citation", "notes"]
REQUIRED_FIELDS = ["indicator_id", "indicator_name", "risk_category", "definition",
                   "audit_rationale", "source_citation"]
ID_PATTERN = re.compile(r"^([A-Z]{2})-(\d+)$")
PREFIX_TO_DOMAIN = {"JE": "journal_entry", "VP": "vendor_payment"}
MAX_COLUMN = 8  # A..H


def _key(text):
    """Matching key: ignore case and spaces (never used to change values)."""
    return "".join(str(text).split()).casefold()


# Evidence names that differ from the indicator name. Linking aid only; every link
# made through this map is flagged for research-team review.
MANUAL_EVIDENCE_LINKS = {
    _key("After-Hours Postings"): ["JE-01"],
    _key("Weekend / Holiday Postings"): ["JE-01"],
    _key("Period-End Postings"): ["JE-02"],
    _key("Super / Privileged Users"): ["JE-06", "JE-08"],
    _key("Shared / Generic Accounts"): ["JE-09"],
    _key("Round-Dollar Entries"): ["JE-13"],
    _key("Top-Side Journal Entries"): ["JE-15"],
}


class CridIngestionError(Exception):
    """A problem that stops ingestion; the message is shown to the user."""


def _is_blank(v):
    return v is None or (isinstance(v, str) and v.strip() == "")


def _text(v):
    return "" if v is None else str(v).strip()


def _flag(flags, severity, ftype, detail, indicator_ids=None, sheet_rows=None):
    flags.append({"severity": severity, "type": ftype, "indicator_ids": indicator_ids or [],
                  "sheet_rows": sheet_rows or [], "detail": detail})


def _check_headers(n, row, expected):
    found = [_text(v) for v in row[:len(expected)]]
    if found != expected:
        raise CridIngestionError(f"Unexpected columns at row {n} of sheet '{SHEET_NAME}'.\n"
                                 f"  Expected: {expected}\n  Found:    {found}")


def open_sheet(input_path, sheet_name=SHEET_NAME):
    input_path = Path(input_path)
    if not input_path.exists():
        raise CridIngestionError(f"CRID file not found: {input_path}\n"
                                 f"  Put it at data\\raw\\CRID_MASTER.xlsx or pass --input <path>.")
    if input_path.suffix.lower() != ".xlsx":
        raise CridIngestionError(f"Expected an .xlsx file, got: {input_path.name}")
    try:
        wb = load_workbook(input_path, data_only=True)
    except (InvalidFileException, OSError, KeyError, ValueError) as err:
        raise CridIngestionError(f"Could not open '{input_path.name}' as Excel: {err}")
    except Exception as err:
        raise CridIngestionError(f"Could not read '{input_path.name}': {err}")
    if sheet_name not in wb.sheetnames:
        raise CridIngestionError(f"Sheet '{sheet_name}' not found in {input_path.name}. "
                                 f"Sheets present: {wb.sheetnames}")
    return wb[sheet_name]


def parse_sheet(sheet):
    """Return (indicators, evidence_rows, scale_legend, flags)."""
    rows = [list(r) for r in sheet.iter_rows(values_only=True)]
    flags = []
    for n, row in enumerate(rows, start=1):
        if any(i >= MAX_COLUMN and not _is_blank(v) for i, v in enumerate(row)):
            raise CridIngestionError(f"Unexpected data beyond column H at row {n}; "
                                     f"the sheet layout has changed.")

    indicators, evidence_rows, legend = [], [], {}
    state, ev_domain = None, None  # state: None | indicators | evidence_title | evidence

    for n, row in enumerate(rows, start=1):
        row = (row + [None] * MAX_COLUMN)[:MAX_COLUMN]
        if all(_is_blank(v) for v in row):
            state = None
            continue
        first = _text(row[0])

        if first == "Indicator ID":
            _check_headers(n, row, INDICATOR_HEADERS)
            state = "indicators"
            continue
        if first.startswith("Evidence Assessment"):
            ev_domain = PREFIX_TO_DOMAIN.get(first.split()[-1])
            if ev_domain is None:
                _flag(flags, "error", "UNRECOGNISED_EVIDENCE_SECTION",
                      f"Unknown evidence section title: '{first}'", sheet_rows=[n])
            state = "evidence_title"
            continue
        if first == "Indicator" and state == "evidence_title":
            _check_headers(n, row, EVIDENCE_HEADERS)
            state = "evidence"
            if not _is_blank(row[5]):
                legend.setdefault(ev_domain, []).append({"sheet_row": n, "text": row[5]})
            continue
        if state is None and all(_is_blank(v) for v in row[1:]):
            continue  # section title row, e.g. "Journal Entry Indicators"

        if state == "indicators":
            if not ID_PATTERN.match(first):
                _flag(flags, "error", "UNRECOGNISED_ROW",
                      f"Row in indicator table does not start with an ID like 'JE-01': '{first}'",
                      sheet_rows=[n])
                continue
            rec = dict(zip(FIELD_NAMES, row))  # exact source values
            rec["_sheet_row"] = n
            indicators.append(rec)
        elif state == "evidence":
            if not _is_blank(row[5]):
                legend.setdefault(ev_domain, []).append({"sheet_row": n, "text": row[5]})
            if any(not _is_blank(row[i]) for i in (3, 4, 6, 7)):
                _flag(flags, "review", "EVIDENCE_ROW_EXTRA_CELLS",
                      "Evidence row has content outside columns A-C and the column F legend.",
                      sheet_rows=[n])
            evidence_rows.append({"domain": ev_domain, "source_row_name": row[0],
                                  "evidence_strength": row[1], "source_type": row[2],
                                  "sheet_row": n})
        else:
            _flag(flags, "error", "UNRECOGNISED_ROW",
                  f"Row outside any known table: '{first}'", sheet_rows=[n])

    if not indicators:
        raise CridIngestionError(f"No indicator table found in sheet '{SHEET_NAME}' "
                                 f"(expected a header row starting with 'Indicator ID').")
    return indicators, evidence_rows, legend, flags


def check_indicators(indicators, flags):
    seen = {}
    for rec in indicators:
        rid, row = _text(rec["indicator_id"]), rec["_sheet_row"]
        prefix = ID_PATTERN.match(rid).group(1)
        if prefix not in PREFIX_TO_DOMAIN:
            _flag(flags, "error", "UNKNOWN_ID_PREFIX",
                  f"ID prefix '{prefix}' is not a known CRID domain.", [rid], [row])
        if rid in seen:
            _flag(flags, "error", "DUPLICATE_ID",
                  f"{rid} appears in rows {seen[rid]} and {row}.", [rid], [seen[rid], row])
        seen.setdefault(rid, row)
        for field in REQUIRED_FIELDS:
            if _is_blank(rec[field]):
                _flag(flags, "error", "MISSING_REQUIRED_FIELD",
                      f"{rid}: required field '{field}' is empty.", [rid], [row])


def link_evidence(indicators, evidence_rows, flags):
    by_domain = {}
    for rec in indicators:
        prefix = ID_PATTERN.match(_text(rec["indicator_id"])).group(1)
        by_domain.setdefault(PREFIX_TO_DOMAIN.get(prefix), []).append(rec)
        rec["evidence_assessment"] = []

    for ev in evidence_rows:
        cands = by_domain.get(ev["domain"], [])
        name_key = _key(ev["source_row_name"])
        linked = [c for c in cands if _key(c["indicator_name"]) == name_key]
        method = "exact_name_match"
        if not linked:
            wanted = MANUAL_EVIDENCE_LINKS.get(name_key, [])
            linked = [c for c in cands if _text(c["indicator_id"]) in wanted]
            method = "manual_name_map"
        if not linked:
            _flag(flags, "review", "UNLINKED_EVIDENCE_ROW",
                  f"Evidence row '{ev['source_row_name']}' matches no indicator.",
                  sheet_rows=[ev["sheet_row"]])
            continue

        ids = [_text(c["indicator_id"]) for c in linked]
        if method == "manual_name_map":
            _flag(flags, "review", "MANUAL_EVIDENCE_LINK",
                  f"Evidence row '{ev['source_row_name']}' does not match an indicator name; "
                  f"linked by manual map to {ids}. Please confirm.", ids, [ev["sheet_row"]])
        if len(ids) > 1:
            _flag(flags, "review", "SHARED_EVIDENCE_ROW",
                  f"One evidence row ('{ev['source_row_name']}', strength "
                  f"{ev['evidence_strength']!r}) applies to several indicators {ids}. "
                  f"Not split or modified.", ids, [ev["sheet_row"]])
        if _text(ev["evidence_strength"]) not in {"1", "2", "3", "4", "5"}:
            _flag(flags, "review", "EVIDENCE_STRENGTH_INVALID",
                  f"Evidence strength {ev['evidence_strength']!r} is not 1-5 "
                  f"(row '{ev['source_row_name']}').", ids, [ev["sheet_row"]])

        entry = {"source_row_name": ev["source_row_name"],
                 "evidence_strength": ev["evidence_strength"],
                 "source_type": ev["source_type"],
                 "sheet_row": ev["sheet_row"], "link_method": method}
        for c in linked:
            c["evidence_assessment"].append(dict(entry))

    for rec in indicators:
        rid, items = _text(rec["indicator_id"]), rec["evidence_assessment"]
        if not items:
            _flag(flags, "review", "NO_EVIDENCE_ROW",
                  f"{rid} has no evidence-assessment row.", [rid], [rec["_sheet_row"]])
        elif len(items) > 1:
            strengths = [i["evidence_strength"] for i in items]
            differ = len({_text(s) for s in strengths}) > 1
            _flag(flags, "review", "MULTIPLE_EVIDENCE_ROWS",
                  f"{rid} has {len(items)} evidence rows "
                  f"({[i['source_row_name'] for i in items]}) with strengths {strengths}"
                  f"{' - values differ' if differ else ''}. Not resolved.",
                  [rid], [i["sheet_row"] for i in items])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_crid(input_path=DEFAULT_INPUT, version="0.1", sheet_name=SHEET_NAME):
    """Read the workbook and return the release as a dictionary."""
    sheet = open_sheet(input_path, sheet_name)
    indicators, evidence_rows, legend, flags = parse_sheet(sheet)
    check_indicators(indicators, flags)
    link_evidence(indicators, evidence_rows, flags)

    records, ws_count = [], 0
    for rec in indicators:
        rid = _text(rec["indicator_id"])
        out = {"domain": PREFIX_TO_DOMAIN.get(ID_PATTERN.match(rid).group(1))}
        for field in FIELD_NAMES:
            v = rec[field]
            ws_count += isinstance(v, str) and v != v.strip()
            out[field] = v  # exact source value
        out.update({
            "evidence_assessment": rec["evidence_assessment"],
            # Empty in v0.1 on purpose: no audit guidance is invented.
            "control_objective": [], "risk_increasing_context": [],
            "risk_reducing_context": [], "evidence_to_examine": [],
            "status": "ACTIVE", "introduced_version": version,
            "last_modified_version": version, "deprecated_version": None,
            "source_sheet_row": rec["_sheet_row"],
        })
        records.append(out)

    counts = {"total_indicators": len(records), "evidence_rows": len(evidence_rows)}
    for d in PREFIX_TO_DOMAIN.values():
        counts[d] = sum(1 for r in records if r["domain"] == d)

    p = Path(input_path)
    try:
        shown = p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        shown = str(p)
    return {
        "crid_version": version,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"file": shown, "sheet": sheet_name, "sha256": _sha256(p)},
        "counts": counts,
        "source_stats": {"text_fields_with_leading_or_trailing_whitespace": ws_count},
        "evidence_strength_scale": legend,
        "review_flags": flags,
        "records": records,
    }


def write_release(release, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"crid_v{release['crid_version']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(release, f, ensure_ascii=False, indent=2)
    return out_path


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # avoid Windows console encoding errors
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Convert CRID Excel (Sheet2) to JSON.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="path to CRID_MASTER.xlsx")
    parser.add_argument("--version", default="0.1", help="CRID release version, e.g. 0.1")
    args = parser.parse_args(argv)
    if not re.match(r"^\d+\.\d+$", args.version):
        print(f"ERROR: --version must look like 0.1 (got '{args.version}').", file=sys.stderr)
        return 1
    try:
        release = load_crid(args.input, args.version)
    except CridIngestionError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    out_path = write_release(release)
    c, flags = release["counts"], release["review_flags"]
    errors = [f for f in flags if f["severity"] == "error"]
    print(f"Wrote {out_path}")
    print(f"Indicators: {c['total_indicators']} (journal_entry {c['journal_entry']}, "
          f"vendor_payment {c['vendor_payment']}); evidence rows: {c['evidence_rows']}")
    print(f"Flags: {len(errors)} error(s), {len(flags) - len(errors)} for review")
    for f in flags:
        print(f"  [{f['severity']}] {f['type']} ({','.join(f['indicator_ids']) or '-'}): {f['detail']}")
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
