"""Read-only validation of CRID releases using existing integrity checks."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.evaluation.technical_checks import crid_integrity_checks
from src.evaluation.crid_regression import reconcile_workbook, manifest_check
from src.ingestion.load_crid import DEFAULT_INPUT


def validate_release(release, workbook_path=None):
    """Return technical errors and unresolved review flags without mutation."""
    errors = []
    flags = release['review_flags']
    if not isinstance(flags, list) or not release['records']:
        raise ValueError('Expected review flags and nonempty records')
    checks = crid_integrity_checks(release, workbook_path)
    if workbook_path is not None:
        checks += reconcile_workbook(release, workbook_path)
    errors.extend(c['check_id'] for c in checks if c['status'] == 'FAIL')
    errors.extend(f['type'] for f in flags if f['severity'] != 'review')
    for record in release['records']:
        prefix = record['indicator_id'].strip().split('-')[0]
        if record.get('domain') != {'JE': 'journal_entry', 'VP': 'vendor_payment'}.get(prefix):
            errors.append('DOMAIN_MISMATCH')
    return {'valid': not errors, 'errors': errors, 'checks': checks,
            'review_flags': [f for f in flags if f['severity'] == 'review']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=ROOT / 'data/processed/crid_v0.1.json')
    parser.add_argument('--workbook', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/crid_release_manifest.json')
    args = parser.parse_args(argv)
    try:
        result = validate_release(json.loads(args.release.read_text(encoding='utf-8')), args.workbook)
        check = manifest_check(args.release, args.manifest)
        result['checks'].append(check)
        if check['status'] == 'FAIL':
            result['errors'].append(check['check_id'])
            result['valid'] = False
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 2 if not result['valid'] or check['status'] == 'FAIL' else (0 if all(c['status'] == 'PASS' for c in result['checks']) else 3)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        print(f'ERROR: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
