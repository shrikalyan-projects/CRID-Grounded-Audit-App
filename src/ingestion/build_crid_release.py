"""Build a validated candidate release, never publish or overwrite a release."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.ingestion.load_crid import DEFAULT_INPUT, CridIngestionError, load_crid
from src.ingestion.validate_crid import validate_release


def build_candidate(input_path, version, output_dir):
    if not re.fullmatch(r'\d+\.\d+', version):
        raise ValueError('Version must look like 0.1')
    release = load_crid(input_path, version)
    result = validate_release(release, input_path)
    if not result['valid'] or any(c['status'] != 'PASS' for c in result['checks']):
        raise ValueError(f"Candidate validation failed: {result['errors']}")
    output_dir = Path(output_dir)
    if output_dir.resolve() == (ROOT / 'data/processed').resolve():
        raise ValueError('Use a separate candidate directory, not data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'crid_v{version}.json'
    payload = json.dumps(release, ensure_ascii=False, indent=2)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload)
    return path, len(result['review_flags'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--version', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output_dir.resolve() == (ROOT / 'data/processed').resolve():
            raise ValueError('Use a separate candidate directory, not data/processed')
        path, flags = build_candidate(args.input, args.version, args.output_dir)
        print(f'Candidate: {path}; unresolved review flags: {flags}')
        print('Not published. Research-team approval and existing regression/manifest workflow required.')
        return 0
    except (OSError, ValueError, CridIngestionError, KeyError, TypeError, AttributeError) as err:
        print(f'ERROR: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
