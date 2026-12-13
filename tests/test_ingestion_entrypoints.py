import pytest
from src.ingestion import build_crid_release as builder
from src.ingestion import validate_crid as validator


def test_domain_mismatch(monkeypatch):
    monkeypatch.setattr(validator, 'crid_integrity_checks', lambda *a: [])
    release = {'records': [{'indicator_id': 'JE-01', 'domain': 'vendor_payment'}], 'review_flags': []}
    assert not validator.validate_release(release)['valid']


def test_review_flag_preserved(monkeypatch):
    monkeypatch.setattr(validator, 'crid_integrity_checks', lambda *a: [])
    flag = {'severity': 'review', 'type': 'UNRESOLVED'}
    release = {'records': [{'indicator_id': 'JE-01', 'domain': 'journal_entry'}], 'review_flags': [flag]}
    result = validator.validate_release(release)
    assert result['valid'] and result['review_flags'] == [flag]


def test_invalid_candidate_not_written(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, 'load_crid', lambda *a: {})
    monkeypatch.setattr(builder, 'validate_release', lambda *a: {'valid': False, 'errors': ['bad']})
    with pytest.raises(ValueError):
        builder.build_candidate('unused', '0.1', tmp_path)
    assert not list(tmp_path.iterdir())


def test_no_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, 'load_crid', lambda *a: {'crid_version': '0.1'})
    monkeypatch.setattr(builder, 'validate_release', lambda *a: {'valid': True, 'checks': [], 'review_flags': []})
    path, _ = builder.build_candidate('unused', '0.1', tmp_path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        builder.build_candidate('unused', '0.1', tmp_path)
    assert path.read_bytes() == before

def test_protected_release_directory(monkeypatch):
    monkeypatch.setattr(builder, 'load_crid', lambda *a: {})
    monkeypatch.setattr(builder, 'validate_release', lambda *a: {
        'valid': True, 'checks': [], 'review_flags': []
    })
    with pytest.raises(ValueError, match='separate candidate directory'):
        builder.build_candidate(
            'unused', '0.2', builder.ROOT / 'data/processed'
        )


def test_manifest_failure(monkeypatch, tmp_path, capsys):
    import json
    path = tmp_path / 'release.json'
    path.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(validator, 'validate_release', lambda *a: {
        'valid': True, 'errors': [],
        'checks': [], 'review_flags': []
    })
    monkeypatch.setattr(validator, 'manifest_check', lambda *a: {
        'check_id': 'MAN-01', 'status': 'FAIL'
    })
    assert validator.main(['--release', str(path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result['valid'] is False
    assert 'MAN-01' in result['errors']