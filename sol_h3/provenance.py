"""Verify packaged source before importing the optional GPU runtime."""
import hashlib
import json
from pathlib import Path

SOURCE = 'sana-sol-engine'
REVISION = '2936c47637380842aaa4a4488fac5006cc542b70'
CONTRACT = 'sana-sol-engine-sol-attn-64-rect-sm120-query-origin-v5'


def _manifest_name(path, source):
    """Return a platform-independent manifest key for a source-tree path."""
    return path.relative_to(source).as_posix()


def _matches_packaged_hash(path, expected):
    """Match exact bytes, or the same text after Git-style CRLF normalization.

    The manifest records the canonical LF bytes committed by this project. Git
    for Windows can materialize tracked text as CRLF depending on the user's
    checkout configuration. Treat only CRLF -> LF as transport normalization;
    every other byte difference remains a hard provenance failure.
    """
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return True
    if b'\r\n' not in data:
        return False
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest() == expected


SOL2_REVISION = "03bd0029455e1295cd9055352c7ea67bc2adfb9d"
SOL2_CONTRACT = "sol-attn2-sm120a-full4-q128-mapped-density-v2"


def verify_sol2_source():
    return _verify("sol2_manifest.json", "sol_attn2", SOL2_REVISION, SOL2_CONTRACT)


def verify_source():
    return _verify("sol_manifest.json", "sol_attn", REVISION, CONTRACT)


def _verify(filename, package, revision, contract):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / filename).read_text(encoding='utf-8'))
    if (
        manifest.get('revision') != revision
        or manifest.get('source') != SOURCE
        or manifest.get('contract') != contract
    ):
        raise RuntimeError('Packaged Sana source identity mismatch')
    source = root / '_vendor' / package
    actual = {_manifest_name(p, source) for p in source.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    expected = set(manifest['files'])
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise RuntimeError(
            'Packaged Sana source file set mismatch: '
            f'missing={missing or []}, unexpected={unexpected or []}'
        )
    mismatches = []
    for name, hashes in manifest['files'].items():
        path = source / name
        if not _matches_packaged_hash(path, hashes['packaged_sha256']):
            mismatches.append({
                'path': name,
                'expected': hashes['packaged_sha256'],
                'actual': hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    if mismatches:
        raise RuntimeError(f'Packaged Sana source hash mismatch: {mismatches}')
    return manifest
