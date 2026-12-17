"""Locate and verify a named NBA research artifact."""

import json
import re

from scripts.nba_archive_snapshot import file_sha


def version_path(root, regime, version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Version must be a simple name, e.g. season-v1')
    return (root / 'nba-models' / regime / version).resolve()


def artifact_hashes(path):
    files = sorted(p for p in path.iterdir() if p.name != 'manifest.json')
    if not files or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Invalid model version contents')
    return {p.name: file_sha(p) for p in files}


def read_manifest(path, regime, version):
    manifest = json.loads((path / 'manifest.json').read_bytes())
    if (not isinstance(manifest, dict)
            or (manifest.get('format'), manifest.get('version'), manifest.get('regime')) != (1, version, regime)
            or not isinstance(manifest.get('models'), dict) or manifest.get('files') != artifact_hashes(path)):
        raise ValueError('Model version identity or artifact checksum mismatch')
    return manifest
