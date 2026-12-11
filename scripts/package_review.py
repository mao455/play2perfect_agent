#!/usr/bin/env python3
"""Archive the complete extant local evidence without dereferencing symlinks.

This does not upload, publish, train, or modify frozen evidence. Run only after
committing the textual review. Every archived file is verified on readback.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import tarfile
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='outputs/final_review_20261212')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = (root / args.out).resolve()
    out.relative_to(root)
    assert out.is_dir(), 'Prepare the textual review first.'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=root), 'Commit the textual review before packaging.'
    archive = out / 'play2perfect_agent_evidence_20261212.tar.gz'
    manifest_path = out / 'archive_manifest.json'
    delivery_path = out / 'delivery.json'
    checksum_path = out / 'archive.sha256'
    bundle = out / 'code.bundle'
    for f in [archive, manifest_path, delivery_path, checksum_path, bundle]:
        assert not f.exists(), f'Refusing to overwrite {f}'
    start = time.monotonic()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    protocol_path = root / 'runs/034_final_freeze/protocol.json'
    protocol = json.loads(protocol_path.read_text())
    for name, expected in protocol['file_sha256'].items():
        assert digest(root / name) == expected, f'Frozen file changed: {name}'
    for item in protocol['checkpoints'].values():
        assert digest(root / item['path']) == item['sha256']
    for name in ['035_final_baseline_n32', '036_final_grasp_only_n32', '038_final_full_learned_retry_n32']:
        run = root / 'runs' / name
        result = json.loads((run / 'results.json').read_text())
        assert result['optimizer_updates'] == 0
        assert [e['env_seed'] for e in result['episodes']] == protocol['seeds']
        assert (run / 'trajectory.npz').is_file()
        assert all((run / f'episode_{i:04d}.mp4').is_file() for i in range(32))
    current_guidance = json.loads((out / 'verification.json').read_text())['guidance_sha256']
    for name, expected in current_guidance.items():
        assert digest(root / name) == expected
    subprocess.run(['git', 'bundle', 'create', str(bundle), '--all'], cwd=root, check=True)
    subprocess.run(['git', 'bundle', 'verify', str(bundle)], cwd=root, check=True, stdout=subprocess.DEVNULL)
    print('Frozen evidence verified; local code bundle created.', flush=True)
    excluded_dirs = {'.git', '__pycache__', '.pytest_cache', '.venv'}
    excluded_paths = {archive, manifest_path, delivery_path, checksum_path, root / 'runs/simulator.lock'}
    paths = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded_dirs)
        parent = Path(directory)
        for name in dirs + sorted(files):
            path = parent / name
            if path in excluded_paths or path.suffix == '.pyc':
                continue
            if path.is_symlink() or path.is_file():
                paths.append(path)
    paths.sort()
    entries = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries.append({'path': relative, 'type': 'symlink', 'target': os.readlink(path)})
        else:
            entries.append({'path': relative, 'type': 'file', 'bytes': path.stat().st_size, 'sha256': digest(path)})
    manifest = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'project_root': str(root), 'code_commit': commit,
        'protocol_sha256': digest(protocol_path), 'frozen_files_checked': len(protocol['file_sha256']),
        'checkpoint_hashes_checked': len(protocol['checkpoints']),
        'scope': 'All extant project/run evidence and vendor assets; no upload. Existing missing records cannot be restored.',
        'exclusions': sorted(excluded_dirs) + ['*.pyc', 'runs/simulator.lock', 'this manifest is added separately', 'archive and post-write receipt/checksum'],
        'portability': 'Original absolute paths and symlink targets retained; existing Isaac environment required. Not a cross-machine turnkey package.',
        'entries': entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'Archiving {len(entries)} entries, {sum(x.get("bytes", 0) for x in entries)} file bytes.', flush=True)
    with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
        for path in paths + [manifest_path]:
            tar.add(path, arcname='play2perfect_agent/' + path.relative_to(root).as_posix(), recursive=False)
    print('Archive written; verifying every member against SHA256/target.', flush=True)
    expected = {'play2perfect_agent/' + e['path']: e for e in entries}
    expected['play2perfect_agent/' + manifest_path.relative_to(root).as_posix()] = {
        'type': 'file', 'sha256': digest(manifest_path), 'bytes': manifest_path.stat().st_size,
    }
    checked = 0
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            entry = expected.pop(member.name)
            if entry['type'] == 'symlink':
                assert member.issym() and member.linkname == entry['target'], member.name
            else:
                with tar.extractfile(member) as f:
                    actual = hashlib.file_digest(f, 'sha256').hexdigest()
                assert actual == entry['sha256'], member.name
            checked += 1
    assert not expected, f'Missing archive members: {len(expected)}'
    archive_sha = digest(archive)
    checksum_path.write_text(f'{archive_sha}  {archive.name}\n')
    delivery = {
        'status': 'complete_local_private_archive', 'uploaded': False, 'code_commit': commit,
        'archive': str(archive), 'archive_bytes': archive.stat().st_size, 'archive_sha256': archive_sha,
        'manifest': str(manifest_path), 'manifest_sha256': digest(manifest_path),
        'archive_members_verified': checked, 'bundle': str(bundle), 'bundle_sha256': digest(bundle),
        'packaging_wall_s': time.monotonic() - start,
        'experiment_cost_scope': 'Packaging is not added to experiment receipts; this measured packaging time is separate.',
        'scope_and_limitations': manifest['scope'] + ' ' + manifest['portability'],
    }
    delivery_path.write_text(json.dumps(delivery, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(delivery, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
