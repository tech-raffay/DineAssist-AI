"""Download the large transformer checkpoints from a GitHub release and verify them.

DistilBERT (~268 MB) and RoBERTa (~499 MB) are too large for a normal Git commit,
so they are attached as assets to the GitHub release. This script downloads them
into saved_models/baselines/ and checks each file's SHA-256 against
saved_models/weights_manifest.json, so a corrupted or different file is rejected.

Usage:
    python scripts/download_weights.py --repo OWNER/REPO --tag v1.0-lab3
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'saved_models/weights_manifest.json'
LARGE = ('distilbert', 'roberta')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest.with_suffix('.part')
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length', 0))
        done = 0
        while chunk := r.read(1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f'\r  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB', end='', flush=True)
    print()
    tmp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', required=True, help='GitHub repository as OWNER/REPO')
    p.add_argument('--tag', default='v1.0-lab3', help='Release tag that holds the weight files')
    a = p.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    for name in LARGE:
        entry = manifest[name]
        dest = ROOT / entry['filename']
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha256(dest) == entry['sha256']:
            print(f'{dest.name}: already present and verified')
            continue
        url = f'https://github.com/{a.repo}/releases/download/{a.tag}/{dest.name}'
        print(f'Downloading {url}')
        download(url, dest)
        if sha256(dest) != entry['sha256']:
            dest.unlink()
            sys.exit(f'ERROR: checksum mismatch for {dest.name}; file removed.')
        print(f'{dest.name}: checksum verified')


if __name__ == '__main__':
    main()
