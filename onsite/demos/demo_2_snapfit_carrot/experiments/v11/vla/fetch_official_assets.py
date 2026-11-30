"""Fetch the official X2Real G-gripper USD used by the Demo 2 simulation.

The public asset bundle is published as versioned tar shards on Hugging Face
(``x-square-robot/x2real-assets``). Only one 95 MB robot file is needed, so this
script downloads a single shard, extracts that member, verifies both the shard
and the member against the published SHA-256 values, and caches it locally.

    python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.fetch_official_assets

The default destination is ``<repo>/.cache/snapfit-assets/ex001_6r.usd`` and is
ignored by git. Pass ``--dest`` to put it elsewhere, or point the simulation at
an existing file with ``--usd`` / ``SNAPFIT_USD``.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import urllib.request

REPO = "x-square-robot/x2real-assets"
MEMBER = "simready/robots/ex001/v00.05.05/ex001_6r.usd"
MEMBER_SHA = "8e263854dcb0b7e1c2fb08ccf831488d1722543f01e629e4fafa7e8098caacb4"
MEMBER_BYTES = 99_547_546
SHARD = "shards/assets-107-of-107.tar"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
ROOT = Path(__file__).resolve().parents[5]
DEFAULT_DEST = ROOT / ".cache" / "snapfit-assets" / "ex001_6r.usd"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shard_sha(shard):
    with urllib.request.urlopen(f"{BASE}/upload-manifest.json", timeout=60) as response:
        manifest = json.load(response)
    for entry in manifest["shards"]:
        if entry["path"] == shard:
            return entry["sha256"]
    raise ValueError(f"{shard} is not listed in the published upload manifest")


def download(url, path, expected_bytes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
        while chunk := response.read(1 << 20):
            stream.write(chunk)
    if expected_bytes is not None and partial.stat().st_size != expected_bytes:
        raise ValueError(f"Short download: {partial.stat().st_size} of {expected_bytes} bytes")
    partial.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    dest = args.dest.expanduser().resolve()

    if dest.is_file() and not args.force:
        if sha256(dest) == MEMBER_SHA:
            print(f"Official G-gripper USD already cached: {dest}")
            print(f"SHA-256 {MEMBER_SHA} verified")
            return 0
        print(f"Cached file hash mismatch, re-downloading: {dest}")

    expected_shard = shard_sha(SHARD)
    archive = dest.parent / Path(SHARD).name
    if not archive.is_file() or args.force:
        print(f"Downloading {SHARD} ...", flush=True)
        download(f"{BASE}/{SHARD}", archive)
    got = sha256(archive)
    if got != expected_shard:
        archive.unlink(missing_ok=True)
        raise SystemExit(f"Shard hash mismatch: expected {expected_shard}, got {got}")

    print(f"Extracting {MEMBER} ...", flush=True)
    with tarfile.open(archive) as tar:
        member = tar.getmember(MEMBER)
        source = tar.extractfile(member)
        if source is None:
            raise SystemExit(f"{MEMBER} is not a regular file in {SHARD}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as out:
            while chunk := source.read(1 << 20):
                out.write(chunk)
    size = tmp.stat().st_size
    if size != MEMBER_BYTES:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Extracted size mismatch: {size} of {MEMBER_BYTES} bytes")
    got = sha256(tmp)
    if got != MEMBER_SHA:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"USD hash mismatch: expected {MEMBER_SHA}, got {got}")
    tmp.replace(dest)

    print(f"Official G-gripper USD ready: {dest}")
    print(f"SHA-256 {MEMBER_SHA} verified ({size:,} bytes)")
    if os.environ.get("SNAPFIT_KEEP_SHARD") != "1":
        archive.unlink(missing_ok=True)
        print("Removed the 478 MB shard archive (set SNAPFIT_KEEP_SHARD=1 to keep it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
