"""Copy and verify the multilingual data from a sibling Fingerprint checkout.

Run from the Fingerprint-Resolution repository root on a machine with both
repositories checked out. The source SHA manifest is tracked in this repo.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def blob_sha(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_data(source: Path, destination: Path, manifest: Path) -> tuple[int, int]:
    source, destination = source.resolve(), destination.resolve()
    copied = verified = 0
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 156:
        raise ValueError(f"Expected 156 source files, got {len(rows)}")
    for row in rows:
        src = (source / row["source_path"]).resolve()
        dst = (destination / row["destination_path"]).resolve()
        if not src.is_relative_to(source) or not dst.is_relative_to(destination):
            raise ValueError("Manifest path escapes a repository")
        if not src.is_file() or src.stat().st_size != int(row["bytes"]):
            raise FileNotFoundError(f"Missing or wrong-sized source: {src}")
        expected = row["git_blob_sha"]
        if blob_sha(src) != expected:
            raise ValueError(f"Source Git blob SHA mismatch: {src}")
        if dst.exists():
            if blob_sha(dst) != expected:
                raise ValueError(f"Destination differs; refusing to overwrite: {dst}")
            verified += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".multilingual-", dir=dst.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            shutil.copyfile(src, tmp)
            if blob_sha(tmp) != expected:
                raise ValueError(f"Copied file SHA mismatch: {dst}")
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
        copied += 1
    return copied, verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("../Fingerprint"))
    parser.add_argument("--destination", type=Path, default=Path("."))
    args = parser.parse_args()
    manifest = args.destination / "Data/multilingual/source_sha_manifest.csv"
    copied, verified = import_data(args.source, args.destination, manifest)
    print(f"Verified 156 multilingual data files: {copied} copied, {verified} already present.")


if __name__ == "__main__":
    main()
