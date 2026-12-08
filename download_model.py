#!/usr/bin/env python3
"""Install a pinned Cohere checkpoint and optionally its official test cases."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    # The Hub exposes SHA-256 for LFS, Git blob IDs for small files.
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def install(model, root, name):
    size, digest = model["files"][name]
    dest = root / name
    if verify(dest, size, digest):
        return
    if dest.exists():
        raise ValueError(f"{dest} differs from the pinned file. Move it aside first.")
    url = f'https://huggingface.co/{model["repo"]}/resolve/{model["revision"]}/{name}'
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {dest}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(["curl", "-fLsS", "--retry", "5", "--connect-timeout", "20",
                        "--speed-time", "90", "--speed-limit", "1024", "-o", str(part), url],
                       check=True)
        if not verify(part, size, digest):
            raise ValueError(f"Corrupt download of {name}")
        part.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=MODELS, default="2b", nargs="?")
    parser.add_argument("--tests", action="store_true", help="include upstream regression fixtures")
    parser.add_argument("-d", "--directory", type=Path)
    args = parser.parse_args()
    model = MODELS[args.size]
    root = args.directory or Path(model["repo"].split("/")[-1])
    names = [name for name in model["files"] if args.tests or not name.startswith("tests/")]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: install(model, root, name), names))
    print("Verified", root)


if __name__ == "__main__":
    main()
