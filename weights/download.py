"""List, download or check selected artifacts using only the Python standard library."""

import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/Streptococcus-pyogenes/ChemFacet/releases/download/"
BLOCK = 1024 * 1024


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest() == row["sha256"]


def download(path, row):
    if path.exists():
        if valid(path, row):
            print(f"Already verified  {path.name}")
            return
        raise ValueError(f"Existing file failed verification at {path}. Move it aside before retrying.")
    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {tmp}")
    start = tmp.stat().st_size if tmp.is_file() else 0
    if start == row["size"] and valid(tmp, row):
        tmp.rename(path)
        return
    version = row.get("release", "v0.1.0")
    request = Request(RELEASE + version + "/" + row["file"], headers={"User-Agent": "ChemFacet-download/0.1.1"})
    if 0 < start < row["size"]:
        request.add_header("Range", f"bytes={start}-")
    with urlopen(request, timeout=120) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                raise ValueError(f"Unexpected resume offset for {path.name}")
            mode = "ab"
        elif response.status == 200:
            mode = "wb"
        else:
            raise ValueError(f"Unexpected response {response.status}")
        with tmp.open(mode) as f:
            for block in iter(lambda: response.read(BLOCK), b""):
                f.write(block)
    if not valid(tmp, row):
        raise ValueError(f"Integrity check failed for {tmp}")
    tmp.rename(path)
    print(f"Verified  {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Asset names or quoted filename patterns")
    parser.add_argument("--directory", type=Path, default=ROOT / "downloads")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Print names and sizes without downloading")
    mode.add_argument("--check", action="store_true", help="Verify local files without using the network")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text("utf-8"))
    rows = {r["file"]: r for r in manifest}
    if len(rows) != len(manifest):
        parser.error("Duplicate asset name")
    selected = {}
    for pattern in args.names or ["*"]:
        matches = [name for name in rows if fnmatch.fnmatchcase(name, pattern)]
        if not matches:
            parser.error(f"No matching asset for {pattern}")
        for name in matches:
            if not name.isascii() or not name.replace("-", "").replace(".", "").replace("_", "").isalnum():
                parser.error("Invalid asset name")
            selected[name] = rows[name]
    if args.list or not args.names and not args.check:
        for name, row in selected.items():
            print(f"{row['size'] / 2**20:9.2f} MiB  {name}")
        print(f"Total {sum(r['size'] for r in selected.values()) / 2**30:.2f} GiB")
        return 0
    if not args.check:
        args.directory.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, row in selected.items():
        path = args.directory / name
        try:
            if args.check:
                if not valid(path, row):
                    raise ValueError(f"Missing or mismatched  {path}")
                print(f"Verified  {name}")
            else:
                print(f"Checking  {name}", flush=True)
                download(path, row)
        except (OSError, HTTPError, ValueError) as exc:
            print(f"{name}  {exc}", file=sys.stderr)
            failed += 1
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
