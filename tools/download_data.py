"""Download and verify the data for the v1.0.0 source tree using Python 3.10+."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen
from http.client import HTTPException

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/"
QUICK = "quick-check.zip"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def get_file(dest, name, expected):
    path = dest / name
    if path.is_symlink():
        raise ValueError(f"Refusing a symbolic link: {path}")
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}. Move it aside or use a new --dest.")
        print("Verified existing", name, flush=True)
        return
    print("Downloading", name, flush=True)
    req = Request(BASE + name, headers={"User-Agent": "UAV-Clustering-Drones-v1.0.0"})
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder) / name
        with urlopen(req, timeout=120) as response, tmp.open("xb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if digest(tmp) != expected:
            raise ValueError(f"Download checksum mismatch: {name}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Destination appeared during download: {path}")
        os.rename(tmp, path)
    print("Verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true", help="35 inputs for Tables 2–7 and Figure 8")
    group.add_argument("--full", action="store_true", help="All five archives with checksums and guide")
    parser.add_argument("--dest", type=Path, help="Default: ../quick or ../assets beside the checkout")
    args = parser.parse_args()
    dest = args.dest or ROOT.parent / ("quick" if args.quick else "assets")
    manifest = (ROOT / "docs" / "downloads.sha256").read_text(encoding="utf-8")
    checks = {}
    for row in manifest.splitlines():
        sha, name = row.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", name) or name in checks:
            raise ValueError("Invalid release manifest")
        checks[name] = sha
    if len(checks) != 13 or QUICK not in checks:
        raise ValueError("Incomplete release manifest")
    selected = [n for n in checks if (n == QUICK) == args.quick]
    dest.mkdir(parents=True, exist_ok=True)
    if any(p.name not in selected for p in dest.glob("*.zip")):
        raise ValueError("Use a separate folder for each data set. Change the destination with --dest.")
    for name in selected:
        get_file(dest, name, checks[name])
    print(f"Verified {len(selected)} downloads in {dest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, HTTPException) as error:
        sys.exit(f"Download stopped: {error}. Run again to reuse verified files.")
