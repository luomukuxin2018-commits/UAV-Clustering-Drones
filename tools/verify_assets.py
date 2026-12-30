'''Check local data archives, and optionally install the requested files without replacing existing content.'''
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PACKS = ("01-static", "02-dynamic-main", "03-dynamic-additional", "04-r1", "05-r2")
INVALID = re.compile(r'[\\:*?"<>|\x00-\x1f]')


def relative(name):
    parts = name.split("/")
    if any(p in {"", ".", ".."} or INVALID.search(p) or p.endswith((" ", ".")) or
           re.fullmatch(r"CON|NUL|PRN|AUX|COM\d|LPT\d", p.split(".")[0], re.I) for p in parts):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return PurePosixPath(name)


def small_subset(path):
    '''Exactly the inputs needed for validate_tables.py without --check-logs.'''
    if path.name in {"compliance_runs.csv", "static_summary.csv"} and path.parent.name == "offline":
        return True
    if path.name in {"motion_size_paired_bootstrap.csv", "unit_methods.csv"} and path.parent.name == "all":
        return True
    if path.name == "tr_rebuild_metadata_tasks.csv":
        return True
    if path.parent.name == "summary":
        return (path.parent.parent.name[:3], path.name) in {
            ("Q51", "formal.json"), ("Q53", "formal.json"),
            ("Q54", "static.json"), ("Q65", "q65.json")
        }
    if path.name == "timing.csv" and path.parent.name == "R1_本地补充实验_20261221":
        return True
    if path.parts[0] == "R1_闭环与400架压力_本地补实验_20261221":
        return path.name == "stress_windows.csv" or (
            "stress_raw" in path.parts and path.parent.name.startswith("M2-")
            and re.fullmatch(r"(TRrs|LRc)_(base|strong)\.json\.gz", path.name))
    return False


def file_hash(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def manifest(path):
    entries = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            digest, name = line.rstrip("\r\n").split("  ", 1)
            if name in entries or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"Duplicate or invalid checksum entry: {name}")
            relative(name)
            entries[name] = digest
    if not entries:
        raise ValueError(f"Empty manifest: {path}")
    return entries


def destination(root, member):
    dest = root.joinpath(*member.parts)
    if not dest.resolve().is_relative_to(root) or dest.is_symlink():
        raise ValueError(f"Unsafe destination: {dest}")
    return dest


def process(assets, pack, root, mode, names):
    archive = assets / f"{pack}.zip"
    expected = manifest(assets / f"{pack}.sha256")
    install = []
    with zipfile.ZipFile(archive) as z:
        files = [x for x in z.infolist() if not x.is_dir()]
        if len(files) != len(expected) or {x.filename for x in files} != set(expected):
            raise ValueError(f"File list mismatch for {archive}")
        for info in files:
            name = info.filename
            path = relative(name)
            if stat.S_ISLNK(info.external_attr >> 16) or name.casefold() in names:
                raise ValueError(f"Duplicate name or symlink: {name}")
            names.add(name.casefold())
            with z.open(info) as f:
                if file_hash(f) != expected[name]:
                    raise ValueError(f"Checksum mismatch in {archive}: {name}")
            if mode == "all" or (mode == "tables" and small_subset(path)):
                dest = destination(root, path)
                if dest.exists():
                    with dest.open("rb") as f:
                        if file_hash(f) != expected[name]:
                            raise FileExistsError(f"Refusing to overwrite a different file: {dest}")
                else:
                    install.append((info, path))
        # Start writing only after the whole selected pack has passed its checksum check.
        for info, path in install:
            dest = destination(root, path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as source, dest.open("xb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
        print(f"{pack}: verified {len(files)} files. Extracted {len(install)}.", flush=True)
    return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path, help="Directory of matching ZIP and .sha256 pairs")
    p.add_argument("--pack", choices=PACKS, action="append", help="Process one named pack (repeatable)")
    p.add_argument("--extract", choices=("all", "tables"), help="Omit to verify without writing any file")
    p.add_argument("--dest", type=Path, default=HERE.parent / "reproduction")
    args = p.parse_args()
    packs = args.pack or PACKS
    if len(set(packs)) != len(packs):
        p.error("Specify each data pack only once.")
    names = set()
    count = sum(process(args.assets, pack, args.dest.resolve(), args.extract, names) for pack in packs)
    print(f"Checked {count} files in {len(packs)} archive(s).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(f"Data check failed: {exc}")
