"""Audit the checked-in horse images or build a new, group-aware ImageFolder tree."""

import argparse
import hashlib
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

BREEDS = {
    "01": "Akhal-Teke",
    "02": "Appaloosa",
    "03": "Orlov-Trotter",
    "04": "Vladimir-Heavy-Draft",
    "05": "Percheron",
    "06": "Arabian",
    "07": "Friesian",
}
SPLITS = ("train", "val", "test")

# Visually reviewed source stems. See docs/dataset.md for the evidence and limits.
REVIEWED_GROUPS = (
    ("01_001", "01_003"),
    ("01_036", "01_115"),
    ("02_004", "02_009"),
    ("02_018", "02_052"),
    ("02_036", "02_074", "02_085", "02_090", "02_092"),
    ("02_065", "02_084"),
    ("02_076", "02_083"),
    ("07_005", "07_067"),
    ("07_010", "07_049"),
    ("07_026", "07_097"),
)


def _entries(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"Expected a directory, found {directory}")
    for path in sorted(directory.iterdir()):
        if path.is_symlink():
            raise ValueError(f"Refusing symbolic link {path}")
        if path.name != ".DS_Store" or not path.is_file():
            yield path


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inventory(source):
    hashes = {}
    seen = {}
    for path in _entries(source):
        if not path.is_file() or not re.fullmatch(r"0[1-7]_[0-9]+\.png", path.name):
            raise ValueError(f"Unexpected source entry {path}")
        with Image.open(path) as image:
            if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Expected a single PNG image at {path}")
            rgb = image.convert("RGB")
            key = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
        if key in seen:
            raise ValueError(f"Duplicate RGB content in {seen[key]} and {path.name}")
        seen[key] = path.name
        hashes[path.name] = _sha256(path)
    return hashes


def _groups(names):
    for stems in REVIEWED_GROUPS:
        members = [stem + ".png" for stem in stems if stem + ".png" in names]
        if len(members) >= 2:
            yield members


def _validate(dataset, hashes):
    if {p.name for p in _entries(dataset)} != set(SPLITS):
        raise ValueError(f"Expected train, val and test directories under {dataset}")
    counts = {}
    locations = {}
    fingerprint = hashlib.sha256()
    for split in SPLITS:
        counts[split] = {}
        folders = list(_entries(dataset / split))
        if {p.name for p in folders} != set(BREEDS.values()):
            raise ValueError(
                f"Expected all seven breed directories under {dataset / split}"
            )
        for folder in folders:
            files = list(_entries(folder))
            if not files:
                raise ValueError(f"Empty class directory {folder}")
            counts[split][folder.name] = len(files)
            for path in files:
                name = path.name
                if name not in hashes or not path.is_file():
                    raise ValueError(f"Unexpected dataset entry {path}")
                if BREEDS[name[:2]] != folder.name:
                    raise ValueError(f"Wrong breed folder for {path}")
                if name in locations:
                    raise ValueError(
                        f"{name} appears in both {locations[name]} and {split}"
                    )
                if _sha256(path) != hashes[name]:
                    raise ValueError(f"Different bytes from source for {path}")
                locations[name] = split
                relative = path.relative_to(dataset).as_posix()
                fingerprint.update(f"{relative}\t{hashes[name]}\n".encode())
    missing = sorted(hashes.keys() - locations.keys())
    if missing:
        raise ValueError(
            f"Missing {len(missing)} source images, starting with {missing[0]}"
        )
    groups = list(_groups(locations))
    overlaps = [
        {name: locations[name] for name in group}
        for group in groups
        if len({locations[name] for name in group}) > 1
    ]
    return {
        "images": len(hashes),
        "counts": counts,
        "split_sha256": fingerprint.hexdigest(),
        "reviewed_groups": len(groups),
        "group_overlaps": overlaps,
    }


def audit(source, dataset):
    """Validate structure and content, reporting any reviewed groups across splits."""
    return _validate(dataset, _inventory(source))


def _assign(names, rng):
    """Keep historical per-class sizes and allocate reviewed groups before singletons."""
    rng.shuffle(names)
    n = len(names)
    train, val = n * 7 // 10, n * 2 // 10
    if not min(train, val, n - train - val):
        raise ValueError("Each breed requires at least five images")
    remaining = Counter(train=train, val=val, test=n - train - val)
    original = dict(zip(names, remaining.elements()))
    assigned = {}
    for group in sorted(_groups(original), key=len, reverse=True):
        votes = Counter(original[name] for name in group)
        options = [s for s in SPLITS if remaining[s] >= len(group)]
        if not options:
            raise ValueError(
                f"Cannot keep {group} together at the requested split sizes"
            )
        split = max(options, key=votes.__getitem__)
        for name in group:
            assigned[name] = split
        remaining[split] -= len(group)
    for name, split in original.items():
        if name not in assigned and remaining[split]:
            assigned[name] = split
            remaining[split] -= 1
    vacancies = remaining.elements()
    for name in names:
        if name not in assigned:
            assigned[name] = next(vacancies)
    return assigned


def prepare(source, output, seed=42):
    """Publish only a complete, audited split. Existing directories are never reused."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if source.resolve() in output.resolve().parents:
        raise ValueError("Output must be outside the source directory")
    hashes = _inventory(source)
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "split"
        for code, breed in BREEDS.items():
            names = sorted(name for name in hashes if name[:2] == code)
            for name, split in _assign(names, rng).items():
                folder = staged / split / breed
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, folder / name)
        report = _validate(staged, hashes)
        if report["group_overlaps"]:
            raise ValueError("Reviewed group crosses split boundaries")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {output}")
        staged.rename(output)
    return dict(report, seed=seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("audit", help="Validate an existing split")
    check.add_argument("--dataset", type=Path, default=Path("horsebreed"))
    check.add_argument(
        "--strict", action="store_true", help="Fail on reviewed group overlaps"
    )
    build = commands.add_parser("prepare", help="Create an audited split at a new path")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--seed", type=int, default=42)
    for command in (build, check):
        command.add_argument("--source", type=Path, default=Path("data/raw_images"))
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            report = audit(args.source, args.dataset)
        else:
            report = prepare(args.source, args.output, args.seed)
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        parser.error(str(error))
    print(json.dumps(report, sort_keys=True, indent=2))
    return int(
        args.command == "audit" and args.strict and bool(report["group_overlaps"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
