"""Check selected paths for local backup and alternative-byte records."""
import argparse
import csv
import json
from pathlib import Path

from freeze import HERE, digest


def inspect(root, records):
    with (records / "scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {r["path"] for r in rows}
    backups = {}
    for directory in root.glob(".zero_backup_*"):
        for path in directory.rglob("*"):
            if path.is_file():
                key = path.relative_to(directory).as_posix()
                if key in names:
                    backups.setdefault(key, []).append(path)
    # Scan non-image siblings such as JPEG.repair_tmp and retain exact source-stem matches.
    alternates = {}
    by_parent = {}
    for name in names:
        filename = Path(name)
        by_parent.setdefault(filename.parent, {})[filename.stem.lower()] = name
    for parent, stems in by_parent.items():
        for path in (root / parent).iterdir():
            if path.suffix.lower() not in (".jpeg", ".jpg", ".png"):
                key = stems.get(path.name.split(".")[0].lower())
                if key and path.is_file():
                    alternates.setdefault(key, []).append(path)
    flagged = []
    for row in rows:
        key = row["path"]
        files = sorted(set(backups.get(key, []) + alternates.get(key, [])))
        if files:
            assert digest(root / key) == row["file_sha256"]
            flagged.append(dict(draw=int(row["draw"]), path=key, file_sha256=row["file_sha256"],
                                related=[dict(path=f.relative_to(root).as_posix(), bytes=f.stat().st_size,
                                              sha256=digest(f)) for f in files]))
    return dict(checked_draws=len(rows), score_sha256=digest(records / "scores.csv"), flagged=flagged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenet", type=Path)
    parser.add_argument("--records", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(inspect(args.imagenet, args.records), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
