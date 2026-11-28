"""Lock the predefined independent source draws before image scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / "evidence/from_pixels/iteration/imagenet"
RULES = BASE / "transfer/locked/rules.json"
SEED = 2811202603


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(root, output):
    manifest = json.loads((DATA / "manifest.json").read_text())
    classes = manifest["classes"]
    assert classes == sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    excluded = {path for split in ("fit", "basis", "anchor") for path, _ in manifest["splits"][split]}
    pool = []
    matched = 0
    for label in classes:
        names = sorted(p.name for p in (root / "train" / label).iterdir()
                       if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        paths = [f"train/{label}/{name}" for name in names]
        eligible = [name for name in paths if name not in excluded]
        matched += len(paths) - len(eligible)
        pool.extend(eligible)
    assert matched == len(excluded) == 18200
    assert len(pool) == manifest["population_size"] == 1262967
    prior_records = json.loads((DATA / "train_audit_ids.json").read_text())
    for archival, seed in ((manifest["splits"]["cal"], 81023), (prior_records, 81026)):
        indices = np.random.default_rng(seed).integers(len(pool), size=len(archival))
        assert all(pool[idx] == path for idx, (path, _) in zip(indices, archival))
    indices = np.random.Generator(np.random.PCG64(SEED)).integers(len(pool), size=8000)
    selected = [pool[idx] for idx in indices]
    output.mkdir(parents=True, exist_ok=True)
    paths_csv = output / "draws.csv"
    if paths_csv.exists() or (output / "lock.json").exists():
        raise FileExistsError("Use an empty output directory to regenerate and compare the frozen draw.")
    with paths_csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw", "population_index", "path"])
        writer.writerows((position, int(i), path) for position, (i, path) in enumerate(zip(indices, selected)))
    historical = {name: {row[0] for row in rows} for name, rows in
                  (("calibration", manifest["splits"]["cal"]), ("previous_audit", prior_records))}
    lock = dict(seed=SEED, generator="PCG64", draws=len(selected), distinct=len(set(selected)),
                population=len(pool), excluded=matched, classes=len(classes), previous_ordered_ids_verified=[4000, 50000],
                pool_sha256_newline_delimited=hashlib.sha256(("\n".join(pool) + "\n").encode()).hexdigest(),
                overlapping_draws={k: sum(path in ids for path in selected) for k, ids in historical.items()},
                checkpoint_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
                locked_sha256={str(path.relative_to(BASE)).replace("\\", "/"): digest(path) for path in
                               (HERE / "PROTOCOL.md", HERE / "freeze.py", RULES, DATA / "manifest.json",
                                DATA / "train_audit_ids.json", DATA / "train_audit.py")},
                draws_sha256=digest(paths_csv))
    (output / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenet", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    freeze(args.imagenet, args.output)
