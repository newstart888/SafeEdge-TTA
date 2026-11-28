"""Materialize the metadata-only test split. Run before any external target inference."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILE_PATTERN = re.compile(r"^rgbd-dataset_eval/([^/]+)/([^/]+)/([^/]+)_(\d+)_(\d+)_crop\.png$")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main(archive, history):
    indices = json.loads((history / "video_robust/metadata/imagenet_class_index.json").read_text())
    native = {v[1]: int(k) for k, v in indices.items()}
    paths = []
    with zipfile.ZipFile(archive) as data:
        for name in data.namelist():
            match = FILE_PATTERN.fullmatch(name)
            if match is None:
                continue
            category, obj, prefix, view, frame = match.groups()
            assert prefix == obj
            if category in native and category not in {"plate", "notebook"}:
                paths.append((obj, int(view), int(frame), name, native[category], category))
    assert paths and len({r[3] for r in paths}) == len(paths)
    paths.sort()
    cfg = json.loads((history.parent / "temporal/routing/control/calibration.json").read_text())["vid"]["thresholds"]
    geometry = json.loads((history.parent / "temporal/vid/geometry.json").read_text())
    cfg.update(vote_strength=geometry["unrestricted_strength"], history=16, epsilon=.05, delta=.05)
    manifests = HERE / "locked"
    manifests.mkdir(exist_ok=True)
    save_rows(manifests / "targets.csv", ["object","view","frame","path","class_id","category"], paths)
    (manifests/"rules.json").write_text(json.dumps(cfg,indent=2))
    val = json.loads((history/"manifest.json").read_text())["splits"]["val"]
    train = json.loads((history/"train_audit_ids.json").read_text())
    ids = np.sort(np.random.default_rng(11935).choice(len(val),2000,replace=False))
    save_rows(manifests/"monitors.csv", ["bank","index","imagenet_path"],
              [("source",i,train[i][0]) for i in range(2000)] +
              [("validation",int(i),val[i][0]) for i in ids])
    records = {p.name:digest(p) for p in (manifests/"targets.csv",manifests/"monitors.csv",
               manifests/"rules.json",HERE/"protocol.md",history/"video_robust/metadata/imagenet_class_index.json")}
    records["official_archive_sha256"] = digest(archive)
    (manifests/"sha256.json").write_text(json.dumps(records,indent=2))
    print(len(paths),len({(x[0],x[1]) for x in paths}),len({x[0] for x in paths}),sorted({x[-1] for x in paths}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--history",type=Path,default=HERE.parents[1]/"iteration/imagenet")
    args=parser.parse_args()
    main(args.archive,args.history)

