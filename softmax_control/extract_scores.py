"""Reconstruct the scalar scores from the licensed-data feature workflow."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def max_softmax(logits):
    values = logits.astype(np.float64)
    return 1 / np.exp(values - values.max(axis=1, keepdims=True)).sum(axis=1)


def text_digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()


def extract(history, target_cache, out):
    out.mkdir(parents=True, exist_ok=True)
    with (ROOT / "transfer/locked/monitors.csv").open(newline="", encoding="utf-8-sig") as stream:
        monitors = list(csv.DictReader(stream))
    with np.load(history / "head.npz") as head:
        weight, bias = head["W"], head["b"]
    head_files = {"calibration": "cal_clean.npy", "source": "train_audit_clean.npy", "validation": "val_clean.npy"}
    scores = {}
    for bank, filename in head_files.items():
        features = np.load(history / filename, mmap_mode="r")
        if bank != "calibration":
            positions = [int(r["index"]) for r in monitors if r["bank"] == bank]
            features = features[positions]
        scores[bank] = max_softmax(features @ weight + bias)
    with np.load(target_cache) as target:
        np.testing.assert_array_equal(target["weight"].T, weight)
        np.testing.assert_array_equal(target["bias"], bias)
        scores["target"] = max_softmax(target["target_score"])
        with (ROOT / "transfer/records/predictions.csv").open(newline="", encoding="utf-8-sig") as stream:
            frozen = [int(r["frozen"]) for r in csv.DictReader(stream)]
        np.testing.assert_array_equal(target["target_score"].argmax(axis=1), frozen)
    assert [len(scores[k]) for k in ("calibration","source","validation","target")] == [4000,2000,2000,6644]
    np.savez_compressed(out / "scores.npz", **scores)
    files = {name: digest(history / name) for name in ["head.npz", *head_files.values()]}
    files["predictor_study_target_cache_r18.npz"] = digest(target_cache)
    text_files = {}
    for name in ("transfer/locked/rules.json", "transfer/locked/targets.csv","transfer/locked/monitors.csv",
                 "transfer/records/eligibility.csv","transfer/records/predictions.csv",
                 "transfer/records/ever_masks.csv","holdout_audit/scores.csv","softmax_control/PROTOCOL.md"):
        files[name] = digest(ROOT / name)
        text_files[name] = text_digest(ROOT / name)
    provenance = {"sha256_inputs":files, "sha256_text_inputs_utf8_lf":text_files,
                  "scores_sha256":digest(out / "scores.npz"), "numpy":np.__version__}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history-cache", type=Path, required=True)
    p.add_argument("--target-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "records")
    args = p.parse_args()
    extract(args.history_cache, args.target_cache, args.out)
