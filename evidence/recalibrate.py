"""Repeat the paired protected-population calibration stress test."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent


def repetitions(unit, scores, n, seed):
    ordered = np.sort(scores)
    valid = np.flatnonzero(binom.cdf(np.arange(n), n, .05) <= .05)
    k = valid[-1] + 1
    rng = np.random.default_rng(seed)
    for start in range(0, 10000, 50):
        ids = rng.integers(len(scores), size=(50, n))
        sample = scores[ids]
        statistic = np.partition(sample, k - 1, axis=1)[:, k - 1]
        tolerance = np.nextafter((1 - 1e-12) * statistic, 0.)
        empirical = np.quantile(sample, .05, axis=1, method="linear")
        for rule, thresholds in [("tolerance", tolerance), ("empirical", empirical)]:
            counts = np.searchsorted(ordered, thresholds, side="right")
            for i, (threshold, count) in enumerate(zip(thresholds, counts)):
                yield [unit, start + i, seed, n, rule, threshold, count, len(ordered)]


def run(output):
    inputs = np.load(HERE / "raw/geometry_and_ids.npz")
    membership = np.load(HERE / "raw/box_traces.npz")["source_units"]
    margin = inputs["margin_9"]
    with output.open("w", encoding="utf-8", newline="") as stream:
        wr = csv.writer(stream)
        wr.writerow(["unit", "replicate", "seed", "draws", "rule", "cutoff", "eligible", "population"])
        wr.writerows(repetitions("frame", margin, 4000, 1928801))
        wr.writerows(repetitions("segment", margin[membership].min(1), 200, 1928802))
    print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "raw/recalibration_trials.csv")
    run(p.parse_args().output)
