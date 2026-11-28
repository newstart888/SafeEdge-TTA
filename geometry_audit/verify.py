"""Recompute the all-rival geometry and the exact finite-population calibration risks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence" / "raw"


def inward(values):
    return np.nextafter((1.0 - 1e-12) * values, 0.0)


def rank_for(n):
    valid = np.flatnonzero(binom.cdf(np.arange(n), n, 0.05) <= 0.05)
    return int(valid[-1] + 1)


def appearance_geometry(source, historical, draws):
    logits = source["logits"]
    low = np.minimum(source["displacements"].min(axis=0), 0)
    high = np.maximum(source["displacements"].max(axis=0), 0)
    differences = source["B"][:, :, None] - source["B"][:, None, :]
    support = np.maximum(low[:, None, None] * differences, high[:, None, None] * differences).sum(axis=0)

    ranking = np.argsort(-logits, axis=1, kind="stable")
    winner, runner = ranking[:, 0], ranking[:, 1]
    rows = np.arange(len(logits))
    gaps = logits[rows, winner, None] - logits
    ratios = np.full_like(gaps, np.inf)
    np.divide(gaps, support[winner], out=ratios, where=support[winner] > 0)
    full_score = ratios.min(axis=1)
    shortcut = ratios[rows, runner]
    margins = gaps[rows, runner]
    np.testing.assert_allclose(full_score, historical["box_critical_9"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(margins, historical["margin_9"], atol=1e-12, rtol=1e-12)

    k = rank_for(len(draws))
    policies = {}
    for label, score in (("all_rivals", full_score), ("runner_up_only", shortcut)):
        cutoff = float(inward(np.sort(score[draws])[k - 1]))
        marked = score <= cutoff
        exposed = full_score <= cutoff
        policies[label] = dict(radius=cutoff, marked=int(marked.sum()), exposed=int(exposed.sum()),
                               missed=int((exposed & ~marked).sum()))
    return dict(population=len(logits), calibration_draws=len(draws), rank=k,
                smaller_than_runner_up=int((full_score < shortcut).sum()), policies=policies,
                max_critical_difference=float(np.abs(full_score - historical["box_critical_9"]).max()),
                max_margin_difference=float(np.abs(margins - historical["margin_9"]).max()))


def exact_calibration(scores, n, trials):
    # The first population score whose inclusion puts exposure strictly above 5%.
    boundary = np.sort(scores)[len(scores) // 20]
    if np.any(scores <= 0) or not np.all(np.isfinite(scores)):
        raise ValueError("The stored CORe50 margin populations should be positive and finite.")
    safe_count = int((inward(scores) < boundary).sum())
    k = rank_for(n)
    probability = binom.cdf(k - 1, n, safe_count / len(scores))
    rows = [r for r in trials if r["rule"] == "tolerance"]
    if len(rows) != 10000 or len({r["replicate"] for r in rows}) != len(rows):
        raise ValueError("Incomplete archived calibration simulation.")
    # Each archived cutoff is verified by looking up its eligible count in the population.
    thresholds = np.array([float(r["cutoff"]) for r in rows])
    counts = np.searchsorted(np.sort(scores), thresholds, side="right")
    np.testing.assert_array_equal(counts, [int(r["eligible"]) for r in rows])
    return dict(population=len(scores), draws=n, rank=k, first_excess_score=float(boundary),
                safe_draws_in_population=safe_count, exact_failure_probability=float(probability),
                simulation_banks=len(rows), simulation_exceedances=int((20 * counts > len(scores)).sum()))


def run(inputs):
    with (EVIDENCE / "recalibration_trials.csv").open(newline="") as handle:
        simulations = list(csv.DictReader(handle))
    with np.load(inputs) as source, np.load(EVIDENCE / "geometry_and_ids.npz") as historical, \
            np.load(EVIDENCE / "box_traces.npz") as traces:
        geometry = appearance_geometry(source, historical, traces["frame_draws"])
        margin = historical["margin_9"]
        segment = margin[traces["source_units"]].min(axis=1)
        calibration = {}
        for unit, scores, n in (("frame", margin, 4000), ("segment", segment, 200)):
            trials = [row for row in simulations if row["unit"] == unit]
            calibration[unit] = exact_calibration(scores, n, trials)
    return dict(appearance=geometry, calibration=calibration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "inputs.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.input), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
