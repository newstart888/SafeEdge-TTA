"""Evaluate fixed recording histories as the source-frame exposure budget varies."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent


def thresholds(margins, budget):
    n = len(margins)
    k = np.flatnonzero(binom.cdf(np.arange(n), n, budget) <= .05)[-1] + 1
    statistic = np.partition(margins, k - 1)[k - 1]
    return k, {"tolerance": np.nextafter((1 - 1e-12) * statistic, 0.),
               "empirical": np.quantile(margins, budget)}


def unpack(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value), dtype=np.uint8)).astype(bool)


def main(records, out):
    out.mkdir(exist_ok=True, parents=True)
    banks = pd.read_csv(HERE.parent / "transfer/locked/monitors.csv").bank.to_numpy()
    outcomes, summaries = [], []
    for encoder in ("r18", "r50"):
        pred = pd.read_csv(records / f"{encoder}_predictions.csv")
        masks = pd.read_csv(records / f"{encoder}_ever.csv", dtype={"mask_hex": str})
        native = pred.frozen.to_numpy()
        truth = pred.truth.to_numpy()
        rules = json.loads((records / f"{encoder}_calibration.json").read_text())["rules"]
        locked = {"tolerance": rules["margin_cert"], "empirical": rules["margin_emp5"]}
        with np.load(records / f"{encoder}_selectors.npz") as data:
            scores = {k: data[k] for k in data.files}
        all_rules = [("locked", .05, 178, locked)]
        for budget in (.01, .02, .05, .10):
            rank, fitted = thresholds(scores["cal_margin"], budget)
            all_rules.append(("refit", budget, rank, fitted))
        for predictor in ("vote", "t3a"):
            full = pred[f"{predictor}_full"].to_numpy()
            for bank in ("source", "validation"):
                group = masks[(masks.predictor == predictor) & (masks.bank == bank)]
                matrices = {p: group[group.policy == p].set_index("recording").mask_hex.sort_index()
                            for p in ("full", "tolerance", "empirical")}
                ids = matrices["full"].index
                unrestricted = np.stack([unpack(x) for x in matrices["full"]])
                assert unrestricted.shape == (150, 2000)
                for fit, budget, rank, cutoffs in all_rules:
                    for policy, cutoff in cutoffs.items():
                        admitted = scores["source_margin"][banks == bank] <= cutoff
                        use = scores["target_margin"] <= cutoff
                        changed = unrestricted & admitted
                        if fit == "locked":
                            np.testing.assert_array_equal(use, pred[policy].to_numpy())
                            assert ids.equals(matrices[policy].index)
                            np.testing.assert_array_equal(changed, np.stack([unpack(x) for x in matrices[policy]]))
                        counts = changed.sum(axis=1)
                        key = dict(encoder=encoder, predictor=predictor, fit=fit, budget=budget,
                                   bank=bank, policy=policy)
                        summaries.append({**key, "cutoff": cutoff, "rank": rank if policy == "tolerance" else "",
                            "target_correct": int((np.where(use, full, native) == truth).sum()), "target_n": len(truth),
                            "eligible": int(admitted.sum()), "monitor_n": len(admitted),
                            "mean_ever_pct": 100 * changed.mean(), "recordings_above_budget": int((counts > len(admitted) * budget).sum())})
                        outcomes.extend({**key, "recording": rid, "ever": int(c)} for rid, c in zip(ids, counts))
    for name, rows in [("budget_summary.csv", summaries), ("budget_recordings.csv", outcomes)]:
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    original = pd.read_csv(HERE.parent / "transfer/records/eligibility.csv")
    primary = original[original.bank == "source"]
    bounds = {}
    for policy in ("margin_cert", "margin_emp5"):
        n, k = len(primary), int(primary[policy].sum())
        bounds[policy] = dict(n=n, k=k, upper95=float(beta.ppf(.95, k + 1, n - k)),
                              upper975=float(beta.ppf(.975, k + 1, n - k)))
    (out / "holdout_bounds.json").write_text(json.dumps(bounds, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "records")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    main(args.records, args.out)
