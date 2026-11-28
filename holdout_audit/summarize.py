"""Recompute simultaneous one-sided eligibility bounds from the frozen source-only audit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from freeze import BASE, HERE, RULES, digest


def summarize(records):
    lock = json.loads((HERE / "lock.json").read_text())
    assert digest(HERE / "draws.csv") == lock["draws_sha256"]
    for name, expected in lock["locked_sha256"].items():
        assert digest(BASE / name) == expected, name
    metadata = json.loads((records / "runtime.json").read_text())
    assert metadata["score_sha256"] == digest(records / "scores.csv")
    assert metadata["protocol_lock_sha256"] == digest(HERE / "lock.json")
    with (records / "scores.csv").open(newline="") as handle, (HERE / "draws.csv").open(newline="") as stream:
        scores, draws = list(csv.DictReader(handle)), list(csv.DictReader(stream))
    n = len(draws)
    assert n == len(scores) == 8000
    matching = [(row["draw"], row["path"]) for row in scores] == [(row["draw"], row["path"]) for row in draws]
    assert matching and all(int(r["draw"]) == i for i, r in enumerate(scores))
    assert len({(r["path"], r["file_sha256"]) for r in scores}) == len({r["path"] for r in scores})
    native_gaps = np.array([float(r["gap"]) for r in scores])
    probabilities = np.array([float(r["max_softmax"]) for r in scores])
    assert np.isfinite(native_gaps).all() and np.all(native_gaps >= 0)
    assert np.all((probabilities >= .001) & (probabilities <= 1))
    rules = json.loads(RULES.read_text())
    with (records / "provenance.json").open() as handle:
        provenance = json.load(handle)
    assert provenance["score_sha256"] == metadata["score_sha256"] and provenance["checked_draws"] == n
    uncertain = np.zeros(n, dtype=bool)
    for flag in provenance["flagged"]:
        draw = flag["draw"]
        assert flag["path"] == scores[draw]["path"] and flag["file_sha256"] == scores[draw]["file_sha256"]
        uncertain[draw] = True
    results = []
    for rule, values in (("margin_cert", native_gaps), ("margin_emp5", native_gaps), ("msp_cert", probabilities)):
        eligible = values <= rules[rule]
        k = int(eligible.sum())
        upper = 1.0 if k == n else float(beta.ppf(1 - .05 / 3, k + 1, n - k))
        worst = int((eligible | uncertain).sum())
        upper_worst = 1.0 if worst == n else float(beta.ppf(1 - .05 / 3, worst + 1, n - worst))
        if k < n:
            assert np.isclose(binom.cdf(k, n, upper), .05 / 3, rtol=1e-9)
        results.append(dict(rule=rule, threshold=rules[rule], eligible=k, draws=n,
                            exposure_pct=100*k/n, upper_pct=100*upper, passes=upper <= .05,
                            worst_case_eligible=worst, worst_case_upper_pct=100*upper_worst,
                            worst_case_passes=upper_worst <= .05))
    return dict(population=lock["population"], seed=lock["seed"], draws=n, distinct=lock["distinct"],
                simultaneous_confidence=.95, per_rule_alpha=.05/3, budget_pct=5, results=results,
                black_draws=sum(int(r["all_black"]) for r in scores),
                in_zero_backup=sum(int(r["in_zero_backup"]) for r in scores), flagged_draws=int(uncertain.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.records), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
