"""Rebuild a retrospective matched maximum-softmax comparison from scalar scores and vote records."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

from extract_scores import digest, text_digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ("tolerance", "empirical")
BANKS = ("source", "validation")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([int(r[name]) for r in rows])


def mask(row):
    packed = np.frombuffer(bytes.fromhex(row["mask_hex"]), dtype=np.uint8)
    return np.unpackbits(packed, count=int(row["n"])).astype(bool)


def analyze(out):
    out.mkdir(parents=True, exist_ok=True)
    transfer = ROOT / "transfer"
    audit = read(ROOT / "holdout_audit/scores.csv")
    audit_scores = np.array([float(r["max_softmax"]) for r in audit])
    assert len(audit_scores) == 8000
    records = HERE / "records"
    prov = json.loads((records / "provenance.json").read_text(encoding="utf-8"))
    assert digest(records / "scores.npz") == prov["scores_sha256"]
    for name, expected in prov["sha256_text_inputs_utf8_lf"].items():
        assert text_digest(ROOT / name) == expected, name
    with np.load(records / "scores.npz") as archive:
        scores = {name: archive[name] for name in archive.files}
    cfg = json.loads((transfer / "locked/rules.json").read_text(encoding="utf-8"))
    cuts = {"tolerance":cfg["msp_cert"], "empirical":float(np.quantile(scores["calibration"], .05, method="linear"))}
    assert cuts["tolerance"] < np.sort(scores["calibration"])[177]
    preds = read(transfer / "records/predictions.csv")
    manifest = read(transfer / "locked/targets.csv")
    assert len(preds) == len(manifest) == len(scores["target"])
    assert all(all(p[key] == m[key] for key in m) for p, m in zip(preds, manifest))
    frozen, vote, truth = [column(preds, key) for key in ("frozen","vote","class_id")]
    times = defaultdict(list)
    for i, p in enumerate(preds):
        times[p["object"],p["view"]].append(i)
    assert len(times) == 150
    source = read(transfer / "records/eligibility.csv")
    entries = read(transfer / "records/ever_masks.csv")
    masks = {(r["object"],r["view"],r["bank"],r["method"]): r for r in entries}

    rows = []
    summary = {"recordings":len(times), "objects":len({obj for obj, _ in times}), "calibration_draws":4000,
               "risk_budget_pct":5, "confidence_for_tolerance_fit":.95, "rules":{}}
    for method, cutoff in cuts.items():
        eligible = {bank: s <= cutoff for bank, s in scores.items()}
        emitted = np.where(eligible["target"], vote, frozen)
        if method == "tolerance":
            np.testing.assert_array_equal(emitted, column(preds, "msp_cert"))
            for bank in BANKS:
                np.testing.assert_array_equal(eligible[bank], [r["msp_cert"]=="True" for r in source if r["bank"]==bank])
        unions = {bank:np.zeros(len(scores[bank]),dtype=bool) for bank in BANKS}
        for (obj, view), idx in times.items():
            hit = emitted[idx] == truth[idx]
            base_hit = frozen[idx] == truth[idx]
            row = {"object":obj, "view":view, "method":method, "frames":len(idx), "correct":int(hit.sum()),
                   "fixed":int((hit & ~base_hit).sum()), "spoiled":int((~hit & base_hit).sum()),
                   "target_eligible":int(eligible["target"][idx].sum())}
            for bank in BANKS:
                changed = mask(masks[obj,view,bank,"vote"]) & eligible[bank]
                if method == "tolerance":
                    np.testing.assert_array_equal(changed, mask(masks[obj,view,bank,"msp_cert"]))
                unions[bank] |= changed
                row[f"{bank}_ever"] = int(changed.sum())
                row[f"{bank}_n"] = len(changed)
            rows.append(row)
        selected = [r for r in rows if r["method"] == method]
        hit = emitted == truth
        base_hit = frozen == truth
        outcome = {"cutoff":cutoff, "correct":int(hit.sum()), "frames":len(preds),"accuracy_pct":100*float(hit.mean()),
                   "fixed":int((hit & ~base_hit).sum()),"spoiled":int((~hit & base_hit).sum()),
                   "target_eligible":int(eligible["target"].sum()),
                   "audit_eligible":int((audit_scores<=cutoff).sum()),"audit_n":len(audit_scores)}
        for bank in BANKS:
            n = len(scores[bank])
            ever = np.array([r[f"{bank}_ever"] for r in selected])
            exceeding = {r["object"] for r in selected if r[f"{bank}_ever"] > .05*n}
            outcome[bank] = {"eligible":int(eligible[bank].sum()),"n":n, "mean_ever_pct":100*float(ever.mean())/n,
                             "max_ever_pct":100*float(ever.max())/n, "over_5pct":int((ever>.05*n).sum()),
                             "objects_over_5pct":len(exceeding), "union_ever":int(unions[bank].sum())}
        summary["rules"][method] = outcome

    with (out / "per_recording.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    objects = sorted({r["object"] for r in rows})
    assert len(objects) == 50
    draws = np.random.default_rng(4517).integers(len(objects), size=(10000,len(objects)))
    summary["paired_tolerance_minus_empirical_pp"] = {}
    for metric, numerator, denominator in [("accuracy","correct","frames"),
                                            ("source_mean_ever","source_ever","source_n"),
                                            ("validation_mean_ever","validation_ever","validation_n")]:
        diff, den = [], []
        for obj in objects:
            subset = [[r for r in rows if r["object"]==obj and r["method"]==m] for m in METHODS]
            assert all(len(group)==3 for group in subset)
            totals = [sum(r[numerator] for r in group) for group in subset]
            denominators = [sum(r[denominator] for r in group) for group in subset]
            assert denominators[0]==denominators[1]
            diff.append(totals[0]-totals[1])
            den.append(denominators[0])
        diff, den = np.array(diff), np.array(den)
        boot = 100*diff[draws].sum(1)/den[draws].sum(1)
        low, high = np.quantile(boot,[.025,.975])
        summary["paired_tolerance_minus_empirical_pp"][metric] = {"estimate":100*diff.sum()/den.sum(),
                                                                   "lower95":low,"upper95":high}
    if all(summary["rules"][m][b]["objects_over_5pct"]==0 for m in METHODS for b in BANKS):
        summary["object_exceedance_exact_two_sided_95pct"] = [0,100*float(beta.ppf(.975,1,len(objects)))]
    summary["tolerance_target_predictions_matched"] = len(preds)
    summary["tolerance_recording_monitor_masks_matched"] = len(times)*len(BANKS)
    summary["tolerance_monitor_eligibility_flags_matched"] = sum(len(scores[b]) for b in BANKS)
    (out / "summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    rule = summary["rules"]["empirical"]
    cells = ["Softmax, empirical", f"{rule['accuracy_pct']:.2f}", "--", "--"]
    for bank in BANKS:
        cells.extend((f"{rule[bank]['mean_ever_pct']:.2f}", f"{rule[bank]['over_5pct']}/{len(times)}"))
    (out / "softmax_rows.tex").write_text(" & ".join(cells) + r" \\" + "\n", encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"generated")
    analyze(p.parse_args().out)
