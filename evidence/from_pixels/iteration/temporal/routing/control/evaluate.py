"""Fair eligibility-score controls for the identical full-strength video vote."""
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROUTE = HERE.parent
sys.path.insert(0, str(ROUTE))
from verify_independent import core_data, vid_data, gaps, source_radius, routed_vote_ever


def max_softmax(logits):
    result = np.empty(len(logits))
    for start in range(0, len(logits), 256):
        s = logits[start:start+256].astype(float)
        result[start:start+len(s)] = 1 / np.exp(s - s.max(1, keepdims=True)).sum(1)
    return result


def selectors(scores, thresholds):
    margin = gaps(scores)
    return {"margin_cert": margin <= thresholds["margin_cert"],
            "margin_emp5": margin <= thresholds["margin_emp5"],
            "msp_cert": max_softmax(scores) <= thresholds["msp_cert"],
            "frozen": np.zeros(len(scores), bool)}


def main():
    thresholds = {}
    summaries = []
    monitor_rows = []
    grouped = []
    traces = {}
    boot = []
    for dataset, load in (("core",core_data), ("vid",vid_data)):
        cal, anchor, monitors, _, mapping, streams = load()
        t = dict(margin_cert=source_radius(cal), margin_emp5=float(np.quantile(gaps(cal),.05)),
                 msp_cert=float(np.nextafter(np.sort(max_softmax(cal))[177]*(1-1e-12),0.)))
        thresholds[dataset] = dict(thresholds=t, calibration_selected={k:int(v.sum()) for k,v in selectors(cal,t).items()})
        gain = max(t["margin_cert"], float(np.median(gaps(anchor))))
        source = {group:selectors(clean,t) for group,clean in monitors.items()}
        for seed, native_scores, _, clip, labels in streams:
            methods = selectors(native_scores, t)
            if dataset == "core":
                archive = np.load(ROUTE.parent / f"core50/session{seed}.npz")
                original = {"fine":archive["frozen_pred"]}
                full = {"fine":archive["vote_pred"]}
                hist = archive["histograms"][archive["proposal_ids"]] * gain
            else:
                archive = np.load(ROUTE.parent / "vid/temporal_traces.npz")
                original = {"native_void":mapping[archive[f"{seed}_frozen_native"]],
                            "restricted_30":archive[f"{seed}_frozen_restricted"]}
                full = {"native_void":mapping[archive[f"{seed}_unrestricted_native"]],
                        "restricted_30":archive[f"{seed}_unrestricted_restricted"]}
            reference = np.load(ROUTE / "predictions.npz")
            names, ids = np.unique(clip, return_inverse=True)
            count = np.bincount(ids)
            for method, eligible in methods.items():
                traces[f"{dataset}_{seed}_{method}_route"] = np.packbits(eligible)
                for scoring, frozen in original.items():
                    pred = np.where(eligible, full[scoring], frozen)
                    if method == "margin_cert":
                        assert np.array_equal(pred, reference[f"{dataset}_{seed}_routed_vote_{scoring}_pred"])
                    correct = labels[np.arange(len(pred)),pred]
                    hits = np.bincount(ids, weights=correct).astype(int)
                    summaries.append(dict(dataset=dataset,stream=seed,mode=scoring,method=method,
                                          frames=len(pred),correct=int(correct.sum()),
                                          accuracy=100*correct.mean(),eligible=100*eligible.mean()))
                    grouped.extend(dict(dataset=dataset,stream=seed,mode=scoring,method=method,
                                        clip=name,n=int(n),k=int(k)) for name,n,k in zip(names,count,hits))
                    traces[f"{dataset}_{seed}_{method}_{scoring}_pred"] = pred.astype("i2")
            for domain, clean in monitors.items():
                eligible = source[domain]
                union_candidates = np.logical_or.reduce(list(eligible.values()))
                if dataset == "core" and domain == "protected":
                    # No preexisting all-session-9 unrestricted source mask. Test all candidates directly.
                    full_ever = routed_vote_ever(clean, union_candidates, hist)
                elif dataset == "core":
                    src = archive["vote_ever"]
                    full_ever = src.astype(bool) if len(src)==len(clean) else np.unpackbits(src,count=len(clean)).astype(bool)
                else:
                    key = "train" if domain == "protected" else "val"
                    bits = archive[f"{seed}_unrestricted_{key}_ever"]
                    full_ever = np.unpackbits(bits,count=len(clean)).astype(bool)
                for method, mask in eligible.items():
                    changed = full_ever & mask
                    packed = np.packbits(changed)
                    if method == "margin_cert":
                        assert np.array_equal(packed,reference[f"{dataset}_{seed}_{domain}_routed_vote_ever"])
                    traces[f"{dataset}_{seed}_{domain}_{method}_ever"] = packed
                    monitor_rows.append(dict(dataset=dataset,stream=seed,monitor=domain,method=method,
                                             n=len(clean),eligible_count=int(mask.sum()),eligible_pct=100*mask.mean(),
                                             ever_count=int(changed.sum()),ever_pct=100*changed.mean()))
    g = pd.DataFrame(grouped)
    for (dataset,mode),block in g.groupby(["dataset","mode"]):
        base = block.groupby(["clip","method"])[["n","k"]].sum()
        hits = base.k.unstack()
        n = base.n.unstack()["frozen"].to_numpy()
        for a,b in combinations(("margin_cert","margin_emp5","msp_cert","frozen"),2):
            d = (hits[a]-hits[b]).to_numpy()
            rng = np.random.default_rng(12491)
            samples = []
            for i in range(40):
                ids = rng.integers(len(n), size=(250,len(n)))
                samples.extend(100*d[ids].sum(1)/n[ids].sum(1))
            lo,hi = np.quantile(samples,[.025,.975])
            boot.append(dict(dataset=dataset,mode=mode,method=a,reference=b,delta_pp=100*d.sum()/n.sum(),lo_pp=lo,hi_pp=hi))
    g.to_csv(HERE/"clips.csv",index=False)
    pd.DataFrame(summaries).to_csv(HERE/"streams.csv",index=False)
    pd.DataFrame(monitor_rows).to_csv(HERE/"source_risk.csv",index=False)
    pd.DataFrame(boot).to_csv(HERE/"paired.csv",index=False)
    aggregates = pd.DataFrame(summaries).groupby(["dataset","mode","method"])[["frames","correct"]].sum()
    aggregates["top1_pct"] = 100*aggregates.correct/aggregates.frames
    risk = pd.DataFrame(monitor_rows).groupby(["dataset","method","monitor"]).ever_pct.mean().unstack()
    aggregates.join(risk,on=["dataset","method"]).to_csv(HERE/"summary.csv")
    (HERE/"calibration.json").write_text(json.dumps(thresholds, indent=2))
    np.savez_compressed(HERE/"traces.npz", **traces)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
