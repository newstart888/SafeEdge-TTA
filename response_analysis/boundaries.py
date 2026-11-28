"""Classify the original continuous replay decisions by time since a recording switch."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "evidence/raw"
METHODS = ("frozen","full_mean","full_vote","margin_cert","margin_emp5","msp_cert","routed_mean")


def read(name):
    with (ARCHIVE/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main(records,out):
    out.mkdir(parents=True,exist_ok=True)
    expected = {}
    for filename in ("routing_accuracy.csv","control_accuracy.csv"):
        for r in read(filename):
            method = {"causal_mean":"full_mean", "routed_vote":"margin_cert"}.get(r["method"],r["method"])
            key = r["dataset"],int(r["stream"]),r["mode"],method
            pair = (int(r.get("n",r.get("frames"))),int(r["correct"]))
            if key in expected:
                assert expected[key] == pair
            expected[key] = pair
    core_full = {int(r["session"]):r for r in read("core_sessions.csv") if r["method"] == "vote"}
    vid_full = {(int(r["seed"]),r["scoring"]):float(r["frame_top1_pct"]) for r in read("vid_orders.csv") if r["policy"] == "unrestricted"}
    totals = defaultdict(lambda:np.zeros(6,np.int64))
    streams = []
    for dataset, seeds, modes in (("core",(3,7,10),("fine",)),("vid",(41,42,43),("restricted_30","native_void"))):
        for seed in seeds:
            for mode in modes:
                with np.load(records/f"{dataset}_{seed}_{mode}.npz") as data:
                    clip = data["clip"]
                    breaks = np.r_[True,clip[1:] != clip[:-1]]
                    starts = np.flatnonzero(breaks)
                    assert len(starts) == len(np.unique(clip)) == (50 if dataset == "core" else 1109)
                    assert np.all((np.diff(data["frame"]) > 0) | breaks[1:])
                    t = np.arange(len(clip))
                    elapsed = t - np.maximum.accumulate(np.where(breaks,t,0))
                    first = clip == clip[0]
                    strata = {"initial_1_to_16":first & (elapsed < 16),
                              "switch_1_to_16":~first & (elapsed < 16),
                              "arrival_17_plus":elapsed >= 16}
                    np.testing.assert_array_equal(sum(v.astype(int) for v in strata.values()),np.ones(len(t),int))
                    labels = data["accepted_mask"]
                    def scored(method):
                        return ((labels >> data[method].astype(np.uint64)) & 1).astype(bool)
                    frozen = scored("frozen")
                    for method in METHODS:
                        hit = scored(method)
                        sign = hit.astype(int)-frozen.astype(int)
                        if method != "full_vote":
                            assert expected[dataset,seed,mode,method] == (len(hit),int(hit.sum()))
                        elif dataset == "core":
                            ref = core_full[seed]
                            assert (len(hit),hit.sum()) == (int(ref["n"]),int(ref["correct"]))
                            for group, column in (("initial_1_to_16","initial"),("switch_1_to_16","boundary"),("arrival_17_plus","interior")):
                                assert (strata[group].sum(),hit[strata[group]].sum()) == (int(ref[column+"_n"]),int(ref[column+"_correct"]))
                        else:
                            np.testing.assert_allclose(100*hit.mean(),vid_full[seed,mode],atol=1e-8,rtol=0)
                        for group, mask in strata.items():
                            v = np.array([mask.sum(),frozen[mask].sum(),hit[mask].sum(),(sign[mask]==1).sum(),
                                          (sign[mask]==-1).sum(),len(np.unique(clip[mask]))],np.int64)
                            assert v[2]-v[1] == v[3]-v[4]
                            totals[dataset,mode,group,method] += v
                            streams.append(result(dataset,seed,mode,group,method,v))
    summary = [result(dataset,"pooled",mode,group,method,v) for (dataset,mode,group,method),v in totals.items()]
    write(out/"boundary_by_stream.csv",streams)
    write(out/"boundary_pooled.csv",summary)


def result(dataset,stream,mode,group,method,counts):
    n,frozen,correct,fixed,spoiled,recordings = map(int,counts)
    return dict(dataset=dataset,stream=stream,scoring=mode,stratum=group,policy=method,
                recording_passes=recordings,arrivals=n,frozen_correct=frozen,correct=correct,
                fixed=fixed,spoiled=spoiled,net=fixed-spoiled,
                frozen_top1_pct=100*frozen/n,top1_pct=100*correct/n,delta_pp=100*(correct-frozen)/n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=HERE/"records")
    parser.add_argument("--out",type=Path,default=HERE/"generated")
    args = parser.parse_args()
    main(args.records,args.out)
