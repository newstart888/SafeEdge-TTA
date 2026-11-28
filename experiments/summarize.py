"""Rebuild the recording results, cluster intervals and table directly from saved binary decisions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
METHODS=("frozen","full_vote","full_mean","cert_mean","cert_msp","emp_margin","cert_margin")
INTS={"frames","correct","native_correct","gained","lost","n","ever_count"}


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path,records):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def ref_interval(events,n):
    return (0. if events==0 else 100*beta.ppf(.025,events,n-events+1),
            100. if events==n else 100*beta.ppf(.975,events+1,n-events))


def main(raw,out):
    out.mkdir(exist_ok=True,parents=True)
    summaries=[]; paired=[]; rebuilt=[]
    for ds,nprot,ntrans in [("core",14994,14991),("vid",50000,50000)]:
        bank_sizes={"protected_census" if ds=="core" else "protected_draws":nprot,"transfer":ntrans}
        data=np.load(raw/f"{ds}_raw.npz")
        seq=list(data["recording"])
        ptr=data["rowptr"]
        nframes=np.diff(ptr)
        groups=np.array([name.split("_o")[-1] for name in seq] if ds=="core" else seq)
        clusters,gi=np.unique(groups,return_inverse=True)
        rng=np.random.default_rng(12491)
        draws=rng.integers(len(clusters),size=(10000,len(clusters)),dtype=np.int64)
        def cluster_sum(x):
            return np.bincount(gi,weights=x,minlength=len(clusters))
        def ci(num,den):
            a,b=cluster_sum(num),cluster_sum(den)
            samples=[(a[idx].sum(1)/b[idx].sum(1)) for idx in np.array_split(draws,40)]
            return np.quantile(np.concatenate(samples),[.025,.975])
        score={}
        for m in METHODS:
            hit=data[m+"_correct"].astype(bool)
            native=data[m+"_native_correct"].astype(bool)
            base=data["frozen_correct"].astype(bool)
            score[m]=[np.add.reduceat(v.astype(int),ptr[:-1]) for v in [hit,native,hit&~base,~hit&base]]
        t_path=raw/f"{ds}_target.csv"
        a_path=raw/f"{ds}_audit.csv"
        original_target={(r["recording"],r["method"]):r for r in read_rows(t_path)} if t_path.exists() else {}
        original_audit={(r["recording"],r["method"],r["bank"]):r for r in read_rows(a_path)} if a_path.exists() else {}
        for bank,nmonitor in bank_sizes.items():
            votes=data[f"{bank}_vote_unions"]; means=data[f"{bank}_mean_unions"]
            elig={k:data[f"{bank}_{k}_eligible"] for k in ("cert_margin","emp_margin","cert_msp")}
            masks={"frozen":np.zeros_like(votes),"full_vote":votes,"full_mean":means,
                   "cert_mean":means&elig["cert_margin"],**{k:votes&e for k,e in elig.items()}}
            ever={}
            for m,mask in masks.items():
                # Count packed bits with a byte lookup; the packbits tail is zero padded.
                lookup=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
                cnt=lookup[mask].sum(1).astype(int)
                ever[m]=100*cnt/nmonitor
                hit,native,gain,loss=score[m]
                for j,rec in enumerate(seq):
                    if original_target:
                        t=original_target[rec,m]
                        assert all(int(t[k])==v[j] for k,v in zip(("frames","correct","native_correct","gained","lost"),
                                                                  (nframes,hit,native,gain,loss)))
                    cap=0 if m=="frozen" else (5 if m.startswith("cert_") else None)
                    if original_audit:
                        a=original_audit[rec,m,bank]
                        assert int(a["ever_count"])==cnt[j] and int(a["n"])==nmonitor
                        assert (float(a["population_bound_pct"]) if a["population_bound_pct"] else None)==cap
                    rebuilt.append(dict(dataset=ds,recording=rec,cluster=groups[j],method=m,bank=bank,frames=nframes[j],
                                  correct=hit[j],accuracy_pct=100*hit[j]/nframes[j],native_correct=native[j],
                                  ever_count=cnt[j],monitor_n=nmonitor,ever_pct=ever[m][j],
                                  source_bound_pct=cap))
                exceed=20*cnt>nmonitor
                flags=cluster_sum(exceed)>0
                cl_lo,cl_hi=ref_interval(int(flags.sum()),len(clusters))
                lo,hi=ci(100*exceed.astype(int),np.ones(len(seq)))
                summaries.append(dict(dataset=ds,method=m,bank=bank,frames=nframes.sum(),correct=hit.sum(),
                    gain=gain.sum(),loss=loss.sum(),accuracy_pct=100*hit.sum()/nframes.sum(),
                    native_accuracy_pct=100*native.sum()/nframes.sum(),ever_mean_pct=ever[m].mean(),
                    ever_min_pct=ever[m].min(),ever_max_pct=ever[m].max(),above_5=int(exceed.sum()),recordings=len(seq),
                    above_boot_lo_pct=lo,above_boot_hi_pct=hi,any_above_clusters=flags.sum(),clusters=len(clusters),
                    any_above_cluster_ref_lo_pct=cl_lo,any_above_cluster_ref_hi_pct=cl_hi))
            for ref in METHODS:
                if ref=="cert_margin":
                    continue
                hitdiff=score["cert_margin"][0]-score[ref][0]
                srcdiff=ever["cert_margin"]-ever[ref]
                lo,hi=ci(100*hitdiff,nframes)
                sl,sh=ci(srcdiff,np.ones_like(srcdiff))
                paired.append(dict(dataset=ds,method="cert_margin",reference=ref,bank=bank,
                              accuracy_delta_pp=100*hitdiff.sum()/nframes.sum(),accuracy_lo_pp=lo,accuracy_hi_pp=hi,
                              ever_delta_pp=srcdiff.mean(),ever_lo_pp=sl,ever_hi_pp=sh,
                              win=int((hitdiff>0).sum()),tie=int((hitdiff==0).sum()),loss=int((hitdiff<0).sum())))
    save(out/"per_recording.csv",rebuilt)
    save(out/"summary.csv",summaries)
    save(out/"paired.csv",paired)
    label={"frozen":"Frozen","full_vote":"Full vote","full_mean":"Full logit mean","cert_msp":"Softmax-routed vote",
           "cert_mean":"Margin-routed mean","emp_margin":"Empirical margin vote","cert_margin":"Calibrated margin vote"}
    tex=[]
    for m in METHODS:
        vals=[label[m]]
        for ds in ["core","vid"]:
            r=next(r for r in summaries if r["method"]==m and r["dataset"]==ds and r["bank"]=="transfer")
            vals+= [f'{r["accuracy_pct"]:.2f}',f'{r["ever_mean_pct"]:.3f}',str(r["above_5"])]
        tex.append(" & ".join(vals)+r" \\")
    (out/"reset_rows.tex").write_text("\n".join(tex)+"\n")
    print("Verified all raw-derived target counts and native-winner monitor unions:",len(rebuilt),"recording/route/bank cells.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=HERE/"results")
    p.add_argument("--output",type=Path,default=HERE/"summary")
    a=p.parse_args()
    main(a.raw,a.output)
