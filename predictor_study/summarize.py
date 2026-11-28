"""Build the follow-up tables from saved native predictions and complete source masks."""
import argparse
from collections import defaultdict
from itertools import groupby
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save(path,data):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def build(records,out):
    out.mkdir(parents=True,exist_ok=True)
    all_rows=[]; totals=[]; contrasts=[]; extras=[]; timing_pairs=[]; tex=[]
    for b in ("r18","r50"):
        frames=read(records/f"{b}_predictions.csv")
        ids=[(k,np.array([i for i,_ in group])) for k,group in groupby(enumerate(frames),lambda v:v[1]["recording"])]
        objects=np.array([frames[idx[0]]["object"] for _,idx in ids])
        obj_names,oi=np.unique(objects,return_inverse=True)
        ns=np.array([len(idx) for _,idx in ids])
        num=lambda k:np.array([int(r[k]) for r in frames])
        truth,base=num("truth"),num("frozen")
        earlier=base==truth
        m={};n={};mask={};e={}
        for r in read(records/f"{b}_ever.csv"):
            rec,p,h,bank=r["recording"],r["predictor"],r["policy"],r["bank"]
            raw=np.unpackbits(np.frombuffer(bytes.fromhex(r["mask_hex"]),dtype="u1"),count=int(r["n"]))
            assert int(raw.sum())==int(r["ever_count"])
            m[rec,p,h,bank]=int(raw.sum());n[rec,p,h,bank]=len(raw)
            mask[rec,p,h,bank]=raw
        for r in read(records/f"{b}_warm.csv"):
            bits=np.unpackbits(np.frombuffer(bytes.fromhex(r["warm_mask_hex"]),dtype="u1"),count=int(r["n"]))
            assert bits.sum()==int(r["warm_changed"])
            for rec,_ in ids:
                assert not (bits.astype(bool)&~mask[rec,"t3a","full",r["bank"]].astype(bool)).any()
            extras.append(dict(backbone=b,diagnostic="T3A warm initialization",bank=r["bank"],
                               target_correct=int((num("t3a_warm")==truth).sum()),frames=len(base),changed=int(bits.sum()),monitor_n=len(bits)))
        extras.append(dict(backbone=b,diagnostic="T3A same-frame",bank="",target_correct=int((num("t3a_same_frame")==truth).sum()),
                           frames=len(base),changed="",monitor_n=""))
        prior=num("t3a_full"); same=num("t3a_same_frame"); switched=prior!=same
        timing_pairs.append(dict(backbone=b,switched=int(switched.sum()),return_to_frozen=int((switched&(same==base)).sum()),
                            same_frame_fixed=int(((prior!=truth)&(same==truth)).sum()),
                            same_frame_spoiled=int(((prior==truth)&(same!=truth)).sum())))
        rng=np.random.default_rng(4517)
        draws=rng.integers(len(obj_names),size=(10000,len(obj_names)))
        for predictor in ("vote","t3a"):
            full=num(predictor+"_full")
            predictions={"frozen":base,"full":full,**{key:np.where(num(key).astype(bool),full,base) for key in ("tolerance","empirical")}}
            hits={}
            cell=[{"r18":"ResNet-18","r50":"ResNet-50"}[b],{"vote":"Vote","t3a":"T3A-P"}[predictor]]
            for k,pred in predictions.items():
                good=pred==truth
                correct=np.array([good[ix].sum() for rec,ix in ids])
                hit0=np.array([earlier[ix].sum() for rec,ix in ids]); hits[k]=correct
                counts={}
                for bank in ("source","validation"):
                    change=np.array([m[rec,predictor,k,bank] for rec,ix in ids])
                    denom=np.array([n[rec,predictor,k,bank] for rec,ix in ids])
                    value=100*change/denom
                    e[predictor,k,bank]=value
                    counts[bank]=value
                    for j,(rec,ix) in enumerate(ids):
                        all_rows.append(dict(backbone=b,predictor=predictor,policy=k,recording=rec,object=objects[j],bank=bank,
                            n=len(ix),correct=int(correct[j]),gained=int((good[ix]&~earlier[ix]).sum()),
                            lost=int((~good[ix]&earlier[ix]).sum()),ever_count=int(change[j]),monitor_n=int(denom[j])))
                    totals.append(dict(backbone=b,predictor=predictor,policy=k,bank=bank,correct=int(good.sum()),frames=len(good),
                            accuracy_pct=100*good.mean(),gain=int((good&~earlier).sum()),loss=int((~good&earlier).sum()),
                            win=int((correct>hit0).sum()),tie=int((correct==hit0).sum()),defeat=int((correct<hit0).sum()),
                            ever_mean_pct=value.mean(),ever_min_pct=value.min(),ever_max_pct=value.max(),
                            recording_above5=int((20*change>denom).sum()),recordings=len(ids)))
                cell.append(f"{100*good.mean():.2f}")
                if k!="frozen":cell.append(f"{counts['source'].mean():.2f}")
            for alt,ref in [("tolerance","frozen"),("empirical","frozen"),("full","frozen"),("tolerance","empirical")]:
                delta=hits[alt]-hits[ref]
                ho=np.bincount(oi,weights=delta); no=np.bincount(oi,weights=ns)
                sam=100*ho[draws].sum(1)/no[draws].sum(1)
                lo,hi=np.quantile(sam,[.025,.975])
                d=e[predictor,alt,"source"]-e[predictor,ref,"source"]
                dm=np.bincount(oi,weights=d)/np.bincount(oi)
                sl,sh=np.quantile(dm[draws].mean(1),[.025,.975])
                contrasts.append(dict(backbone=b,predictor=predictor,method=alt,reference=ref,
                    accuracy_delta_pp=100*delta.sum()/ns.sum(),lo_pp=lo,hi_pp=hi,
                    source_delta_pp=d.mean(),source_lo_pp=sl,source_hi_pp=sh,
                    wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum())))
            tex.append(" & ".join(cell)+r" \\")
    save(out/"per_recording.csv",all_rows);save(out/"summary.csv",totals);save(out/"paired.csv",contrasts);save(out/"timing_check.csv",extras)
    save(out/"timing_pairs.csv",timing_pairs)
    (out/"rows.tex").write_text("\n".join(tex)+"\n")
    print("\n".join(tex))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",type=Path,default=HERE/"records");p.add_argument("--out",type=Path,default=HERE/"generated")
    a=p.parse_args();build(a.records,a.out)
