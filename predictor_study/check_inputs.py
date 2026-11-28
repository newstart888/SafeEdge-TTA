"""Record exact source pixel identities and optionally audit a prior ResNet-18 feature reconstruction."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from encode import HERE,BASE,read,rows,digest,gaps


def audit(imagenet,cache,out,historical=None):
    splits=read(BASE/"evidence/from_pixels/iteration/imagenet/manifest.json")["splits"]
    mon=rows(BASE/"transfer/locked/monitors.csv")
    paths=[(name,i,p) for name in ("cal","anchor") for i,(p,_) in enumerate(splits[name])]
    paths += [(r["bank"],r["index"],r["imagenet_path"]) for r in mon]
    unique={}
    for _,_,p in paths:
        if p not in unique:
            unique[p]=digest(imagenet/p)
    with (out/"source_pixels.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["role","index","relative_image_id","image_sha256"])
        for role,i,p in paths: w.writerow([role,i,p,unique[p]])
    report=dict(source_rows=len(paths),unique_source_files=len(unique),files_with_empty_payload=sum(
        v=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" for v in unique.values()))
    for b in ("r18","r50"):
        d=np.load(cache/f"{b}.npz")
        finite=all(np.isfinite(d[k]).all() for k in ("source_feature","source_score","target_feature","target_score"))
        assert finite and np.all(np.linalg.norm(d["source_feature"],axis=1)>0)
        report[b]=dict(finite=finite,calibration_rank_178=float(np.sort(d["cal_margins"])[177]),
                       archived_feature_cache_sha256=digest(cache/f"{b}.npz"))
    if historical:
        r18=np.load(cache/"r18.npz");w=r18["weight"];bias=r18["bias"]
        feats=np.vstack([np.load(historical/f"{name}_clean.npy",mmap_mode="r")[
            [int(r["index"]) for r in mon if r["bank"]==bank]] for bank,name in [("source","train_audit"),("validation","val")]])
        prior=feats@w.T+bias
        current=r18["source_score"]
        report["monitor_reencoding"]={}
        for bank in ("source","validation"):
            ix=np.array([r["bank"]==bank for r in mon])
            df=np.max(abs(prior[ix]-current[ix]),axis=1)
            report["monitor_reencoding"][bank]=dict(n=int(ix.sum()),frozen_top1_differences=int(np.sum(
                prior[ix].argmax(1)!=current[ix].argmax(1))),median_max_logit_difference=float(np.median(df)),
                max_logit_difference=float(df.max()),max_logit_difference_above_point_one=int((df>.1).sum()))
        old=rows(BASE/"transfer/records/predictions.csv")
        now=rows(out/"r18_predictions.csv")
        mismatches={}
        for i,r in enumerate(now):
            for k,v in {"frozen":r["frozen"],"vote":r["vote_full"],
                       "margin_cert":r["vote_full"] if int(r["tolerance"]) else r["frozen"],
                       "margin_emp5":r["vote_full"] if int(r["empirical"]) else r["frozen"]}.items():
                mismatches[k]=mismatches.get(k,0)+int(int(old[i][k])!=int(v))
        report["prior_target_native_differences"]=mismatches
    (out/"input_audit.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imagenet",required=True,type=Path);p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--out",type=Path,default=HERE/"records")
    p.add_argument("--historical",type=Path,help="Optional archived ImageNet-1K cache directory")
    a=p.parse_args();audit(a.imagenet,a.cache,a.out,a.historical)
