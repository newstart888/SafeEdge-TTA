"""Rebuild recording counts, object-cluster intervals and the main table from saved outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
LABELS={"frozen":"Frozen","cap":"Capped vote","margin_cert":"Margin, tolerance","margin_emp5":"Margin, empirical","msp_cert":"Softmax, tolerance","vote":"Full vote","mean":"Full logit mean"}


def main(raw,out,audit_summary):
    audit={row['rule']:row['upper_pct'] for row in json.loads(audit_summary.read_text())['results']}
    out.mkdir(parents=True,exist_ok=True)
    pred=pd.read_csv(raw/"predictions.csv")
    manifest=pd.read_csv(HERE/"locked/targets.csv")
    pd.testing.assert_frame_equal(pred[manifest.columns], manifest)
    masks=pd.read_csv(raw/"ever_masks.csv")
    eligibility=pd.read_csv(raw/"eligibility.csv")
    groups=pred.groupby(["object","view"])
    counts=[]
    pooled={}
    for r in masks.itertuples():
        g=groups.get_group((r.object,r.view))
        fixed=g.frozen==g.class_id
        correct=g[r.method]==g.class_id
        bits=np.unpackbits(np.frombuffer(bytes.fromhex(r.mask_hex),dtype="u1"))[:r.n].astype(bool)
        key=(r.bank,r.method)
        if key not in pooled:
            pooled[key]=np.zeros(len(bits),bool)
        pooled[key] |= bits
        bank=eligibility.loc[eligibility.bank==r.bank]
        assert len(bits)==r.n==len(bank)
        score="margin_cert" if r.method=="cap" else r.method
        eligible=None
        if score in bank:
            eligible=bank[score].to_numpy()
            assert not (bits & ~eligible).any()
        elif r.method=="frozen":
            eligible=np.zeros(len(bits),bool)
            assert not bits.any()
        bound={"margin_cert":5,"msp_cert":5,"cap":5,"frozen":0}.get(r.method,np.nan)
        counts.append(dict(object=r.object,view=r.view,category=g.category.iat[0],method=r.method,bank=r.bank,
                       frames=len(g),correct=correct.sum(),fixed=(~fixed&correct).sum(),spoiled=(fixed&~correct).sum(),
                       monitor_n=r.n,ever_n=int(bits.sum()),ever_pct=100*bits.mean(),over5=int(100*bits.sum()>5*r.n),
                       eligible_n=eligible.sum() if eligible is not None else np.nan,
                       analytic_source_bound_pct=bound))
    pd.DataFrame([dict(bank=b,method=m,ever_union=int(mask.sum()),monitor_n=len(mask))
                  for (b,m),mask in pooled.items()]).to_csv(out/"across_recording_union.csv",index=False)
    rows=pd.DataFrame(counts)
    rows.to_csv(out/"recordings.csv",index=False)
    summaries=[]
    pairs=[]
    for bank,block in rows.groupby("bank"):
        for name in LABELS:
            set1=block[block.method==name].set_index(["object","view"]).sort_index()
            set0=block[block.method=="margin_emp5"].set_index(["object","view"]).sort_index()
            g=set1.groupby(level=0).sum(numeric_only=True)
            ref=set0.groupby(level=0).sum(numeric_only=True)
            n=len(g)
            ids=np.random.default_rng(4517).integers(n,size=(10000,n))
            def sums(x):
                return x.to_numpy()[ids].sum(1)
            def ci(x):
                return np.quantile(x,[.025,.975])
            nvid=set1.groupby(level=0).size()
            objects_over=int((g.over5>0).sum())
            upper=beta.ppf(.975,objects_over+1,n-objects_over) if objects_over<n else 1
            ever=set1.ever_pct.mean()
            stats=dict(method=name,bank=bank,N=len(set1),top1=100*g.correct.sum()/g.frames.sum(),
                       mean_ever=ever,min_ever=set1.ever_pct.min(),max_ever=set1.ever_pct.max(),
                       over=int(g.over5.sum()),over_ci_low=ci(100*sums(g.over5)/sums(nvid))[0],
                       over_ci_high=ci(100*sums(g.over5)/sums(nvid))[1],
                       objects=n,objects_over=objects_over,object_over_upper95=100*upper,
                       fixed=int(g.fixed.sum()),spoiled=int(g.spoiled.sum()),eligible_n=set1.eligible_n.iloc[0])
            summaries.append(stats)
            for col,den in [("correct",g.frames),("ever_pct",nvid)]:
                diff=g[col]-ref[col]
                mult=100 if col=="correct" else 1
                lo,hi=ci(mult*sums(diff)/sums(den))
                pairs.append(dict(method=name,reference="margin_emp5",bank=bank,metric=col,
                                  difference_pp=mult*diff.sum()/den.sum(),lo=lo,hi=hi))
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/"summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"paired.csv",index=False)
    lines=[]
    for name,label in LABELS.items():
        g=summary[summary.method==name].set_index("bank")
        s=g.loc["source"];v=g.loc["validation"]
        bound={"margin_cert":"5","msp_cert":"5","cap":"5","frozen":"0"}.get(name,"--")
        qualified=f"{audit[name]:.2f}" if name in audit else "--"
        lines.append(f"{label} & {s.top1:.2f} & {bound} & {qualified} & {s.mean_ever:.2f} & {int(s.over)}/{int(s.N)} & {v.mean_ever:.2f} & {int(v.over)}/{int(v.N)} "+r"\\")
    (out/"main_rows.tex").write_text("\n".join(lines)+"\n")
    print(summary[["method","bank","top1","mean_ever","over","max_ever","fixed","spoiled","eligible_n"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=HERE/"records")
    p.add_argument("--out",type=Path,default=HERE/"generated")
    p.add_argument("--audit-summary",type=Path,default=HERE.parent/"holdout_audit/summary.json")
    a=p.parse_args()
    main(a.raw,a.out,a.audit_summary)

