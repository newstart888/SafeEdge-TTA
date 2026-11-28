"""Independent direct-argmax check for saved target decisions and sampled monitor rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from replay import HERE, METHODS, load_data, read_json, sha, verify_lock


def flags(s,p):
    vals=np.sort(s,axis=-1).astype(float)
    gaps=vals[:,-1]-vals[:,-2]
    e=np.exp(s.astype(float)-np.max(s,axis=1,keepdims=True))
    probs=e.max(1)/e.sum(1)
    return {"cert_margin":gaps<=p["margin_cert"],"cert_msp":probs<=p["msp_cert"],"emp_margin":gaps<=p["margin_emp5"]}


def main(it,raw,out,reencoded):
    verify_lock(it,reencoded)
    report={}
    for ds in ("core","vid"):
        p=read_json(HERE/"parameters.json")[ds]
        data=np.load(raw/f"{ds}_raw.npz")
        cal,_,banks,lut,streams=load_data(ds,it)
        bank_flags={}
        top2=np.sort(cal,axis=1)[:,-2:].astype(float)
        calibration_gap=top2[:,1]-top2[:,0]
        cal64=cal.astype(float)
        calibration_msp=1/np.exp(cal64-cal64.max(1,keepdims=True)).sum(1)
        assert p["thresholds"]["margin_cert"]<np.sort(calibration_gap)[177]
        assert p["thresholds"]["msp_cert"]<np.sort(calibration_msp)[177]
        for bank,s in banks.items():
            f=flags(s,p["thresholds"])
            for k,v in f.items():
                assert np.array_equal(np.packbits(v),data[f"{bank}_{k}_eligible"])
            bank_flags[bank]=f
        results={k:data[k] for k in data.files if k.endswith(("_unions","_native","_task","_correct"))}
        group_idx=None if lut is None else [np.flatnonzero(lut==k) for k in range(30)]
        recordings=data["recording"]; boundaries=data["rowptr"]; allframes=data["frame"]
        source_checks=0
        for j,(name,_,frames,x,y) in enumerate(streams):
            assert name==recordings[j]
            sub=slice(boundaries[j],boundaries[j+1])
            np.testing.assert_array_equal(frames,allframes[sub])
            w=x.argmax(1)
            h=np.zeros(x.shape,dtype=float)
            sums=np.zeros_like(h)
            for t in range(1,len(x)):
                start=max(0,t-16)
                h[t]=np.bincount(w[start:t],minlength=x.shape[1])*(p["vote_strength"]/(t-start))
                sums[t]=x[start:t].sum(0,dtype=float)
            f=flags(x,p["thresholds"])
            for k in METHODS:
                if k=="frozen":
                    z=x
                elif k in ("full_mean","cert_mean"):
                    z=x+sums if k=="full_mean" else x+sums*f["cert_margin"][:,None]
                else:
                    z=x+h if k=="full_vote" else x+h*f[k][:,None]
                pred=z.argmax(1)
                task=pred if lut is None else np.column_stack([z[:,v].max(1) for v in group_idx]).argmax(1)
                gold=task==y if lut is None else y[np.arange(len(x)),task]
                np.testing.assert_array_equal(pred,results[k+"_native"][sub])
                np.testing.assert_array_equal(task,results[k+"_task"][sub])
                np.testing.assert_array_equal(gold,results[k+"_correct"][sub])
            for bank,s in banks.items():
                rng=np.random.default_rng(763809+j)
                full_bits={k:np.unpackbits(results[f"{bank}_{k}_unions"][j],count=len(s)).astype(bool) for k in ("vote","mean")}
                # Use uniform rows plus changed/unchanged cases and eligible rows; inspect every time for each sampled row.
                ix=[rng.choice(len(s),12,replace=False)]
                for mask in [full_bits["vote"],~full_bits["mean"],bank_flags[bank]["cert_margin"]]:
                    bank_ids=np.flatnonzero(mask)
                    if len(bank_ids):
                        ix.append(rng.choice(bank_ids,min(8,len(bank_ids)),replace=False))
                ix=np.unique(np.concatenate(ix))
                z=s[ix]
                src=z.argmax(1)
                for key,hist in [("vote",h),("mean",sums)]:
                    changed=np.zeros(len(z),bool)
                    for t in range(len(hist)):
                        changed |= (z+hist[t]).argmax(1)!=src
                    np.testing.assert_array_equal(full_bits[key][ix],changed)
                    source_checks+=len(z)
        report[ds]=dict(recordings=len(recordings),target_decisions=int(len(allframes)*len(METHODS)),
                        checked_monitor_row_trajectory_pairs=source_checks,
                        raw_sha256=sha(raw/f"{ds}_raw.npz"))
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iteration",type=Path,default=HERE.parents[1]/"iteration")
    p.add_argument("--raw",type=Path,default=HERE/"results")
    p.add_argument("--report",type=Path,default=HERE/"summary/verification.json")
    p.add_argument("--reencoded-inputs",action="store_true")
    a=p.parse_args()
    with threadpool_limits(3):
        main(a.iteration,a.raw,a.report,a.reencoded_inputs)
