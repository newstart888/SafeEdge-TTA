"""Replay predictions at the exact state preceding each labelled frame."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from encode import BASE,HERE,rows,read,digest,gaps,check_lock

POLICIES=("frozen","full","tolerance","empirical")


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def entropy(logits):
    shifted=logits.astype(float)-logits.max(1,keepdims=True)
    logp=shifted-np.log(np.exp(shifted).sum(1,keepdims=True))
    return -(np.exp(logp)*logp).sum(1)


def write_csv(path,records):
    with path.open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)


class WarmHead:
    def __init__(self,weight,bias):
        initial=weight@weight.T+bias
        pseudo=initial.argmax(1)
        ent=entropy(initial)
        support=norm(weight.astype(float))
        self.banks=[]
        self.weights=np.zeros_like(support)
        for c in range(len(weight)):
            ids=np.flatnonzero(pseudo==c)
            ids=sorted(ids,key=lambda i:(ent[i],i))[:20]
            self.banks.append([(ent[i],support[i]) for i in ids])
            if len(ids):
                self.weights[c]=norm(support[ids].sum(0))

    def updates(self,features,logits):
        """Only the arriving pseudo-class can change its template."""
        history=[list(entries) for entries in self.banks]
        vectors=[]
        pseudo=logits.argmax(1)
        for v,c,h in zip(norm(features.astype(float)),pseudo,entropy(logits)):
            bank=history[c]
            bank.append((h,v))
            bank.sort(key=lambda pair:pair[0])
            del bank[20:]
            vectors.append(norm(np.sum([entry[1] for entry in bank],axis=0)))
        return np.stack(vectors),pseudo


class Winner:
    """Maximum over changing columns plus the best class whose score is constant."""
    def __init__(self,init,active):
        fixed=np.setdiff1d(np.arange(init.shape[1]),active)
        self.active=active
        self.row=np.arange(len(init))
        self.index=fixed[init[:,fixed].argmax(1)]
        self.value=init[self.row,self.index]
        self.live=init[:,active].copy()
    def predict(self,live):
        cidx=live.argmax(1)
        s=live[self.row,cidx]
        c=self.active[cidx]
        return np.where((s>self.value)|((s==self.value)&(c<self.index)),c,self.index)


def run_one(features,scores,monitor_features,monitor_scores,warm,base_target,base_monitor,rules):
    n=len(scores)
    fixed=scores.argmax(1)
    native=monitor_scores.argmax(1)
    updated,target_classes=warm.updates(features,scores)
    active,which=np.unique(target_classes,return_inverse=True)
    mon_t=Winner(base_monitor,active)
    mon_v=Winner(monitor_scores,active)
    current_t=mon_t.live.copy()
    tscore=base_target.copy()
    target_cols=features.astype(float)@updated.T
    mon_cols=monitor_features@updated.T
    tpred=[];vpred=[];same=[]
    prior_votes=np.zeros((n,len(active)))
    prior_votes[np.arange(n),which]=1
    prefix=np.vstack([np.zeros(len(active)),np.cumsum(prior_votes,axis=0)])
    idx=np.arange(n)
    start=np.maximum(0,idx-16)
    shifts=(prefix[idx]-prefix[start])*(rules["vote_strength"]/np.maximum(1,idx-start))[:,None]
    raw_vote=mon_v.live
    changed_t=np.zeros(len(native),bool); changed_v=np.zeros(len(native),bool)
    for t,c in enumerate(target_classes):
        v=scores[t].astype(float)
        v[active]+=shifts[t]
        vpred.append(v.argmax())
        tpred.append(tscore[t].argmax())
        changed_v|=mon_v.predict(raw_vote+shifts[t])!=native
        changed_t|=mon_t.predict(current_t)!=native
        # Only after making the prediction does the current support enter the state.
        current_t[:,which[t]]=mon_cols[:,t]
        tscore[:,c]=target_cols[:,t]
        same.append(tscore[t].argmax())
    return {"vote":(np.array(vpred),changed_v),"t3a":(np.array(tpred),changed_t)},np.array(same)


def main(cache,out):
    check_lock()
    targets=rows(BASE/"transfer/locked/targets.csv")
    monitors=rows(BASE/"transfer/locked/monitors.csv")
    banks=np.array([r["bank"] for r in monitors]); assert set(banks)=={"source","validation"}
    recs=[(k,np.array([i for i,_ in g])) for k,g in groupby(enumerate(targets),lambda v:(v[1]["object"],v[1]["view"]))]
    assert len(recs)==150
    for backbone in ("r18","r50"):
        data=np.load(cache/f"{backbone}.npz")
        rules=read(out/f"{backbone}_calibration.json")["rules"]
        f,x=data["target_feature"],data["target_score"]
        mf,mx=data["source_feature"].astype(float),data["source_score"].astype(float)
        warm=WarmHead(data["weight"],data["bias"])
        w0=f.astype(float)@warm.weights.T
        wm=mf@warm.weights.T
        native=mx.argmax(1); frozen=x.argmax(1)
        tgap,mgap=gaps(x),gaps(mx)
        route={"tolerance":tgap<=rules["margin_cert"],"empirical":tgap<=rules["margin_emp5"]}
        allowed={"tolerance":mgap<=rules["margin_cert"],"empirical":mgap<=rules["margin_emp5"]}
        params={}
        for r in allowed:
            params[r]=dict(cal_eligible=int((data["cal_margins"]<=rules["margin_cert" if r=="tolerance" else "margin_emp5"]).sum()),
                           source_eligible=int(allowed[r][banks=="source"].sum()),validation_eligible=int(allowed[r][banks=="validation"].sum()))
        samples=[]; masks=[]; diagnostics=[]
        for j,((obj,view),ids) in enumerate(recs):
            if j%50==0: print(backbone,j,flush=True)
            methods,same=run_one(f[ids],x[ids],mf,mx,warm,w0[ids],wm,rules)
            base=frozen[ids]
            for i,frame in enumerate(ids):
                samples.append(dict(recording=f"{obj}_v{view}",object=obj,view=view,frame=targets[frame]["frame"],
                       truth=targets[frame]["class_id"],frozen=base[i],t3a_warm=w0[frame].argmax(),t3a_same_frame=same[i],
                       vote_full=methods["vote"][0][i],t3a_full=methods["t3a"][0][i],
                       tolerance=int(route["tolerance"][frame]),empirical=int(route["empirical"][frame])))
            for pred,(full,changed) in methods.items():
                for bank in ("source","validation"):
                    ix=banks==bank
                    for policy in POLICIES:
                        mask=np.zeros_like(changed) if policy=="frozen" else changed if policy=="full" else changed&allowed[policy]
                        bits=mask[ix]
                        masks.append(dict(recording=f"{obj}_v{view}",object=obj,view=view,predictor=pred,policy=policy,
                                        bank=bank,n=int(ix.sum()),ever_count=int(bits.sum()),mask_hex=np.packbits(bits).tobytes().hex()))
        write_csv(out/f"{backbone}_predictions.csv",samples)
        write_csv(out/f"{backbone}_ever.csv",masks)
        for bank in ("source","validation"):
            ix=banks==bank
            warm_mask=(wm.argmax(1)!=native)[ix]
            diagnostics.append(dict(bank=bank,n=int(ix.sum()),warm_changed=int(warm_mask.sum()),warm_mask_hex=np.packbits(warm_mask).tobytes().hex()))
        write_csv(out/f"{backbone}_warm.csv",diagnostics)
        (out/f"{backbone}_eligibility.json").write_text(json.dumps(params,indent=2))
        np.savez_compressed(out/f"{backbone}_selectors.npz",cal_margin=data["cal_margins"],anchor_margin=data["anchor_margins"],
                            source_margin=mgap,target_margin=tgap)
        print(backbone,"complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"records")
    args=p.parse_args()
    with threadpool_limits(4):
        main(args.cache,args.out)
