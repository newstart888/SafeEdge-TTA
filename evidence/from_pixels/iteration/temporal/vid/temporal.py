"""Causal previous-16 native winner histograms with matched source retention controls."""
from collections import Counter
import json
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
from common import Data,HERE,VIDEO,im,add_metrics,save


def states_for_sequences(data):
    all_states={():0};by={}
    for seed,ids in data.ord.items():
        pred=data.scores[ids].argmax(1)
        seq=np.empty(len(ids),np.int32)
        for t in range(len(seq)):
            key=tuple(sorted(Counter(pred[max(0,t-16):t]).items()))
            if key not in all_states:all_states[key]=len(all_states)
            seq[t]=all_states[key]
        by[seed]=seq
    counts=np.zeros((len(all_states),1000),np.uint8)
    sparse=np.full((len(counts),16),-1,np.int16)
    for key,s in all_states.items():
        for j,(cls,n) in enumerate(key):
            counts[s,cls]=n;sparse[s,j]=cls
    den=np.maximum(counts.sum(1),1).astype("u1")
    return counts,sparse,den,by


@njit
def collect(counts,sparse,den,gain,rptr,rrows,rwinners,rv,winv,nrows):
    ptr=np.zeros(len(counts)+1,np.int64)
    hits=np.empty(0,np.int32)
    for mode in range(2):
        if mode==1:hits=np.empty(ptr[-1],np.int32)
        last=np.full(nrows,-1,np.int32)
        total=0
        for st in range(len(counts)):
            for ci in sparse[st]:
                if ci<0:break
                inc=gain*(np.float64(counts[st,ci])/den[st])
                for k in range(rptr[ci],rptr[ci+1]):
                    row=rrows[k]
                    if last[row]==st:continue
                    w=rwinners[k]
                    lhs=rv[k]+inc
                    rhs=winv[k]+gain*(np.float64(counts[st,w])/den[st])
                    if lhs>rhs or (lhs==rhs and ci<w):
                        if mode==1:hits[total]=row
                        total+=1
                        last[row]=st
            if mode==0:ptr[st+1]=total
    return ptr,hits


def potential_flips(scores,counts,sparse,den,gain):
    winner=scores.argmax(1)
    rows=[];rivals=[]
    for start in range(0,len(scores),512):
        part=scores[start:start+512].astype("d")
        w=winner[start:start+len(part)]
        can=part[np.arange(len(part)),w,None]-part<=gain+1e-12
        can[np.arange(len(part)),w]=False
        i,j=np.nonzero(can)
        rows.append(start+i);rivals.append(j)
    r,j=np.concatenate(rows),np.concatenate(rivals)
    order=np.argsort(j,kind="stable");r,j=r[order],j[order]
    ptr=np.r_[0,np.bincount(j,minlength=scores.shape[1]).cumsum()]
    out=collect(counts,sparse,den,gain,ptr,r.astype("i4"),winner[r].astype("i2"),scores[r,j],
                scores[r,winner[r]],len(scores))
    check=np.unique(np.linspace(0,len(counts)-1,min(9,len(counts))).astype(int))
    for st in check:
        h=gain*(counts[st].astype("d")/den[st])
        hit=np.zeros(len(scores),bool)
        hit[out[1][out[0][st]:out[0][st+1]]]=True
        for start in range(0,len(scores),512):
            x=scores[start:start+512]
            direct=(x+h).argmax(1)!=winner[start:start+len(x)]
            assert np.array_equal(hit[start:start+len(x)],direct)
    return out


def margins(score):
    top=np.partition(score,-2,axis=1)[:,-2:].astype("d")
    return top.max(1)-top.min(1)


def union_control(sequence,pointers,hits,n):
    union=np.zeros(n,bool);current=0;pub=np.empty_like(sequence);accepted=np.ones(len(sequence),bool)
    for t,s in enumerate(sequence):
        potential=hits[pointers[s]:pointers[s+1]]
        if union.sum()+len(potential)-union[potential].sum()<=n//20:
            union[potential]=True
            current=s
        else:accepted[t]=False
        pub[t]=current
    return pub,accepted,union


def old_control(seq,ptr,cap=10):
    ok=(ptr[seq+1]-ptr[seq])<=cap
    last=np.maximum.accumulate(np.where(ok,np.arange(len(seq)),0))
    return seq[last],ok


def realized_risk(seq,ptr,hits,n):
    mask=np.zeros(n,bool)
    for st in np.unique(seq):mask[hits[ptr[st]:ptr[st+1]]]=True
    return mask


def main():
    data=Data()
    counts,sparse,den,seqs=states_for_sequences(data)
    cm=margins(data.cal)
    rank=im.core.order_index(len(cm),.05,.05)
    assert rank==178
    a=float(np.nextafter(np.sort(cm)[rank-1]*(1-1e-12),0.))
    anchor_median=float(np.median(margins(data.anchor)))
    raw=max(a,anchor_median)
    print("Locked source strengths",a,raw,"distinct states",len(counts),flush=True)
    calptr,calhit=potential_flips(data.cal,counts,sparse,den,raw)
    anchorptr,_=potential_flips(data.anchor,counts,sparse,den,raw)
    methods=("frozen","unrestricted","old_gate","cumulative","certified","ensemble")
    states={};accepted={};records={};details={}
    for seed,seq in seqs.items():
        old,ok=old_control(seq,anchorptr)
        union,accepted_union,union_mask=union_control(seq,calptr,calhit,len(cm))
        assert union_mask.sum()<=200
        records[f"{seed}_draw_union"]=np.packbits(union_mask)
        states[seed,"frozen"]=np.zeros_like(seq)
        states[seed,"certified"]=states[seed,"unrestricted"]=seq
        states[seed,"old_gate"]=old
        states[seed,"cumulative"]=union
        accepted[seed,"old_gate"]=ok.mean()
        accepted[seed,"cumulative"]=accepted_union.mean()
        records[f"{seed}_ids"]=data.ord[seed]
        for policy in methods:
            if policy!="ensemble":
                records[f"{seed}_{policy}_state"]=states[seed,policy]
    rows=[];clips=[];geometry={}
    for domain,logits in [("cal",data.cal),("anchor",data.anchor),("train",data.source("train_audit_clean")),("val",data.source("val_clean"))]:
        mg=margins(logits)
        geometry[domain]={}
        for strength,name in [(raw,"unrestricted"),(a,"certified")]:
            if domain=="cal" and name=="unrestricted":ptr,hits=calptr,calhit
            else:ptr,hits=potential_flips(logits,counts,sparse,den,strength)
            geometry[domain][name+"_envelope_pct"]=100*np.mean(mg<=strength)
            for seed in seqs:
                for policy in (("certified",) if name=="certified" else ("old_gate","cumulative","unrestricted")):
                    pub=states[seed,policy]
                    mask=realized_risk(pub,ptr,hits,len(logits))
                    details.setdefault((seed,policy),{})[domain+"_ever_pct"]=100*mask.mean()
                    if domain=="cal" and policy=="cumulative":
                        assert np.array_equal(np.packbits(mask),records[f"{seed}_draw_union"])
                    if policy=="certified":
                        assert not (mask&(mg>strength)).any()
                    if domain=="anchor" and policy=="old_gate":
                        assert max(np.diff(ptr)[pub])<=10
                    records[f"{seed}_{policy}_{domain}_ever"]=np.packbits(mask)
    for seed,ids in data.ord.items():
        s=data.scores[ids]
        # Sum only current and preceding scores at each t; future vectors never enter the running sum.
        csum=np.vstack((np.zeros((1,s.shape[1])),np.cumsum(s,axis=0,dtype=np.float64)))
        for policy in methods:
            n=len(s);native=[];restricted=[]
            for start in range(0,n,512):
                ts=np.arange(start,min(n,start+512))
                if policy=="ensemble":
                    begin=(ts-16).clip(min=0)
                    adjusted=(csum[ts+1]-csum[begin])/(ts-begin+1)[:,None]
                else:
                    gain=a if policy=="certified" else raw
                    q=states[seed,policy][ts]
                    adjusted=s[ts]+gain*(counts[q].astype("d")/den[q,None])
                native_block,rest_block=data.predict(adjusted)
                native.extend(native_block);restricted.extend(rest_block)
            native=np.array(native);restricted=np.array(restricted)
            extra=details.get((seed,policy),{}).copy()
            if policy=="frozen":extra={k+"_ever_pct":0. for k in geometry}
            extra.update(accept_pct=(100*accepted.get((seed,policy),1.) if policy not in ("ensemble","frozen") else np.nan),
                         distinct_states=(len(np.unique(states[seed,policy])) if policy!="ensemble" else np.nan),
                         target_changed_pct=100*np.mean(native!=s.argmax(1)))
            add_metrics(data,ids,seed,policy,native,restricted,extra,rows,clips)
            records[f"{seed}_{policy}_native"]=native.astype("i2")
            records[f"{seed}_{policy}_restricted"]=restricted.astype("u1")
        print("Scored",seed,flush=True)
    save("temporal",rows,clips,"certified")
    np.savez_compressed(HERE/"temporal_traces.npz",state_class=sparse,counts=counts,denominator=den,**records)
    (HERE/"geometry.json").write_text(json.dumps(dict(window=16,ncal=len(cm),rank=rank,epsilon=.05,delta=.05,
                                                      certified_strength=a,anchor_median=anchor_median,
                                                      unrestricted_strength=raw,domains=geometry),indent=2))


if __name__=="__main__":
    with threadpool_limits(3):main()
