"""Replay the unmodified ImageNet head and evaluate lifetime source disagreements."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"certificate"))
import core

CACHE=HERE/"cache"
OUT=HERE/"results"
Q=4096
POLICIES=("frozen","old_gate","uncapped","box","ball","empirical_box")


def write_csv(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def logits(x,W,b):
    # All methods and risk calculations use the same native-score arithmetic.
    return np.asarray(x,dtype=np.float32)@W+b


def replay(scores,coord,B,anchor,policy,limit):
    n=len(scores)
    states=np.zeros((n//64+1,8),np.int64)
    action=np.zeros(n//64,np.uint8)
    predicted=np.empty(n,np.int16)
    anchor_top=anchor.argmax(1)
    max_anchor_flips=0
    for t in range(n//64):
        begin=64*t
        state=states[t]
        predicted[begin:begin+64]=(scores[begin:begin+64]-(state/Q)@B).argmax(1)
        if policy=="frozen":
            continue
        fit=np.clip(np.rint(Q*coord[begin:begin+32].mean(0)),-32768,32767).astype(np.int64)
        check=np.clip(np.rint(Q*coord[begin+32:begin+64].mean(0)),-32768,32767).astype(np.int64)
        candidate=np.rint(.5*(state+fit)).astype(np.int64)
        if limit is not None:
            candidate=limit.clip(candidate)
        options=np.stack((state,np.zeros_like(state),candidate))
        costs=np.square(options-check).sum(1)
        if policy=="old_gate" and ((anchor-(candidate/Q)@B).argmax(1)!=anchor_top).sum()>10:
            costs[2]=np.iinfo(np.int64).max
        action[t]=costs.argmin()
        states[t+1]=options[action[t]]
        anchor_flips=((anchor-(states[t+1]/Q)@B).argmax(1)!=anchor_top).sum()
        max_anchor_flips=max(max_anchor_flips,anchor_flips)
    return predicted,action,states,int(max_anchor_flips)


def maxmargin_baseline(scores,support):
    out=[]
    for start in range(0,len(scores),512):
        block=scores[start:start+512]
        top=block.argmax(1)
        highest=np.partition(block,-2,axis=1)[:,-2:]
        gap=highest.max(1)-highest.min(1)
        worst=support[top].max(1)
        out.append(np.divide(gap,worst,out=np.full(len(block),np.inf),where=worst>0))
    return np.concatenate(out)


def exact_flip_masks(scores,B,all_states):
    """Prune provably noncompetitive rivals, then compare native logits at every distinct state."""
    low,high=all_states.min(0)/Q,all_states.max(0)/Q
    upper=core.support_matrix(B,"box",low,high)
    winner=scores.argmax(1)
    rows,rivals=[],[]
    for start in range(0,len(scores),512):
        part=scores[start:start+512].astype(np.float64)
        top=winner[start:start+len(part)]
        possible=(part[np.arange(len(part)),top,None]-part)<=upper[top]+1e-11
        possible[np.arange(len(part)),top]=False
        i,j=np.nonzero(possible)
        rows.append(start+i)
        rivals.append(j)
    rows,rivals=np.concatenate(rows),np.concatenate(rivals)
    starts=np.flatnonzero(np.r_[True,np.diff(rows)!=0]) if len(rows) else np.array([],dtype=int)
    offsets=(all_states/Q)@B
    masks=np.empty((len(all_states),(len(scores)+7)//8),np.uint8)
    for offset in range(0,len(all_states),32):
        block=offsets[offset:offset+32]
        changed=np.zeros((len(scores),len(block)),bool)
        if len(rows):
            a=scores[rows,winner[rows],None]-block[:,winner[rows]].T
            b=scores[rows,rivals,None]-block[:,rivals].T
            crosses=(b>a)|((b==a)&(rivals<winner[rows])[:,None])
            changed[rows[starts]]=np.logical_or.reduceat(crosses,starts,axis=0)
        masks[offset:offset+len(block)]=np.packbits(changed,axis=0).T
    for j in np.linspace(0,len(all_states)-1,min(len(all_states),9)).astype(int):
        direct=np.zeros(len(scores),bool)
        for start in range(0,len(scores),512):
            part=scores[start:start+512]
            direct[start:start+len(part)]=(part-offsets[j]).argmax(1)!=winner[start:start+len(part)]
        assert np.array_equal(masks[j],np.packbits(direct))
    return masks


def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((HERE/"manifest.json").read_text())
    labels=lambda group:np.array([y for _,y in manifest["splits"][group]])
    paths=lambda group:{p for p,_ in manifest["splits"][group]}
    for a,b in [("fit","basis"),("basis","cal"),("anchor","cal"),("fit","cal"),("cal","val")]:
        assert paths(a).isdisjoint(paths(b))
    head=np.load(CACHE/"head.npz")
    W,b=head["W"],head["b"]
    feat=lambda group,s:np.load(CACHE/f"{group}_{s}.npy",mmap_mode="r")
    fit=feat("fit","clean")
    scale=float(np.median(np.linalg.norm(fit,axis=1)))
    mu=fit.mean(0,dtype=np.float64)/scale
    src=feat("basis","clean")
    diff=np.stack([(feat("basis",s).astype(np.float64)-src)/scale for s in ("dim","motion","warm","grain")])
    flat=diff.reshape(-1,len(mu))
    U=np.linalg.eigh(flat.T@flat)[1][:,-1:-9:-1].copy()
    U*=np.sign(U[np.abs(U).argmax(0),np.arange(8)])
    shifts=diff.mean(1)@U
    B=U.T@(scale*W.astype(np.float64))
    means=(fit.reshape(1000,16,-1).mean(1,dtype=np.float64)/scale)-mu
    C,singular,_=np.linalg.svd(means.T,full_matrices=False)
    rank=int((singular>singular[0]*1e-8).sum())
    orth=U-C[:,:rank]@(C[:,:rank].T@U)
    residual=float(np.linalg.svd(orth,compute_uv=False).min())
    anchor=logits(feat("anchor","clean"),W,b)
    cal=logits(feat("cal","clean"),W,b)
    limits_by_n={n:core.fit_bounds(B,cal[:n],shifts) for n in (200,1000,4000)}
    limits=limits_by_n[4000]
    # Evaluate all published states, including the state at end of stream.
    rows,states_by_run,docs=[],{},{}
    y=labels("target")
    for style in ("exposure","defocus","cold"):
        z=feat("target",style)
        score=logits(z,W,b)
        read=z.astype(np.float64)@U/scale-mu@U
        for seed in (41,42,43):
            rng=np.random.default_rng(seed)
            shuffled=rng.permutation(len(y))
            rank_order=rng.permutation(1000)
            for order in ("shuffled","clustered"):
                ids=shuffled if order=="shuffled" else shuffled[np.argsort(rank_order[y[shuffled]],kind="stable")]
                tag=f"{style}_{seed}_{order}"
                docs[tag+"_ids"]=ids.astype(np.int16)
                s,c=score[ids],read[ids]
                frozen=s.argmax(1)
                for policy in POLICIES:
                    run=tag+"_"+policy
                    pred,act,states,peak=replay(s,c,B,anchor,policy,limits.get(policy))
                    if policy=="old_gate":assert peak<=10
                    docs[run+"_pred"]=pred
                    docs[run+"_action"]=act
                    docs[run+"_states"]=states.astype(np.int16)
                    states_by_run[run]=states
                    rows.append(dict(run=run,style=style,seed=seed,order=order,policy=policy,
                                     correct=int((pred==y[ids]).sum()),target_n=len(ids),
                                     target_top1_pct=100*float((pred==y[ids]).mean()),
                                     target_changed=int((pred!=frozen).sum()),n_commit=int((act==2).sum()),
                                     nonzero_states=int(np.any(states[1:]!=0,axis=1).sum()),
                                     unique_states=len(np.unique(states,axis=0)),max_anchor_flips=peak))
    np.savez_compressed(OUT/"stream_traces.npz",**docs)
    val=feat("val","clean")
    scores=logits(val,W,b)
    y_val=labels("val")
    hold=np.ones(len(scores),bool)
    hold[manifest["target_val_rows"]]=False
    envelopes=[]
    monitor=np.arange(len(scores))
    summary=dict(encoder="torchvision_resnet18_IMAGENET1K_V1",scale=scale,fit_rows=len(fit),
                 native_clean_correct=int((scores.argmax(1)==y_val).sum()),
                 native_clean_top1_pct=float((scores.argmax(1)==y_val).mean()*100),val_rows=len(val),
                 native_scaled_probe_max_abs=float(np.max(abs((fit[:128].astype(np.float64)/scale)@(W.astype(np.float64)*scale)
                                                                +b-logits(fit[:128],W,b)))),
                 native_scaled_probe_top1_equal=bool(np.array_equal(((fit[:128].astype(np.float64)/scale)@(W.astype(np.float64)*scale)+b).argmax(1),
                                                                    logits(fit[:128],W,b).argmax(1))),
                 class_span_rank=rank,sigma_min_residual=residual,eligible_source_population=manifest["population_size"],
                 unique_calibration_ids=manifest["calibration_unique"],core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())
    population={}
    bounds={}
    for n,configured in limits_by_n.items():
        for label,lim in configured.items():
            if lim.shape not in population:
                population[lim.shape]=lim.critical(scores)
            crit=population[lim.shape]
            env=(crit<=lim.radius) if lim.radius>0 else np.zeros(len(scores),bool)
            short=maxmargin_baseline(cal[:n],lim.support)
            top2=float(np.nextafter(np.sort(short)[lim.rank-1],0.)) if lim.rank else 0.
            envelopes.append(dict(n=n,policy=label,tolerance_rank=lim.rank,radius=lim.radius,
                                  top2_conservative_radius=top2,cal_envelope_pct=100*lim.envelope(cal[:n]).mean(),
                                  val_envelope_pct=100*env.mean(),val_disjoint_envelope_pct=100*env[hold].mean(),
                                  val_envelope_count=int(env.sum())))
            if n==4000:
                bounds[label]=env
                docs={}
                if lim.shape=="box":
                    # The support identity is attainable at a continuous box vertex.
                    low=lim.radius*np.minimum(0.,shifts.min(0))
                    high=lim.radius*np.maximum(0.,shifts.max(0))
                    bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(bool)
                    vertices=np.where(bits,high,low)
                    subset=np.arange(0,len(val),max(1,len(val)//256))
                    local=scores[subset]
                    top=local.argmax(1)
                    violated=np.zeros(len(local),bool)
                    for vertex in vertices:
                        revised=local-vertex@B
                        copy=revised.copy()
                        copy[np.arange(len(local)),top]=-np.inf
                        violated|=copy.max(1)>=revised[np.arange(len(local)),top]
                    assert np.array_equal(violated,env[subset])
    write_csv("envelopes",envelopes)
    unique=np.unique(np.vstack(list(states_by_run.values())),axis=0)
    masks=exact_flip_masks(scores,B,unique)
    lookup={tuple(a):j for j,a in enumerate(unique)}
    subset_masks={name:np.packbits(env) for name,env in bounds.items()}
    weight=np.array([bin(j).count("1") for j in range(256)],np.uint8)
    rates=100*weight[masks].sum(1)/len(val)
    for r in rows:
        ix=np.array([lookup[tuple(z)] for z in states_by_run[r["run"]]])
        combined=np.bitwise_or.reduce(masks[np.unique(ix)],axis=0)
        flip=np.unpackbits(combined)[:len(val)].astype(bool)
        r.update(clean_ever=int(flip.sum()),ever_pct=100*flip.mean(),mean_flip_pct=float(rates[ix[:-1]].mean()),
                 max_flip_pct=float(rates[ix].max()),final_flip_pct=float(rates[ix[-1]]),
                 disjoint_ever_pct=100*flip[hold].mean())
        if r["policy"] in bounds:
            assert not (combined&~subset_masks[r["policy"]]).any()
    write_csv("streams",rows)
    # Independent, explicitly finite-population tolerance-limit stress check.
    stress=[]
    for n in (200,1000,4000):
        ranks={k:v.rank for k,v in limits_by_n[n].items()}
        rng=np.random.default_rng(81621)
        for shape in ("box","ball"):
            c=population[shape]
            pop=np.sort(c)
            risks={"certified":[],"empirical":[]}
            for _ in range(1000):
                sample=np.sort(c[rng.integers(len(c),size=n)])
                for label,k in [("certified",ranks[shape]),("empirical",int(np.ceil(n*.05)))]:
                    rad=np.nextafter(sample[k-1],0.) if k else 0.
                    risks[label].append(np.searchsorted(pop,rad,side="right")/len(c))
            for label,values in risks.items():
                values=np.asarray(values)
                stress.append(dict(n=n,shape=shape,quantile=label,replicates=len(values),
                                   exceedances=int((values>.05).sum()),mean_risk_pct=100*values.mean()))
    write_csv("resampled_validation",stress)
    np.savez_compressed(OUT/"source_geometry.npz",mu=mu,U=U,B=B,scale=scale,shift_means=shifts,
                        **{k+"_radius":v.radius for k,v in limits.items()},
                        **{k+"_lo_int":v.lo_int for k,v in limits.items()},
                        **{k+"_hi_int":v.hi_int for k,v in limits.items()})
    (OUT/"verification.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
