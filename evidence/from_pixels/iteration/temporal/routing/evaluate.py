"""Risk-controlled routing of a causal video predictor, with exact monitor unions."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ITER=HERE.parents[1]
sys.path.insert(0,str(ITER/"certificate"))
from core import order_index

def margin(scores):
    top=np.partition(scores,-2,axis=1)[:,-2:].astype(float)
    return top[:,1]-top[:,0]

def threshold(calibration):
    k=order_index(len(calibration),.05,.05)
    return np.nextafter(np.sort(margin(calibration))[k-1]*(1.-1.e-12),0.)

def unit(x):
    return x / np.linalg.norm(x,axis=1,keepdims=True).clip(min=1e-12)


def cut_threshold(clean, disturbed, labels):
    ref=unit(clean)
    pos=np.concatenate([1-np.sum(ref*unit(view),axis=1) for view in disturbed])
    rng=np.random.default_rng(701)
    pick=np.array([rng.choice(np.flatnonzero(labels!=label)) for label in labels])
    neg=1-np.sum(ref*ref[pick],axis=1)
    first=np.quantile(pos,.95); second=np.quantile(neg,.05)
    return dict(same_q95=float(first),different_q05=float(second),threshold=float((first+second)/2))


def past_sum(scores,features=None,cutoff=None):
    prefix=np.vstack([np.zeros((1,scores.shape[1])),np.cumsum(scores,axis=0,dtype=float)])
    n=np.arange(len(scores)); first=np.maximum(0,n-16)
    cut=np.zeros(len(scores),bool)
    if cutoff is not None:
        normalized=unit(features)
        cut[1:]=1-np.einsum("ij,ij->i",normalized[:-1],normalized[1:])>cutoff
        # A change at t is discovered after scoring t; it can affect t+1 onward.
        last=np.maximum.accumulate(np.where(cut,n,0))
        first=np.maximum(first,np.r_[0,last[:-1]])
    result=prefix[n]-prefix[first]
    for i in (0,1,15,16,17,len(scores)-1):
        np.testing.assert_allclose(result[i],scores[first[i]:i].astype(float).sum(0),atol=1e-8)
    return result,cut


def exact_union(clean,history):
    fixed=clean.argmax(axis=1)
    pending=np.arange(len(clean))
    # A witness at any time suffices. Every state is tested until no pending image remains.
    first=np.unique(np.linspace(1,len(history)-1,min(200,len(history)-1),dtype=int))
    rest=np.setdiff1d(np.arange(len(history)),first)
    for t in np.r_[first,rest]:
        if len(pending)==0:break
        segments=[]
        for b in range(0,len(pending),1024):
            ids=pending[b:b+1024]
            keep=(clean[ids]+history[t]).argmax(1)==fixed[ids]
            segments.append(ids[keep])
        pending=np.concatenate(segments)
    changed=np.ones(len(clean),bool)
    changed[pending]=False
    return changed

def main(use_cuts=False):
    records=[]; rows=[]; risks=[]; traces={}; cuts=[]; configs={}; vote_strength={}
    out=HERE/"cuts" if use_cuts else HERE
    out.mkdir(exist_ok=True)
    def run(dataset,stream,scores,clip_ids,within,accepted,features,cal,monitors,groups=None):
        radius=threshold(cal)
        qualify=margin(scores)<=radius
        past,cut=past_sum(scores,features,configs[dataset]["threshold"] if use_cuts else None)
        if use_cuts:
            boundary=(within==0); boundary[0]=False
            cuts.append(dict(dataset=dataset,stream=stream,true_cuts=boundary.sum(),detected=cut.sum(),
                hit=(boundary&cut).sum(),false_alarm=(cut&~boundary).sum(),miss=(boundary&~cut).sum()))
        if not use_cuts:
            winner=scores.argmax(1)
            vote=np.zeros(scores.shape,dtype=float)
            vote[np.arange(len(vote)),winner]=1.
            history,_=past_sum(vote)
            history*=vote_strength[dataset]/np.minimum(16,np.maximum(1,np.arange(len(vote))))[:,None]
            archive=np.load(ITER/"temporal"/"core50"/f"session{stream}.npz" if dataset=="core"
                            else ITER/"temporal"/"vid"/"temporal_traces.npz")
        for monitor,clean in monitors.items():
            mask=exact_union(clean,past)
            vulnerable=margin(clean)<=radius
            seen=[("frozen",np.zeros_like(mask)),("causal_mean",mask),("routed_mean",mask&vulnerable)]
            if not use_cuts:
                if dataset=="core" and monitor=="protected":
                    full_vote=exact_union(clean[vulnerable],history)
                    found=np.zeros(len(clean),bool)
                    found[vulnerable]=full_vote
                else:
                    key="vote_ever" if dataset=="core" else f"{stream}_unrestricted_{'train' if monitor=='protected' else 'val'}_ever"
                    packed=archive[key]
                    full_vote=np.unpackbits(packed)[:len(clean)].astype(bool) if len(packed)!=len(clean) else packed.astype(bool)
                    found=full_vote&vulnerable
                seen.append(("routed_vote",found))
            for label,changed in seen:
                risks.append(dict(dataset=dataset,stream=stream,monitor=monitor,policy=label,n=len(mask),
                    possible_pct=100*vulnerable.mean(),ever_pct=100*changed.mean(),ever_count=changed.sum()))
                traces[f"{dataset}_{stream}_{monitor}_{label}_ever"]=np.packbits(changed)
        methods=["frozen","causal_mean","routed_mean"]
        if not use_cuts:
            methods.append("routed_vote")
        for label in methods:
            if label=="frozen":cur=scores
            elif label=="causal_mean":cur=scores+past
            elif label=="routed_mean":cur=scores+past*qualify[:,None]
            else:cur=scores+history*qualify[:,None]
            native=cur.argmax(1)
            modes={"fine":native}
            if groups is not None:
                mapped,subclass=groups
                modes={"native_void":mapped[native],"restricted_30":np.stack([cur[:,g].max(1) for g in subclass],axis=1).argmax(1)}
            for which,pred in modes.items():
                good=accepted[np.arange(len(scores)),pred]
                name=f"{dataset}_{stream}_{label}_{which}"
                traces[name+"_pred"]=pred.astype("i2")
                for clip in np.unique(clip_ids):
                    idx=clip_ids==clip
                    records.append(dict(dataset=dataset,stream=stream,clip=clip,mode=which,method=label,
                        frames=idx.sum(),correct=good[idx].sum(),start_n=(idx&(within==0)).sum(),start_correct=good[idx&(within==0)].sum(),
                        first_n=(idx&(within<16)).sum(),
                        first_correct=good[idx&(within<16)].sum(),after_n=(idx&(within>=16)).sum(),
                        after_correct=good[idx&(within>=16)].sum()))
                rows.append(dict(dataset=dataset,stream=stream,mode=which,method=label,n=len(scores),correct=int(good.sum()),
                    top1=100*good.mean(),eligibility=100*qualify.mean(),radius=radius))
        print(dataset,stream,[(r["mode"],r["method"],round(r["top1"],3)) for r in rows if r["dataset"]==dataset and r["stream"]==stream],flush=True)

    vd=ITER/"video";p=np.load(vd/"source_model.npz")
    def core(s):
        data=np.load(vd/"cache"/f"session{s}.npz")
        y=data["object"].astype(int)-1
        scores=data["clean"].astype(float)@p["w"]+p["b"]
        return y,scores
    if use_cuts:
        basis=np.load(vd/"cache"/"session6.npz")
        configs["core"]=cut_threshold(basis["clean"],[basis[v] for v in ("dim","motion","warm","grain")],basis["object"])
    monitors={"protected":core(9)[1],"heldout":core(11)[1]}
    cal=monitors["protected"][p["draw"]]
    vote_strength["core"]=float(json.loads((ITER/"temporal/core50/settings.json").read_text())["unrestricted"])
    for s in (3,7,10):
        y,scores=core(s)
        within=np.concatenate([np.arange((y==c).sum()) for c in np.unique(y)])
        run("core",s,scores,y,within,np.eye(50,dtype=bool)[y],np.load(vd/"cache"/f"session{s}.npz")["clean"],cal,monitors)
    im=ITER/"imagenet";vid=im/"video_robust";head=np.load(im/"cache"/"head.npz")
    def logits(x):
        return np.asarray(x,dtype="f4")@head["W"]+head["b"]
    if use_cuts:
        basis_labels=np.array([v[1] for v in json.loads((im/"manifest.json").read_text())["splits"]["basis"]])
        read=lambda k:np.load(im/"cache"/f"basis_{k}.npy")
        configs["vid"]=cut_threshold(read("clean"),[read(v) for v in ("dim","motion","warm","grain")],basis_labels)
    vote_strength["vid"]=float(json.loads((ITER/"temporal/vid/geometry.json").read_text())["unrestricted_strength"])
    features=np.load(vid/"pooled.npy")
    scores=logits(features)
    cal=logits(np.load(im/"cache"/"cal_clean.npy"))
    monitors={k:logits(np.load(im/"cache"/f"{file}_clean.npy")) for k,file in (("protected","train_audit"),("heldout","val"))}
    def meta(name):
        return json.loads((vid/"metadata"/f"{name}.json").read_text())
    index=meta("imagenet_class_index");vidindex=meta("imagenet_vid_class_index")
    native={v[0]:int(k) for k,v in index.items()}; reverse=meta("rev_wnid_map")
    categories={v[0]:int(k) for k,v in vidindex.items()}
    group={categories[v]:[native[i] for i in fine] for v,fine in reverse.items()}
    mapped=np.full(1000,30)
    for g,subset in group.items():mapped[subset]=g
    files=[a["path"] for a in json.loads((vid/"frames.json").read_text())]
    labels=meta("labels");accept=np.zeros((len(files),31),dtype=bool)
    clips=np.array([Path(f).parent.name for f in files])
    for i,f in enumerate(files):accept[i,labels[f]]=True
    trace=np.load(vid/"states_and_predictions.npz")
    for seed in (41,42,43):
        ids=trace[f"{seed}_ids"]
        ordered=clips[ids]
        split=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1,len(ordered)]
        within=np.concatenate([np.arange(b-a) for a,b in zip(split,split[1:])])
        run("vid",seed,scores[ids],ordered,within,accept[ids],features[ids],cal,monitors,(mapped,[group[c] for c in range(30)]))
    if use_cuts:
        pd.DataFrame(cuts).to_csv(out/"cuts.csv",index=False)
        (out/"source_thresholds.json").write_text(json.dumps(configs,indent=2))
    pd.DataFrame(rows).to_csv(out/"streams.csv",index=False)
    pd.DataFrame(risks).to_csv(out/"source_risk.csv",index=False)
    data=pd.DataFrame(records)
    data.to_csv(out/"clips.csv",index=False)
    ci=[]
    for (d,mode),g in data.groupby(["dataset","mode"]):
        n=g.groupby(["clip","method"]).frames.sum().unstack()["frozen"].to_numpy()
        correct=g.groupby(["clip","method"]).correct.sum().unstack()
        for policy in (["causal_mean","routed_mean"] if use_cuts else ["causal_mean","routed_mean","routed_vote"]):
            delta=(correct[policy]-correct.frozen).to_numpy()
            rng=np.random.default_rng(12491)
            bootstrap=np.empty(10000)
            for start in range(0,len(bootstrap),250):
                take=rng.integers(len(n),size=(250,len(n)))
                bootstrap[start:start+250]=100*delta[take].sum(1)/n[take].sum(1)
            a,b=np.quantile(bootstrap,[.025,.975])
            ci.append(dict(dataset=d,mode=mode,policy=policy,delta_vs_frozen=100*delta.sum()/n.sum(),lo=a,hi=b))
    pd.DataFrame(ci).to_csv(out/"paired.csv",index=False)
    np.savez_compressed(out/"predictions.npz",**traces)
    print(pd.DataFrame(ci).to_string(index=False))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--cuts",action="store_true")
    with threadpool_limits(limits=2):main(parser.parse_args().cuts)

