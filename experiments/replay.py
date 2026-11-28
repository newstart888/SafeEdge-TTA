"""Replay isolated recordings from frozen pooled features. Predictions use only previous native winners/logits."""
import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
METHODS = ("frozen", "cert_margin", "emp_margin", "cert_msp", "full_vote", "full_mean", "cert_mean")


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_lock(iteration, reencoded=False, dataset='both'):
    lock=read_json(HERE/"LOCK.json")
    for base, key in [(HERE,"revision_inputs"),(iteration,"original_inputs")]:
        for name,expected in lock[key].items():
            if reencoded and key=="original_inputs":
                # Pixel features may vary numerically. The ImageNet source-ID and labelled
                # video manifests are invariant to the encoder and remain independently verifiable.
                protected_ids=name in ("imagenet/manifest.json","imagenet/train_audit_ids.json",
                                       "imagenet/video_robust/frames.json")
                metadata=name.startswith("imagenet/video_robust/metadata/")
                if dataset=="core" or not (protected_ids or metadata):
                    continue
            if sha(base/name)!=expected:
                raise RuntimeError(f"Input differs from frozen version: {name}")


def eligibility(logits, params):
    best = np.partition(logits, -2, axis=1)[:, -2:].astype(float)
    gap = best[:,1]-best[:,0]
    msp = np.empty(len(gap))
    for i in range(0,len(gap),256):
        x = logits[i:i+256].astype(float)
        msp[i:i+len(x)] = 1/np.exp(x-x.max(1,keepdims=True)).sum(1)
    t=params["thresholds"]
    return gap, msp, {"cert_margin":gap<=t["margin_cert"],"emp_margin":gap<=t["margin_emp5"],
                      "cert_msp":msp<=t["msp_cert"]}


def check_cal(cal, anchors, params):
    g,m,e=eligibility(cal,params)
    assert len(cal)==4000 and len(anchors)==200
    assert binom.cdf(177,4000,.05)<=.05<binom.cdf(178,4000,.05)
    expected = [np.nextafter(np.sort(g)[177]*(1-1e-12),0),np.quantile(g,.05),
                np.nextafter(np.sort(m)[177]*(1-1e-12),0)]
    # Native float32 GEMM implementations may differ by a few ulps across BLAS builds.
    np.testing.assert_allclose(expected,[params["thresholds"][k] for k in ("margin_cert","margin_emp5","msp_cert")],
                               rtol=2e-4,atol=2e-6)
    a=eligibility(anchors,params)[0]
    np.testing.assert_allclose(params["vote_strength"], max(expected[0],np.median(a)),rtol=2e-4,atol=2e-6)
    return dict(recomputed=expected, selected={k:int(v.sum()) for k,v in e.items()})


def load_data(dataset, it):
    if dataset=="core":
        video=it/"video"
        model=np.load(video/"source_model.npz")
        def load(s):
            with np.load(video/f"cache/session{s}.npz") as d:
                return d["clean"].astype(float)@model["w"]+model["b"],d["object"],d["frame"]
        src=load(9)[0]
        def streams():
            for s in (3,7,10):
                scores, obj, frame = load(s)
                for o in np.unique(obj):
                    ids=np.flatnonzero(obj==o)
                    ids=ids[np.argsort(frame[ids])]
                    yield f"s{s:02d}_o{o:02d}", str(o),frame[ids],scores[ids],(obj[ids]-1)
        return src[model["draw"]],load(8)[0],{"protected_census":src,"transfer":load(11)[0]},None,streams()
    im=it/"imagenet"
    vid=im/"video_robust"
    head=np.load(im/"cache/head.npz")
    def score(file):
        return np.load(file,mmap_mode="r") @ head["W"] + head["b"]
    def source(k):
        return score(im/f"cache/{k}_clean.npy")
    scores=score(vid/"pooled.npy")
    names=[r["path"] for r in read_json(vid/"frames.json")]
    meta=lambda n: read_json(vid/f"metadata/{n}.json")
    classes={v[0]:int(k) for k,v in meta("imagenet_vid_class_index").items()}
    classmap=meta("wnid_map")
    native=meta("imagenet_class_index")
    lut=np.array([classes.get(classmap.get(native[str(i)][0]),30) for i in range(1000)])
    assert (lut<30).sum()==288
    groups=defaultdict(list)
    for i,name in enumerate(names):
        p=Path(name)
        groups[p.parent.name].append((int(p.stem),i))
    labels=meta("labels")
    def streams():
        for name,seq in sorted(groups.items()):
            frames,ids=np.array(sorted(seq)).T
            accepted=np.zeros((len(ids),31),bool)
            for j,i in enumerate(ids):
                accepted[j,labels[names[i]]]=True
            yield name,name,frames,scores[ids],accepted
    return source("cal"),source("anchor"),{"protected_draws":source("train_audit"),"transfer":source("val")},lut,streams()


def states(scores,gain):
    scores=scores.astype(float)
    votes=np.zeros_like(scores)
    idx=np.arange(len(scores))
    votes[idx,scores.argmax(1)]=1
    past=np.maximum(0,idx-16)
    def lagged(v):
        prefix=np.vstack([np.zeros((1,v.shape[1])),np.cumsum(v,axis=0)])
        return prefix[idx]-prefix[past]
    return lagged(votes)*(gain/np.maximum(1,idx-past))[:,None],lagged(scores)


class Monitor:
    def __init__(self, logits, params):
        self.logits=logits
        self.transpose=np.ascontiguousarray(logits.T)
        self.win=logits.argmax(1)
        self.top=logits[np.arange(len(logits)),self.win].astype(float)
        self.eligible=eligibility(logits,params)[2]

    def vote_union(self,h):
        # A positive boost to a rival is necessary. For each rival and incumbent try
        # the state maximizing their difference, with exact direct-score tie handling.
        changed=np.zeros(len(self.win),bool)
        for c in np.flatnonzero(h.max(0)>0):
            best_time=np.argmax(h[:,c,None]-h,axis=0)[self.win]
            challenger=self.transpose[c]+h[best_time,c]
            incumbent=self.top+h[best_time,self.win]
            changed |= (challenger>incumbent)|((challenger==incumbent)&(c<self.win))
            ambiguous=np.flatnonzero((~changed)&(self.win!=c)&(np.abs(challenger-incumbent)<1e-12))
            if len(ambiguous):
                l=self.transpose[c,ambiguous]+h[:,c,None]
                r=self.top[ambiguous]+h[:,self.win[ambiguous]]
                changed[ambiguous]=((l>r)|((l==r)&(c<self.win[ambiguous]))).any(0)
        return changed

    def mean_union(self,h):
        # First find cheap explicit witnesses. Exhaustively re-score every remaining case.
        pending=np.arange(len(self.win))
        for t in range(len(h)-1,0,-1):
            if not len(pending):
                break
            c=h[t].argmax()
            w=self.win[pending]
            l=self.transpose[c,pending]+h[t,c]
            r=self.top[pending]+h[t,w]
            pending=pending[(l<r)|((l==r)&(c>=w))]
        for offset in h[:0:-1]:
            if not len(pending):
                break
            survivors=[]
            for k in range(0,len(pending),256):
                ix=pending[k:k+256]
                survivors.append(ix[(self.logits[ix]+offset).argmax(1)==self.win[ix]])
            pending=np.concatenate(survivors)
        changed=np.ones(len(self.win),bool)
        changed[pending]=False
        return changed


def population_bound(method):
    if method=="frozen":
        return 0.
    return 5. if method in ("cert_margin","cert_msp","cert_mean") else None


def prediction(scores,lut):
    n=scores.argmax(1)
    if lut is None:
        return n,n
    return n,np.stack([scores[:,lut==k].max(1) for k in range(30)],axis=1).argmax(1)


def masks_by_method(vote,mean,masks):
    return {"frozen":np.zeros_like(vote),"full_vote":vote,"full_mean":mean,
            "cert_mean":mean & masks["cert_margin"], **{k:vote & mask for k,mask in masks.items()}}


def run(dataset,it,out,reencoded=False):
    params=read_json(HERE/"parameters.json")[dataset]
    cal,anchor,sources,lut,streams=load_data(dataset,it)
    checks=check_cal(cal,anchor,params)
    monitors={k:Monitor(x,params) for k,x in sources.items()}
    geom=[]; arrays={}
    for name,mon in monitors.items():
        for k,v in mon.eligible.items():
            arrays[f"{name}_{k}_eligible"]=np.packbits(v)
            geom.append(dict(dataset=dataset,bank=name,method=k,eligible=int(v.sum()),n=len(v)))
    target=[]; audit=[]; traces=defaultdict(list); sequence=[]; mask_lists=defaultdict(list)
    with (HERE/"split.csv").open(newline="") as f:
        expected={r["recording"]:r for r in csv.DictReader(f) if r["dataset"]==dataset and r["role"]=="target"}
    for j,(record,cluster,frames,s,y) in enumerate(streams):
        if j%100==0:
            print(dataset,j,record,flush=True)
        assert record in expected and len(frames)==int(expected[record]["frame_count"])
        assert frames[0]==int(expected[record]["first_frame"]) and frames[-1]==int(expected[record]["last_frame"])
        assert np.all(np.diff(frames)>0)
        sequence.append(record)
        traces["frame"].append(frames)
        vote,mean=states(s,params["vote_strength"])
        f=prediction(s,lut)
        v=prediction(s+vote,lut)
        m=prediction(s+mean,lut)
        eligible=eligibility(s,params)[2]
        pred={"frozen":f,"full_vote":v,"full_mean":m}
        for k in ("cert_margin","emp_margin","cert_msp","cert_mean"):
            route=eligible["cert_margin" if k=="cert_mean" else k]
            alt=m if k=="cert_mean" else v
            pred[k]=tuple(np.where(route,b,a) for a,b in zip(f,alt))
        good0=f[1]==y if lut is None else y[np.arange(len(s)),f[1]]
        for k,(native,task) in pred.items():
            if lut is None:
                good=task==y
                nativegood=good
            else:
                good=y[np.arange(len(s)),task]
                nativegood=y[np.arange(len(s)),lut[native]]
            traces[k+"_native"].append(native)
            traces[k+"_task"].append(task)
            traces[k+"_correct"].append(good)
            traces[k+"_native_correct"].append(nativegood)
            target.append(dict(dataset=dataset,recording=record,cluster=cluster,method=k,frames=len(s),correct=int(good.sum()),
                               native_correct=int(nativegood.sum()),gained=int((good&~good0).sum()),lost=int((~good&good0).sum())))
        for name,mon in monitors.items():
            vu=mon.vote_union(vote)
            mu=mon.mean_union(mean)
            for typ,a in (("vote",vu),("mean",mu)):
                mask_lists[f"{name}_{typ}_unions"].append(np.packbits(a))
            for k,changed in masks_by_method(vu,mu,mon.eligible).items():
                audit.append(dict(dataset=dataset,recording=record,cluster=cluster,method=k,bank=name,n=len(changed),
                                  ever_count=int(changed.sum()),population_bound_pct=population_bound(k)))
    assert set(sequence)==set(expected) and len(sequence)==len(expected)
    out.mkdir(exist_ok=True,parents=True)
    for suffix,rows in [("target",target),("audit",audit),("geometry",geom)]:
        with (out/f"{dataset}_{suffix}.csv").open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    arrays.update({k:np.stack(v) for k,v in mask_lists.items()})
    arrays.update({k:np.concatenate(v).astype("int16") for k,v in traces.items()})
    arrays["recording"]=np.array(sequence)
    arrays["rowptr"]=np.r_[0,np.cumsum([len(v) for v in traces["frame"]])]
    np.savez_compressed(out/f"{dataset}_raw.npz",**arrays)
    (out/f"{dataset}_run.json").write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reencoded_inputs=reencoded,calibration_recheck=checks,lock_sha256=sha(HERE/"LOCK.json"),script_sha256=sha(Path(__file__))),indent=2))
    print(dataset,"complete",len(sequence),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iteration",type=Path,default=HERE.parents[1]/"iteration")
    ap.add_argument("--output",type=Path,default=HERE/"results")
    ap.add_argument("--dataset",choices=["core","vid","both"],default="both")
    ap.add_argument("--reencoded-inputs",action="store_true",help="Allow byte-different source feature files after re-extraction; still verify saved protocol, recording list, source-only thresholds and dimensions.")
    args=ap.parse_args()
    if args.reencoded_inputs and args.output.resolve()==(HERE/"results").resolve():
        ap.error("Set --output to a separate directory when using re-encoded inputs.")
    verify_lock(args.iteration,args.reencoded_inputs,args.dataset)
    with threadpool_limits(3):
        for ds in (("core","vid") if args.dataset=="both" else (args.dataset,)):
            run(ds,args.iteration,args.output,args.reencoded_inputs)
