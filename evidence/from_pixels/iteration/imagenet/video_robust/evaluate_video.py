"""Prequential scoring of unique real frames with the original ImageNet-1K classifier."""
import importlib.util
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
IM=HERE.parent
spec=importlib.util.spec_from_file_location("imagenet_replay",IM/"evaluate.py")
im=importlib.util.module_from_spec(spec)
spec.loader.exec_module(im)


def main(prefix=False):
    out=HERE/"prefix256" if prefix else HERE
    meta=lambda key:json.loads((HERE/"metadata"/(key+".json")).read_text())
    labels,pm=meta("labels"),meta("pmsets")
    vid_classes,inet,rev=meta("imagenet_vid_class_index"),meta("imagenet_class_index"),meta("rev_wnid_map")
    native={v[0]:int(k) for k,v in inet.items()}
    vlabel={v[0]:int(k) for k,v in vid_classes.items()}
    group={vlabel[v]:[native[q] for q in fine] for v,fine in rev.items()}
    assert set(group)==set(range(30))
    mapped=np.full(1000,30)
    for g,v in group.items():mapped[v]=g
    assert (mapped<30).sum()==288
    manifest=json.loads((IM/"manifest.json").read_text())
    assert manifest["classes"]==[inet[str(i)][0] for i in range(1000)]
    files=[a["path"] for a in json.loads((out/"frames.json").read_text())]
    if prefix:
        recovered=set(files)
        pm={a:near for a,near in pm.items() if a in recovered and all(j in recovered for j in near)}
        labels={k:labels[k] for k in recovered}
    assert set(files)==set(labels)
    file_index={name:i for i,name in enumerate(files)}
    allowed=np.zeros((len(files),31),bool)
    for i,k in enumerate(files):allowed[i,labels[k]]=True
    assert not allowed[:,30].any()
    clip_of=lambda k:Path(k).parent.name
    clips=sorted({clip_of(k) for k in files})
    byclip={clip:[] for clip in clips}
    for i,k in enumerate(files):byclip[clip_of(k)].append(i)
    for clip in clips:byclip[clip].sort(key=lambda i:int(Path(files[i]).stem))
    anchors={clip_of(a):a for a in pm}
    assert len(pm)==len(anchors)==len(clips)
    for clip,a in anchors.items():assert set([a,*pm[a]])=={files[i] for i in byclip[clip]}
    index_inet=np.array([native[inet[str(i)][0]] for i in range(1000)])
    assert np.array_equal(index_inet,np.arange(1000))
    z=np.load(out/"pooled.npy",mmap_mode="r")
    params=np.load(IM/"results/source_geometry.npz")
    head=np.load(IM/"cache/head.npz")
    W,b=head["W"],head["b"]
    B,scale,U,mu,shifts=[params[k] for k in ("B","scale","U","mu","shift_means")]
    coords=z.astype(np.float64)@U/scale-mu@U
    scores=im.logits(z,W,b)
    cal=im.logits(np.load(IM/"cache/cal_clean.npy"),W,b)
    anchor=im.logits(np.load(IM/"cache/anchor_clean.npy"),W,b)
    limits=im.core.fit_bounds(B,cal,shifts)
    rows=[];perclip=[];traces={};states_by_key={};confidence=[]
    policies=("frozen","old_gate","box","ball")
    for seed in (41,42,43):
        order=np.random.default_rng(seed).permutation(len(clips))
        ids=np.concatenate([byclip[clips[i]] for i in order])
        traces[f"{seed}_ids"]=ids.astype(np.int32)
        n=len(ids);full=n//64*64
        for policy in policies:
            s=scores[ids]
            pred,act,states,_=im.replay(s[:full],coords[ids[:full]],B,anchor,policy,limits.get(policy))
            nativepred=np.zeros(n,dtype=np.int16)
            limited=np.zeros(n,dtype=np.int8)
            for i in range(len(states)):
                index=slice(i*64,min(i*64+64,n))
                adjusted=s[index]-(states[i]/4096)@B
                nativepred[index]=adjusted.argmax(1)
                collapsed=np.stack([adjusted[:,group[k]].max(1) for k in range(30)],axis=1)
                limited[index]=collapsed.argmax(1)
            assert np.array_equal(nativepred[:full],pred)
            key=f"{seed}_{policy}"
            states_by_key[key]=states
            traces[key+"_states"]=states.astype("i2")
            traces[key+"_actions"]=act
            traces[key+"_native_prediction"]=nativepred
            traces[key+"_restricted_prediction"]=limited
            for mode,class_pred in [("native_void",mapped[nativepred]),("restricted_30",limited)]:
                correct=np.zeros(n,bool)
                correct[ids]=allowed[ids,class_pred]
                r=dict(seed=seed,policy=policy,scoring=mode,frames=n,correct=int(correct.sum()),
                       frame_top1_pct=100*correct.mean(),groups=len(clips),native_void_pct=100*(mapped[nativepred]==30).mean(),
                       native_target_changed_pct=100*np.mean(nativepred!=s.argmax(1)),commits=int((act==2).sum()),
                       distinct_states=len(np.unique(states,axis=0)))
                a_hits=pm_hits=0
                for clip in clips:
                    ci=byclip[clip]
                    good=int(correct[ci].sum())
                    agood=int(correct[file_index[anchors[clip]]])
                    pg=int(good==len(ci))
                    a_hits+=agood;pm_hits+=pg
                    perclip.append(dict(seed=seed,policy=policy,scoring=mode,clip=clip,n=len(ci),correct=good,anchor=agood,pm10=pg))
                r.update(anchor_pct=100*a_hits/len(clips),pm10_pct=100*pm_hits/len(clips))
                rows.append(r)
    unique=np.unique(np.vstack(list(states_by_key.values())),axis=0)
    lookup={tuple(a):j for j,a in enumerate(unique)}
    for prefix,filename in (("val","val_clean.npy"),("train","train_audit_clean.npy")):
        clean=im.logits(np.load(IM/"cache"/filename,mmap_mode="r"),W,b)
        masks=im.exact_flip_masks(clean,B,unique)
        fullmasks={k:limit.envelope(clean) for k,limit in limits.items()}
        for r in rows:
            state=states_by_key[f"{r['seed']}_{r['policy']}"]
            ix=np.unique([lookup[tuple(q)] for q in state])
            mask=np.unpackbits(np.bitwise_or.reduce(masks[ix],axis=0))[:len(clean)].astype(bool)
            r[prefix+"_ever_pct"]=100*mask.mean()
            if r["policy"] in fullmasks:assert not (mask & ~fullmasks[r["policy"]]).any()
    data=pd.DataFrame(rows)
    clipscores=pd.DataFrame(perclip)
    cols=["frame_top1_pct","anchor_pct","pm10_pct","native_void_pct","native_target_changed_pct","val_ever_pct","train_ever_pct","commits","distinct_states"]
    data.to_csv(out/"streams.csv",index=False)
    data.groupby(["scoring","policy"])[cols].mean().to_csv(out/"summary.csv")
    clipscores.to_csv(out/"per_clip.csv",index=False)
    for mode,g in clipscores.groupby("scoring"):
        n=g.groupby("clip").n.mean().to_numpy()
        for metric in ("correct","anchor","pm10"):
            arr=g.groupby(["clip","policy"])[metric].mean().unstack()
            for baseline in ("frozen","old_gate","ball"):
                difference=(arr.box-arr[baseline]).to_numpy()
                den=n if metric=="correct" else np.ones_like(n)
                rng=np.random.default_rng(3175)
                boot=[]
                for batch in range(40):
                    idx=rng.integers(len(n),size=(250,len(n)))
                    boot.extend(100*difference[idx].sum(1)/den[idx].sum(1))
                ci=np.quantile(boot,[.025,.975])
                confidence.append(dict(scoring=mode,metric=metric,contrast="box_minus_"+baseline,
                                       difference_pp=100*difference.sum()/den.sum(),lo_pp=ci[0],hi_pp=ci[1]))
    pd.DataFrame(confidence).to_csv(out/"clip_bootstrap.csv",index=False)
    np.savez_compressed(out/"states_and_predictions.npz",**traces)
    lens=np.array([len(byclip[v]) for v in clips])
    summary=dict(clip_count=len(clips),frames=len(files),min_frames=int(lens.min()),max_frames=int(lens.max()),
                 median_frames=float(np.median(lens)),mean_frames=float(lens.mean()),singletons=int((lens==1).sum()),
                 multilabel_frames=int((allowed.sum(1)>1).sum()),mapped_native_classes=int((mapped<30).sum()),
                 void_native_classes=int((mapped==30).sum()),labeled_void=int(allowed[:,30].sum()),
                 full_batches_per_seed=len(files)//64,tail_frames=len(files)%64)
    (out/"verification.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
    print(data.groupby(["scoring","policy"])[cols].mean().round(3).to_string(),flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--prefix",action="store_true")
    with threadpool_limits(3):main(args.parse_args().prefix)
