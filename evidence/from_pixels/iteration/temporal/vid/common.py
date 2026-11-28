"""Original data, native/VID label mapping, and whole-video uncertainty."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
IM=HERE.parent.parent/"imagenet"
VIDEO=IM/"video_robust"
spec=importlib.util.spec_from_file_location("native_experiment",IM/"evaluate.py")
im=importlib.util.module_from_spec(spec)
spec.loader.exec_module(im)


class Data:
    def __init__(self):
        files=json.loads((VIDEO/"frames.json").read_text())
        self.names=[x["path"] for x in files]
        meta=lambda k:json.loads((VIDEO/"metadata"/(k+".json")).read_text())
        native=meta("imagenet_class_index"); coarse=meta("imagenet_vid_class_index")
        vi={v[0]:int(k) for k,v in coarse.items()}
        wn=meta("wnid_map")
        self.lut=np.array([vi.get(wn.get(native[str(i)][0]),30) for i in range(1000)])
        self.restricted=np.flatnonzero(self.lut<30)
        assert len(self.restricted)==288
        labels=meta("labels")
        self.labels=np.zeros((len(files),31),bool)
        for i,k in enumerate(self.names):self.labels[i,labels[k]]=True
        allclips=[Path(k).parent.name for k in self.names]
        self.clips,self.clip=np.unique(allclips,return_inverse=True)
        lookup={v:i for i,v in enumerate(self.names)}
        self.anchors=np.array(sorted(lookup[k] for k in meta("pmsets")))
        assert len(self.anchors)==len(self.clips)==1109
        self.counts=np.bincount(self.clip)
        self.ord={s:np.load(VIDEO/"states_and_predictions.npz")[f"{s}_ids"] for s in (41,42,43)}
        head=np.load(IM/"cache/head.npz");self.W,self.b=head["W"],head["b"]
        self.z=np.load(VIDEO/"pooled.npy",mmap_mode="r")
        self.scores=im.logits(self.z,self.W,self.b)
        self.cal=self.source("cal_clean")
        self.anchor=self.source("anchor_clean")
        self.B=np.load(IM/"results/source_geometry.npz")["B"]
    def source(self,name):
        return im.logits(np.load(IM/f"cache/{name}.npy",mmap_mode="r"),self.W,self.b)
    def predict(self,s):
        # Mapping the best of all supported subclasses is equivalent to max pooling each group.
        # Handle score ties across categories using the official category-index order.
        grouped=np.column_stack([s[:,self.lut==k].max(1) for k in range(30)])
        return s.argmax(1),grouped.argmax(1)


def add_metrics(data,ids,seed,policy,native,restricted,extra,rows,clips):
    clip=data.clip[ids]
    starts=np.r_[0,np.flatnonzero(clip[1:]!=clip[:-1])+1]
    positions=np.arange(len(clip))-np.maximum.accumulate(np.where(np.isin(np.arange(len(clip)),starts),np.arange(len(clip)),0))
    for mode,pred in (("native_void",data.lut[native]),("restricted_30",restricted)):
        score=np.empty(len(ids),np.int8)
        score[ids]=data.labels[ids,pred]
        hits=np.bincount(data.clip,weights=score).astype(int)
        anchorhits=np.bincount(data.clip[data.anchors],weights=score[data.anchors]).astype(int)
        pm=hits==data.counts
        row=dict(seed=seed,policy=policy,scoring=mode,frame_top1_pct=100*score.mean(),
                 anchor_pct=100*anchorhits.mean(),pm10_pct=100*pm.mean(),
                 first_frame_pct=100*score[ids[positions==0]].mean(),
                 first_four_pct=100*score[ids[positions<4]].mean(),
                 after_four_pct=100*score[ids[positions>=4]].mean(),
                 after_sixteen_pct=100*score[ids[positions>=16]].mean(),**extra)
        rows.append(row)
        for i,name in enumerate(data.clips):
            clips.append((seed,policy,mode,name,data.counts[i],hits[i],anchorhits[i],int(pm[i])))


def save(prefix,rows,clips,main):
    streams=pd.DataFrame(rows);streams.to_csv(HERE/f"{prefix}_streams.csv",index=False)
    streams.groupby(["scoring","policy"]).mean(numeric_only=True).drop(columns="seed").to_csv(HERE/f"{prefix}_summary.csv")
    per=pd.DataFrame(clips,columns="seed policy scoring clip n correct anchor pm10".split())
    per.to_csv(HERE/f"{prefix}_clips.csv",index=False)
    data=[]
    for mode,g in per.groupby("scoring"):
        n=g.groupby("clip").n.mean().to_numpy()
        for metric in ("correct","anchor","pm10"):
            a=g.groupby(["clip","policy"])[metric].mean().unstack()
            den=n if metric=="correct" else np.ones_like(n)
            for ref in a.columns:
                if ref==main:continue
                delta=(a[main]-a[ref]).to_numpy()
                boot=[];rng=np.random.default_rng(3175)
                for _ in range(40):
                    sel=rng.integers(len(n),size=(250,len(n)))
                    boot.extend(100*delta[sel].sum(1)/den[sel].sum(1))
                data.append(dict(scoring=mode,metric=metric,contrast=main+"_minus_"+ref,
                                 delta_pp=100*delta.sum()/den.sum(),lo_pp=np.quantile(boot,.025),hi_pp=np.quantile(boot,.975)))
    pd.DataFrame(data).to_csv(HERE/f"{prefix}_paired.csv",index=False)
