"""Post-hoc source trajectory diagnostic for the T3A warm and updated class templates."""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from replay import WarmHead,Winner,write_csv,norm
from encode import HERE,BASE,rows


def analyze(cache,raw,out):
    targets=rows(BASE/"transfer/locked/targets.csv")
    bank=np.array([r["bank"] for r in rows(BASE/"transfer/locked/monitors.csv")])
    trajectory=[]; capture=[]
    for b in ("r18","r50"):
        data=np.load(cache/f"{b}.npz")
        f,s=data["target_feature"],data["target_score"]
        z=data["source_feature"].astype(float); native=data["source_score"].argmax(1)
        head=WarmHead(data["weight"],data["bias"])
        warm=z@head.weights.T
        warm_top=warm.argmax(1)
        masks={(r["recording"],r["bank"]):r["mask_hex"] for r in rows(raw/f"{b}_ever.csv") if r["predictor"]=="t3a" and r["policy"]=="full"}
        for (obj,view),g in groupby(enumerate(targets),lambda v:(v[1]["object"],v[1]["view"])):
            ix=np.array([i for i,r in g])
            vectors,classes=head.updates(f[ix],s[ix])
            active,seq=np.unique(classes,return_inverse=True)
            model=Winner(warm,active)
            live=model.live.copy()
            cols=z@vectors.T
            ever=np.zeros(len(z),bool)
            rec=f"{obj}_v{view}"
            for t in range(len(ix)):
                now=model.predict(live)
                changed=now!=native
                if t==1:
                    novel=changed&~ever
                    c=classes[0]
                    for key in ("source","validation"):
                        pick=bank==key
                        capture.append(dict(backbone=b,recording=rec,object=obj,bank=key,monitor_n=int(pick.sum()),
                                initial_pseudoclass=int(c),warm_in_class=int(((warm_top==c)&pick).sum()),
                                after_one_in_class=int(((now==c)&pick).sum()),newly_changed=int((novel&pick).sum()),
                                newly_to_pseudoclass=int((novel&(now==c)&pick).sum())))
                ever|=changed
                if t in (0,1,4,16,32) or t==len(ix)-1:
                    for key in ("source","validation"):
                        pick=bank==key
                        trajectory.append(dict(backbone=b,recording=rec,object=obj,bank=key,
                            stage="end" if t==len(ix)-1 else str(t),previous_frames=t,
                            ever=int(ever[pick].sum()),monitor_n=int(pick.sum())))
                live[:,seq[t]]=cols[:,t]
            for key in ("source","validation"):
                assert np.packbits(ever[bank==key]).tobytes().hex()==masks[rec,key]
    write_csv(out/"trajectory.csv",trajectory)
    write_csv(out/"first_support.csv",capture)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--records",type=Path,default=HERE/"records")
    a=p.parse_args()
    with threadpool_limits(4):analyze(a.cache,a.records,a.records)
