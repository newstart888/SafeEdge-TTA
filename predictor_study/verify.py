"""Independent all-class argmax replay with templates rebuilt from full preceding support lists."""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from encode import HERE,BASE,rows,read,digest,check_lock

def template(supports,ent,k=20):
    # Stable sorting preserves original order at equal entropy.
    take=torch.argsort(ent,stable=True)[:k]
    return F.normalize(F.normalize(supports[take],dim=1).sum(0),dim=0)


@torch.inference_mode()
def verify(cache,records,out,device):
    check_lock()
    torch.backends.cuda.matmul.allow_tf32=False
    banks=np.array([r["bank"] for r in rows(BASE/"transfer/locked/monitors.csv")])
    answer={}
    for b in ("r18","r50"):
        data=np.load(cache/f"{b}.npz")
        source=torch.from_numpy(data["source_feature"].astype(float)).to(device)
        target=torch.from_numpy(data["target_feature"].astype(float)).to(device)
        native=torch.from_numpy(data["source_score"].astype(float)).to(device)
        ts=torch.from_numpy(data["target_score"].astype(float)).to(device)
        w0=data["weight"]; bias=data["bias"]
        weight=torch.from_numpy(w0.astype(float)).to(device)
        warm_logits=torch.from_numpy((w0@w0.T+bias).astype(float)).to(device)
        softent=lambda s:-(s.softmax(1)*s.log_softmax(1)).sum(1)
        warm_ent=softent(warm_logits); warm_class=warm_logits.argmax(1)
        warm_template=torch.zeros_like(weight)
        for c in torch.unique(warm_class).tolist():
            mask=warm_class==c;warm_template[c]=template(weight[mask],warm_ent[mask])
        base_monitor=source@warm_template.T
        base_target=target@warm_template.T
        baseline=native.argmax(1)
        masks=rows(records/f"{b}_ever.csv")
        mask_map={(r["recording"],r["predictor"],r["policy"],r["bank"]):r for r in masks}
        frame=rows(records/f"{b}_predictions.csv")
        rng=read(records/f"{b}_calibration.json")["rules"]
        mg=native.topk(2,dim=1).values.diff(dim=1).flatten().neg()
        tg=ts.topk(2,dim=1).values.diff(dim=1).flatten().neg()
        coverage=set()
        for name,group in groupby(enumerate(frame),lambda v:v[1]["recording"]):
            g=list(group); ids=np.array([i for i,r in g]); s=ts[ids]; f=target[ids]
            cls=s.argmax(1); ent=softent(s)
            source_state=base_monitor.clone()
            target_state=base_target[ids].clone()
            changed=torch.zeros((2,len(source)),dtype=torch.bool,device=device)
            verify_t=[];verify_v=[];same=[]
            for i,c in enumerate(cls.tolist()):
                past=cls[max(i-16,0):i]
                vote=torch.bincount(past,minlength=1000).double()*float(rng["vote_strength"])/max(len(past),1)
                verify_v.append((s[i]+vote).argmax())
                verify_t.append(target_state[i].argmax())
                changed[0]|=(native+vote).argmax(1)!=baseline
                changed[1]|=source_state.argmax(1)!=baseline
                wmask=warm_class==c; tmask=cls[:i+1]==c
                # Rebuild this class from all available warm and preceding target supports,
                # including previously rejected candidates, with no incremental bank mutation.
                v=template(torch.cat((weight[wmask],f[:i+1][tmask])),torch.cat((warm_ent[wmask],ent[:i+1][tmask])))
                source_state[:,c]=source@v
                target_state[:,c]=f@v
                same.append(target_state[i].argmax())
            for key,vals in [("frozen",cls),("t3a_full",torch.stack(verify_t)),("vote_full",torch.stack(verify_v)),
                             ("t3a_same_frame",torch.stack(same)),("t3a_warm",base_target[ids].argmax(1)),
                             ("tolerance",tg[ids]<=rng["margin_cert"]),("empirical",tg[ids]<=rng["margin_emp5"])]:
                np.testing.assert_array_equal([int(r[key]) for _,r in g],vals.cpu().numpy())
            for j,pred in enumerate(["vote","t3a"]):
                for policy,mask in [("full",changed[j]),("frozen",torch.zeros_like(changed[j])),
                            ("tolerance",changed[j]&(mg<=rng["margin_cert"])),("empirical",changed[j]&(mg<=rng["margin_emp5"]))]:
                    bits=mask.cpu().numpy()
                    for bank in ("source","validation"):
                        r=mask_map[name,pred,policy,bank]
                        assert np.packbits(bits[banks==bank]).tobytes().hex()==r["mask_hex"]
                        coverage.add((name,pred,policy,bank))
        assert len(coverage)==len(masks)==2400
        answer[b]=dict(frames=len(frame),recordings=150,exact_masks=len(coverage),
            counterfactual_native_comparisons=2*len(frame)*len(source),
            prediction_sha256=digest(records/f"{b}_predictions.csv"),mask_sha256=digest(records/f"{b}_ever.csv"))
        print("verified",b,answer[b],flush=True)
    out.write_text(json.dumps(answer,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--records",type=Path,default=HERE/"records")
    p.add_argument("--report",type=Path,default=HERE/"generated/verification.json");p.add_argument("--device",default="cuda")
    a=p.parse_args()
    verify(a.cache,a.records,a.report,a.device)
