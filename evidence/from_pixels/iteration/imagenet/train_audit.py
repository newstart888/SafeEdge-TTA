"""Independent sampling audit on the declared finite ImageNet training population."""
import json
import numpy as np
from scipy.special import betaincinv
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18,ResNet18_Weights
from extract import DATA,ROOT,CACHE,ImageRows
from evaluate import logits,exact_flip_masks,write_csv,core


def draw(manifest):
    used={p for s in ("fit","basis","anchor") for p,_ in manifest["splits"][s]}
    pool=[]
    for y,c in enumerate(manifest["classes"]):
        files=sorted(f"train/{c}/{p.name}" for p in (DATA/"train"/c).iterdir() if p.suffix.lower() in (".jpeg",".jpg",".png"))
        pool.extend((p,y) for p in files if p not in used)
    assert len(pool)==manifest["population_size"]
    ids=np.random.default_rng(81026).integers(len(pool),size=50000)
    return [pool[i] for i in ids]


def main():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    path=ROOT/"train_audit_ids.json"
    if not path.exists():
        path.write_text(json.dumps(draw(manifest)))
    rows=json.loads(path.read_text())
    output=CACHE/"train_audit_clean.npy"
    if not output.exists():
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        weights=ResNet18_Weights.IMAGENET1K_V1
        model=resnet18(weights=weights).eval().cuda()
        backbone=torch.nn.Sequential(*list(model.children())[:-1])
        dl=DataLoader(ImageRows(rows,weights.transforms()),batch_size=128,num_workers=8,pin_memory=True)
        temp=output.with_suffix(".partial.npy")
        fmap=np.lib.format.open_memmap(temp,mode="w+",dtype="float32",shape=(len(rows),512))
        i=0
        with torch.inference_mode():
            for batch in dl:
                f=backbone(batch.cuda(non_blocking=True)).flatten(1).cpu().numpy()
                fmap[i:i+len(batch)]=f
                i+=len(batch)
        assert i==len(rows)
        fmap.flush()
        temp.replace(output)
    fit=np.load(ROOT/"results/source_geometry.npz")
    head=np.load(CACHE/"head.npz")
    score=lambda x:logits(x,head["W"],head["b"])
    cal=score(np.load(CACHE/"cal_clean.npy"))
    incoming=score(np.load(output,mmap_mode="r"))
    configs=core.fit_bounds(fit["B"],cal,fit["shift_means"])
    outcome=[]
    n=len(incoming)
    for label,limit in configs.items():
        assert np.isclose(fit[label+"_radius"],limit.radius)
        k=int(limit.envelope(incoming).sum())
        lo=0. if k==0 else betaincinv(k,n-k+1,.025)
        hi=1. if k==n else betaincinv(k+1,n-k,.975)
        outcome.append(dict(policy=label,draws=n,exposed=k,risk_pct=100*k/n,
                            exact_95_low_pct=100*lo,exact_95_high_pct=100*hi))
    write_csv("train_audit_envelopes",outcome)
    traces=np.load(ROOT/"results/stream_traces.npz")
    byrun={key[:-7]:traces[key] for key in traces.files if key.endswith("_states")}
    unique=np.unique(np.vstack(list(byrun.values())),axis=0)
    masks=exact_flip_masks(incoming,fit["B"],unique)
    lookup={tuple(q):j for j,q in enumerate(unique)}
    keep=[]
    for run,states in byrun.items():
        idx=np.unique([lookup[tuple(q)] for q in states])
        changed=int(np.unpackbits(np.bitwise_or.reduce(masks[idx],axis=0))[:n].sum())
        keep.append(dict(run=run,ever_count=changed,ever_pct=100*changed/n))
    write_csv("train_audit_streams",keep)
    calibpaths={p for p,_ in manifest["splits"]["cal"]}
    report=dict(unique=len({p for p,_ in rows}),n=len(rows),calibration_overlap_draws=sum(p in calibpaths for p,_ in rows),
                accuracy=100*float(np.mean(incoming.argmax(1)==[y for _,y in rows])))
    (ROOT/"results/train_audit_verification.json").write_text(json.dumps(report,indent=2))
    print(outcome,report,flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        main()
