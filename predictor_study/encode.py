"""Encode the fixed source and target manifests and freeze each backbone's parameters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import threading
import zipfile

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.models import resnet18,resnet50,ResNet18_Weights,ResNet50_Weights

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def rows(file):
    with file.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check_lock():
    for f,expected in read(HERE/"lock.json")["sha256"].items():
        assert digest(BASE/f)==expected,f


def gaps(x):
    top=np.partition(x,-2,axis=1)[:,-2:].astype(float)
    return top[:,1]-top[:,0]


def encode(args):
    check_lock()
    assert digest(args.archive)==read(BASE/"transfer/locked/sha256.json")["official_archive_sha256"]
    targets=rows(BASE/"transfer/locked/targets.csv")
    monitors=rows(BASE/"transfer/locked/monitors.csv")
    splits=read(BASE/"evidence/from_pixels/iteration/imagenet/manifest.json")["splits"]
    cal=[p for p,k in splits["cal"]]
    anchors=[p for p,k in splits["anchor"]]
    source=cal+anchors+[r["imagenet_path"] for r in monitors]
    assert len(cal)==4000 and len(anchors)==200 and len(source)==8200 and len(targets)==6644
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    args.cache.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,constructor,weights in [("r18",resnet18,ResNet18_Weights.IMAGENET1K_V1),("r50",resnet50,ResNet50_Weights.IMAGENET1K_V2)]:
        transform=weights.transforms()
        model=constructor(weights=weights).eval().to(args.device)
        linear=model.fc
        model.fc=torch.nn.Identity()
        private=threading.local()
        def get(spec):
            target,path=spec
            if target:
                if not hasattr(private,"archive"): private.archive=zipfile.ZipFile(args.archive)
                loc=BytesIO(private.archive.read(path))
            else:
                loc=args.imagenet/path
            with Image.open(loc) as image:
                return transform(image.convert("RGB"))
        def extract(paths,target=False):
            feats=[];logits=[]
            with ThreadPoolExecutor(max_workers=args.workers) as workers,torch.inference_mode():
                for start in range(0,len(paths),64):
                    batch=paths[start:start+64]
                    x=torch.stack(list(workers.map(get,[(target,p) for p in batch]))).to(args.device)
                    z=model(x)
                    feats.append(z.cpu().numpy())
                    logits.append(linear(z).cpu().numpy())
                    if start%2048==0: print(name,"target" if target else "source",start,flush=True)
            return np.concatenate(feats),np.concatenate(logits)
        f,s=extract(source)
        margins=gaps(s[:4000])
        radius=float(np.nextafter(np.sort(margins)[177]*(1-1e-12),0.))
        estimate={"margin_cert":radius,"margin_emp5":float(np.quantile(margins,.05)),
                  "vote_strength":float(max(radius,np.median(gaps(s[4000:4200]))))}
        rules=read(BASE/"transfer/locked/rules.json") if name=="r18" else estimate
        cfg=dict(backbone=name,weights=weights.url,transform=str(transform),calibration_n=len(margins),
                 anchors=200,rank=178,source_recomputed=estimate,rules={k:rules[k] for k in estimate},
                 torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,device=args.device)
        (args.output/f"{name}_calibration.json").write_text(json.dumps(cfg,indent=2))
        print(name,"source settings frozen",cfg["rules"],flush=True)
        tf,ts=extract([r["path"] for r in targets],True)
        np.savez(args.cache/f"{name}.npz",source_feature=f[4200:],source_score=s[4200:],target_feature=tf,
                 target_score=ts,cal_margins=margins,anchor_margins=gaps(s[4000:4200]),weight=linear.weight.detach().cpu().numpy(),
                 bias=linear.bias.detach().cpu().numpy())
        print(name,"feature extraction complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True); p.add_argument("--imagenet",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True); p.add_argument("--output",type=Path,default=HERE/"records")
    p.add_argument("--workers",type=int,default=8); p.add_argument("--device",default="cuda")
    encode(p.parse_args())
