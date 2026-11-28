"""Replay prespecified policies on unseen turntable recordings. No fitting on target frames."""
import argparse
import io
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

from freeze import HERE, digest

LOCK = HERE / "locked"
METHODS = ("frozen", "margin_cert", "margin_emp5", "msp_cert", "cap", "vote", "mean")


def encode(inputs, model, transform, device):
    result = []
    batch = []
    with torch.inference_mode():
        for image in inputs:
            batch.append(transform(image.convert("RGB")))
            if len(batch) == 64:
                result.append(model(torch.stack(batch).to(device)).cpu().numpy())
                batch.clear()
        if batch:
            result.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(result)


def eligibility(scores, cfg):
    pair = np.partition(scores, -2, axis=1)[:, -2:].astype(float)
    gap = pair[:, 1] - pair[:, 0]
    values = scores.astype(float)
    prob = 1 / np.exp(values - values.max(1, keepdims=True)).sum(1)
    return {k:gap <= cfg[k] for k in ("margin_cert", "margin_emp5")} | {"msp_cert":prob <= cfg["msp_cert"]}


def history(scores, cfg):
    rank = np.arange(len(scores))
    first = np.maximum(0, rank - cfg["history"])
    vote = np.zeros_like(scores, dtype=float)
    vote[rank, scores.argmax(1)] = 1
    def past(x):
        prefix = np.vstack((np.zeros(x.shape[1]), x.cumsum(0, dtype=float)))
        return prefix[rank] - prefix[first]
    return past(vote) / np.maximum(1, rank-first)[:,None], past(scores)


def ever(clean, shifts, device):
    """Evaluate all distinct states, in small blocks, with a deterministic first-index tie rule."""
    fixed = clean.argmax(1)
    found = torch.zeros(len(clean), dtype=torch.bool, device=device)
    for block in np.array_split(np.unique(shifts,axis=0), max(1,(len(shifts)+7)//8)):
        if len(block):
            delta = torch.as_tensor(block,device=device)
            found |= (torch.argmax(clean[None] + delta[:,None], dim=2) != fixed).any(0)
    return found.cpu().numpy()


def main(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((LOCK/"sha256.json").read_text())
    for p in (LOCK/"rules.json",LOCK/"targets.csv",LOCK/"monitors.csv",HERE/"protocol.md"):
        assert digest(p)==hashes[p.name], p.name
    assert digest(args.archive)==hashes["official_archive_sha256"]
    cfg=json.loads((LOCK/"rules.json").read_text())
    targets=pd.read_csv(LOCK/"targets.csv")
    mon=pd.read_csv(LOCK/"monitors.csv")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    device=torch.device(args.device)
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights).eval().to(device)
    with zipfile.ZipFile(args.archive) as archive:
        scores=encode((Image.open(io.BytesIO(archive.read(s))) for s in targets.path),
                      model,weights.transforms(),device)
    if args.imagenet:
        def source_images():
            for p in mon.imagenet_path:
                with Image.open(args.imagenet/p) as im:
                    yield im
        monitors=encode(source_images(),model,weights.transforms(),device)
    else:
        cache=args.history_cache
        head=np.load(cache/"head.npz")
        np.testing.assert_array_equal(model.fc.weight.detach().cpu().numpy().T,head["W"])
        parts=[]
        for bank,name in (("source","train_audit"),("validation","val")):
            feats=np.load(cache/f"{name}_clean.npy",mmap_mode="r")
            parts.append(feats[mon.loc[mon.bank==bank,"index"].to_numpy()] @ head["W"] + head["b"])
        monitors=np.vstack(parts)
    clean=torch.as_tensor(monitors.astype(float),device=device)
    allowed=eligibility(monitors,cfg)
    saved=[]
    witnesses=[]
    for (obj,view),rows in targets.groupby(["object","view"],sort=False):
        current=scores[rows.index].astype(float)
        unit,sums=history(current,cfg)
        full=unit * cfg["vote_strength"]
        cap=unit * cfg["margin_cert"]
        route=eligibility(current,cfg)
        base=current.argmax(1)
        vote=(current+full).argmax(1)
        target_pred={"frozen":base,"vote":vote,"mean":(current+sums).argmax(1),"cap":(current+cap).argmax(1)}
        full_union=ever(clean,full,device)
        union={"frozen":np.zeros(len(clean),bool),"vote":full_union,"mean":ever(clean,sums,device),"cap":ever(clean,cap,device)}
        for method in route:
            target_pred[method]=np.where(route[method],vote,base)
            union[method]=full_union & allowed[method]
        assert not np.any(union["cap"] & ~allowed["margin_cert"])
        frame=rows.copy()
        for method in METHODS:
            frame[method]=target_pred[method]
            for bank in ("source","validation"):
                # Each row retains the complete monitor mask for independent counting.
                keep=(mon.bank==bank).to_numpy()
                bits=np.packbits(union[method][keep])
                witnesses.append((obj,view,method,bank,keep.sum(),bits.tobytes().hex()))
        saved.append(frame)
    pd.concat(saved).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(witnesses,columns=["object","view","method","bank","n","mask_hex"]).to_csv(out/"ever_masks.csv",index=False)
    pd.DataFrame({"bank":mon.bank,"index":mon["index"],**allowed}).to_csv(out/"eligibility.csv",index=False)
    (out/"runtime.json").write_text(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,
          numpy=np.__version__,device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
          python=platform.python_version(),weights_url=weights.url,source_mode="encode" if args.imagenet else "historical features",
          frames=len(targets),recordings=len(saved),lock_sha256=digest(LOCK/"sha256.json")),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--imagenet",type=Path,help="Licensed ILSVRC2012 train/ and class-folder val/ tree")
    p.add_argument("--history-cache",type=Path,default=HERE.parents[1]/"iteration/imagenet/cache")
    p.add_argument("--output",type=Path,default=HERE/"records")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())

