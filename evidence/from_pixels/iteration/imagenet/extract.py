"""Extract real ImageNet-1K pooled features with the deployed torchvision native head."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18,ResNet18_Weights
from torchvision.transforms import functional as TF

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get("ILSVRC2012_ROOT", "imagenet1k"))
CACHE=ROOT/"cache"


def make_splits():
    names=sorted(a.name for a in (DATA/"train").iterdir() if a.is_dir())
    assert len(names)==1000 and names==sorted(a.name for a in (DATA/"val").iterdir() if a.is_dir())
    rng=np.random.default_rng(81021)
    target_rng=np.random.default_rng(81024)
    splits={k:[] for k in ("fit","basis","anchor","cal","val","target")}
    pool=[]
    target_positions=[]
    for y,c in enumerate(names):
        train=sorted(f"train/{c}/{p.name}" for p in (DATA/"train"/c).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png"))
        order=rng.permutation(len(train))
        splits["fit"].extend((train[i],y) for i in order[:16])
        splits["basis"].extend((train[i],y) for i in order[16:18])
        pool.extend((train[i],y) for i in sorted(order[18:]))
        val=sorted(f"val/{c}/{p.name}" for p in (DATA/"val"/c).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png"))
        assert len(val)==50
        chosen=sorted(target_rng.choice(50,8,replace=False))
        target_positions.extend(50*y+np.asarray(chosen))
        splits["val"].extend((f,y) for f in val)
        splits["target"].extend((val[i],y) for i in chosen)
    anchors=np.random.default_rng(81022).choice(len(pool),200,replace=False)
    splits["anchor"]=[pool[i] for i in anchors]
    available=np.ones(len(pool),bool);available[anchors]=False
    eligible=np.flatnonzero(available)
    cal=np.random.default_rng(81023).choice(eligible,4000,replace=True)
    splits["cal"]=[pool[i] for i in cal]
    with (ROOT/"manifest.json").open("w") as f:
        json.dump(dict(splits=splits,target_val_rows=np.asarray(target_positions).tolist(),
                       population_size=len(eligible),classes=names,calibration_unique=len(set(cal))),f)


class ImageRows(Dataset):
    def __init__(self,rows,transform):
        self.rows=rows
        self.transform=transform
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,idx):
        path,_=self.rows[idx]
        with Image.open(DATA/path) as im:
            return self.transform(im.convert("RGB"))


def transform_batch(u,style,start):
    if style=="dim":return .7*u
    if style=="motion":
        return F.avg_pool2d(F.pad(u,(2,2,0,0),mode="reflect"),(1,5),stride=1)
    if style=="warm":return (u*u.new_tensor([1.20,.90,.80])[None,:,None,None]).clamp(0,1)
    if style=="grain":
        gen=torch.Generator(device=u.device).manual_seed(81025+start)
        return (u+.06*torch.randn(u.shape,device=u.device,generator=gen)).clamp(0,1)
    if style=="exposure":return (.035+.82*u.pow(1.8)).clamp(0,1)
    if style=="defocus":return TF.gaussian_blur(u,[9,9],[2.2,2.2])
    if style=="cold":return (u*u.new_tensor([.48,.82,1.35])[None,:,None,None]).clamp(0,1)
    raise ValueError(style)


def main():
    CACHE.mkdir(exist_ok=True)
    if not (ROOT/"manifest.json").exists():
        make_splits()
    manifest=json.loads((ROOT/"manifest.json").read_text())
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights).eval().cuda()
    np.savez(CACHE/"head.npz",W=model.fc.weight.detach().cpu().numpy().T,b=model.fc.bias.detach().cpu().numpy())
    backbone=torch.nn.Sequential(*list(model.children())[:-1])
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    mean=torch.tensor(weights.transforms().mean,device="cuda")[None,:,None,None]
    std=torch.tensor(weights.transforms().std,device="cuda")[None,:,None,None]
    for group,styles in [("fit",["clean"]),("basis",["clean","dim","motion","warm","grain"]),
                         ("anchor",["clean"]),("cal",["clean"]),("target",["exposure","defocus","cold"]),("val",["clean"])]:
        rows=manifest["splits"][group]
        if all((CACHE/f"{group}_{s}.npy").exists() for s in styles):
            continue
        dl=DataLoader(ImageRows(rows,weights.transforms()),batch_size=128,num_workers=8,pin_memory=True)
        maps={s:np.lib.format.open_memmap(CACHE/f"{group}_{s}.partial.npy",mode="w+",dtype="float32",shape=(len(rows),512)) for s in styles}
        start=0
        with torch.inference_mode():
            for norm in dl:
                norm=norm.cuda(non_blocking=True)
                if start==0 and group=="fit":
                    f=backbone(norm).flatten(1)
                    ref=model(norm)
                    aa=model.fc(f)
                    assert (ref.argmax(1)==aa.argmax(1)).all()
                    print("native head max abs difference",float((ref-aa).abs().max()),flush=True)
                u=(norm*std+mean).clamp(0,1)
                for style,mmap in maps.items():
                    v=norm if style=="clean" else (transform_batch(u,style,start)-mean)/std
                    fmap=backbone(v).flatten(1).cpu().numpy()
                    mmap[start:start+len(norm)]=fmap
                start+=len(norm)
            assert start==len(rows)
        for style,arr in maps.items():
            arr.flush()
            os.replace(CACHE/f"{group}_{style}.partial.npy",CACHE/f"{group}_{style}.npy")
        print(group,len(rows),flush=True)
    print(json.dumps({"torch":torch.__version__,"gpu":torch.cuda.get_device_name(),
                      "weight":weights.url,"population":manifest["population_size"]}),flush=True)


if __name__=="__main__":
    main()

