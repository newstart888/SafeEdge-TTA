"""Read and encode only annotated ImageNet-VID frames from the prefix of the public release."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import os
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18,ResNet18_Weights
ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(5)
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights).eval()
    transform=weights.transforms()
    head=np.load(ROOT.parent/"cache/head.npz")
    np.testing.assert_array_equal(model.fc.weight.detach().numpy().T,head["W"])
    np.testing.assert_array_equal(model.fc.bias.detach().numpy(),head["b"])
    model.fc=torch.nn.Identity()
    metadata=ROOT/"metadata";metadata.mkdir(exist_ok=True)
    expected=None
    index={}
    hashes={}
    seq=[]
    tensors=[]
    archive_path = Path(os.environ["VID_ROBUST_ARCHIVE"])
    prefix="imagenet_vid_ytbb_robust/imagenet-vid-robust/"
    def flush():
        if tensors:
            with torch.inference_mode(): f=model(torch.stack(tensors)).numpy()
            pooled[[index[name] for name in seq]]=f
            seq.clear();tensors.clear()
    with tarfile.open(archive_path, mode="r|gz", bufsize=32768) as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith(prefix):continue
            name=member.name[len(prefix):]
            if name.startswith(("misc/","metadata/")) and name.endswith(".json"):
                (metadata/Path(name).name).write_bytes(archive.extractfile(member).read())
            if not name.startswith("val/"):continue
            if expected is None:
                label=json.loads((metadata/"labels.json").read_text())
                neighborhoods=json.loads((metadata/"pmsets.json").read_text())
                expected=set(neighborhoods).union(*(set(rows) for rows in neighborhoods.values()))
                assert expected==set(label)
                names=sorted(expected)
                index={s:i for i,s in enumerate(names)}
                pooled=np.zeros((len(index),512),np.float32)
            if name not in expected:continue
            if name in hashes:raise ValueError("Duplicate file: "+name)
            raw=archive.extractfile(member).read()
            hashes[name]=hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as image:
                tensors.append(transform(image.convert("RGB")))
            seq.append(name)
            if len(tensors)>=64:flush()
            if len(hashes)%2000==0:print("encoded",len(hashes),flush=True)
            if len(hashes)==len(expected):break
        flush()
    if set(hashes)!=expected:raise ValueError("Incomplete annotated frame set")
    np.save(ROOT/"pooled.npy",pooled)
    (ROOT/"frames.json").write_text(json.dumps([{"path":name,"sha256":hashes[name]} for name in names]))
    (ROOT/"extracted.json").write_text(json.dumps(dict(frames=len(hashes),
                                                       device="cpu",weights=weights.url),indent=2))
    print("Complete",len(hashes),flush=True)


if __name__=="__main__":main()

