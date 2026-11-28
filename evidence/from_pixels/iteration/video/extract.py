"""Extract frozen RN18 features while preserving each recording's frame index."""
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'experiments'))
from extract_tiny import PROBE_STYLES, perturb


def selected(rows,session):
    if session in (1,2,4,5):return rows[::5]
    if session==6:return rows[::15]
    if session==8:return [rows[i] for i in np.linspace(0,len(rows)-1,4).round().astype(int)]
    return rows


@torch.inference_mode()
def extract_session(s, clips, read, net, cache):
    output=cache/f'session{s}.npz'
    rows=[]
    for obj in range(1,51):
        seq=sorted(clips[s,obj]); assert len(seq)==len(set(r[1] for r in seq))
        rows.extend(selected(seq,s))
    if output.exists():
        with np.load(output) as saved:
            np.testing.assert_array_equal(saved['object'],[o for o,_,_ in rows])
            np.testing.assert_array_equal(saved['frame'],[f for _,f,_ in rows])
        return
    names=('clean',*PROBE_STYLES) if s==6 else ('clean',)
    zz={style:[] for style in names}
    gen=torch.Generator(device='cuda').manual_seed(2407)
    for i in range(0,len(rows),128):
        batch=rows[i:i+128]
        pixels=np.stack([np.asarray(Image.open(io.BytesIO(read(path))).convert('RGB')) for _,_,path in batch])
        x=torch.from_numpy(pixels).cuda().permute(0,3,1,2).float()/255
        for style in names:
            image=F.interpolate(perturb(x,style,gen),(112,112),mode='bilinear',align_corners=False)
            image=(image-image.new_tensor([.485,.456,.406])[None,:,None,None])/image.new_tensor([.229,.224,.225])[None,:,None,None]
            zz[style].append(F.normalize(net(image)).cpu().numpy())
    np.savez(output, object=np.array([o for o,_,_ in rows],dtype='i2'), frame=np.array([f for _,f,_ in rows],dtype='i2'),
             **{k:np.concatenate(v) for k,v in zz.items()})
    print('session',s,len(rows),names,flush=True)

def make_model():
    net=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval().cuda().to(memory_format=torch.channels_last)
    net.fc=torch.nn.Identity()
    return net

@torch.inference_mode()
def main():
    cache=HERE/'cache'
    paths=cache/'core50_128x128.zip'
    net=make_model()
    with zipfile.ZipFile(paths) as dataset:
        clips=defaultdict(list)
        match=re.compile(r'(?:^|/)s(\d+)/o(\d+)/C_(\d+)_(\d+)_(\d+)\.png$',re.I)
        for path in dataset.namelist():
            m=match.search(path)
            if m:
                s,o,s2,o2,frame=map(int,m.groups()); assert (s,o)==(s2,o2)
                clips[s,o].append((o,frame,path))
        assert len(clips)==550 and sum(map(len,clips.values()))==164866
        for s in (1,2,4,5,6,8,9,11,3,7,10):
            extract_session(s,clips,dataset.read,net,cache)


if __name__=='__main__':main()
