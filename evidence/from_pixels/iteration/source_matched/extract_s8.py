"""Extract full source session 8 without changing the 200 archived anchor rows."""
import re,sys,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
VIDEO=HERE.parent/"video"
sys.path.insert(0,str(VIDEO))
import extract as original

if __name__=="__main__":
    out=HERE/"cache";out.mkdir(exist_ok=True)
    clips=defaultdict(list)
    pattern=re.compile(r"(?:^|/)s8/o(\d+)/C_08_(\d+)_(\d+)\.png$",re.I)
    with zipfile.ZipFile(VIDEO/"cache"/"core50_128x128.zip") as archive:
        for name in archive.namelist():
            match=pattern.search(name)
            if match:
                obj,other,frame=map(int,match.groups());assert obj==other
                clips[8,obj].append((obj,frame,name))
        assert len(clips)==50 and sum(map(len,clips.values()))>14000
        original.selected=lambda rows,session:rows
        with threadpool_limits(limits=2):
            original.extract_session(8,clips,archive.read,original.make_model(),out)
    with np.load(out/"session8.npz") as full,np.load(VIDEO/"cache"/"session8.npz") as archived:
        key={(int(o),int(f)):i for i,(o,f) in enumerate(zip(full["object"],full["frame"]))}
        anchor=[key[int(o),int(f)] for o,f in zip(archived["object"],archived["frame"])]
        delta=np.abs(full["clean"][anchor]-archived["clean"])
        print("matched archived anchors, max abs feature delta", len(anchor),delta.max())
        assert len(anchor)==200 and delta.max()<1e-3
