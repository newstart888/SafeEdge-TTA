"""Post-review diagnostic: identical videos, exact finite census, no sampled-rank penalty."""
from pathlib import Path
import csv
import numpy as np
import segment_eval as video
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent

def census():
    p=np.load(HERE.parent/"source_model.npz")
    with np.load(HERE/"evidence.npz") as e:
        src_units=e["source_units"]
        mon_units=e["monitor_units"]
    lo,hi=np.minimum(0,p["shifts"].min(0)),np.maximum(0,p["shifts"].max(0))
    support=video.support_matrix(p["B"],"box",lo,hi)
    critical={}
    for name,s,ids in (("source",9,src_units),("monitor",11,mon_units)):
        x=video.load(s)["clean"].astype(float)
        scores=x@p["w"]+p["b"]
        critical[name]=video.first_flip(scores,support)[ids]
    src=critical["source"]
    rows=[]
    for unit,values in (("frame",src.flatten()),("segment",src.min(1))):
        boundary=np.sort(values)[len(values)//20]
        radius=np.nextafter((1.-1e-12)*boundary,0.)
        for name,matrix in critical.items():
            hits=matrix<=radius
            rows.append(dict(calibration_unit=unit,calibration_population=len(values),radius=radius,
                audit=name,frames=hits.size,exposed_frames=int(hits.sum()),frame_pct=100*hits.mean(),
                segments=len(hits),exposed_segments=int(hits.any(1).sum()),segment_pct=100*hits.any(1).mean()))
    with (HERE/"exact_census.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r)

if __name__=="__main__":
    with threadpool_limits(limits=2):
        census()

