"""A retention bound for full one-second segments on temporally correlated video."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent
sys.path.insert(0,str(VIDEO))
from evaluate import load, replay
from core import fit_bounds, order_index, first_flip, support_matrix


def segments(objects, frames):
    pieces = []
    split = np.flatnonzero((objects[1:]!=objects[:-1]) | (np.diff(frames)!=1)) + 1
    for run in np.split(np.arange(len(frames)),split):
        length = 20*(len(run)//20)
        if length:
            pieces.append(run[:length].reshape(-1,20))
    idx = np.vstack(pieces)
    assert len(np.unique(idx))==idx.size
    assert np.all(np.diff(frames[idx],axis=1)==1)
    assert np.all(objects[idx]==objects[idx[:,[0]]])
    return idx


def save_table(name, rows):
    with (HERE/name).open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = np.load(VIDEO/"source_model.npz")
    B,shifts = p["B"],p["shifts"]
    source,monitor=load(9),load(11)
    src=source["clean"].astype(float)@p["w"]+p["b"]
    mon=monitor["clean"].astype(float)@p["w"]+p["b"]
    src_units=segments(source["object"],source["frame"])
    mon_units=segments(monitor["object"],monitor["frame"])
    sampled=np.random.default_rng(94803).integers(len(src_units),size=200)
    low=np.minimum(0,shifts.min(0))
    high=np.maximum(0,shifts.max(0))
    crit = first_flip(src,support_matrix(B,"box",low,high))
    scores_by_unit = crit[src_units]
    worst_ids=src_units[np.arange(len(src_units)),scores_by_unit.argmin(1)]
    assert np.array_equal(crit[worst_ids],scores_by_unit.min(1))
    limits={"segment":fit_bounds(B,src[worst_ids[sampled]],shifts)["box"],
            "frame":fit_bounds(B,src[p["draw"]],shifts)["box"]}
    k=order_index(len(sampled),.05,.05)
    target=np.sort(scores_by_unit.min(1)[sampled])[k-1]
    assert limits["segment"].radius<target and np.isclose(limits["segment"].radius,target)
    stored=dict(source_units=src_units,monitor_units=mon_units,segment_draws=sampled,
                worst_source_ids=worst_ids,frame_draws=p["draw"])
    envelope=[]
    for method,lim in limits.items():
        for tag,logits,units in (("session9",src,src_units),("session11",mon,mon_units)):
            mask=lim.envelope(logits)
            seg=mask[units].any(1)
            envelope.append(dict(method=method,data=tag,rank=lim.rank,radius=lim.radius,draws=200 if method=="segment" else 4000,
                frames=len(mask),frame_exposed=mask.sum(),frame_pct=100*mask.mean(),segments=len(seg),
                segment_exposed=seg.sum(),segment_pct=100*seg.mean()))
            stored[f"{method}_{tag}"]=np.packbits(mask)
    anchors=load(8)["clean"].astype(float)@p["w"]+p["b"]
    rows=[]
    for session in (3,7,10):
        data=load(session)
        features=data["clean"].astype(float)
        scores=features@p["w"]+p["b"]
        n=len(scores); blocks=n//64
        coords=((features[:blocks*64]-p["mu"])@p["A"]).reshape(blocks,2,32,-1).mean(2)
        f,a=np.rint(4096*coords).clip(-32768,32767).astype("i8").transpose(1,0,2)
        mon_top=mon.argmax(1)
        for method in ("frame","segment","frozen"):
            states,actions=replay("frozen" if method=="frozen" else "box",f,a,limits.get(method),B,(anchors,src[p["draw"]]))
            offsets=-(states/4096)@B
            pred=(scores+offsets[np.arange(n)//64]).argmax(1)
            mask=np.zeros(len(mon),bool)
            for offset in np.unique(offsets,axis=0):
                mask|=(mon+offset).argmax(1)!=mon_top
            if method=="frame":
                with np.load(VIDEO/f"target_session{session}.npz") as checked:
                    assert np.array_equal(states,checked["box_states"])
                    assert np.array_equal(pred,checked["box_pred"])
                    assert np.array_equal(np.packbits(mask),checked["box_monitor_mask"])
            if method in limits:
                assert np.all(~mask|limits[method].envelope(mon))
            y=data["object"]-1
            seg=mask[mon_units].any(1)
            rows.append(dict(method=method,target_session=session,target_frames=n,correct=(pred==y).sum(),top1=100*(pred==y).mean(),
                clean_frames=len(mon),ever_frames=mask.sum(),frame_pct=100*mask.mean(),clean_segments=len(seg),
                ever_segments=seg.sum(),segment_pct=100*seg.mean()))
            stored[f"s{session}_{method}_states"]=states.astype("i2")
            stored[f"s{session}_{method}_pred"]=pred.astype("u1")
            stored[f"s{session}_{method}_ever"]=np.packbits(mask)
    np.savez_compressed(HERE/"evidence.npz",**stored)
    save_table("envelopes.csv",envelope)
    save_table("streams.csv",rows)
    print(json.dumps(envelope,default=float))

if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

