"""Compare unions over the same recordings under two history policies and audit target eligibility."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
BANKS = {"core":{"transfer":14991,"protected_census":14994},
         "vid":{"transfer":50000,"protected_draws":50000}}
SEEDS = {"core":(3,7,10),"vid":(41,42,43)}
MONITORS = {("core","transfer"):"CORe50 session 11 frames",
            ("core","protected_census"):"CORe50 session 9 frames",
            ("vid","transfer"):"ImageNet validation images",
            ("vid","protected_draws"):"ImageNet training audit draw positions"}


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def import_history(iteration, records):
    # Continuous full-vote masks were saved for all comparisons except the session-9 census.
    records.mkdir(parents=True,exist_ok=True)
    lock=json.loads((REV/"experiments/LOCK.json").read_text())["original_inputs"]
    provenance={}
    def archive(name):
        path=iteration/name
        with path.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        if name in lock:
            assert digest == lock[name],name
        provenance[name]=digest
        return np.load(path)

    # Use the same geometry and tie rule as the isolated replay to reconstruct session 9.
    spec=importlib.util.spec_from_file_location("isolated_replay",REV/"experiments/replay.py")
    replay=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    params=json.loads((REV/"experiments/parameters.json").read_text())["core"]
    monitors={}
    with archive("video/source_model.npz") as model:
        for s in (9,11):
            with archive(f"video/cache/session{s}.npz") as data:
                logits=data["clean"].astype(float)@model["w"]+model["b"]
                monitors[s]=replay.Monitor(logits,params)
    masks={}
    for session in SEEDS["core"]:
        with archive(f"temporal/core50/session{session}.npz") as data:
            ids=np.unique(data["vote_published"])
            hist=data["histograms"][ids]*params["vote_strength"]
            actual=data["vote_ever"]
            np.testing.assert_array_equal(np.packbits(monitors[11].vote_union(hist)),actual)
            masks[f"core_{session}_transfer"]=actual
            masks[f"core_{session}_protected_census"]=np.packbits(monitors[9].vote_union(hist))
    with archive("temporal/vid/temporal_traces.npz") as data:
        for order in SEEDS["vid"]:
            for bank,src in (("transfer","val"),("protected_draws","train")):
                masks[f"vid_{order}_{bank}"]=data[f"{order}_unrestricted_{src}_ever"]
    np.savez_compressed(records/"continuous_full_vote_masks.npz",**masks)
    (records/"union_source_sha256.json").write_text(json.dumps(provenance,sort_keys=True,indent=2)+"\n",encoding="utf-8")


def matched(records,out):
    output=[]
    raw=REV/"experiments/results"
    core_reports={int(r["session"]):int(r["ever_n"]) for r in rows(REV/"evidence/raw/core_sessions.csv") if r["method"]=="vote"}
    vid_reports={int(r["seed"]):r for r in rows(REV/"evidence/raw/vid_orders.csv")
                 if r["scoring"]=="restricted_30" and r["policy"]=="unrestricted"}
    with np.load(records/"continuous_full_vote_masks.npz") as continuous:
        for dataset in ("core","vid"):
            audit={(r["recording"],r["bank"]):(int(r["n"]),int(r["ever_count"])) for r in rows(raw/f"{dataset}_audit.csv")
                   if r["method"]=="full_vote"}
            with np.load(raw/f"{dataset}_raw.npz") as archive:
                clips=archive["recording"]
                lengths=np.diff(archive["rowptr"])
                for bank,n in BANKS[dataset].items():
                    matrix=archive[bank+"_vote_unions"]
                    counts=np.unpackbits(matrix,count=n,axis=1).sum(1)
                    assert [audit[str(c),bank] for c in clips] == [(n,int(x)) for x in counts]
                    for seed in SEEDS[dataset]:
                        belongs=np.char.startswith(clips,f"s{seed:02d}_") if dataset=="core" else np.ones(len(clips),bool)
                        nclips=int(belongs.sum())
                        assert nclips == (50 if dataset=="core" else 1109)
                        reset=np.unpackbits(np.bitwise_or.reduce(matrix[belongs],axis=0),count=n).astype(bool)
                        cont=np.unpackbits(continuous[f"{dataset}_{seed}_{bank}"],count=n).astype(bool)
                        n_reset,n_cont=int(reset.sum()),int(cont.sum())
                        if dataset=="core" and bank=="transfer":
                            assert n_cont==core_reports[seed]
                        if dataset=="vid":
                            column="train_ever_pct" if bank=="protected_draws" else "val_ever_pct"
                            np.testing.assert_allclose(100*n_cont/n,float(vid_reports[seed][column]),rtol=0,atol=1e-9)
                        output.append(dict(dataset=dataset,session_or_order=seed,bank=bank,monitor=MONITORS[dataset,bank],
                                           monitor_positions=n,recordings=nclips,target_arrivals=int(lengths[belongs].sum()),
                                           reset_mean_recording_pct=100*float(counts[belongs].mean())/n,
                                           reset_union=n_reset,reset_union_pct=100*n_reset/n,
                                           continuous_union=n_cont,continuous_union_pct=100*n_cont/n,
                                           both=int((reset & cont).sum()),reset_only=int((reset & ~cont).sum()),
                                           continuous_only=int((cont & ~reset).sum())))
    write(out/"matched_full_vote_unions.csv",output)


def target_eligibility(out):
    records=REV/"predictor_study/records"
    original=rows(REV/"transfer/records/predictions.csv")
    target=rows(REV/"transfer/locked/targets.csv")
    original_ids=[(r["object"],r["view"],r["frame"],r["class_id"]) for r in target]
    assert original_ids==[(r["object"],r["view"],r["frame"],r["class_id"]) for r in original]
    output=[]
    for backbone in ("r18","r50"):
        frame_rows=rows(records/f"{backbone}_predictions.csv")
        assert [(r["object"],r["view"],r["frame"],r["truth"]) for r in frame_rows] == original_ids
        config=json.loads((records/f"{backbone}_calibration.json").read_text())["rules"]
        with np.load(records/f"{backbone}_selectors.npz") as data:
            gaps=data["target_margin"]
            assert len(gaps)==len(frame_rows)==6644
            for rule,field in (("tolerance","margin_cert"),("empirical","margin_emp5")):
                cutoff=config[field]
                selected=gaps<=cutoff
                recorded_flags=np.array([int(r[rule]) for r in frame_rows])
                np.testing.assert_array_equal(selected,recorded_flags)
                if backbone=="r18":
                    reconstructed=np.where(selected,[int(r["vote_full"]) for r in frame_rows],
                                           [int(r["frozen"]) for r in frame_rows])
                    np.testing.assert_array_equal(reconstructed,[int(r[field]) for r in original])
                output.append(dict(backbone=backbone,policy=rule,cutoff=cutoff,target_frames=len(gaps),
                                   eligible=int(selected.sum()),eligible_pct=100*selected.mean()))
    write(out/"washington_target_eligibility.csv",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration",type=Path,help="Rebuild the continuous mask extract from the historical checkout")
    parser.add_argument("--records",type=Path,default=HERE/"records")
    parser.add_argument("--out",type=Path,default=HERE/"generated")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.iteration:
        import_history(args.iteration,args.records)
    matched(args.records,args.out)
    target_eligibility(args.out)
