"""Reproduce the photographs, source trace and order statistics for the calibration figure."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
PROJECT = "https://vlomonaco.github.io/core50/"
LICENCE = "https://creativecommons.org/licenses/by/4.0/"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def extract_full_size(archive, out):
    """Recover the four larger photographs and verify the benchmark crop in each."""
    dest = out / "full_size"
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as images, (HERE / "full_size_manifest.csv").open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            data = images.read(row["archive_member"])
            name = row["png"]
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Original image hash differs for {name}")
            x, y, w, h = (int(row[key]) for key in ("crop_left", "crop_top", "crop_width", "crop_height"))
            with Image.open(BytesIO(data)) as full, Image.open(out / name) as crop:
                if full.size != (350, 350) or full.crop((x, y, x+w, y+h)).tobytes() != crop.tobytes():
                    raise ValueError(f"Benchmark crop differs for {name}")
            (dest / name).write_bytes(data)


def main(archive, out, iteration=None):
    out.mkdir(parents=True, exist_ok=True)
    geometry = np.load(REV/"evidence/raw/geometry_and_ids.npz")
    traces = np.load(REV/"evidence/raw/box_traces.npz")
    units = traces["source_units"]
    sampled = traces["segment_draws"]
    critical, gap = geometry["box_critical_9"], geometry["margin_9"]
    minima = critical[units].min(axis=1)
    idx = sampled[np.argsort(minima[sampled],kind="stable")[4]]
    segment = units[idx]
    obj = geometry["object_9"][segment]
    frames = geometry["frame_9"][segment]
    assert idx == 648 and (obj==44).all() and np.array_equal(frames, np.arange(103,123))
    weak = int(np.argmin(critical[segment]))
    assert frames[weak] == 112
    write_csv(out/"cup_trace.csv",[
        dict(session=9,object_id=44,segment_id_zero_based=int(idx),position=i+1,
             source_pool_row=int(row),frame_id=int(frames[i]),first_tie_radius=critical[row],
             native_logit_gap=gap[row])
        for i,row in enumerate(segment)
    ])

    calibration = []
    config = json.loads((REV/"illustrations/raw/policy_examples.json").read_text())
    for unit, rank in (("frame",178),("segment",5)):
        draws = traces[unit+"_draws"]
        for metric, per_frame, key in (("box",critical,"box_radius"),("vote",gap,"vote_gap")):
            values = per_frame if unit=="frame" else per_frame[units].min(axis=1)
            ordered = np.sort(values[draws])
            marked = float(ordered[rank-1])
            rebuilt_cutoff = float(np.nextafter((1-1e-12)*marked,0.))
            cutoff = float(config["calibration"][unit][key])
            np.testing.assert_allclose(rebuilt_cutoff,cutoff,rtol=5e-10,atol=1e-15)
            assert cutoff < marked
            # Unique points and cumulative counts exactly reconstruct the calibration ECDF.
            unique, repeats = np.unique(ordered,return_counts=True)
            for value,total in zip(unique,np.cumsum(repeats)):
                calibration.append(dict(unit=unit, score=metric, value=value, draw_count_le=int(total),
                                        draws=len(draws), mark_rank=rank, mark_score=marked, deployed_cutoff=cutoff))
    write_csv(out/"calibration_ecdf.csv",calibration)
    roles=[(9,44,int(frames[0]),"source window begins"),(9,44,int(frames[weak]),"source box score minimum"),
           (9,44,int(frames[-1]),"source window ends"),(3,1,129,"frame-calibrated fallback"),
           (3,1,170,"frame-calibrated vote correction"),(3,1,267,"segment-calibrated vote correction")]
    manifest=[]
    with zipfile.ZipFile(archive) as z:
        for session,object_id,frame,role in roles:
            name=f"C_{session:02d}_{object_id:02d}_{frame:03d}.png"
            member=f"core50_128x128/s{session}/o{object_id}/{name}"
            im=z.read(member)
            assert im[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack(">II",im[16:24])==(128,128)
            (out/name).write_bytes(im)
            manifest.append(dict(png=name,archive_member=member,session=session,object_id=object_id,
                                 category="cup" if session==9 else "plug adapter",frame_id=frame,role=role,
                                 sha256=hashlib.sha256(im).hexdigest(),licence=LICENCE,dataset=PROJECT))
    write_csv(out/"manifest.csv",manifest)
    if iteration:
        # Verify the target examples directly using the frozen CORe50 head and source-fitted vote.
        with np.load(iteration/"video/cache/session3.npz") as data, np.load(iteration/"video/source_model.npz") as head:
            scores=data["clean"].astype(float)@head["w"]+head["b"]
            ids,frames=data["object"],data["frame"]
        gain=config["full_vote_strength"]
        target = []
        for frame in (129,170,267):
            i,=np.flatnonzero((ids==1)&(frames==frame))
            prior=scores[i-16:i].argmax(1)
            history=np.bincount(prior,minlength=50)
            ordered=np.sort(scores[i])
            margin=float(ordered[-1]-ordered[-2])
            frozen=int(scores[i].argmax()+1)
            vote=int((scores[i]+gain*history/16).argmax()+1)
            target.append(dict(session=3,object_id=1,frame_id=frame,native_gap=margin,
                               frozen_class=frozen,full_vote_class=vote,
                               preceding_class_1_count=int(history[0]),history_length=16,
                               frame_routed_class=vote if margin<=config["calibration"]["frame"]["vote_gap"] else frozen,
                               segment_routed_class=vote if margin<=config["calibration"]["segment"]["vote_gap"] else frozen))
        write_csv(out/"target_decisions.csv",target)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,help="Authors' cropped 128-by-128 RGB archive")
    parser.add_argument("--iteration",type=Path,help="Original experiment's feature records, to regenerate target_decisions.csv")
    parser.add_argument("--wide-archive",type=Path,help="Original 350-by-350 RGB archive for Figure 2")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    main(args.archive,args.out,args.iteration)
    if args.wide_archive:
        extract_full_size(args.wide_archive, args.out)
