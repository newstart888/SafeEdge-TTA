"""Capture recording IDs and source-only frozen parameters before running new outcomes."""
import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITER = HERE.parents[1] / "iteration"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    lock = HERE / "LOCK.json"
    if lock.exists():
        raise SystemExit("Frozen lock already exists. Use verify_inputs.py for replay.")
    video = ITER / "video"
    vid = ITER / "imagenet/video_robust"
    rows = []
    core = defaultdict(list)
    with zipfile.ZipFile(video / "cache/core50_128x128.zip") as z:
        for name in z.namelist():
            m = re.search(r'/s(\d+)/o(\d+)/C_\d+_\d+_(\d+)\.png$', name, re.I)
            if m:
                s,o,f = map(int,m.groups())
                core[s,o].append(f)
    assert len(core)==550 and sum(map(len,core.values()))==164866
    for (s,o),frames in sorted(core.items()):
        if s in (1,2,4,5):
            role = "source_head_fit"
        else:
            role = {6:"source_appearance_basis",8:"source_anchors_and_matching",9:"protected_calibration",11:"transfer_monitor"}.get(s,"target")
        rows.append(["core",f"s{s:02d}_o{o:02d}",s,o,min(frames),max(frames),len(frames),role,"previously_analyzed",0])
    def by_video(file):
        g = defaultdict(list)
        for row in json.loads(file.read_text()):
            path = Path(row["path"])
            g[path.parent.name].append(int(path.stem))
        return g
    prefix = by_video(vid/"prefix256/frames.json")
    allvid = by_video(vid/"frames.json")
    assert len(prefix)==314 and len(allvid)==1109 and set(prefix)<=set(allvid)
    for name,frames in sorted(allvid.items()):
        rows.append(["vid",name,"","",min(frames),max(frames),len(frames),"target","previously_analyzed",int(name in prefix)])
    with (HERE/"split.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("dataset recording session object first_frame last_frame frame_count role historical_use early_prefix".split())
        w.writerows(rows)
    route = ITER / "temporal/routing/control/calibration.json"
    params = json.loads(route.read_text())
    core_settings = ITER/"temporal/core50/settings.json"
    vid_settings = ITER/"temporal/vid/geometry.json"
    params["core"]["vote_strength"]=json.loads(core_settings.read_text())["unrestricted"]
    params["vid"]["vote_strength"]=json.loads(vid_settings.read_text())["unrestricted_strength"]
    (HERE/"parameters.json").write_text(json.dumps(params,indent=2)+"\n")
    paths = [route,core_settings,vid_settings,video/"source_model.npz",vid/"frames.json",vid/"prefix256/frames.json",
             vid/"pooled.npy",ITER/"imagenet/manifest.json",ITER/"imagenet/train_audit_ids.json"]
    paths += list((vid/"metadata").glob("*.json"))
    paths += [ITER/("imagenet/cache/"+k) for k in ["head.npz","cal_clean.npy","anchor_clean.npy","train_audit_clean.npy","val_clean.npy"]]
    paths += [video/f"cache/session{s}.npz" for s in (3,7,8,9,10,11)]
    local = ["PROTOCOL.md","split.csv","parameters.json","freeze.py"]
    lock.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(),
        revision_inputs={k:digest(HERE/k) for k in local},
        original_inputs={p.relative_to(ITER).as_posix():digest(p) for p in paths}),indent=2)+"\n")
    print(digest(lock))

if __name__=="__main__":
    main()
