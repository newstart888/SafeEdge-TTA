"""Collect and audit the numerical records for both explanatory figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def collect(project):
    it = project / "iteration"
    video = it / "video"
    head = np.load(video / "source_model.npz")
    sessions = {n: np.load(video / "cache" / f"session{n}.npz") for n in (3, 9, 11)}
    logits = {s: d["clean"].astype(float) @ head["w"] + head["b"] for s, d in sessions.items()}
    baseline = {s: x.argmax(1) for s, x in logits.items()}
    first = sessions[11]["object"] == 1
    states = np.load(video / "target_session3.npz")
    original_trace = read(video / "figure_data/session3_retention.csv")
    changed = []
    ever = np.zeros(len(logits[11]), dtype=bool)
    for t, state in enumerate(states["old_states"]):
        offset = -(state.astype(float) / 4096) @ head["B"]
        now = (logits[11] + offset).argmax(1) != baseline[11]
        ever |= now
        assert int(original_trace[t]["old_ever_n"]) == ever.sum()
        assert int(original_trace[t]["old_current_n"]) == now.sum()
        changed.append(now[first])
    np.testing.assert_array_equal(np.packbits(ever), states["old_monitor_mask"])
    np.savez_compressed(RAW / "trajectory.npz", changed=np.array(changed), frame_ids=sessions[11]["frame"][first],
                        monitor_size=len(ever), updates=[int(r["published_updates"]) for r in original_trace],
                        ever=[int(r["old_ever_n"]) for r in original_trace],
                        current=[int(r["old_current_n"]) for r in original_trace])
    evidence = np.load(video / "shots/evidence.npz")
    geometry = next(r for r in read(video / "geometry.csv") if r["method"] == "box")
    envelopes = {r["method"]:r for r in read(video / "shots/envelopes.csv") if r["data"] == "session9"}
    settings = json.loads((it / "temporal/core50/settings.json").read_text())
    gaps = {}
    for s, x in logits.items():
        pair = np.partition(x, -2, axis=1)[:, -2:]
        gaps[s] = pair[:,1] - pair[:,0]
    seg = gaps[9][evidence["source_units"]].min(1)
    scores = {"frame": gaps[9][evidence["frame_draws"]], "segment": seg[evidence["segment_draws"]]}
    calibration = {}
    for name, x in scores.items():
        r = envelopes[name]
        cutoff = np.nextafter(np.sort(x)[int(r["rank"])-1] * (1-1e-12), 0.)
        calibration[name] = dict(draws=len(x), rank=int(r["rank"]), units=int(r["frames"] if name == "frame" else r["segments"]),
                                 box_radius=float(r["radius"]), vote_gap=cutoff)
    assert calibration["frame"]["vote_gap"] == settings["certified"]
    assert np.sum(seg <= calibration["segment"]["vote_gap"]) == 24
    next64 = sessions[3]["clean"][:64].astype(float)
    fit = (((next64[:32] - head["mu"]) @ head["A"]).mean(0) * 4096).round().clip(-32768, 32767).astype(int)
    proposal = np.rint(fit / 2).astype(int)
    low, high = json.loads(geometry["lo"]), json.loads(geometry["hi"])
    clipped = np.clip(proposal, low, high)
    np.testing.assert_array_equal(clipped, states["box_states"][1])
    votes = np.load(it / "temporal/core50/session3.npz")
    route_archive = np.load(it / "temporal/routing/predictions.npz")
    targets = []
    for fid in (129,170):
        row, = np.flatnonzero((sessions[3]["object"] == 1) & (sessions[3]["frame"] == fid))
        prior = baseline[3][max(0,row-16):row]
        bias = settings["unrestricted"] * np.bincount(prior, minlength=50)/len(prior)
        vote = int(np.argmax(logits[3][row] + bias))
        assert vote == votes["vote_pred"][row]
        pooled = vote if gaps[3][row] <= calibration["frame"]["vote_gap"] else int(baseline[3][row])
        assert pooled == route_archive["core_3_routed_vote_fine_pred"][row]
        targets.append(dict(frame_id=fid, gap=float(gaps[3][row]), frozen=int(baseline[3][row])+1,
                            vote=vote+1, routed=pooled+1, true_object=1))
    summary = dict(calibration=calibration, budget=.05, confidence=.95, session=3, source_session=9,
                   window=16, full_vote_strength=settings["unrestricted"], batch=64, quantization=4096,
                   box=dict(low=low, high=high, proposal=proposal.tolist(), published=clipped.tolist()),
                   targets=targets)
    (RAW / "policy_examples.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical_project",type=Path)
    with threadpool_limits(limits=2):
        collect(p.parse_args().historical_project)
