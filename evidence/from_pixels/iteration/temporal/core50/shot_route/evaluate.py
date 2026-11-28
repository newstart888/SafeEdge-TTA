"""Post-review analysis with the original CORe50 vote, draws and recorded histories."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEMPORAL = HERE.parents[1]
VIDEO = TEMPORAL.parent / "video"


def save(name, rows):
    with (HERE / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def margin(z):
    pair = np.sort(z, axis=1)[:, -2:]
    return pair[:, 1] - pair[:, 0]


def inward(values, rank):
    return np.nextafter(np.sort(values)[rank - 1] * (1 - 1e-12), 0.)


def main():
    model = np.load(VIDEO / "source_model.npz")
    evidence = np.load(VIDEO / "shots/evidence.npz")
    def scores(session):
        obs = np.load(VIDEO / "cache" / f"session{session}.npz")
        return obs["object"].astype(int) - 1, obs["clean"].astype(float) @ model["w"] + model["b"]

    source = margin(scores(9)[1])
    monitor = margin(scores(11)[1])
    units = evidence["source_units"]
    mon_units = evidence["monitor_units"]
    frame_radius = inward(source[model["draw"]], 178)
    shot_radius = inward(source[units].min(1)[evidence["segment_draws"]], 5)
    assert (source[units].min(1) <= shot_radius).sum() == 24
    assert (monitor[mon_units].min(1) <= shot_radius).sum() == 16
    full_a = float(json.loads((HERE.parent / "settings.json").read_text())["unrestricted"])
    frame_reference = np.load(TEMPORAL / "routing/predictions.npz")
    cap_reference = np.load(HERE.parent / "secondary.npz")
    records, correct_by_object = [], {}
    for session in (3, 7, 10):
        labels, logits = scores(session)
        frozen = logits.argmax(1)
        archive = np.load(HERE.parent / f"session{session}.npz")
        full = archive["vote_pred"]
        full_ever = np.unpackbits(archive["vote_ever"])[:len(monitor)].astype(bool)
        bounded = cap_reference[f"segment_certified_{session}_pred"]
        bounded_ever = np.unpackbits(cap_reference[f"segment_certified_{session}_monitor_flipmask"])[:len(monitor)].astype(bool)
        previous = archive["histograms"][archive["proposal_ids"]]
        np.testing.assert_array_equal(full, (logits + full_a * previous).argmax(1))
        # Independently replay every state on all shot-eligible held-out images.
        verify = monitor <= shot_radius
        clean = scores(11)[1][verify]
        check = np.zeros(verify.sum(), dtype=bool)
        for start in range(0, len(previous), 200):
            check |= ((clean[:, None] + full_a * previous[None, start:start + 200]).argmax(2) != clean.argmax(1)[:, None]).any(1)
        np.testing.assert_array_equal(check, full_ever[verify])
        within = np.concatenate([np.arange(np.sum(labels == obj)) for obj in np.unique(labels)])
        assert np.all(np.diff(labels) >= 0)
        tests = {"frozen": (frozen, np.zeros_like(full_ever)), "segment_cap": (bounded, bounded_ever)}
        for method, radius in [("frame_route", frame_radius), ("segment_route", shot_radius)]:
            eligible = margin(logits) <= radius
            pred = np.where(eligible, full, frozen)
            changed = full_ever & (monitor <= radius)
            tests[method] = (pred, changed)
            if method == "frame_route":
                np.testing.assert_array_equal(pred, frame_reference[f"core_{session}_routed_vote_fine_pred"])
        for method, (pred, changed) in tests.items():
            good, old = pred == labels, frozen == labels
            delta = np.bincount(labels, weights=good.astype(int) - old.astype(int), minlength=50)
            count = np.bincount(labels, minlength=50)
            if method not in correct_by_object:
                correct_by_object[method] = np.zeros((2, 50))
            correct_by_object[method] += np.stack([delta, count])
            for part, take in [("all", np.ones(len(labels), bool)), ("first16", within < 16), ("later", within >= 16)]:
                records.append(dict(session=session, method=method, slice=part, n=take.sum(), correct=good[take].sum(),
                                    gained=(good & ~old & take).sum(), lost=(~good & old & take).sum(),
                                    ever_frames=changed.sum(), clean_frames=len(changed),
                                    ever_segments=changed[mon_units].any(1).sum(), clean_segments=len(mon_units)))
    save("session_results.csv", records)
    summary = []
    for method, (delta, count) in correct_by_object.items():
        draw = np.random.default_rng(12491).integers(50, size=(10000, 50))
        lo, hi = np.quantile(100 * delta[draw].sum(1) / count[draw].sum(1), [.025, .975])
        rows = [r for r in records if r["method"] == method and r["slice"] == "all"]
        correct = sum(r["correct"] for r in rows)
        summary.append(dict(method=method, n=int(count.sum()), correct=correct, top1=100*correct/count.sum(),
                            vs_frozen_pp=100*delta.sum()/count.sum(), lo=lo, hi=hi, gained=sum(r["gained"] for r in rows),
                            lost=sum(r["lost"] for r in rows), frame_ever=np.mean([100*r["ever_frames"]/r["clean_frames"] for r in rows]),
                            segment_ever=np.mean([100*r["ever_segments"]/r["clean_segments"] for r in rows])))
    save("summary.csv", summary)


if __name__ == "__main__":
    main()

