"""Paired post-hoc Washington analyses from the locked experiment's frame and probe records."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent / "transfer"
METHODS = ("margin_cert", "msp_cert", "margin_emp5", "vote", "mean", "cap", "frozen")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    records = TRANSFER / "records"
    frames = read(records / "predictions.csv")
    manifest = read(TRANSFER / "locked/targets.csv")
    assert len(frames) == len(manifest) == 6644
    assert all(all(r[k] == v for k, v in m.items()) for r, m in zip(frames, manifest))
    clusters = sorted({r["object"] for r in frames})
    n = len(clusters)
    assert n == 50
    object_idx = {obj: i for i, obj in enumerate(clusters)}
    origin = np.array([object_idx[r["object"]] for r in frames])
    labels = np.array([int(r["class_id"]) for r in frames])
    correct = {m: np.array([int(r[m]) for r in frames]) == labels for m in METHODS}
    cats = np.array([r["category"] for r in frames])
    frozen = correct["frozen"]
    margin = correct["margin_cert"]
    softmax = correct["msp_cert"]
    categories = []
    for category in ["ALL", *sorted(set(cats))]:
        mask = cats == category if category != "ALL" else np.ones(len(cats),bool)
        row = dict(category=category, objects=len(set(origin[mask])), frames=int(mask.sum()))
        row["frozen_correct"] = int(frozen[mask].sum())
        for key in METHODS[:3]:
            hits = correct[key]
            row[key+"_correct"] = int(hits[mask].sum())
            row[key+"_fixed_vs_frozen"] = int((mask & hits & ~frozen).sum())
            row[key+"_spoiled_vs_frozen"] = int((mask & ~hits & frozen).sum())
        row["both_correct"] = int((mask & softmax & margin).sum())
        row["softmax_only_correct"] = int((mask & softmax & ~margin).sum())
        row["margin_only_correct"] = int((mask & margin & ~softmax).sum())
        row["both_wrong"] = int((mask & ~softmax & ~margin).sum())
        assert sum(row[k] for k in ("both_correct","softmax_only_correct","margin_only_correct","both_wrong")) == row["frames"]
        categories.append(row)
    write(out / "washington_correctness.csv", categories)

    eligrows = read(records / "eligibility.csv")
    locked_monitors = read(TRANSFER / "locked/monitors.csv")
    assert [(r["bank"], r["index"]) for r in eligrows] == [(r["bank"], r["index"]) for r in locked_monitors]
    banks = sorted({r["bank"] for r in eligrows})
    eligibility = {}
    unions = {}
    object_ever = {}
    view_counts = {}
    for bank in banks:
        bank_rows = [r for r in eligrows if r["bank"] == bank]
        assert len(bank_rows) == len({r["index"] for r in bank_rows}) == 2000
        for m in METHODS:
            key = (bank, m)
            col = "margin_cert" if m == "cap" else m
            if col in bank_rows[0]:
                assert {r[col] for r in bank_rows} <= {"True", "False"}
                eligibility[key] = np.array([r[col] == "True" for r in bank_rows])
            else:
                eligibility[key] = np.full(len(bank_rows), m != "frozen")
            unions[key] = np.zeros(len(bank_rows), bool)
            object_ever[key] = np.zeros(n, int)
            view_counts[key] = np.zeros(n, int)
    seen = set()
    perview = defaultdict(list)
    for r in read(records / "ever_masks.csv"):
        key = (r["bank"], r["method"])
        view = (*key, r["object"], r["view"])
        assert view not in seen
        seen.add(view)
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(r["mask_hex"]),np.uint8),count=int(r["n"])).astype(bool)
        assert len(bits) == 2000 and not (bits & ~eligibility[key]).any()
        unions[key] |= bits
        idx = object_idx[r["object"]]
        object_ever[key][idx] += bits.sum()
        view_counts[key][idx] += 1
        perview[key].append(int(bits.sum()))

    # Reuse the locked recording bootstrap design, with paired object draws for all contrasts.
    draws = np.random.default_rng(4517).integers(n,size=(10000,n))
    counts = np.bincount(origin)
    pairs = []
    def contrast(metric, quantity, units, reference):
        boot = 100 * quantity[draws].sum(1) / units[draws].sum(1)
        lo, hi = np.quantile(boot, [.025,.975])
        pairs.append(dict(metric=metric, method="msp_cert", reference=reference,
                          difference_pp=100*quantity.sum()/units.sum(), lower95_pp=lo, upper95_pp=hi))
    for comparison in ("margin_cert","frozen"):
        ref = correct[comparison]
        contrast("native_target_accuracy", np.bincount(origin,weights=softmax.astype(int)-ref.astype(int)), counts, comparison)

    archived_union = {(r["bank"], r["method"]):int(r["ever_union"]) for r in read(TRANSFER / "generated/across_recording_union.csv")}
    archived_summary = {(r["bank"], r["method"]):r for r in read(TRANSFER / "generated/summary.csv")}
    rows = []
    for bank in banks:
        for m in METHODS:
            key = (bank,m)
            assert np.all(view_counts[key] == 3)
            union = int(unions[key].sum())
            mean_ever = 100 * object_ever[key].sum() / (view_counts[key].sum()*2000)
            rec = archived_summary[key]
            assert union == archived_union[key]
            np.testing.assert_allclose([100*correct[m].mean(), mean_ever], [float(rec["top1"]),float(rec["mean_ever"])])
            eligible = int(eligibility[key].sum())
            if m not in ("vote","mean"):
                assert eligible == int(float(rec["eligible_n"]))
            rows.append(dict(bank=bank, method=m, monitor_n=2000, eligible=eligible,
                             union=union, mean_ever_pct=mean_ever, max_ever_pct=100*max(perview[key])/2000,
                             exceeding_views=sum(100*x > 5*2000 for x in perview[key]),
                             correct_target=int(correct[m].sum()),target_n=len(frames)))
        contrast(bank+"_mean_view_ever", object_ever[bank,"msp_cert"]-object_ever[bank,"margin_cert"],
                 2000*view_counts[bank,"msp_cert"], "margin_cert")
    write(out / "washington_monitors.csv", rows)
    write(out / "washington_paired.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"generated")
    main(parser.parse_args().out)
