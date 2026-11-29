"""Regenerate the historical video tables, calibration audit and segment figure."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def rows(name):
    with (RAW / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=records[0])
        wr.writeheader()
        wr.writerows(records)


def write_tex(path, records):
    path.write_text("".join(" & ".join(line) + r" \\" + "\n" for line in records), encoding="ascii")


def historical(out):
    core = rows("core_sessions.csv")
    vid = rows("vid_orders.csv")
    results = []
    for label, ca, va in [
        ("Frozen", "frozen", "frozen"), ("Full vote", "vote", "unrestricted"),
        ("Stepwise vote", "old", "old_gate"), ("Cumulative vote", "union", "cumulative"),
        ("Capped vote", "simplex", "certified")]:
        c = [r for r in core if r["method"] == ca]
        v = [r for r in vid if r["scoring"] == "restricted_30" and r["policy"] == va]
        assert len(c) == len(v) == 3
        results.append([label, 100 * sum(int(r["correct"]) for r in c) / sum(int(r["n"]) for r in c),
                        np.mean([100 * int(r["ever_n"]) / 14991 for r in c]),
                        np.mean([float(r["frame_top1_pct"]) for r in v]),
                        np.mean([float(r["val_ever_pct"]) for r in v])])
    for label, method, family in [
        ("Margin-routed vote", "margin_cert", "control"), ("Empirical margin vote", "margin_emp5", "control"),
        ("Softmax-routed vote", "msp_cert", "control"), ("Full logit mean", "causal_mean", "routing"),
        ("Routed logit mean", "routed_mean", "routing")]:
        counts = rows(f"{family}_accuracy.csv")
        risk = rows(f"{family}_risk.csv")
        line = [label]
        for dataset, mode in [("core", "fine"), ("vid", "restricted_30")]:
            samples = [r for r in counts if (r["dataset"], r["mode"], r["method"]) == (dataset, mode, method)]
            risks = [r for r in risk if (r["dataset"], r["monitor"], r.get("method", r.get("policy"))) ==
                     (dataset, "heldout", method)]
            assert len(samples) == len(risks) == 3
            line.extend([100 * sum(int(r["correct"]) for r in samples) /
                         sum(int(r.get("frames", r.get("n"))) for r in samples),
                         np.mean([100 * int(r["ever_count"]) / int(r["n"]) for r in risks])])
        results.append(line)
    write_tex(out / "history_rows.tex", [[r[0], *(f"{v:.2f}" for v in r[1:])] for r in results])
    write_csv(out / "history.csv", [dict(zip(["policy", "core_top1", "core_monitor_ever",
                                               "vid_top1", "vid_monitor_ever"], r)) for r in results])


def segments(out):
    tr = np.load(RAW / "box_traces.npz")
    ids = np.load(RAW / "geometry_and_ids.npz")
    units = {}
    census = []
    envelopes = rows("box_envelopes.csv")
    exact = rows("box_census.csv")
    for tag, s in [("source", 9), ("monitor", 11)]:
        frames, objects = ids[f"frame_{s}"], ids[f"object_{s}"]
        breaks = np.flatnonzero((np.diff(frames) != 1) | (np.diff(objects) != 0)) + 1
        runs = np.split(np.arange(len(frames)), breaks)
        units[s] = np.vstack([r[:20 * (len(r) // 20)].reshape(-1, 20) for r in runs])
        np.testing.assert_array_equal(units[s], tr[tag + "_units"])
        for r in [r for r in envelopes if r["data"] == f"session{s}"]:
            mask = np.unpackbits(tr[r["method"] + "_" + r["data"]], count=len(frames)).astype(bool)
            assert int(r["frames"]) == len(mask) and int(r["frame_exposed"]) == mask.sum()
            assert int(r["segments"]) == len(units[s]) and int(r["segment_exposed"]) == mask[units[s]].any(1).sum()
        thresholds = ids[f"box_critical_{s}"][units[s]]
        for r in [r for r in exact if r["audit"] == tag]:
            mask = thresholds <= float(r["radius"])
            assert mask.size == int(r["frames"]) and mask.sum() == int(r["exposed_frames"])
            assert mask.any(1).sum() == int(r["exposed_segments"])
    # Check both independently sampled banks and their radii.
    np.testing.assert_array_equal(tr["frame_draws"], np.random.default_rng(184130).integers(len(ids["frame_9"]), size=4000))
    np.testing.assert_array_equal(tr["segment_draws"], np.random.default_rng(94803).integers(len(units[9]), size=200))
    for method in ("frame", "segment"):
        r = next(r for r in envelopes if r["method"] == method and r["data"] == "session9")
        crit = ids["box_critical_9"]
        if method == "segment":
            crit = crit[units[9]].min(1)
        q = np.sort(crit[tr[f"{method}_draws"]])[int(r["rank"]) - 1]
        assert np.isclose(float(r["radius"]), np.nextafter((1 - 1e-12) * q, 0.), rtol=1e-12, atol=0)
        mask = np.unpackbits(tr[f"{method}_session9"], count=len(ids["frame_9"]))
        for i, seg in enumerate(units[9]):
            census.append(dict(method=method, session=9, object=ids["object_9"][seg[0]],
                               first_frame=ids["frame_9"][seg[0]], last_frame=ids["frame_9"][seg[-1]],
                               segment_index=i, exposed_frames=int(mask[seg].sum())))
    write_csv(out / "segment_source_data.csv", census)
    records = []
    observed = {(r["method"], int(r["target_session"])): r for r in rows("box_sessions.csv")}
    for method in ["frozen", "frame", "segment"]:
        for s in (3, 7, 10):
            correct = tr[f"s{s}_{method}_pred"] == ids[f"object_{s}"] - 1
            original = tr[f"s{s}_frozen_pred"] == ids[f"object_{s}"] - 1
            ever = np.unpackbits(tr[f"s{s}_{method}_ever"], count=len(ids["frame_11"])).astype(bool)
            record = dict(policy=method + "_box", session=s, n=len(correct), correct=int(correct.sum()),
                          corrected=int((correct & ~original).sum()), spoiled=int((~correct & original).sum()),
                          monitor_frames=len(ever), ever_frames=int(ever.sum()), monitor_segments=len(units[11]),
                          ever_segments=int(ever[units[11]].any(1).sum()))
            check = observed[(method, s)]
            for k in ("correct", "ever_frames", "ever_segments"):
                assert record[k] == int(check[k])
            records.append(record)
    for r in rows("vote_segment_sessions.csv"):
        if r["slice"] == "all" and r["method"] in ("frame_route", "segment_route", "segment_cap"):
            records.append(dict(policy=r["method"], session=int(r["session"]), n=int(r["n"]),
                                correct=int(r["correct"]), corrected=int(r["gained"]), spoiled=int(r["lost"]),
                                monitor_frames=int(r["clean_frames"]), ever_frames=int(r["ever_frames"]),
                                monitor_segments=int(r["clean_segments"]), ever_segments=int(r["ever_segments"])))
    write_csv(out / "segment_outcomes.csv", records)
    tex = []
    for policy, label in [("frozen_box", "Frozen"), ("frame_box", "Frame box"), ("segment_box", "Segment box"),
                          ("frame_route", "Frame-routed vote"), ("segment_route", "Segment-routed vote"),
                          ("segment_cap", "Segment-capped vote")]:
        obs = [r for r in records if r["policy"] == policy]
        assert len(obs) == 3 and sum(r["n"] for r in obs) == 44972
        tex.append([label, *(str(sum(r[k] for r in obs)) for k in ("correct", "corrected", "spoiled")),
                    *(f"{np.mean([100*r['ever_'+k]/r['monitor_'+k] for r in obs]):.2f}" for k in ("frames", "segments"))])
    write_tex(out / "segment_rows.tex", tex)
    plot(census, envelopes, out)


def plot(census, envelopes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    plt.rcParams.update({
        "font.size": 8, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.65, 2.55))
    fig.subplots_adjust(left=.087, right=.982, bottom=.215, top=.86, wspace=.41)
    ink, accent = "#26333b", "#33657b"
    counts = np.bincount([r["exposed_frames"] for r in census if r["method"] == "frame"])
    centres = np.arange(len(counts))
    left.bar(centres, counts, width=.70, color=["#e0e3e4"] + [accent] * (len(counts)-1),
             edgecolor=ink, linewidth=.55, zorder=2)
    for x, count in zip(centres, counts):
        left.annotate(str(count), (x, count), xytext=(0, 2.5), textcoords="offset points",
                      ha="center", va="bottom", color=ink)
    left.set(xticks=centres, xlim=(-.6, centres[-1]+.6), ylim=(0, 450), yticks=[0, 100, 200, 300, 400],
             xlabel="Exposed frames in a 20-frame segment", ylabel="Number of segments")
    left.set_title("(a)  Frame calibration", loc="left", fontsize=9.5, pad=5)

    # Group by the calibration unit. Each bar uses the denominator of the counted unit.
    methods = ("frame", "segment")
    population = [next(r for r in envelopes if (r["method"], r["data"]) == (m, "session9"))
                  for m in methods]
    positions = np.arange(len(methods))
    for key, name, offset, color in [("frame", "Frames", -.18, "#e0e3e4"),
                                      ("segment", "1-s segments", .18, accent)]:
        values = [100 * int(r[key + "_exposed"]) / int(r[key + "s"]) for r in population]
        np.testing.assert_allclose(values, [float(r[key + "_pct"]) for r in population])
        bars = right.bar(positions + offset, values, width=.32, color=color,
                         edgecolor=ink, linewidth=.55, label=name, zorder=2)
        for bar, value in zip(bars, values):
            right.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width()/2, value),
                           xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
    right.set(xlim=(-.52, 1.52), ylim=(0, 55), yticks=np.arange(0, 51, 10),
              xticks=positions, xticklabels=["Frame", "1-s segment"], xlabel="Calibration unit",
              ylabel="Exposed share of source units (%)")
    right.legend(loc="upper right", bbox_to_anchor=(.98, .98), frameon=False,
                 handlelength=1.05, handletextpad=.5, borderaxespad=0, labelspacing=.35)
    right.set_title("(b)  Source population exposure", loc="left", fontsize=9.5, pad=5)
    for ax in (left, right):
        ax.tick_params(axis="both", which="major", direction="out", length=2.7, pad=2.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=.38, color="#e1e4e5")
    for ext in ("pdf", "svg", "png"):
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else ({"Date": None} if ext == "svg" else {})
        with matplotlib.rc_context({"svg.hashsalt": "paa-segments-v1"}):
            fig.savefig(out / f"segment_exposure.{ext}", dpi=250, metadata=meta)
    plt.close(fig)


def calibration(out):
    summary = []
    groups = defaultdict(list)
    for r in rows("recalibration_trials.csv"):
        groups[(r["unit"], r["rule"])].append(int(r["eligible"]) / int(r["population"]))
    for (unit, rule), fractions in groups.items():
        arr = np.array(fractions)
        n = len(arr)
        assert n == 10000
        exceed = int((arr > .05).sum())
        ci = binomtest(exceed, n).proportion_ci(.95, method="exact")
        summary.append(dict(unit=unit, rule=rule, banks=n, exceeding=exceed, failure_pct=100*exceed/n,
                            mc_lo_pct=100*ci.low, mc_hi_pct=100*ci.high, mean_eligible_pct=100*arr.mean(),
                            q025_eligible_pct=100*np.quantile(arr,.025), q975_eligible_pct=100*np.quantile(arr,.975)))
    write_csv(out / "recalibration_summary.csv", summary)


def hardware(out):
    labels = np.load(RAW / "hardware_labelled_masks.npz")
    original_correct = labels["labels"] == labels["frozen"]
    for r in rows("hardware_labelled_counts.csv"):
        policy = r["policy"]
        ever = np.unpackbits(labels[policy + "_ever"], count=len(original_correct)).astype(bool)
        corrected = np.unpackbits(labels[policy + "_ever_corrected"], count=len(original_correct)).astype(bool)
        assert int(r["ever_changed"]) == ever.sum()
        assert int(r["initial_correct"]) == original_correct.sum()
        assert int(r["initial_correct_ever_lost"]) == (ever & original_correct).sum()
        assert int(r["initial_wrong_ever_corrected"]) == (~original_correct & corrected).sum()
    local = np.load(RAW / "hardware_local.npz")
    gold = np.load(RAW / "hardware_expected.npz")
    hybrid = np.load(RAW / "hardware_hybrid.npz")
    checks = json.loads((RAW / "hardware_verified.json").read_text())
    summary = []
    for policy in ("anchor", "box"):
        for repeat in (0, 1):
            for key in ("before", "fit", "audit", "candidate", "after", "pred", "action"):
                np.testing.assert_array_equal(local[f"{policy}_{repeat}_{key}"], gold[f"{policy}_{key}"])
        for metric, scale, name in [("batch_ns", 1e6, "batch_ms"), ("guard_ns", 1e3, "guard_us")]:
            times = np.concatenate([local[f"{policy}_{i}_{metric}"] for i in (0, 1)]) / scale
            stats = np.percentile(times, [50, 95])
            np.testing.assert_allclose(stats, checks[policy][name + "_p50_p95"])
            summary.append(dict(policy=policy, measure=name, n=len(times), p50=stats[0], p95=stats[1]))
    readback = rows("hardware_readbacks.csv")
    assert len(readback) == 156
    for j, row in enumerate(readback):
        assert int(row["ticks"]) == 73
        # RTL byte ordering puts coordinate zero in the least significant bits.
        words = np.frombuffer(bytes.fromhex(row["after"]), dtype=">i2")[::-1]
        np.testing.assert_array_equal(words, gold["box_after"][j])
    np.testing.assert_array_equal(hybrid["pred"], gold["box_pred"])
    stats = np.percentile(hybrid["batch_ns"] / 1e6, [50, 95])
    np.testing.assert_allclose(stats, checks["hybrid"]["batch_ms_p50_p95"])
    summary.append(dict(policy="hybrid", measure="batch_ms", n=len(hybrid["batch_ns"]), p50=stats[0], p95=stats[1]))
    write_csv(out / "hardware_timing.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "generated")
    dest = p.parse_args().out.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    historical(dest)
    segments(dest)
    calibration(dest)
    hardware(dest)
    print(f"Verified and rebuilt numerical results in {dest}")
