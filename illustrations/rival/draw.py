"""Show the first reachable rival and frozen runner-up on an actual CORe50 frame."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIRST = "#176B70"
RUNNER = "#934A2A"
INK = "#202831"
GREY = "#647177"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reduce_data():
    input_path = ROOT / "geometry_audit/inputs.npz"
    ids_path = ROOT / "evidence/raw/geometry_and_ids.npz"
    trace_path = ROOT / "evidence/raw/box_traces.npz"
    with np.load(input_path) as inputs, np.load(ids_path) as ids, np.load(trace_path) as states:
        logits = inputs["logits"]
        displacement = inputs["displacements"]
        low = np.minimum(displacement.min(0), 0)
        high = np.maximum(displacement.max(0), 0)
        B = inputs["B"]
        directions = B[:, :, None] - B[:, None, :]
        support = np.maximum(low[:, None, None] * directions, high[:, None, None] * directions).sum(0)
        rank = np.argsort(-logits, axis=1, kind="stable")
        winner, second = rank[:, 0], rank[:, 1]
        rows = np.arange(len(logits))
        gaps = logits[rows, winner, None] - logits
        ratio = np.full_like(gaps, np.inf)
        np.divide(gaps, support[winner], out=ratio, where=support[winner] > 0)
        first = ratio.argmin(1)
        true_radius = ratio[rows, first]
        runner_radius = ratio[rows, second]
        np.testing.assert_allclose(true_radius, ids["box_critical_9"], atol=1e-12, rtol=1e-12)
        draws = states["frame_draws"]
        k = int(np.flatnonzero(binom.cdf(np.arange(len(draws)), len(draws), .05) <= .05)[-1]) + 1
        cutoff = float(np.nextafter(np.sort(runner_radius[draws])[k - 1] * (1 - 1e-12), 0.))
        exposed = true_radius <= cutoff
        reported = runner_radius <= cutoff
        missed_ids = rows[exposed & ~reported]
        # Compare additive radius differences, resolving equal differences by first pool position.
        largest = missed_ids[np.argmax(runner_radius[missed_ids] - true_radius[missed_ids])]
        source_rows = []
        for i in missed_ids:
            source_rows.append(dict(pool_position=int(i), object=int(ids["object_9"][i]), frame=int(ids["frame_9"][i]),
                                    frozen_winner=int(winner[i] + 1), first_rival=int(first[i] + 1),
                                    first_rival_frozen_rank=int(np.flatnonzero(rank[i] == first[i])[0] + 1),
                                    runner_up=int(second[i] + 1), gap_first=float(gaps[i, first[i]]),
                                    gap_runner=float(gaps[i, second[i]]), support_first=float(support[winner[i], first[i]]),
                                    support_runner=float(support[winner[i], second[i]]), first_tie=float(true_radius[i]),
                                    runner_tie=float(runner_radius[i]), exemplar=bool(i == largest)))
        pool = dict(population=len(rows), calibration_draws=len(draws), tolerance_rank=k, cutoff=cutoff,
                    exposed_all=int(exposed.sum()), exposed_shortcut=int(reported.sum()), missed=len(missed_ids),
                    nonrunner_strictly_first=int((true_radius < runner_radius).sum()))
        source_hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                         for path in (input_path, ids_path, trace_path)}
    return source_rows, pool, source_hashes


def draw(rows, pool, output):
    plt.style.use(ROOT / "figure_style.mplstyle")
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8,
        "axes.linewidth": 0.65, "axes.edgecolor": GREY,
        "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "text.color": INK,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "svg.hashsalt": 'paa-first-rival',
    })
    example = next(r for r in rows if r["exemplar"])
    fig = plt.figure(figsize=(165/25.4, 74/25.4), facecolor="white")
    left = fig.add_axes([.085, .205, .407, .538])
    right = fig.add_axes([.640, .205, .339, .538])
    fig.text(.012, .94, "a", fontsize=10, weight="bold")
    fig.text(.047, .94, "How a lower-ranked rival reaches the winner", fontsize=8.7, weight="bold")
    fig.text(.047, .862, f"Object {example['object']}, frame {example['frame']}  ·  frozen winner {example['frozen_winner']}", color=GREY)
    fig.text(.555, .94, "b", fontsize=10, weight="bold")
    fig.text(.590, .94, "All eight missed frames", fontsize=8.7, weight="bold")
    fig.text(.590, .862, "Object / frame", color=GREY)
    left.axhline(0, linewidth=.8, color=GREY)
    left.set(xlim=(0,.139), ylim=(-1.5,8.3), yticks=[0,2,4,6,8], xticks=[0,.04,.08,.12],
             xticklabels=["0",".04",".08",".12"], xlabel="Box radius  ρ", ylabel="Minimum logit gap  (×10⁻³)")
    for spec, color, style, marker, face in (("first", FIRST, "-", "o", FIRST), ("runner", RUNNER, "--", "D", "white")):
        x = np.array([0, .139])
        y = (example[f"gap_{spec}"] - example[f"support_{spec}"] * x) * 1000
        left.plot(x, y, color=color, linestyle=style, lw=1.45)
        tie = example["first_tie" if spec == "first" else "runner_tie"]
        left.plot(tie, 0, marker=marker, markersize=4.3, markeredgewidth=1.0,
                  markeredgecolor=color, markerfacecolor=face, zorder=5)
    left.annotate(f"Class {example['first_rival']} · rank {example['first_rival_frozen_rank']}", xy=(.005, 7.4), xytext=(.019, 7.4),
                  color=FIRST, weight="bold")
    left.text(.068, 3.55, f"Class {example['runner_up']} · rank 2", color=RUNNER, weight="bold")
    left.annotate(f"{example['first_tie']:.4f}", (example["first_tie"], 0),
                  xytext=(4, 5), textcoords="offset points", ha="left", color=FIRST)
    left.annotate(f"{example['runner_tie']:.4f}", (example["runner_tie"], 0),
                  xytext=(-2, -11), textcoords="offset points", ha="right", color=RUNNER)

    order = sorted(rows, key=lambda r: (-int(r["exemplar"]), r["object"], r["frame"]))
    right.axvline(pool["cutoff"], color=GREY, lw=.95, ls=(0, (2, 2)))
    right.text(pool["cutoff"], 1.045, f"Cutoff {pool['cutoff']:.4f}", transform=right.get_xaxis_transform(),
               ha="center", va="bottom", color=GREY)
    for i, row in enumerate(order):
        right.plot([row["first_tie"], row["runner_tie"]], [i, i], lw=1.15, color="#68777D")
        right.plot(row["first_tie"], i, "o", ms=4.2, color=FIRST)
        right.plot(row["runner_tie"], i, "D", ms=3.9, mec=RUNNER, mfc="white", mew=1.0)
    right.set(xlim=(.02,.138), ylim=(len(order)-.5,-.5), yticks=np.arange(len(order)),
              yticklabels=[f"{r['object']} / {r['frame']}" for r in order], xticks=[.04,.08,.12],
              xticklabels=[".04",".08",".12"], xlabel="Radius for a tie")
    right.get_yticklabels()[0].set_weight("bold")
    right.tick_params(axis="y", length=0, pad=5)
    fig.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=FIRST, markersize=4.3, label="First rival"),
                        mpl.lines.Line2D([], [], marker="D", ls="", mec=RUNNER, mfc="white", markersize=4.0,
                                         label="Frozen runner-up")],
               loc="lower right", bbox_to_anchor=(.979,.004), borderaxespad=0, frameon=False, ncol=2,
               handletextpad=.2, columnspacing=1.2, handlelength=1.0)
    for ext in ("pdf", "svg", "png", "eps"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else ({"Date": None} if ext == "svg" else {})
        fig.savefig(output / f"first_rival.{ext}", dpi=300, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, pool, hashes = reduce_data()
    with (args.output / "missed_frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(pool=pool, exemplar=next(r for r in rows if r["exemplar"]), sha256=hashes)
    (args.output / "geometry.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    draw(rows, pool, args.output)
