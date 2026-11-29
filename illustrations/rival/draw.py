"""Show the first reachable rival and frozen runner-up on an actual CORe50 frame."""
import argparse
import csv
import hashlib
import json
import os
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
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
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
    fig, (left, right) = plt.subplots(1, 2, figsize=(165/25.4, 72/25.4), facecolor="white")
    fig.subplots_adjust(left=.089, right=.984, top=.83, bottom=.265, wspace=.51)
    left.set_title(f"(a)  Object {example['object']}, frame {example['frame']}", loc="left", fontsize=9.2)
    right.set_title("(b)  Missed source frames", loc="left", fontsize=9.2)
    for ax in (left, right):
        ax.set(xlim=(0, .14), xticks=[0, .04, .08, .12],
               xticklabels=["0", "0.04", "0.08", "0.12"], xlabel="Box radius ρ")
    left.axhline(0, linewidth=.65, color=GREY, zorder=0)
    left.set(ylim=(-1.8, 8.3), yticks=[0, 2, 4, 6, 8], ylabel="Winner–rival logit gap (×10⁻³)")
    handles = []
    for spec, color, style, mark, fill, label in (
        ("first", FIRST, "-", "o", FIRST, "First rival"),
        ("runner", RUNNER, "--", "D", "white", "Frozen runner-up"),
    ):
        x = np.array(left.get_xlim())
        gap, gain = example[f"gap_{spec}"], example[f"support_{spec}"]
        y = (gap - gain*x)*1000
        left.plot(x, y, color=color, linestyle=style, lw=1.2)
        tie = example["first_tie" if spec == "first" else "runner_tie"]
        np.testing.assert_allclose(gap - gain*tie, 0, atol=1e-13)
        left.plot(tie, 0, marker=mark, markersize=4.5, markeredgewidth=.9,
                  markeredgecolor=color, markerfacecolor=fill, zorder=5)
        offset = (4, 4) if spec == "first" else (-2, -5)
        left.annotate(f"{tie:.4f}", (tie, 0), xytext=offset, textcoords="offset points",
                      ha="left" if spec=="first" else "right", va="bottom" if spec=="first" else "top",
                      color=color)
        handles.append(mpl.lines.Line2D([], [], color=color, linestyle=style, marker=mark,
                                        mfc=fill, mec=color, ms=4.5, lw=1.2, label=label))

    order = sorted(rows, key=lambda r: (-int(r["exemplar"]), r["object"], r["frame"]))
    right.axvline(pool["cutoff"], color=GREY, lw=.8, ls=(0, (2, 2)))
    for i, row in enumerate(order):
        assert row["first_tie"] <= pool["cutoff"] < row["runner_tie"]
        right.plot([row["first_tie"], row["runner_tie"]], [i, i], lw=.85, color="#6c6c6c")
        right.plot(row["first_tie"], i, "o", ms=4.2, color=FIRST)
        right.plot(row["runner_tie"], i, "D", ms=3.9, mec=RUNNER, mfc="white", mew=.9)
    right.set(ylim=(len(order)-.5, -.5), yticks=np.arange(len(order)),
              yticklabels=[f"{r['object']} / {r['frame']}" for r in order], ylabel="Object / frame")
    right.tick_params(axis="y", length=0, pad=3)
    handles.append(mpl.lines.Line2D([], [], color=GREY, linestyle=(0,(2,2)), lw=.85,
                                    label=f"Runner-up cutoff ({pool['cutoff']:.4f})"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.006),
               frameon=False, ncol=3, handletextpad=.4, columnspacing=1.25, handlelength=1.65)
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
