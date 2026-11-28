"""Draw the changes in correct target frames and source probes for each physical object."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import groupby
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("frozen", "margin_cert", "margin_emp5")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def object_rows(raw):
    targets = defaultdict(Counter)
    source = defaultdict(Counter)
    labels = {}
    for row in read(raw / "predictions.csv"):
        obj = row["object"]
        labels[obj] = row["category"]
        targets[obj]["frames"] += 1
        for method in METHODS:
            targets[obj][method] += row[method] == row["class_id"]
    by_record = defaultdict(dict)
    for row in read(raw / "ever_masks.csv"):
        if row["bank"] == "source" and row["method"] in METHODS:
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["mask_hex"]), dtype="u1"))
            assert len(bits) == int(row["n"])
            by_record[row["object"], int(row["view"])][row["method"]] = bits.astype(bool)
    for (obj, view), masks in by_record.items():
        assert not masks["frozen"].any()
        assert not (masks["margin_cert"] & ~masks["margin_emp5"]).any()
        source[obj]["views"] += 1
        source[obj]["additional"] += int((masks["margin_emp5"] & ~masks["margin_cert"]).sum())
    rows = []
    for obj, counts in targets.items():
        assert source[obj]["views"] == 3
        rows.append(dict(object=obj, category=labels[obj], frames=counts["frames"],
                         tolerance_gain=counts["margin_cert"]-counts["frozen"],
                         empirical_increment=counts["margin_emp5"]-counts["margin_cert"],
                         additional_probes=source[obj]["additional"]))
    return sorted(rows, key=lambda row: (row["category"], row["object"]))


def draw(rows, out):
    os.environ.setdefault("SOURCE_DATE_EPOCH","0")
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    mpl.rcParams.update({
        "font.size": 9, "axes.linewidth": 0.65,
        "axes.labelcolor": '#212529', "xtick.color": '#343a40',
        "svg.hashsalt": 'external-turntable-v1',
    })
    groups = [(label, list(values)) for label, values in groupby(rows, key=lambda r:r["category"])]
    fig, axes = plt.subplots(1, 3, figsize=(6.55, 3.35), sharey=True,
                             gridspec_kw={"width_ratios":[1.3, .95, .95]})
    fig.subplots_adjust(left=.19, right=.975, top=.74, bottom=.145, wspace=.22)
    settings = [
        ("tolerance_gain","Tolerance vs. frozen","Net correct frames",[-3,0,3,6,9,12],"#14566b"),
        ("empirical_increment","Empirical vs. tolerance","Net correct frames",[-1,0,1,2],"#7c4928"),
        ("additional_probes","Empirical vs. tolerance","Additional probe changes",[0,1,2,3,4],"#7c4928"),
    ]
    for idx, (ax, (key, title, xlabel, ticks, color)) in enumerate(zip(axes, settings)):
        ax.axvline(0, color="#83878a", lw=.7, zorder=0)
        for y, (_, records) in enumerate(groups):
            ax.axhline(y, color="#e8e8e8", lw=.6, zorder=0)
            count = Counter(row[key] for row in records)
            for x, n in sorted(count.items()):
                # Circle area scales with count at this exact integer coordinate.
                ax.scatter(x, y, s=11*n, edgecolors="white", linewidths=.5, color=color, zorder=2)
        ax.set_title(title, pad=12, fontsize=9.2, fontweight="bold")
        ax.text(0, 1.15, chr(97+idx), ha="left", va="bottom", transform=ax.transAxes,
                fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, labelpad=4, fontsize=8.8)
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0]-.75,ticks[-1]+.75)
        ax.tick_params(axis="x", length=3, labelsize=8)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8.5)
    handles=[axes[0].scatter([], [], s=11*n, facecolor="#546773", edgecolors="white", linewidths=.5)
             for n in (1,3,5)]
    fig.legend(handles, ["1 object", "3 objects", "5 objects"], loc="upper center", bbox_to_anchor=(.56,1.01),
               ncol=3, frameon=False, handletextpad=.3, columnspacing=1.5)
    axes[0].set_yticks(range(len(groups)), [k.replace("_"," ").capitalize() for k,_ in groups])
    axes[0].set_ylim(len(groups)-.45,-.55)
    for ext in ("pdf","svg","eps"):
        fig.savefig(out / f"object_differences.{ext}", metadata={"Creator":"Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE/"records")
    parser.add_argument("--out", type=Path, default=HERE/"generated")
    args = parser.parse_args()
    rows = object_rows(args.raw)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"object_differences.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, args.out)


if __name__ == "__main__":
    main()
