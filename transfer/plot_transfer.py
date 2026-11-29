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
    groups = [(name, list(values)) for name, values in groupby(rows, key=lambda row: row["category"])]
    fig, axes = plt.subplots(1, 3, figsize=(6.55, 3.15), sharey=True,
                             gridspec_kw={"width_ratios": [1.12, 1, 1]})
    fig.subplots_adjust(left=.18, right=.985, top=.805, bottom=.17, wspace=.22)
    settings = [
        ("tolerance_gain", "(a) Tolerance − frozen", "Net correct frames", [-3, 0, 3, 6, 9, 12]),
        ("empirical_increment", "(b) Empirical − tolerance", "Net correct frames", [-1, 0, 1, 2]),
        ("additional_probes", "(c) Empirical − tolerance", "Extra probe changes", [0, 1, 2, 3, 4]),
    ]
    # The scatter marker has no stroke: visible area, including the legend, scales with object count.
    color = "#264d60"
    area = 10
    for ax, (key, title, xlabel, ticks) in zip(axes, settings):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dadada", linewidth=.45)
        ax.axvline(0, color="#747474", linewidth=.65, linestyle=(0, (3, 2)), zorder=1)
        for y, (_, records) in enumerate(groups):
            counts = Counter(row[key] for row in records)
            assert ticks[0] <= min(counts) <= max(counts) <= ticks[-1]
            ax.scatter(list(counts), [y] * len(counts), s=[area*n for n in counts.values()],
                       edgecolors="none", facecolor=color, zorder=2)
        ax.set_title(title, loc="left", pad=5, color="black", fontsize=9)
        ax.set_xlabel(xlabel, labelpad=4, color="black", fontsize=9)
        ax.set_xticks(ticks)
        if key == "tolerance_gain":
            ax.set_xticks(range(ticks[0], ticks[-1] + 1), minor=True)
            ax.tick_params(axis="x", which="minor", length=1.6, width=.5)
        ax.set_xlim(ticks[0]-.8, ticks[-1]+.8)
        ax.tick_params(axis="x", length=3, width=.65, labelsize=8.5, colors="black")
        ax.tick_params(axis="y", length=0, pad=4, labelsize=8.5, colors="black")
    sizes = [1, 4, 8]
    handles = [axes[0].scatter([], [], s=area*n, facecolor=color, edgecolors="none") for n in sizes]
    fig.legend(handles, [f"{n} object" if n == 1 else f"{n} objects" for n in sizes],
               loc="upper center", bbox_to_anchor=(.56, 1), ncol=3, frameon=False,
               handletextpad=.35, columnspacing=1.4, fontsize=9)
    labels = [f"{key.replace('_', ' ').capitalize()} ({len(records)})" for key, records in groups]
    axes[0].set_yticks(range(len(groups)), labels)
    axes[0].set_ylim(len(groups)-.45, -.55)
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
