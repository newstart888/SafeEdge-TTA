"""Plot the measured RK3588 update and full-batch latency from the archived timer arrays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "evidence" / "raw"
PHOTO_SHA256 = "9973e0f2db1527ae621a80409eb696d922a3d6e26e7607efe850b20c70e54100"


def timing_rows(raw):
    verified = json.loads((raw / "hardware_verified.json").read_text())
    rows = []

    def append(policy, timer, values, scale, unit):
        values = np.asarray(values) / scale
        median, p95 = np.percentile(values, [50, 95])
        np.testing.assert_allclose(
            [median, p95], verified[policy][f"{timer}_{unit}_p50_p95"], rtol=0, atol=1e-8
        )
        rows.append(dict(policy=policy, timer=timer, unit=unit, n=len(values),
                         median=float(median), p95=float(p95)))

    with np.load(raw / "hardware_local.npz") as local:
        for policy in ("anchor", "box"):
            for timer, scale, unit in (("guard", 1e3, "us"), ("batch", 1e6, "ms")):
                reps = [local[f"{policy}_{run}_{timer}_ns"] for run in (0, 1)]
                assert all(rep.shape == (156,) for rep in reps)
                append(policy, timer, np.concatenate(reps), scale, unit)
    with np.load(raw / "hardware_hybrid.npz") as hybrid:
        assert hybrid["batch_ns"].shape == (156,)
        append("hybrid", "batch", hybrid["batch_ns"], 1e6, "ms")
    with (raw / "hardware_readbacks.csv").open(newline="") as stream:
        cycles = [int(row["ticks"]) for row in csv.DictReader(stream)]
    assert len(cycles) == 156 and set(cycles) == {73}
    return rows


def latency_panel(ax, rows, title, xlabel, limits, ticks, median_format):
    labels = {"anchor": "Anchor gate", "box": "Local box", "hybrid": "Hybrid box"}
    ink = "#25353e"
    for y, row in enumerate(rows):
        median, p95 = row["median"], row["p95"]
        assert limits[0] <= median <= p95 <= limits[1]
        ax.hlines(y, median, p95, color=ink, linewidth=.85)
        ax.plot(median, y, marker="o", markersize=4.3, color=ink)
        ax.plot(p95, y, marker="|", markersize=7, markeredgewidth=1, color=ink)
        near_left = median - limits[0] < .20 * (limits[1] - limits[0])
        ax.annotate(format(median, median_format), (p95 if near_left else median, y),
                    xytext=(4 if near_left else -4, 0), textcoords="offset points",
                    ha="left" if near_left else "right", va="center", fontsize=8.3)
    ax.set(yticks=np.arange(len(rows)), yticklabels=[labels[r["policy"]] for r in rows],
           ylim=(len(rows)-.5, -.5), xticks=ticks, xlim=limits, xlabel=xlabel)
    ax.xaxis.labelpad = 1
    ax.tick_params(axis="x", direction="out", length=2.5, pad=2)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=.38, color="#e1e4e5")
    ax.set_title(title, loc="left", fontsize=9.6, pad=4)


def draw(out, rows):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    mpl.rcParams.update({"font.size": 8.5, "axes.linewidth": .65})
    photo = HERE / "hardware_pair.jpg"
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == PHOTO_SHA256
    fig = plt.figure(figsize=(170 / 25.4, 2.08))
    # At the final 170 mm width each native photo pixel occupies at most 1/600 inch.
    board_width = .138
    board_height = board_width * fig.get_figwidth() * 780 / 575 / fig.get_figheight()
    board = fig.add_axes([.015, .26, board_width, board_height])
    with Image.open(photo) as im:
        assert im.size == (575, 780)
        board.imshow(im, interpolation="none")
    board.set(xticks=[], yticks=[])
    board.set_title("(a)  Test hardware", loc="left", fontsize=9.6, pad=4)
    labelbox = dict(facecolor="white", edgecolor="none", pad=1.5)
    board.text(.036, .52, "RK3588", transform=board.transAxes, fontsize=8.4,
               va="bottom", ha="left", bbox=labelbox)
    board.text(.036, .026, "VU9P", transform=board.transAxes, fontsize=8.4,
               va="bottom", ha="left", bbox=labelbox)

    guard = fig.add_axes([.299, .26, .273, board_height])
    latency_panel(guard, [r for r in rows if r["timer"] == "guard"],
                  "(b)  State selection", "Local update time (µs)",
                  (0, 350), [0, 100, 200, 300, 350], ".0f")
    batch = fig.add_axes([.715, .26, .271, board_height])
    latency_panel(batch, [r for r in rows if r["timer"] == "batch"],
                  "(c)  End-to-end batch", "Time per 64 images (ms)",
                  (245, 270), [245, 250, 255, 260, 265, 270], ".2f")

    # Both endpoints are percentiles of the observed batch times.
    keys = [Line2D([], [], color="#25353e", linestyle="none", marker="o", markersize=4.3),
            Line2D([], [], color="#25353e", linestyle="none", marker="|", markersize=7)]
    fig.legend(keys, ["Median", "95th percentile"], loc="center",
                 bbox_to_anchor=(.628, .046), ncol=2, frameon=False, borderaxespad=0,
                 handlelength=.85, handletextpad=.27, columnspacing=.7, fontsize=8.2)
    pdf=out/"device_replay.pdf"
    fig.savefig(pdf, dpi=450, metadata={"Creator":"Matplotlib"})
    plt.close(fig)
    # Convert the embedded-font PDF so EPS interpreters preserve every glyph.
    subprocess.run(["pdftops", "-eps", "-level3", pdf, out/"device_replay.eps"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"generated")
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows=timing_rows(args.raw)
    with (args.out/"device_replay.csv").open("w", newline="", encoding="utf-8") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    draw(args.out, rows)


if __name__ == "__main__":
    main()
