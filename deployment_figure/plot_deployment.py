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


def latency_panel(ax, rows, title, unit, ticks, upper, fmt):
    colors = {"anchor": "#64757e", "box": "#21738a", "hybrid": "#ece9e4"}
    labels = {"anchor": "Anchor\ngate", "box": "Local\nbox", "hybrid": "FPGA\nbox"}
    for i, row in enumerate(rows):
        median, p95, name = row["median"], row["p95"], row["policy"]
        ax.bar(i, median, width=.65, facecolor=colors[name], linewidth=.65, edgecolor="#4e5c63",
               hatch="///" if name == "hybrid" else None, zorder=2)
        ax.vlines(i, median, p95, color="#26323a", lw=.85, zorder=3)
        ax.hlines(p95, i-.12, i+.12, color="#26323a", lw=.85, zorder=3)
        ax.text(i, median-0.035*upper, format(median, fmt), ha="center", va="top",
                color="#212c32" if name == "hybrid" else "white", size=8.5, fontweight="bold",
                bbox=dict(facecolor=colors[name], pad=.1, edgecolor="none"))
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=10)
    ax.set_xticks(range(len(rows)), [labels[r["policy"]] for r in rows], linespacing=1.05)
    ax.set_xlim(-.56,len(rows)-.44)
    ax.set_ylim(0,upper)
    ax.set_yticks(ticks)
    ax.set_ylabel(unit, labelpad=2.5)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=2.8, pad=2.5)
    ax.grid(axis="y", color="#e2e7e9", lw=.55)
    ax.set_axisbelow(True)


def draw(out, rows):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    mpl.rcParams.update({
        "font.size": 8.8, "axes.linewidth": 0.65,
    })
    photo = HERE/"hardware_pair.jpg"
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == PHOTO_SHA256
    fig = plt.figure(figsize=(6.75, 2.77))
    fig.subplots_adjust(left=.018, right=.988, top=.836, bottom=.17, wspace=.42)
    grid = fig.add_gridspec(1, 3, width_ratios=[1,.88,1.22])
    board = fig.add_subplot(grid[0])
    with Image.open(photo) as im:
        board.imshow(im, interpolation="none")
    board.set(xticks=[], yticks=[])
    board.set_title("a   Device replay", loc="left", fontsize=10, fontweight="bold", pad=10)
    labelbox = dict(facecolor="white", edgecolor="none", pad=2.5)
    board.text(.035,.52,"RK3588\nNPU features\nCPU projection", transform=board.transAxes, fontsize=8.2,
               va="bottom", ha="left", linespacing=1.08, bbox=labelbox)
    board.text(.035,.028,"VU9P\nClip + select state", transform=board.transAxes, fontsize=8.2,
               va="bottom", ha="left", linespacing=1.08, bbox=labelbox)
    guard = [r for r in rows if r["timer"]=="guard"]
    batch = [r for r in rows if r["timer"]=="batch"]
    latency_panel(fig.add_subplot(grid[1]), guard, "b   CPU update", "Time (µs)",
                  [0,100,200,300], 357, ".0f")
    latency_panel(fig.add_subplot(grid[2]), batch, "c   Full 64-image batch", "Time (ms)",
                  [0,100,200], 289, ".2f")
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
