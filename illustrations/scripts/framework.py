"""CORe50 method plate drawn at the journal's 165 mm print width."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from draw import export

FRAMES = HERE / "frames"
REVISION = HERE.parent
INK = "#202320"
GRAY = "#5b5e5c"
HAIR = "#b9bdbb"
SIGNAL = "#087c76"
WIDTH = 165 / 25.4 * 72
HEIGHT = 349


def records(name):
    with (FRAMES / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def framework(out):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    def axes(x, top, w, h):
        return fig.add_axes([x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT])

    def text(x, top, label, size=8.5, color=INK, bold=False, **opts):
        return fig.text(x / WIDTH, 1 - top / HEIGHT, label, fontsize=size, va="top",
                        color=color, weight="bold" if bold else "normal", **opts)

    def title(x, top, letter, label):
        text(x, top - 0.5, letter, 12.3, bold=True)
        text(x + 15, top, label, 10.6, bold=True)

    def photo(x, top, width, name):
        a = axes(x, top, width, width)
        with Image.open(FRAMES / name) as source:
            a.imshow(np.asarray(source), interpolation="none")
        a.set(xticks=[], yticks=[])
        for spine in a.spines.values():
            spine.set_color(GRAY)
            spine.set_linewidth(.55)

    def plot_style(ax):
        for spine in ax.spines.values():
            spine.set_color(GRAY)
            spine.set_linewidth(.65)
        ax.tick_params(direction="out", length=2.5, width=.65, pad=2,
                       labelsize=8.1, color=GRAY, labelcolor=INK)
        ax.set_facecolor("none")

    def rule(y):
        fig.add_artist(plt.Line2D([0, 1], [1-y/HEIGHT]*2, transform=fig.transFigure,
                                  linewidth=.55, color=HAIR))

    # The recorded 20-frame window is precisely the fifth sampled box minimum.
    clip = records("cup_trace.csv")
    frame_ids = np.array([int(row["frame_id"]) for row in clip])
    radii = np.array([float(row["first_tie_radius"]) for row in clip])
    minimum = np.argmin(radii)
    selected = [frame_ids[0], frame_ids[minimum], frame_ids[-1]]
    title(3, 3, "a", "Source segment")
    text(18, 19, "Session 9, object 44  ·  one second", color=GRAY)
    for x, fid in zip([4, 90, 177], selected):
        photo(x, 34, 46, f"C_09_44_{fid}.png")
        is_minimum = fid == frame_ids[minimum]
        text(x+23, 81, f"F{fid}", 8.0, SIGNAL if is_minimum else GRAY,
             is_minimum, ha="center")
    text(2, 92, "First-tie radius", 8.5)
    text(220, 92, "○  Segment minimum", 8.4, SIGNAL, ha="right")
    trace = axes(28, 107, 174, 48)
    plot_style(trace)
    trace.plot(frame_ids, radii, color=INK, lw=1.0, marker="o", ms=2.1, clip_on=True)
    trace.scatter(frame_ids[minimum], radii[minimum], s=32, lw=1.4,
                  facecolor="white", edgecolor=SIGNAL, zorder=4, clip_on=True)
    trace.set(xlim=(102.6, 122.4), ylim=(-.18, 2.2), xticks=selected, yticks=[0, 1, 2])
    for tick, fid in zip(trace.get_xticklabels(), selected):
        if fid == frame_ids[minimum]:
            tick.set_color(SIGNAL)
            tick.set_weight("bold")
    text(27, 174, "Frame in the source recording", color=GRAY)
    title(243, 3, "b", "Order statistics")
    text(258, 19, "200 segment draws  ·  first 12 ranks", color=GRAY)
    cdf = records("calibration_ecdf.csv")
    cutoffs = {}
    for score, top, mag, label, symbol, lim, ticks in [
        ("box", 48, 1000, "First-tie radius  (×10⁻³)", "ρ", 7.0, [0, 3, 6]),
        ("vote", 111, 10000, "Top-two gap  (×10⁻⁴)", "τ", 4.3, [0, 2, 4]),
    ]:
        rows = [r for r in cdf if r["unit"] == "segment" and r["score"] == score]
        counts = np.array([int(r["draw_count_le"]) for r in rows])
        values = np.array([float(r["value"]) for r in rows])
        ranks = np.arange(1, 13)
        lowest = values[np.searchsorted(counts, ranks)]
        rank = int(rows[0]["mark_rank"])
        cutoffs[score] = float(rows[0]["deployed_cutoff"])
        assert cutoffs[score] < lowest[rank-1]
        if score == "box":
            np.testing.assert_allclose(lowest[rank-1], radii[minimum], rtol=1e-10)
        text(258, top-16, label, 8.4)
        a = axes(266, top, 183, 41)
        plot_style(a)
        a.set(xlim=(.5, 12.5), ylim=(0, lim), yticks=ticks, xticks=[1, 5, 12])
        a.axvline(rank, color=SIGNAL, ls=(0, (2, 2)), lw=.7)
        a.plot(ranks, lowest*mag, color="#949896", lw=.75)
        a.scatter(ranks, lowest*mag, s=12, color=INK, lw=0, zorder=2)
        y = lowest[rank-1]*mag
        a.scatter(rank, y, s=30, facecolor="white", edgecolor=SIGNAL, lw=1.4, zorder=3)
        a.annotate(f"{symbol} ≈ {cutoffs[score]:.6f}", (rank, y),
                   xytext=(8, -4), textcoords="offset points", color=SIGNAL, fontsize=8.2,
                   ha="left", va="top")
        if score == "box":
            a.tick_params(axis="x", labelbottom=False)
        else:
            a.get_xticklabels()[1].set_color(SIGNAL)
            a.get_xticklabels()[1].set_weight("bold")
    text(266, 174, "Rank of sampled segment minimum", color=GRAY)

    rule(193)
    title(3, 203, "c", "Bounded appearance state")
    text(18, 219, "Session 3  ·  one update per 64 frames", color=GRAY)
    with np.load(REVISION / "evidence/raw/box_traces.npz") as raw:
        states = raw["s3_segment_states"][:9, :2].copy()
    # Signed bounds of the first two coordinates after inward rounding (1/4096 steps).
    # See the source-model shifts and radius calculation in the illustration guide.
    xmin, xmax, ymin, ymax = -2, 0, -1, 1
    assert np.all((states[:,0]>=xmin) & (states[:,0]<=xmax))
    assert np.all((states[:,1]>=ymin) & (states[:,1]<=ymax))
    a = axes(26, 250, 98, 64)
    plot_style(a)
    a.set(xlim=(-2.35, .35), ylim=(-1.29, 1.29), xticks=[-2, -1, 0], yticks=[-1, 0, 1])
    a.set_aspect("auto")
    a.add_patch(Rectangle((xmin,ymin), xmax-xmin, ymax-ymin,
                          fc="#e2efec", ec=SIGNAL, lw=.75))
    for previous, current in zip(states, states[1:]):
        if not np.array_equal(previous, current):
            a.add_patch(FancyArrowPatch(previous,current,arrowstyle="-|>",
                         lw=1, color=INK, mutation_scale=7, shrinkA=2.8, shrinkB=2.8))
    distinct = np.unique(states,axis=0)
    a.scatter(*distinct.T,s=16, color=INK,zorder=4)
    a.scatter(*states[0],s=28,fc="white",ec=INK,lw=1.0,zorder=5)
    text(5, 236, "Coordinate 2", 8.2)
    text(37, 333, "Coordinate 1", 8.2)
    text(141, 245, "First eight updates", size=8.5, bold=True)
    text(141, 263, "○  Initial and final state", size=8.3)
    text(141, 280, "●  Intermediate states", size=8.3)
    text(141, 301, "Allowed integer box", size=8.2, color=SIGNAL)
    text(141, 314, "ρ ≈ 0.002630", size=8.2, color=SIGNAL)

    title(243, 203, "d", "Temporal vote")
    text(258, 219, "Session 3, object 1", color=GRAY)
    row = next(r for r in records("target_decisions.csv") if int(r["frame_id"]) == 267)
    with np.load(REVISION / "experiments/results/core_raw.npz") as raw:
        start, end = raw["rowptr"][:2]
        assert str(raw["recording"][0]) == "s03_o01"
        fid = int(row["frame_id"])
        idx, = np.flatnonzero(raw["frame"][start:end] == fid) + start
        past = raw["frozen_native"][idx-16:idx] + 1
    native, emitted = int(row["frozen_class"]), int(row["segment_routed_class"])
    assert sum(past==emitted) == int(row["preceding_class_1_count"])
    assert float(row["native_gap"]) <= cutoffs["vote"]
    photo(246, 237, 58, f"C_03_01_{fid}.png")
    text(312, 240, f"Frame {fid}", 9.0, bold=True)
    text(312, 257, f"Gap {float(row['native_gap']):.6f} < τ", 8.5)
    text(312, 275, f"Frozen {native}  →  emit {emitted}", 9.0, SIGNAL, True)
    text(246, 301, "Preceding frozen winners", 8.5)
    dot = axes(248, 315, 208, 10)
    dot.set(xlim=(.5,16.5), ylim=(-1,1))
    dot.set(xticks=[], yticks=[])
    for spine in dot.spines.values():
        spine.set_color(GRAY)
        spine.set_linewidth(.55)
    for i, prev in enumerate(past, 1):
        dot.scatter(i,0,s=22,facecolor=SIGNAL if prev==emitted else "white",
                    edgecolor=SIGNAL if prev==emitted else GRAY,lw=.9)
    n_agree = int(row["preceding_class_1_count"])
    text(246, 333, f"●  Object {emitted} ({n_agree})", size=8.2, color=SIGNAL)
    text(341, 333, f"○  Other classes ({len(past)-n_agree})", size=8.2, color=GRAY)
    export(fig, out, "framework")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "generated")
    dest = p.parse_args().out
    dest.mkdir(parents=True, exist_ok=True)
    framework(dest)
