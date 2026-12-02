"""Draw source calibration and online decisions from recorded CORe50 examples."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from draw import export

FRAMES = HERE / "frames"
REVISION = HERE.parent
INK = "#232323"
GRAY = "#525252"
ACCENT = "#186570"
WIDTH = 165 / 25.4 * 72
HEIGHT = 342


def records(name):
    with (FRAMES / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def framework(out):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))

    def axes(x, top, w, h):
        ax = fig.add_axes([x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT])
        for spine in ax.spines.values():
            spine.set_color(GRAY)
            spine.set_linewidth(.6)
        ax.tick_params(direction="out", length=2.5, width=.6, pad=2,
                       labelsize=8.1, color=GRAY, labelcolor=INK)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
        return ax

    def text(x, top, label, size=8.4, color=INK, **opts):
        return fig.text(x / WIDTH, 1 - top / HEIGHT, label, fontsize=size, va="top",
                        color=color, **opts)

    def title(x, top, label):
        text(x, top, label, size=9.5)

    photographs = {row["png"]: row for row in records("full_size_manifest.csv")}

    def photo(centre, top, name):
        width = 38
        a = axes(centre-width/2, top, width, width)
        row = photographs[name]
        x, y, w, h = (int(row[key]) for key in ("crop_left", "crop_top", "crop_width", "crop_height"))
        with Image.open(FRAMES / "full_size" / name) as source, Image.open(FRAMES / name) as crop:
            assert source.size == (350, 350) and crop.size == (w, h)
            assert source.crop((x, y, x+w, y+h)).tobytes() == crop.tobytes()
            a.imshow(np.asarray(source), interpolation="none")
        for color, thickness in [(INK, .85), ("white", .45)]:
            a.add_patch(Rectangle((x-.5, y-.5), w, h, fill=False, ec=color, lw=thickness))
        a.set(xticks=[], yticks=[])

    clip = records("cup_trace.csv")
    frame_ids = np.array([int(row["frame_id"]) for row in clip])
    radii = np.array([float(row["first_tie_radius"]) for row in clip])
    np.testing.assert_array_equal(np.diff(frame_ids), 1)
    assert len(frame_ids) == 20 and np.all(radii > 0)
    minimum = np.argmin(radii)
    selected = frame_ids[[0, minimum, -1]]
    title(3, 2, "(a)  One source segment")
    trace = axes(40, 77, 162, 62)
    trace.set_yscale("log")
    trace.yaxis.set_minor_locator(NullLocator())
    trace.set(xlim=(frame_ids[0]-.5, frame_ids[-1]+.5), ylim=(.001, 4), xticks=selected,
              yticks=[.001, .01, .1, 1], yticklabels=["0.001", "0.01", "0.1", "1"],
              ylabel="First-tie radius (log scale)", xlabel="Frame ID (session 9, object 44)")
    trace.plot(frame_ids, radii, color=INK, lw=.75, marker="o", ms=2.35)
    trace.scatter(frame_ids[minimum], radii[minimum], s=32, lw=1.1,
                  facecolor="white", edgecolor=ACCENT, zorder=3)
    trace.annotate(f"{radii[minimum]:.5f}", (frame_ids[minimum], radii[minimum]),
                   xytext=(6, 2), textcoords="offset points", color=ACCENT,
                   fontsize=8.1, va="center")
    # The photo centres share the horizontal positions of their frame observations.
    span = trace.get_xlim()
    for fid in selected:
        x = 40 + 162 * (fid - span[0]) / (span[1] - span[0])
        photo(x, 24, f"C_09_44_{fid}.png")

    title(244, 2, "(b)  Segment calibration")
    cdf = records("calibration_ecdf.csv")
    cutoffs = {}
    for score, top, mag, label, symbol, limit, ticks in [
        ("box", 34, 1000, "First-tie radius (×10⁻³)", "ρ", 7, [0, 3, 6]),
        ("vote", 102, 10000, "Top-two gap (×10⁻⁴)", "τ", 4.3, [0, 2, 4]),
    ]:
        rows = [r for r in cdf if r["unit"] == "segment" and r["score"] == score]
        counts = np.array([int(r["draw_count_le"]) for r in rows])
        values = np.array([float(r["value"]) for r in rows])
        ranks = np.arange(1, 13)
        assert counts[-1] == int(rows[0]["draws"]) == 200
        lowest = values[np.searchsorted(counts, ranks)]
        rank = int(rows[0]["mark_rank"])
        cutoffs[score] = float(rows[0]["deployed_cutoff"])
        assert rank == 5 and cutoffs[score] < lowest[rank-1]
        if score == "box":
            np.testing.assert_allclose(lowest[rank-1], radii[minimum], rtol=1e-10)
        a = axes(269, top, 183, 39)
        text(268, top-13, label)
        a.set(xlim=(.5, 12.5), ylim=(0, limit), yticks=ticks, xticks=[1, 5, 12])
        a.axvline(rank, color=GRAY, ls=(0, (2, 2)), lw=.7)
        a.scatter(ranks, lowest*mag, s=10, color=INK, lw=0, zorder=2)
        a.scatter(rank, lowest[rank-1]*mag, s=30, facecolor="white",
                  edgecolor=ACCENT, lw=1.1, zorder=3)
        a.annotate(f"{symbol} ≈ {cutoffs[score]:.6f}", (rank, lowest[rank-1]*mag),
                   xytext=(8, -4), textcoords="offset points", color=ACCENT,
                   fontsize=8.1, va="top")
        if score == "box":
            a.tick_params(axis="x", labelbottom=False)
        else:
            a.set_xlabel("Rank among sampled segments")

    title(3, 181, "(c)  Appearance updates")
    with np.load(REVISION / "evidence/raw/box_traces.npz") as raw:
        full_states = raw["s3_segment_states"][:9].copy()
    with np.load(REVISION / "geometry_audit/inputs.npz") as raw:
        shifts = raw["displacements"]
        scale = 4096 * cutoffs["box"]
        lower = np.ceil(scale*np.minimum(shifts.min(0), 0)).astype(int)
        upper = np.floor(scale*np.maximum(shifts.max(0), 0)).astype(int)
    assert np.all((lower<=full_states) & (full_states<=upper))
    states = full_states[:, :2]
    xmin, ymin = lower[:2]
    xmax, ymax = upper[:2]
    a = axes(52, 203, 137, 102)
    a.set(xlim=(xmin-.55, xmax+.55), ylim=(ymin-.45, ymax+.45),
          xticks=np.arange(xmin, xmax+1), yticks=np.arange(ymin, ymax+1),
          xlabel="Appearance coordinate 1", ylabel="Appearance coordinate 2")
    a.set_aspect("equal", adjustable="box")
    a.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                          fc="#e5eeef", ec=ACCENT, lw=.85))
    for start, end in zip(states, states[1:]):
        if not np.array_equal(start, end):
            a.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", lw=.9,
                                        color=INK, mutation_scale=8, shrinkA=2.2, shrinkB=2.2))
    for point in np.unique(states, axis=0):
        visits = np.flatnonzero(np.all(states == point, axis=1))
        # The projected state labels also agree in the other six coordinates on these visits.
        assert np.unique(full_states[visits], axis=0).shape[0] == 1
        label = (f"{visits[0]}–{visits[-1]}" if len(visits)>1 and np.all(np.diff(visits)==1)
                 else ", ".join(str(k) for k in visits))
        at_origin = bool(0 in visits)
        a.plot(*point, "o", ms=4.7, mfc="white" if at_origin else INK, mec=INK, mew=.9)
        offset = (3, 0) if at_origin else (5, -3 if point[1] == ymin else 3.5)
        a.annotate(label, point, xytext=offset, textcoords="offset points",
                   va="center" if at_origin else ("top" if point[1] == ymin else "bottom"), ha="left", fontsize=8.1)
    text(121, 194, "Labels give the update indices", ha="center", color=GRAY)

    title(244, 181, "(d)  Temporal vote")
    row = next(r for r in records("target_decisions.csv") if int(r["frame_id"]) == 267)
    with np.load(REVISION / "experiments/results/core_raw.npz") as raw:
        start, end = raw["rowptr"][:2]
        assert str(raw["recording"][0]) == "s03_o01"
        fid = int(row["frame_id"])
        idx, = np.flatnonzero(raw["frame"][start:end] == fid) + start
        assert idx-16 >= start
        past_ids = raw["frame"][idx-16:idx].copy()
        past = raw["frozen_native"][idx-16:idx] + 1
    np.testing.assert_array_equal(past_ids, np.arange(fid-16, fid))
    native, emitted = int(row["frozen_class"]), int(row["segment_routed_class"])
    assert sum(past==emitted) == int(row["preceding_class_1_count"])
    gap = float(row["native_gap"])
    assert gap <= cutoffs["vote"]
    photo(283.5, 200, f"C_03_01_{fid}.png")
    text(317, 200, f"Frame {fid}: gap {gap:.6f}")
    text(317, 215, f"Frozen class {native}")
    text(317, 230, f"Voted class {emitted} ({sum(past==emitted)}/16)")
    history = axes(272, 259, 180, 46)
    classes, y = np.unique(past, return_inverse=True)
    for cls in classes:
        selected = past == cls
        history.scatter(past_ids[selected], y[selected], s=13, lw=.75,
                        facecolors=ACCENT if cls==emitted else "white",
                        edgecolors=ACCENT if cls==emitted else INK)
    history.set(xlim=(past_ids[0]-.6, past_ids[-1]+.6), ylim=(-.55, len(classes)-.45),
                xticks=past_ids[[0,5,10,15]], yticks=np.arange(len(classes)),
                yticklabels=[str(c) for c in classes], xlabel="Preceding frame ID", ylabel="Frozen class")
    export(fig, out, "framework")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "generated")
    dest = p.parse_args().out
    dest.mkdir(parents=True, exist_ok=True)
    framework(dest)


