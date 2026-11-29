"""Draw the article illustrations from their audited numerical inputs and protocol."""
import argparse
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
NAVY = "#18374B"
TEAL = "#226F78"
RUST = "#9E532C"
GRAY = "#59666C"
PALE = "#E5F1EF"
HAIR = "#D2DADC"
plt.style.use(HERE.parent / "figure_style.mplstyle")
mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 9.3,
    "axes.labelsize": 8, "axes.linewidth": 0.65,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY,
    "text.color": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "svg.hashsalt": 'paa-stream-figures',
    "savefig.facecolor": 'white',
})


def export(fig, out, name):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    for ext in ("pdf", "eps", "png"):
        meta = {"CreationDate":None, "ModDate":None} if ext == "pdf" else {}
        fig.savefig(out / (name+"."+ext), dpi=220, metadata=meta)
    plt.close(fig)


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10, fontweight="bold", va="baseline", color=NAVY)
    fig.text(x+.031, y, title, fontsize=9, fontweight="bold", va="baseline", color=NAVY)


def stream(out):
    with np.load(RAW / "trajectory.npz") as data:
        updates = data["updates"]
        ids = data["frame_ids"]
        changed = data["changed"]
        total = int(data["monitor_size"])
        current, cumulative = data["current"], data["ever"]

    np.testing.assert_array_equal(updates, np.arange(len(updates)))
    np.testing.assert_array_equal(np.diff(ids), 1)
    assert changed.shape == (len(updates), len(ids))
    assert np.all(current <= cumulative) and np.all(np.diff(cumulative) >= 0)
    assert not np.any(changed[0]) and current[0] == cumulative[0] == 0

    ink = "#242424"
    accent = "#186570"
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.65, 2.46))
    fig.subplots_adjust(left=.085, right=.935, bottom=.205, top=.845, wspace=.34)
    left.set_title("(a)  Frame-level disagreement", loc="left", fontsize=9.2, color=ink)
    right.set_title("(b)  All monitor frames", loc="left", fontsize=9.2, color=ink)
    # Each measured update occupies one column, centred on its integer index.
    rectangles = []
    for frame, disagreements in zip(ids, changed.T):
        edges = np.diff(np.r_[False, disagreements, False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            x0, x1 = updates[start] - .5, updates[stop - 1] + .5
            rectangles.append([(x0, frame-.5), (x1, frame-.5), (x1, frame+.5), (x0, frame+.5)])
    left.add_collection(PolyCollection(rectangles, facecolors=accent, edgecolors="none", antialiaseds=False))
    left.set(ylim=(ids[0]-.5, ids[-1]+.5), yticks=[0, 100, 200, 299], ylabel="Source frame ID")
    for ax in (left, right):
        ax.set_xlim(-.5, updates[-1]+.5)
        ax.set_xticks([0, 50, 100, 150, 200, 234])
        ax.set_xlabel("Update index")
        ax.tick_params(colors=ink)
        for spine in ax.spines.values():
            spine.set_color("#555555")
        for label in (ax.xaxis.label, ax.yaxis.label, ax.title):
            label.set_color(ink)
    right.step(updates, 100*cumulative/total, where="post", color=accent, lw=1.2,
               label="Changed at least once")
    right.step(updates, 100*current/total, where="post", color=ink, lw=.75,
               linestyle=(0, (3, 1.15)), label="Currently changed")
    right.set(ylim=(0, 20), yticks=[0, 5, 10, 15, 20], ylabel="Monitor frames (%)")
    right.legend(loc="upper left", frameon=False, handlelength=1.65, handletextpad=.45,
                 borderaxespad=.35, labelspacing=.25, fontsize=8)
    for counts, color in [(cumulative, accent), (current, ink)]:
        percent = 100*counts[-1]/total
        right.annotate(f"{percent:.2f}%", (updates[-1], percent), xytext=(3, 0),
                       textcoords="offset points", ha="left", va="center", fontsize=8, color=color)
    export(fig, out, "stream_motivation")


def method(out):
    d = json.loads((RAW/"policy_examples.json").read_text())
    fig = plt.figure(figsize=(6.65,4.12))
    heading(fig,.032,.947,"a","Calibrate each policy on source units")
    fig.text(.963,.947,"5% exposure budget   ·   95% confidence",ha="right",fontsize=8,color=GRAY)
    ax=fig.add_axes([.043,.665,.922,.205])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    headers = [(.014,"Source unit"),(.338,"Unit score"),(.55,"Draws → rank"),(.724,"Box radius"),(.88,"Vote gap")]
    for x,title in headers:
        ax.text(x,.88,title,fontsize=7.7,color=GRAY,weight="bold",
                ha="left" if x<.51 else "center")
    ax.plot([0,1],[.75,.75],color=HAIR,lw=.8)
    for y,name,label,score in [(.515,"frame","Single frame","Frame score"),(.17,"segment","20-frame segment","Minimum of 20")]:
        cfg=d["calibration"][name]
        ax.text(.014,y,label,va="center",weight="bold",fontsize=8.1)
        ax.text(.338,y,score,va="center",fontsize=7.6)
        ax.text(.55,y,f"{cfg['draws']:,} → {cfg['rank']}",ha="center",va="center")
        ax.text(.724,y,f"{cfg['box_radius']:.5f}",ha="center",va="center",color=TEAL,weight="bold")
        ax.text(.88,y,f"{cfg['vote_gap']:.6f}",ha="center",va="center",color=RUST,weight="bold")
    fig.add_artist(plt.Line2D([.043,.965],[.64,.64],transform=fig.transFigure,color=HAIR,lw=.8))
    heading(fig,.032,.563,"b","Clip the shared appearance state")
    heading(fig,.516,.563,"c","Route an incoming frame")
    fig.text(.064,.501,"First update after 64 target frames",color=GRAY,fontsize=7.7)
    fig.text(.548,.501,"Full vote from up to 16 preceding frames",color=GRAY,fontsize=7.7)
    box = d["box"]
    i,j = 0,3
    ax=fig.add_axes([.113,.20,.345,.258])
    x0,y0=box["low"][i],box["low"][j]
    x1,y1=box["high"][i],box["high"][j]
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=PALE,edgecolor=TEAL,lw=.95))
    ax.text((x0+x1)/2,7,"Allowed\nbox",color=TEAL,ha="center",va="center",fontsize=7.5)
    raw = (box["proposal"][i],box["proposal"][j])
    clipped = (box["published"][i],box["published"][j])
    ax.annotate("",clipped,xytext=raw,arrowprops={"arrowstyle":"->","lw":1.25,"color":NAVY,"shrinkA":4,"shrinkB":4})
    ax.plot(*raw,marker="o",ls="none",mfc="white",mec=NAVY,ms=4.8)
    ax.plot(*clipped,marker="s",ls="none",color=TEAL,ms=4.4)
    ax.annotate("Proposal",raw,xytext=(0,4),textcoords="offset points",ha="left",fontsize=7.4)
    ax.annotate("Published",clipped,xytext=(4,3),textcoords="offset points",fontsize=7.4,color=TEAL)
    ax.set(xlim=(-137,9),ylim=(-9,49),xticks=[-120,-53,0],yticks=[-4,25,37],
           xlabel="State coordinate 1",ylabel="State coordinate 4")
    # A gate and its observed inputs share the native-logit-gap scale.
    gate=fig.add_axes([.571,.257,.377,.171])
    cfg=d["calibration"]["frame"]; rho=cfg["vote_gap"]
    gate.axvspan(0,rho,facecolor="#F4E8DF",edgecolor="none")
    gate.axvline(rho,color=RUST,lw=1,ls="--")
    gate.text(rho,.96,"Cutoff",ha="right",va="top",fontsize=7.3,color=RUST)
    for t,y in zip(d["targets"],(.34,.66)):
        inside=t["gap"]<=rho
        gate.plot(t["gap"],y,ls="none",marker="s" if inside else "o",ms=4.1,
                  mfc=RUST if inside else "white",mec=RUST if inside else NAVY)
        gate.annotate(f"F{t['frame_id']}",(t["gap"],y),xytext=(4,2),textcoords="offset points",fontsize=7.0)
    gate.set(xlim=(0,.0057),ylim=(0,1),yticks=[],xticks=[0,.002,.004],
             xticklabels=["0",".002",".004"],xlabel="Frozen top-two logit gap")
    fig.text(.065,.035,"Coordinates are in integer steps of 1/4,096.\nTwo of eight state coordinates are shown.",fontsize=7.4,color=GRAY,linespacing=1.35)
    keep, use = d["targets"]
    fig.text(.548,.10,f"F{use['frame_id']}  ·  Vote changes object {use['frozen']} to object {use['routed']}.",fontsize=7.4,color=RUST)
    fig.text(.548,.054,f"F{keep['frame_id']}  ·  Keep object {keep['frozen']} although the vote favours {keep['vote']}.",fontsize=7.4,color=NAVY)
    export(fig,out,"calibration_policies")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"generated")
    out=parser.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH","0")
    stream(out)
    method(out)
    from scripts.framework import framework
    framework(out)
