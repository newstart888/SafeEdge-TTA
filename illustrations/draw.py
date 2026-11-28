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
    for ext in ("pdf", "eps", "png"):
        meta = {"CreationDate":None, "ModDate":None} if ext == "pdf" else {}
        fig.savefig(out / (name+"."+ext), dpi=220, metadata=meta)
    plt.close(fig)


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10, fontweight="bold", va="baseline", color=NAVY)
    fig.text(x+.031, y, title, fontsize=9, fontweight="bold", va="baseline", color=NAVY)


def stream(out):
    d = np.load(RAW / "trajectory.npz")
    updates, ids, changed = d["updates"], d["frame_ids"], d["changed"]
    n = int(d["monitor_size"])
    fig = plt.figure(figsize=(6.65,2.74))
    left = fig.add_axes([.096,.24,.355,.55])
    right = fig.add_axes([.605,.24,.350,.55])
    heading(fig,.034,.925,"a","Changes on a single source recording")
    heading(fig,.517,.925,"b","Changes across the source monitor")
    fig.text(.065,.838,f"First object, {len(ids)} monitor frames", color=GRAY)
    fig.text(.548,.838,f"All 50 objects, {n:,} monitor frames", color=GRAY)
    # Each run of true values is drawn as a single, fully vector rectangle.
    rects=[]
    for y, row in zip(ids,changed.T):
        edges = np.diff(np.r_[False,row,False].astype(int))
        for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            rects.append([(start-.5,y-.5),(end-.5,y-.5),(end-.5,y+.5),(start-.5,y+.5)])
    left.add_collection(PolyCollection(rects,facecolors=TEAL,edgecolors="none",antialiaseds=False))
    left.set(xlim=(-.5,updates[-1]+.5),ylim=(ids[0]-.5,ids[-1]+.5),yticks=[0,100,200,299],ylabel="Monitor frame index")
    for ax in (left,right):
        ax.set_xlabel("Published update")
        ax.set_xticks([0,64,128,192,234])
    right.plot(updates,100*d["ever"]/n,color=TEAL,lw=1.6)
    right.plot(updates,100*d["current"]/n,color=RUST,lw=.68)
    right.set(xlim=(0,234),ylim=(0,19),yticks=[0,5,10,15],ylabel="Changed monitor frames (%)")
    right.annotate(f"Ever   {100*d['ever'][-1]/n:.2f}%",(234,100*d['ever'][-1]/n),
                   xytext=(-2,5),textcoords="offset points",ha="right",color=TEAL,fontsize=8,weight="bold")
    right.annotate(f"Current   {100*d['current'][-1]/n:.2f}%",(234,100*d['current'][-1]/n),
                   xytext=(-3,13),textcoords="offset points",ha="right",color=RUST,fontsize=8,weight="bold",
                   bbox=dict(facecolor="white",edgecolor="none",pad=.1))
    fig.patches.append(Rectangle((.095,.046),.014,.028,transform=fig.transFigure,color=TEAL,linewidth=0))
    fig.text(.117,.043,"Disagrees with the frozen winner",fontsize=8)
    fig.text(.603,.043,"A frame contributes once to the union.",fontsize=8)
    export(fig,out,"stream_motivation")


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
