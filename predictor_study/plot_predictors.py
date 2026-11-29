"""Plot source-change accumulation and paired target effects of prototype updates."""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
COLORS={"r18":"#14566b","r50":"#92512e"}
MARKERS={"r18":"o","r50":"s"}


def read(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def summarize(raw):
    path=read(raw/"trajectory.csv")
    cap=read(raw/"first_support.csv")
    records={}
    for b in COLORS:
        frames=read(raw/f"{b}_predictions.csv")
        objects=sorted({r["object"] for r in frames})
        oi={obj:i for i,obj in enumerate(objects)}
        rng=np.random.default_rng(4517)
        draws=rng.integers(len(objects),size=(10000,len(objects)))
        step={}
        for k in ("0","1","4","16","32","end"):
            selected=[r for r in path if r["bank"]=="source" and r["backbone"]==b and r["stage"]==k]
            assert len(selected)==150
            y=np.array([100*int(r["ever"])/int(r["monitor_n"]) for r in selected])
            mid=np.bincount([oi[r["object"]] for r in selected],weights=y)/3
            lo,hi=np.quantile(mid[draws].mean(1),[.025,.975])
            step[k]=[float(y.mean()),float(lo),float(hi)]
        methods={}
        for method in ("t3a_warm","t3a_full","t3a_same_frame","vote_full"):
            d=np.array([int(r[method]==r["truth"])-int(r["frozen"]==r["truth"]) for r in frames])
            groups=[oi[r["object"]] for r in frames]
            a=np.bincount(groups,weights=d)
            n=np.bincount(groups)
            val=100*a[draws].sum(1)/n[draws].sum(1)
            lo,hi=np.quantile(val,[.025,.975])
            methods[method]=[100*d.mean(),float(lo),float(hi)]
        sub=[r for r in cap if r["backbone"]==b and r["bank"]=="source"]
        capture={k:float(np.mean([100*int(r[k])/int(r["monitor_n"]) for r in sub]))
                 for k in ("warm_in_class","after_one_in_class","newly_changed","newly_to_pseudoclass")}
        records[b]=dict(source_trajectory=step,accuracy_gain=methods,first_support=capture)
    return records


def draw(raw,out,preview):
    os.environ.setdefault("SOURCE_DATE_EPOCH","0")
    result=summarize(raw)
    out.mkdir(parents=True,exist_ok=True)
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    mpl.rcParams.update({
        "font.size": 8.5, "axes.linewidth": 0.65,
        "axes.edgecolor": '#535d63', "xtick.color": '#30393e',
        "ytick.color": '#30393e',
    })
    fig, (traj, effects) = plt.subplots(1, 2, figsize=(6.6, 2.85),
                                        gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.092, right=.985, bottom=.20, top=.765, wspace=.67)
    traj.set_title("(a) Source prediction changes", loc="left", fontsize=9.4, pad=5)
    effects.set_title("(b) Target accuracy gains", loc="left", fontsize=9.4, pad=5)
    for ax in (traj, effects):
        ax.set_axisbelow(True)
        ax.tick_params(colors="black", width=.65, length=3, labelsize=8.4)
    traj.grid(axis="y", color="#dedede", linewidth=.45)
    # 'end' occurs at a different frame count in each recording. Only fixed counts
    # share this quantitative axis. The manuscript reports the final-state means.
    checkpoints = np.array([0, 1, 4, 16, 32])
    traj.set_xticks([0, 8, 16, 24, 32])
    traj.set_xlim(-.9, 33.2)
    traj.set_yticks([0, 25, 50, 75, 100])
    traj.set_ylim(0, 100)
    traj.set_ylabel("Monitor inputs ever changed (%)", color="black")
    traj.set_xlabel("Preceding target frames", color="black", labelpad=4)
    effects.axvline(0, color="#646464", lw=.7, ls=(0, (3, 2)))
    effects.set_yticks([3, 2, 1, 0], ["Warm templates", "Prior T3A", "Same-frame T3A", "Prior vote"])
    effects.tick_params(axis="y", length=0, pad=4)
    effects.set_ylim(-.42, 3.42)
    effects.set_xlim(-2.1, 7.6)
    effects.set_xticks([-2, 0, 2, 4, 6])
    effects.set_xlabel("Accuracy gain over frozen (pp)", color="black", labelpad=4)
    handles = []
    for key, name, offset, style in [
            ("r18", "ResNet-18 (V1)", .14, "-"), ("r50", "ResNet-50 (V2)", -.14, "--")]:
        color = COLORS[key]
        marker = MARKERS[key]
        fill = color if key == "r18" else "white"
        values = np.array([result[key]["source_trajectory"][str(i)] for i in checkpoints])
        traj.plot(checkpoints, values[:, 0], linestyle=style, color=color, lw=1, zorder=2)
        # Draw the two percentile endpoints directly, including a zero-width interval at frame 0.
        traj.vlines(checkpoints, values[:, 1], values[:, 2], color=color, lw=.85, zorder=3)
        for bound in (1, 2):
            traj.plot(checkpoints, values[:, bound], "_", color=color, ms=4, mew=.8, zorder=3)
        traj.plot(checkpoints, values[:, 0], linestyle="none", marker=marker, color=color,
                  markerfacecolor=fill, ms=3.5, mew=.8, zorder=4)
        estimates = np.array(list(result[key]["accuracy_gain"].values()))
        y = np.arange(3, -1, -1) + offset
        effects.hlines(y, estimates[:, 1], estimates[:, 2], color=color, lw=1)
        for bound in (1, 2):
            effects.plot(estimates[:, bound], y, "|", color=color, ms=5, mew=.8)
        effects.plot(estimates[:, 0], y, linestyle="none", marker=marker,
                     markerfacecolor=fill, color=color, ms=4, mew=.85)
        handles.append(Line2D([0], [0], color=color, marker=marker, markerfacecolor=fill,
                              mew=.85, ms=4, ls=style, lw=1, label=name))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, 1), frameon=False,
               ncol=2, handlelength=2, columnspacing=2, fontsize=9)
    for ext in ["pdf","eps"]:
        fig.savefig(out/f"predictor_comparison.{ext}",facecolor="white")
    if preview:fig.savefig(preview,dpi=150)
    plt.close(fig)
    (out/"predictor_figure_audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",type=Path,default=HERE/"records");p.add_argument("--out",type=Path,default=HERE/"generated")
    p.add_argument("--preview",type=Path)
    a=p.parse_args();draw(a.records,a.out,a.preview)
