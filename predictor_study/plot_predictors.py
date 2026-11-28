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
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.88),gridspec_kw={"width_ratios":[1.08,1]})
    fig.subplots_adjust(left=.092,right=.979,bottom=.20,top=.76,wspace=.66)
    a,bx=ax
    a.set_title("a   T3A source trajectories",loc="left",fontsize=9.5,fontweight="bold",pad=7)
    a.grid(axis="y",color="#dce0e2",linewidth=.65)
    a.set_axisbelow(True)
    x=np.arange(6)
    a.set_xticks(x,["Warm","1","4","16","32","End"]);a.set_xlim(-.18,5.25)
    a.set_ylim(-2,102);a.set_yticks([0,25,50,75,100]);a.set_ylabel("Source monitor ever changed (%)")
    a.set_xlabel("Preceding target frames",labelpad=5)
    bx.set_title("b   Target accuracy",loc="left",fontsize=9.5,fontweight="bold",pad=7)
    bx.axvline(0,color="#686f73",lw=.8,ls=(0,(2,1.5)))
    bx.grid(axis="x",color="#e1e5e6",linewidth=.6);bx.set_axisbelow(True)
    bx.set_yticks([3,2,1,0],["Warm only","Prior T3A","Same-frame T3A","Prior vote"])
    bx.tick_params(axis="y",length=0,pad=3)
    bx.set_ylim(-.48,3.48);bx.set_xlabel("Accuracy gain over frozen (pp)",labelpad=5)
    for name,sgn in [("r18",1),("r50",-1)]:
        sr=np.array(list(result[name]["source_trajectory"].values()))
        c=COLORS[name];marker=MARKERS[name]
        a.plot(x,sr[:,0],color=c,ls="-" if name=="r18" else "--",lw=1.35,zorder=2)
        a.errorbar(x,sr[:,0],yerr=np.vstack([sr[:,0]-sr[:,1],sr[:,2]-sr[:,0]]).clip(min=0),fmt=marker,
                   color=c,ms=3.5,capsize=2,capthick=.7,elinewidth=.85,zorder=3)
        ps=np.array(list(result[name]["accuracy_gain"].values()))
        y=np.arange(3,-1,-1)+sgn*.12
        bx.errorbar(ps[:,0],y,xerr=[ps[:,0]-ps[:,1],ps[:,2]-ps[:,0]],fmt=marker,ms=4,color=c,
                    elinewidth=1,capsize=2,capthick=.8)
    bx.set_xlim(-1.8,7.5);bx.set_xticks([-1,0,2,4,6])
    handles=[Line2D([0],[0],color=COLORS[k],marker=MARKERS[k],ms=4,
             ls="-" if k=="r18" else "--",label=label) for k,label in [("r18","ResNet-18 (V1)"),("r50","ResNet-50 (V2)")]]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.51,.984),frameon=False,ncol=2,
               handlelength=2.4,columnspacing=2.4,fontsize=9)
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
