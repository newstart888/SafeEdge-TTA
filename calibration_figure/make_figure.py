"""Draw empirical survival curves of complete-population exposure after source calibration."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
UNITS = {"frame": (14994, 4000, 1928801), "segment": (746, 200, 1928802)}
COLORS = {"tolerance": "#14566b", "empirical": "#8c4e2a"}
STYLES = {"tolerance": "-", "empirical": (0, (4, 2))}
LABELS = {"tolerance": "Tolerance rank", "empirical": "Empirical quantile"}


def read_trials(path):
    rows = {(u,r): {} for u in UNITS for r in COLORS}
    with path.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            unit,rule=row["unit"],row["rule"]
            pool,draws,seed=UNITS[unit]
            assert (int(row["population"]),int(row["draws"]),int(row["seed"]))==(pool,draws,seed)
            i=int(row["replicate"])
            if i in rows[unit,rule]:
                raise ValueError(f"Duplicate {unit} {rule} bank {i}")
            count=int(row["eligible"])
            assert 0<=count<=pool
            rows[unit,rule][i]=count
    expected=set(range(10000))
    assert all(set(values)==expected for values in rows.values())
    paired={key:np.array([values[i] for i in range(10000)]) for key,values in rows.items()}
    for u in UNITS:
        assert np.all(paired[u,"tolerance"]<=paired[u,"empirical"])
    return paired


def analyze(counts,n):
    exposure=100*counts/n
    exceed=int((20*counts>n).sum())
    m=len(counts)
    low=0 if exceed==0 else 100*beta.ppf(.025,exceed,m-exceed+1)
    high=100 if exceed==m else 100*beta.ppf(.975,exceed+1,m-exceed)
    return dict(population=n,banks=m,exceeded=exceed,exceeded_pct=100*exceed/m,
                exact_95_mc_interval_pct=[low,high],mean_exposure_pct=float(exposure.mean()),
                exposure_quantiles_pct=np.quantile(exposure,[0,.025,.5,.975,1]).tolist())


def draw(path,out,preview=None):
    os.environ.setdefault("SOURCE_DATE_EPOCH","0")
    out.mkdir(parents=True,exist_ok=True)
    groups=read_trials(path)
    plt.style.use(HERE.parent / "figure_style.mplstyle")
    mpl.rcParams.update({
        "font.size": 9, "axes.linewidth": 0.65,
        "axes.edgecolor": '#566066', "axes.labelcolor": '#263037',
        "xtick.color": '#263037', "ytick.color": '#263037',
        "legend.frameon": False,
    })
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(6.30,2.76))
    fig.subplots_adjust(left=.102,right=.985,top=.775,bottom=.19,wspace=.16)
    audit={}
    for ax,unit,title,bounds,ticks in zip(
            axes,UNITS,["a   Frames (4,000 draws)","b   One-second segments (200 draws)"],
            [(3,6.55),(0,13)],[[3,4,5,6],[0,2,5,8,10,13]]):
        n,draws,_=UNITS[unit]
        ax.set_title(title,loc="left",fontweight="bold",fontsize=9.3,pad=6)
        ax.set_xlim(*bounds); ax.set_xticks(ticks)
        ax.set_ylim(-1,102); ax.set_yticks([0,25,50,75,100])
        ax.tick_params(width=.6,length=3,pad=3)
        ax.grid(axis="y",color="#e2e5e6",lw=.6,zorder=0)
        ax.axvline(5,color="#62696d",lw=.85,linestyle=(0,(1.4,2)),zorder=1)
        audit[unit]={}
        for rule in COLORS:
            counts=groups[unit,rule]
            metrics=analyze(counts,n)
            audit[unit][rule]=metrics
            # Right-continuous survival function: strict exceedance at every threshold x.
            values,freq=np.unique(counts,return_counts=True)
            x=100*values/n
            survival=100*(len(counts)-np.cumsum(freq))/len(counts)
            assert x.min()>=bounds[0] and x.max()<=bounds[1]
            ax.step(np.r_[bounds[0],x,bounds[1]],np.r_[100,survival,0],where="post",
                    color=COLORS[rule],linestyle=STYLES[rule],lw=1.65,zorder=3)
            at5=metrics["exceeded_pct"]
            assert np.isclose(at5,survival[np.searchsorted(x,5,side="right")-1])
            ax.scatter(5,at5,s=20,marker="o" if rule=="tolerance" else "s",
                       facecolor=COLORS[rule],edgecolor="white",linewidth=.6,zorder=4)
            offset=(7,4) if rule=="empirical" else (-9,0)
            align="left" if rule=="empirical" else "right"
            ax.annotate(f"{at5:.2f}%",(5,at5),xytext=offset,textcoords="offset points",ha=align,
                        color=COLORS[rule],fontsize=8.5,fontweight="bold",zorder=5,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.4))
        for label,tick in zip(ax.get_xticklabels(),ticks):
            if tick==5: label.set_fontweight("bold")
    axes[0].set_ylabel("Calibration banks exceeding x (%)",labelpad=4,fontsize=9)
    fig.text(.54,.034,"Source exposure threshold, x (%)",ha="center",fontsize=9)
    handles=[Line2D([0],[0],color=COLORS[k],lw=1.65,ls=STYLES[k],label=LABELS[k]) for k in COLORS]
    handles.append(Line2D([0],[0],color="#62696d",lw=.85,ls=(0,(1.4,2)),label="5% exposure budget"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,.987),ncol=3,
               columnspacing=1.7,handlelength=2.1,handletextpad=.5,borderaxespad=.1,fontsize=9)
    for ext in ["pdf","eps"]:
        fig.savefig(out/f"bank_exposure.{ext}",facecolor="white")
    if preview: fig.savefig(preview,dpi=160,facecolor="white")
    plt.close(fig)
    report=dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),banks_per_unit=10000,
                total_rule_bank_records=40000,all_pairs_nested=True,
                quantile_levels=[0,.025,.5,.975,1],results=audit)
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=Path,default=HERE.parent/"evidence/raw/recalibration_trials.csv")
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--preview",type=Path)
    a=p.parse_args()
    draw(a.trials,a.out,a.preview)
