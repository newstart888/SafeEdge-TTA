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
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(6.45, 2.78))
    fig.subplots_adjust(left=.105, right=.985, top=.76, bottom=.20, wspace=.16)
    bounds = (0, 13)
    ticks = [0, 2.5, 5, 7.5, 10, 12.5]
    audit = {}
    for ax, unit, title in zip(axes, UNITS, ["(a) Frames (4,000 draws)", "(b) One-second segments (200 draws)"]):
        n, _, _ = UNITS[unit]
        ax.set_title(title, loc="left", fontsize=9.4, pad=5, color="black")
        ax.set_xlim(*bounds)
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.set_ylim(-2, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(width=.65, length=3, pad=3, colors="black", labelsize=8.5)
        ax.grid(axis="y", color="#dedede", lw=.45)
        ax.set_axisbelow(True)
        ax.axvline(5, color="#666666", lw=.8, linestyle=(0, (1, 2)), zorder=1)
        audit[unit] = {}
        for rule, color in COLORS.items():
            counts = groups[unit, rule]
            metrics = analyze(counts, n)
            audit[unit][rule] = metrics
            values, freq = np.unique(counts, return_counts=True)
            x = 100 * values / n
            # At each observed exposure, its entire mass has dropped from the strict survival curve.
            above = 100 * (len(counts) - np.cumsum(freq)) / len(counts)
            assert bounds[0] <= min(x) and max(x) <= bounds[1]
            ax.step(np.r_[bounds[0], x, bounds[1]], np.r_[100, above, 0], where="post",
                    color=color, linestyle=STYLES[rule], lw=1.25, zorder=2)
            at5 = metrics["exceeded_pct"]
            assert at5 == above[np.searchsorted(x, 5, side="right") - 1]
            ax.plot(5, at5, marker="o" if rule == "tolerance" else "s", ms=4,
                    mfc="white" if rule == "empirical" else color, mec=color,
                    mew=.85, ls="none", zorder=3)
            label_left = unit == "frame" and rule == "tolerance"
            ax.annotate(f"{at5:.2f}%", (5, at5), xytext=(-5 if label_left else 6, 4),
                        textcoords="offset points", ha="right" if label_left else "left", va="bottom", color="black", fontsize=8.4, zorder=4)
    axes[0].set_ylabel("Fits with exposure above x (%)", color="black", labelpad=3, fontsize=9)
    fig.text(.55, .025, "Source exposure threshold, x (%)", ha="center", fontsize=9)
    handles = [Line2D([0], [0], color=color, lw=1.25, ls=STYLES[rule], label=LABELS[rule])
               for rule, color in COLORS.items()]
    handles.append(Line2D([0], [0], color="#666666", lw=.8, ls=(0, (1, 2)), label="5% budget"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=3,
               columnspacing=1.4, handlelength=1.9, handletextpad=.45, borderaxespad=.3, fontsize=9)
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
