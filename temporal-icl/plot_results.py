"""Aggregate comparable run traces and render scientific plots."""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def collect(root):
    configs = [root/"config.json"] if (root/"config.json").exists() else sorted(root.glob("*/config.json"))
    groups = defaultdict(dict)
    signatures = set()
    for path in configs:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        signature = {k:v for k,v in cfg.items()
                     if k not in {"seed","rho","coupling","mix_independent","evaluated_through"}}
        signatures.add(json.dumps(signature,sort_keys=True))
        steps = {}
        for metrics in sorted(path.parent.glob("metrics-*.npz")):
            step = int(metrics.stem.split("-")[1])
            with np.load(metrics,allow_pickle=False) as data:
                steps[step] = {k:float(data[k].mean()) for k in data.files}
        if steps:
            arm = groups[(cfg["rho"],cfg["coupling"],cfg["mix_independent"])]
            if cfg["seed"] in arm:
                raise ValueError("duplicate training seed within an arm")
            arm[cfg["seed"]] = steps
    if not groups or len(signatures)!=1:
        raise ValueError("plot requires runs with comparable configurations and the same evaluation cohort")
    return cfg,groups


def summarize(root,start,end,rho):
    cfg,groups = collect(root)
    key = f"r{cfg['eval_rhos'].index(rho)}_a{cfg['eval_couplings'].index(0)}_excess"
    common = sorted(set.intersection(*(set(run) for arm in groups.values() for run in arm.values())))
    if start <= 0 or end <= start or start not in common or end not in common:
        raise ValueError("positive window endpoints must be observed in every run")
    steps = [s for s in common if start <= s <= end]
    grid = np.log(steps)
    scores = {}
    for arm,runs in groups.items():
        scores[arm] = {}
        for seed,run in runs.items():
            y = np.array([run[s][key] for s in steps])
            scores[arm][seed] = float(np.sum(np.diff(grid)*(y[:-1]+y[1:])/2))
    d,c = scores.get((.9,.9,0),{}),scores.get((.9,0,0),{})
    return {"metric":"independent excess MSE integral over natural log updates",
            "eval_rho":rho,"eval_seed":cfg["eval_seed"],"common_updates":steps,
            "arms":[dict(rho=r,coupling=a,mix=m,auc_by_seed=values)
                    for (r,a,m),values in sorted(scores.items())],
            "D_minus_C_by_paired_seed":{s:d[s]-c[s] for s in sorted(d.keys()&c.keys())}}


def series(ax,group,key,color,label,style="-"):
    for run in group:
        xs = sorted(s for s in run if key in run[s])
        ax.plot(xs,[run[s][key] for s in xs],color=color,linewidth=.8,alpha=.25)
    common = sorted(set.intersection(*(set(run) for run in group)))
    common = [s for s in common if all(key in run[s] for run in group)]
    ax.plot(common,[np.mean([run[s][key] for run in group]) for s in common],
            color=color,linestyle=style,label=label,linewidth=1.8)


def render(root,output,rho,linked):
    cfg,result = collect(root)
    groups = {k:list(v.values()) for k,v in result.items()}
    i = cfg["eval_rhos"].index(rho)
    zero,near = (cfg["eval_couplings"].index(v) for v in (0,linked))
    prefix = lambda j: f"r{i}_a{j}_"
    fig, axes = plt.subplots(2,3,figsize=(14,8),layout="constrained")
    curves = [
        (axes[0,0],zero,"excess","Independent: Bayes excess"),
        (axes[0,1],near,"excess","Linked: Bayes excess"),
        (axes[0,2],near,"innovation_excess","Innovation: Bayes excess"),
        (axes[1,0],near,"clean","Linked: clean MSE"),
        (axes[1,1],near,"anchor_delta","Moving anchor: change in clean MSE"),
        (axes[1,2],near,"shuffle_delta","Preserving anchor: change in clean MSE"),
    ]
    for color, ((r,a,mix),group) in zip(plt.cm.tab10.colors,sorted(groups.items()),strict=False):
        label = f"rho={r:g}, a={a:g}, mix={mix:g} (n={len(group)})"
        for ax,j,key,title in curves:
            if key.endswith("_delta") and linked not in (0,max(cfg["eval_couplings"])):
                ax.set_axis_off()
                ax.set_title(title+"\nNot measured at this coupling")
                continue
            series(ax,group,prefix(j)+key,color,label)
            ax.set(title=title,xlabel="Training updates",ylabel="MSE")
            ax.set_xscale("symlog",linthresh=1)
            ax.grid(alpha=.22)
    if len(groups)>10:
        raise ValueError("plot at most ten comparable training arms at once")
    first = next(iter(groups.values()))
    for k,label,style in [("bayes","Full-context Bayes","--"),("last","Last-only Bayes",":")]:
        series(axes[1,0],first,prefix(near)+k,"#303843",label,style)
    axes[0,0].legend(fontsize=7)
    axes[1,0].legend(fontsize=7)
    fig.suptitle(f"Temporal ICL · eval rho={rho:g} · linked a={linked:g} · seed={cfg['eval_seed']}")
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=175)
    plt.close(fig)

    n = len(groups)
    fig,axs = plt.subplots(1,n,squeeze=False,figsize=(4*n+1,4.7),layout="constrained")
    images = []
    for ax,(arm,runs) in zip(axs[0],sorted(groups.items())):
        common = sorted(set.intersection(*(set(run) for run in runs)))
        matrix = np.array([[np.mean([run[s][prefix(j)+"excess"] for run in runs]) for s in common]
                           for j in range(len(cfg["eval_couplings"]))])
        images.append((ax,arm,common,matrix))
    upper = max(item[-1].max() for item in images)
    for ax,arm,common,matrix in images:
        art = ax.imshow(matrix,aspect="auto",origin="lower",vmin=0,vmax=upper,cmap="viridis")
        ix = np.unique(np.linspace(0,len(common)-1,min(6,len(common)),dtype=int))
        ax.set_xticks(ix,[f"{common[j]:g}" for j in ix],rotation=35)
        ax.set_yticks(range(len(cfg["eval_couplings"])),cfg["eval_couplings"])
        ax.set(title=f"rho={arm[0]:g}, a={arm[1]:g}, mix={arm[2]:g}",xlabel="Checkpoint update",
               ylabel="Evaluation coupling")
    fig.colorbar(art,ax=list(axs[0]),label="Mean excess MSE")
    fig.savefig(output.with_stem(output.stem+"-heatmap"),dpi=175)
    plt.close(fig)
