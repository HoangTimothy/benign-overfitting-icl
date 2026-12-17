import json
import os
import re
import shutil
import numpy as np
import matplotlib.pyplot as plt

base = r"d:\MyBK\Scientific_Research\Benign Overfitting in ICL\temporal-icl"
log_path = os.path.join(base, "runs", "confirm200k", "launch.log")
out_dir = os.path.join(base, "figures", "confirm200k")
os.makedirs(out_dir, exist_ok=True)

data = {}
cur = None
with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = re.match(r"^EVAL rho-0\.9_a-0\.9_mix-([0-9.]+)_seed-(\d+) seed=(\d+)", line)
        if m:
            cur = (float(m.group(1)), int(m.group(2)), int(m.group(3)))
            continue
        if cur and line.startswith("{"):
            d = json.loads(line)
            data[(cur[0], cur[1], cur[2], d["step"])] = d

steps = [50000, 100000, 150000, 200000]
seeds = [3, 4, 5, 6, 7, 8]
eval_seeds = [3000003, 3000004]

summary = {}
for mix in [0.0, 0.5]:
    summary[str(mix)] = {}
    for st in steps:
        ind_vals, seq_vals = [], []
        for s in seeds:
            ind_s = np.mean([data[(mix, s, es, st)]["eval/r0_a0_clean"] for es in eval_seeds])
            seq_s = np.mean([data[(mix, s, es, st)]["eval/r0_a1_clean"] for es in eval_seeds])
            ind_vals.append(float(ind_s))
            seq_vals.append(float(seq_s))
        summary[str(mix)][str(st)] = {
            "ind_mean": float(np.mean(ind_vals)),
            "ind_sd": float(np.std(ind_vals, ddof=1)),
            "seq_mean": float(np.mean(seq_vals)),
            "seq_sd": float(np.std(seq_vals, ddof=1)),
            "ind_per_seed": ind_vals,
            "seq_per_seed": seq_vals,
        }

with open(os.path.join(out_dir, "confirm-mix-heldout.json"), "w") as f:
    json.dump(summary, f, indent=2)

for mix in ["0.0", "0.5"]:
    s200 = summary[mix]["200000"]
    print(f"mix={mix}: ind={s200['ind_mean']:.3f}+/-{s200['ind_sd']:.3f}, seq={s200['seq_mean']:.3f}+/-{s200['seq_sd']:.3f}")

diff_ind = np.array(summary["0.5"]["200000"]["ind_per_seed"]) - np.array(summary["0.0"]["200000"]["ind_per_seed"])
diff_seq = np.array(summary["0.5"]["200000"]["seq_per_seed"]) - np.array(summary["0.0"]["200000"]["seq_per_seed"])
print(f"paired diff (0.5 - 0.0) at 200k: ind={np.mean(diff_ind):.3f}+/-{np.std(diff_ind, ddof=1):.3f}, seq={np.mean(diff_seq):.3f}+/-{np.std(diff_seq, ddof=1):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
colors = {"0.0": "#d62728", "0.5": "#1f77b4"}
labels = {"0.0": "0% indep. query (mix=0.0)", "0.5": "50% indep. query (mix=0.5)"}
x = [s / 1000 for s in steps]
for ax, key, title in [(axes[0], "ind", "Independent Query (a=0)"), (axes[1], "seq", "Sequential Query (a=0.9)")]:
    for mix in ["0.0", "0.5"]:
        means = [summary[mix][str(st)][f"{key}_mean"] for st in steps]
        sds = [summary[mix][str(st)][f"{key}_sd"] for st in steps]
        for i in range(len(seeds)):
            ys = [summary[mix][str(st)][f"{key}_per_seed"][i] for st in steps]
            ax.plot(x, ys, color=colors[mix], alpha=0.22, linewidth=1)
        ax.errorbar(x, means, yerr=sds, color=colors[mix], marker="o", linewidth=2.2, capsize=3, label=labels[mix])
    ax.set_title(title)
    ax.set_xlabel("Training steps (k)")
    ax.set_ylabel("Clean MSE (held-out)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

fig.suptitle("Confirm Mix (6 new train seeds 3-8, 2 held-out cohorts x 1024 tasks)", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "confirm-mix-heldout.png"))
plt.close()

all_dir = os.path.join(base, "all_plots")
os.makedirs(all_dir, exist_ok=True)
for root, _, files in os.walk(os.path.join(base, "figures")):
    for fn in files:
        if fn.endswith(".png"):
            rel = os.path.relpath(root, os.path.join(base, "figures")).replace(os.sep, "_")
            shutil.copy2(os.path.join(root, fn), os.path.join(all_dir, f"{rel}__{fn}"))
print("ALL_PLOTS_COUNT:", len(os.listdir(all_dir)))
