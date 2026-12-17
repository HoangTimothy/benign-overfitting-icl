"""Compare held-out query mixing at matched AR(1) training budgets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--mix-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    steps = [50000, 100000, 150000, 200000]
    cohorts = [2000003, 2000004]
    arms = [
        ('0% independent', args.baseline_root, 'rho-0.9_a-0.9_seed-{seed}', '#d1493f'),
        ('10% independent', args.mix_root, 'rho-0.9_a-0.9_mix-0.1_seed-{seed}', '#ec9d26'),
        ('50% independent', args.mix_root, 'rho-0.9_a-0.9_mix-0.5_seed-{seed}', '#389768'),
        ('100% independent', args.baseline_root, 'rho-0.9_a-0_seed-{seed}', '#1672b5'),
    ]
    data = {}
    refs = {}
    for label, root, pattern, color in arms:
        per_seed = []
        for seed in (0, 1, 2):
            per_cohort = []
            for cohort in cohorts:
                folder = root / pattern.format(seed=seed) / f'eval-{cohort}'
                cfg = json.loads((folder / 'config.json').read_text())
                if (cfg['evaluation'] != 'held-out' or cfg['eval_tasks'] != 1024
                        or cfg['eval_rhos'] != [.9] or cfg['eval_couplings'] != [0, .9]):
                    raise ValueError(f'incompatible cohort: {folder}')
                metrics = []
                for step in steps:
                    with np.load(folder / f'metrics-{step:08d}.npz') as d:
                        metrics.append([float(d[f'r0_a{j}_clean'].mean()) for j in (0, 1)])
                        if label == '0% independent' and seed == 0 and step == 200000:
                            refs[cohort] = [(float(d[f'r0_a{j}_bayes'].mean()),
                                             float(d[f'r0_a{j}_last'].mean())) for j in (0, 1)]
                per_cohort.append(metrics)
            per_seed.append(np.mean(per_cohort, axis=0))
        data[label] = np.asarray(per_seed)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')
    summary = {}
    for label, _, _, color in arms:
        arr = data[label]
        mean, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        summary[label] = dict(by_training_seed=arr.tolist(), mean=mean.tolist(), sd=sd.tolist())
        for j in (0, 1):
            ax = axes[j]
            for row in arr:
                ax.plot(steps, row[:, j], color=color, lw=.8, alpha=.25)
            ax.plot(steps, mean[:, j], color=color, lw=2.2, marker='o', label=label)
            ax.fill_between(steps, mean[:, j]-sd[:, j], mean[:, j]+sd[:, j],
                            color=color, alpha=.1)
        axes[2].errorbar(mean[-1, 0], mean[-1, 1], xerr=sd[-1, 0], yerr=sd[-1, 1],
                         marker='o', ms=8, color=color, capsize=3, label=label)
    for j, title in enumerate(('Independent query', 'Linked query (a=0.9)')):
        bayes = np.mean([refs[s][j][0] for s in cohorts])
        last = np.mean([refs[s][j][1] for s in cohorts])
        axes[j].axhline(bayes, color='#333333', ls='--', lw=1.2, label='Full-context Bayes')
        axes[j].axhline(last, color='#777777', ls=':', lw=1.2, label='Last-point Bayes')
        axes[j].set(title=title, xlabel='Training updates', ylabel='Clean query MSE',
                    xlim=(45000, 205000))
        axes[j].grid(alpha=.2)
    axes[2].set(title='Tradeoff at 200k (lower is better)',
                xlabel='Independent-query MSE', ylabel='Linked-query MSE')
    axes[2].grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle('AR(1), rho=0.9 · held-out 2 cohorts × 1024 tasks · 3 training seeds')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190)
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
