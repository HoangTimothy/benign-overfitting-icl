"""Focused learning curves for the two AR(1) training arms."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_results import collect


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cfg, groups = collect(args.root)
    i = cfg['eval_rhos'].index(.9)
    labels = [(0, 'Independent-query training', '#1672b5'),
              (.9, 'Linked-query training', '#d1493f')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for ax, a, title in zip(axes, (0, .9), ('Independent query', 'Linked query (a=0.9)')):
        j = cfg['eval_couplings'].index(a)
        key = f'r{i}_a{j}_clean'
        bayes_key = f'r{i}_a{j}_bayes'
        last_key = f'r{i}_a{j}_last'
        for train_a, label, color in labels:
            runs = groups[(.9, train_a, 0)]
            steps = sorted(set.intersection(*(set(run) for run in runs.values())))
            ys = np.array([[run[s][key] for s in steps] for run in runs.values()])
            for row in ys:
                ax.plot(steps, row, lw=.8, color=color, alpha=.24)
            ax.plot(steps, ys.mean(axis=0), lw=2.4, color=color, label=label)
            ax.fill_between(steps, ys.mean(axis=0)-ys.std(axis=0, ddof=1),
                            ys.mean(axis=0)+ys.std(axis=0, ddof=1),
                            color=color, alpha=.12)
        sample = next(iter(groups[(.9, 0, 0)].values()))
        ax.axhline(sample[steps[-1]][bayes_key], color='#333333', ls='--', lw=1.3,
                   label='Full-context Bayes')
        ax.axhline(sample[steps[-1]][last_key], color='#777777', ls=':', lw=1.3,
                   label='Last-point Bayes')
        ax.axvline(200000, color='#999999', lw=1, alpha=.7)
        ax.set(xscale='symlog', xlim=(0, cfg['steps']), xlabel='Training updates',
               ylabel='Clean query MSE', title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('AR(1) training (rho=0.9): test rho=0.9, 3 seeds per arm')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190)


if __name__ == '__main__':
    main()
