"""Plot independent and linked query errors on fresh evaluation cohorts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--root-400k', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    steps = [50000, 100000, 150000, 200000]
    if args.root_400k is not None:
        steps.append(400000)
    eval_seeds = [2000003, 2000004]
    train_seeds = [0, 1, 2]
    arms = [(0, 'Independent-query training', '#1672b5'),
            (.9, 'Linked-query training', '#d1493f')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    summary = {}
    for ax, (j, title) in zip(axes, ((0, 'Independent query'), (1, 'Linked query (a=0.9)'))):
        query_key = f'r0_a{j}_clean'
        bayes_key = f'r0_a{j}_bayes'
        last_key = f'r0_a{j}_last'
        for train_a, label, color in arms:
            by_train_seed = []
            for train_seed in train_seeds:
                by_eval_seed = []
                for eval_seed in eval_seeds:
                    run_name = f'rho-0.9_a-{train_a:g}_seed-{train_seed}'
                    folder = args.root / run_name / f'eval-{eval_seed}'
                    cfg = json.loads((folder / 'config.json').read_text())
                    if cfg['evaluation'] != 'held-out' or cfg['eval_tasks'] != 1024:
                        raise ValueError(f'incompatible held-out evaluation: {folder}')
                    with np.load(folder / 'metrics-00200000.npz') as d:
                        if train_seed == 0 and train_a == 0:
                            summary[f'bayes_a{j}_eval{eval_seed}'] = float(d[bayes_key].mean())
                            summary[f'last_a{j}_eval{eval_seed}'] = float(d[last_key].mean())
                    vals = []
                    for step in steps:
                        source = (args.root_400k / run_name / f'eval-{eval_seed}'
                                  if step == 400000 else folder)
                        with np.load(source / f'metrics-{step:08d}.npz') as d:
                            vals.append(float(d[query_key].mean()))
                    by_eval_seed.append(vals)
                by_train_seed.append(np.mean(by_eval_seed, axis=0))
            matrix = np.asarray(by_train_seed)
            mean, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
            summary[f'train_a{train_a:g}_query_a{j}'] = dict(
                steps=steps, by_train_seed=matrix.tolist(), mean=mean.tolist(), sd=sd.tolist())
            for row in matrix:
                ax.plot(steps, row, lw=.8, alpha=.3, color=color)
            ax.plot(steps, mean, lw=2.4, color=color, marker='o', label=label)
            ax.fill_between(steps, mean-sd, mean+sd, color=color, alpha=.12)
        bayes = np.mean([summary[f'bayes_a{j}_eval{s}'] for s in eval_seeds])
        last = np.mean([summary[f'last_a{j}_eval{s}'] for s in eval_seeds])
        ax.axhline(bayes, color='#333333', ls='--', lw=1.2, label='Full-context Bayes')
        ax.axhline(last, color='#777777', ls=':', lw=1.2, label='Last-point Bayes')
        ax.set(xlabel='Training updates', ylabel='Clean query MSE', title=title,
               xlim=(45000, max(steps) + 5000))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Held-out AR(1) tasks (rho=0.9) · 3 training seeds · 2 cohorts × 1024 tasks')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190)
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
