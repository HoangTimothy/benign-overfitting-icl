"""Print compact numerical summaries of completed pilot artifacts."""
import json
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('runs/pilot'))
parser.add_argument('--step', type=int, default=10000)
args = parser.parse_args()
root = args.root
paths = sorted(root.glob(f'*/metrics-{args.step:08d}.npz'))
print('completed', len(paths))
groups = {}
for path in paths:
    cfg = json.loads((path.parent/'config.json').read_text())
    with np.load(path) as d:
        result = {}
        for i, rho in enumerate(cfg['eval_rhos']):
            for j, a in enumerate(cfg['eval_couplings']):
                if a not in (0, .9):
                    continue
                for metric in ('clean','bayes','last','excess','innovation_excess','anchor_delta','shuffle_delta'):
                    key = f'r{i}_a{j}_{metric}'
                    if key in d:
                        result[f'rho={rho:g},a={a:g},{metric}'] = float(d[key].mean())
        arm = (cfg['rho'],cfg['coupling'],cfg['mix_independent'])
        groups.setdefault(arm, {})[cfg['seed']] = result
for arm, seeds in sorted(groups.items()):
    print('arm', arm, 'n', len(seeds))
    for key in sorted(next(iter(seeds.values()))):
        values = np.array([seeds[s][key] for s in sorted(seeds)])
        print(key, 'mean', round(float(values.mean()), 5), 'sd', round(float(values.std(ddof=1)), 5))
