"""Held-out evaluation on selected frozen checkpoints without changing run.py."""
import argparse
import json
from pathlib import Path

import torch
import transformers

from run import GargModel, emit_eval, metadata, source_identity


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--eval-seed', type=int, required=True)
    p.add_argument('--eval-tasks', type=int, default=1024)
    p.add_argument('--steps', type=int, nargs='+', default=[50000, 100000, 150000, 200000])
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    cfg = json.loads((args.run / 'config.json').read_text())
    if cfg['source_sha256'] != source_identity():
        raise ValueError('training source changed')
    if cfg['torch'] != str(torch.__version__) or cfg['transformers'] != transformers.__version__:
        raise ValueError('package versions changed')
    if args.eval_seed in (cfg['seed'], cfg['eval_seed']):
        raise ValueError('evaluation seed must be new')
    if args.eval_tasks < 1 or len(set(args.steps)) != len(args.steps):
        raise ValueError('invalid evaluation task count or duplicate steps')
    committed = torch.load(args.run / 'latest.pt', map_location='cpu', weights_only=True)['step']
    if max(args.steps) > committed:
        raise ValueError('requested checkpoint is not committed')
    for step in args.steps:
        if not (args.run / f'model-{step:08d}.pt').exists():
            raise FileNotFoundError(f'missing model snapshot at {step}')
    cfg.update(eval_seed=args.eval_seed, eval_tasks=args.eval_tasks,
               eval_rhos=[0.9], eval_couplings=[0, 0.9],
               evaluation='held-out', evaluated_through=committed,
               selected_steps=args.steps, source_run=str(args.run.resolve()))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError('different evaluation already exists at output path')
    if not manifest.exists():
        metadata(manifest, cfg)
    model = GargModel(cfg).to(args.device)
    for step in args.steps:
        target = args.output / f'metrics-{step:08d}.npz'
        if target.exists():
            print(json.dumps(dict(step=step, skipped=True)), flush=True)
            continue
        state = torch.load(args.run / f'model-{step:08d}.pt',
                           map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        metrics = emit_eval(args.output, model, cfg, args.device, args.eval_seed, step)
        focus = {k: v for k, v in metrics.items()
                 if k in ('eval/r0_a0_clean', 'eval/r0_a1_clean',
                          'eval/r0_a0_excess', 'eval/r0_a1_excess')}
        print(json.dumps(dict(step=step, **focus)), flush=True)


if __name__ == '__main__':
    main()
