"""Stage a provenance-preserving continuation of a completed training run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('parent', type=Path)
    p.add_argument('child', type=Path)
    p.add_argument('--steps', type=int, required=True)
    args = p.parse_args()
    parent, child = args.parent.resolve(), args.child.resolve()
    cfg = json.loads((parent / 'config.json').read_text())
    old_steps = cfg['steps']
    if args.steps <= old_steps or old_steps not in (100000, 200000):
        raise ValueError('extension must start from a completed 100k or 200k run')
    for name, expected in cfg['source_sha256'].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f'source changed: {name}')
    final = parent / f'metrics-{old_steps:08d}.npz'
    if not final.exists():
        raise ValueError(f'missing final metrics: {final}')
    latest = parent / 'latest.pt'
    state = torch.load(latest, map_location='cpu', weights_only=True)
    if state['step'] != old_steps:
        raise ValueError(f'checkpoint is at {state["step"]}, expected {old_steps}')
    cfg['steps'] = args.steps
    lineage = dict(parent=str(parent), parent_steps=old_steps,
                   parent_checkpoint_sha256=sha256(latest))
    child.mkdir(parents=True, exist_ok=True)
    manifest = child / 'config.json'
    provenance = child / 'lineage.json'
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError(f'different existing config: {child}')
    if provenance.exists() and json.loads(provenance.read_text()) != lineage:
        raise ValueError(f'different existing lineage: {child}')
    if not manifest.exists():
        for pattern in ('metrics-*.npz', 'model-*.pt'):
            for source in parent.glob(pattern):
                target = child / source.name
                if not target.exists():
                    os.link(source, target)
        shutil.copy2(latest, child / 'latest.pt')
        provenance.write_text(json.dumps(lineage, indent=2) + '\n')
        manifest.write_text(json.dumps(cfg, indent=2) + '\n')
    print(json.dumps(dict(child=str(child), step=state['step'], target=args.steps,
                          parent_sha256=lineage['parent_checkpoint_sha256'])))


if __name__ == '__main__':
    main()
