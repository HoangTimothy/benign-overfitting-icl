import argparse
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location("pool_sweep", Path(__file__).resolve().parents[1] / "scripts/pool_sweep.py")
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)


def test_run_lock_excludes_duplicate_workers(tmp_path):
    first = sweep.acquire_lock(tmp_path / "worker.lock")
    try:
        with pytest.raises(OSError):
            sweep.acquire_lock(tmp_path / "worker.lock")
    finally:
        first.close()
    second = sweep.acquire_lock(tmp_path / "worker.lock")
    second.close()


def test_grid_has_all_seeds_controls_and_paired_capacity(tmp_path):
    args = argparse.Namespace(root=str(tmp_path), steps=100000, eval_tasks=1024, grid="full")
    sweep.generate(args)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    runs = manifest["runs"]
    assert len(runs) == len({r["name"] for r in runs}) == 84
    for rho in (0., .3, .6, .9):
        for size in (16, 64, 256, 1024, 4096, None):
            selected = [r for r in runs if r["rho"] == rho and r["pool_size"] == size and r["capacity"] == "tiny"]
            assert sorted(r["seed"] for r in selected) == [0, 1, 2]
    for run in runs:
        conf = yaml.safe_load(Path(run["config"]).read_text())
        assert conf == run["resolved_config"]
        assert conf["seed"] == run["seed"]
        assert conf["training"]["task_kwargs"]["pool_seed"] == 2000003 + run["seed"]
        assert conf["training"]["train_steps"] == 100000
        assert conf["phase2_eval"]["seed"] == 1000003
    sweep.generate(args)  # An identical invocation is idempotent.
    args.steps += 1
    with pytest.raises(ValueError, match="manifest differs"):
        sweep.generate(args)


def test_summary_separates_prompt_se_and_between_seed_sd(tmp_path):
    runs = []
    for seed, error in ((0, .1), (1, .2)):
        run_dir = tmp_path / f"seed{seed}"
        run_dir.mkdir()
        result = {"metrics": {"query_clean_error": {"mean": error, "se_over_tasks": .01}},
                  "meta_training": {"train_step": 99999},
                  "metadata": {"checkpoint_sha256": str(seed), "training_pool_sha256": str(seed)}}
        (run_dir / "phase2_metrics.json").write_text(json.dumps(result))
        runs.append({"name": run_dir.name, "capacity": "tiny", "pool_size": 256,
                     "rho": 0., "seed": seed, "out_dir": str(run_dir)})
    sweep.atomic_json(tmp_path / "manifest.json", {"steps": 100000, "runs": runs})
    rows = sweep.summarize(tmp_path)
    assert len(rows) == 2 and all(r["se_over_prompts"] == .01 for r in rows)
    aggregate = json.loads((tmp_path / "seed_summary.json").read_text())[0]
    assert aggregate["mean"] == pytest.approx(.15)
    assert aggregate["std_between_seeds"] == pytest.approx(.1 / 2**.5)
    assert aggregate["n_seeds"] == 2
    assert aggregate["train_updates"] == 100000
    assert (tmp_path / "task_diversity.png").exists()
