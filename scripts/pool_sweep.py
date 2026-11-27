"""Generate, execute, resume and summarize the finite-task-pool experiment.

Run from the repository root. No SSH credentials are stored in this program.
The scheduler uses stable run directories and a process lock; restarting it
resumes checkpoints and skips completed runs instead of making duplicate UUIDs.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def acquire_lock(path):
    """Keep the returned handle alive while using the protected directory."""
    lock = Path(path).open("a+")
    if os.name == "nt":
        import msvcrt
        lock.seek(0)
        lock.write("0")
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def source_digest():
    files = sorted((REPO / "src").glob("*.py"))
    files += sorted(p for p in (REPO / "scripts").iterdir() if p.suffix in {".py", ".sh"})
    files += [REPO / "uv.lock", REPO / "pyproject.toml"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(REPO).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def generate(args):
    import yaml
    from munch import unmunchify
    from quinine import QuinineArgumentParser
    from schema import schema
    from phase2 import validate_phase2_config

    old_argv = sys.argv
    try:
        sys.argv = ["train.py", "--config", str(REPO / "src/conf/phase2.yaml")]
        base = QuinineArgumentParser(schema=schema).parse_quinfig()
    finally:
        sys.argv = old_argv
    root = Path(args.root).resolve()
    runs = []
    # First obtain all seeds for representative pool sizes at rho=0 and .9.
    # Then fill intermediate rho / pool sizes, so an interrupted lease leaves
    # interpretable comparisons rather than only repetitions of one setting.
    core_pools = [16, 256, 4096, None]
    settings = [("tiny", p, r, s) for s in (0, 1, 2) for p in core_pools for r in (0., .9)]
    settings += [(c, 256, r, s) for s in (0, 1, 2) for r in (0., .9) for c in ("micro", "small")]
    settings += [("tiny", p, r, s) for p in core_pools for s in (0, 1, 2) for r in (.3, .6)]
    if args.grid == "full":
        settings += [("tiny", p, r, s) for p in (64, 1024) for s in (0, 1, 2) for r in (0., .9, .3, .6)]
    # Hold the data-generating distribution fixed while varying model capacity.
    capacities = {"micro": (32, 2, 2), "tiny": (64, 3, 2), "small": (128, 6, 4)}
    for capacity, pool, rho, seed in settings:
        conf = unmunchify(base)
        label = "fresh" if pool is None else f"pool{pool}"
        name = f"{capacity}_{label}_rho{round(rho*10):02d}_seed{seed}"
        conf["seed"] = seed
        conf["out_dir"] = str(root / "runs" / name)
        conf["model"]["n_embd"], conf["model"]["n_layer"], conf["model"]["n_head"] = capacities[capacity]
        conf["training"].update(num_tasks=pool, train_steps=args.steps, save_every_steps=1000,
                                keep_every_steps=10000, resume_id=None)
        conf["training"]["data_kwargs"] = {"rho": rho}
        conf["training"]["task_kwargs"]["pool_seed"] = 2000003 + seed
        conf["phase2_eval"].update(num_tasks=args.eval_tasks)
        conf["wandb"].update(mode="disabled", name=name)
        from munch import Munch
        validate_phase2_config(Munch.fromDict(conf))
        config_path = root / "configs" / f"{name}.yaml"
        runs.append({"name": name, "capacity": capacity, "pool_size": pool, "rho": rho,
                     "seed": seed, "config": str(config_path), "out_dir": conf["out_dir"],
                     "resolved_config": conf})
    manifest = {"protocol": "phase2-pool-v2", "source_sha256": source_digest(),
                "steps": args.steps, "eval_tasks": args.eval_tasks, "grid": args.grid, "runs": runs}
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing manifest differs; choose a new experiment root")
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for run in runs:
        Path(run["config"]).write_text(yaml.safe_dump(run["resolved_config"], sort_keys=False), encoding="utf-8")
    atomic_json(path, manifest)
    print(f"Generated {len(runs)} runs in {root}", flush=True)


def worker(args):
    worker_source = source_digest()
    if args.source_sha256 and args.source_sha256 != worker_source:
        raise ValueError("Worker source differs from the experiment manifest")
    import torch
    import yaml
    from munch import Munch
    from train import main as train_main
    from phase2_eval import evaluate_run

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    conf = Munch.fromDict(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    run_dir = Path(conf.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_lock(run_dir / "worker.lock")
    started = time.time()
    train_main(conf)
    # Final metrics use the full evaluation budget. Curves use a smaller, fixed
    # budget with the same evaluation seed; all are labeled by checkpoint step.
    for step in (10000, 30000, 60000):
        if (run_dir / f"model_{step}.pt").exists():
            evaluate_run(run_dir, step=step, num_tasks=min(256, conf.phase2_eval.num_tasks))
    if source_digest() != worker_source:
        raise ValueError("Source was modified during this run; do not mix its results with this manifest")
    atomic_json(run_dir / "completed.json", {"finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.time() - started, "train_updates": conf.training.train_steps,
                "source_sha256": worker_source})


def summarize(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for run in manifest["runs"]:
        for path in sorted(Path(run["out_dir"]).glob("phase2_metrics*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            for distribution, part in (("ood", result), ("id", result.get("id_evaluation"))):
                if part is None:
                    continue
                common = {k: run[k] for k in ("name", "capacity", "pool_size", "rho", "seed")}
                common.update(distribution=distribution, train_updates=result["meta_training"]["train_step"] + 1,
                              checkpoint_sha256=result["metadata"]["checkpoint_sha256"],
                              pool_sha256=result["metadata"].get("training_pool_sha256"))
                for metric, value in part["metrics"].items():
                    if isinstance(value, dict):
                        estimate = value.get("mean", value.get("accuracy"))
                        if estimate is not None:
                            rows.append({**common, "metric": metric, "estimate": estimate,
                                         "se_over_prompts": value.get("se_over_tasks")})
    fields = ["name", "capacity", "pool_size", "rho", "seed", "distribution", "train_updates",
              "metric", "estimate", "se_over_prompts", "checkpoint_sha256", "pool_sha256"]
    with (root / "results.csv.tmp").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(root / "results.csv.tmp", root / "results.csv")
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("capacity", "pool_size", "rho", "distribution", "train_updates", "metric"))
        groups.setdefault(key, []).append(row)
    aggregates = []
    for key, values in groups.items():
        estimates = [r["estimate"] for r in values]
        aggregates.append({**dict(zip(("capacity", "pool_size", "rho", "distribution", "train_updates", "metric"), key)),
                           "mean": statistics.mean(estimates),
                           "std_between_seeds": statistics.stdev(estimates) if len(estimates) > 1 else None,
                           "n_seeds": len(estimates), "seeds": sorted(r["seed"] for r in values)})
    atomic_json(root / "seed_summary.json", aggregates)
    if rows:
        plot_results(root, aggregates, manifest["steps"])
    return rows


def plot_results(root, aggregates, final_step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final = [r for r in aggregates if r["train_updates"] == final_step]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, distribution in zip(axes, ("id", "ood")):
        for rho in (0., .3, .6, .9):
            values = sorted([r for r in final if r["capacity"] == "tiny" and r["pool_size"] is not None
                             and r["rho"] == rho and r["distribution"] == distribution
                             and r["metric"] == "query_clean_error"], key=lambda r: r["pool_size"])
            if values:
                ax.errorbar([r["pool_size"] for r in values], [r["mean"] for r in values],
                            yerr=[r["std_between_seeds"] or 0 for r in values], marker="o", capsize=3,
                            label=f"rho={rho:g}; n=" + ",".join(str(r["n_seeds"]) for r in values))
        if distribution == "ood":
            for r in final:
                if r["capacity"] == "tiny" and r["pool_size"] is None and r["distribution"] == "ood" and r["metric"] == "query_clean_error":
                    ax.axhline(r["mean"], linestyle="--", alpha=.5, label=f"fresh rho={r['rho']:g}")
        ax.set_xscale("log", base=2)
        ax.set(xlabel="Training pool size M", ylabel="Clean query error", title=f"{distribution.upper()}: mean +/- seed SD")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=7)
    fig.savefig(root / "task_diversity.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    order = {"micro": 0, "tiny": 1, "small": 2}
    for ax, distribution in zip(axes, ("id", "ood")):
        for rho in (0., .9):
            values = sorted([r for r in final if r["pool_size"] == 256 and r["rho"] == rho
                             and r["distribution"] == distribution and r["metric"] == "query_clean_error"],
                            key=lambda r: order[r["capacity"]])
            if values:
                ax.errorbar([order[r["capacity"]] for r in values], [r["mean"] for r in values],
                            yerr=[r["std_between_seeds"] or 0 for r in values], marker="o", capsize=3, label=f"rho={rho:g}")
        ax.set(xticks=[0, 1, 2], xticklabels=["micro", "tiny", "small"], ylabel="Clean query error",
               title=f"{distribution.upper()}, M=256: mean +/- seed SD")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend()
    fig.savefig(root / "capacity.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, metric in zip(axes, ("query_clean_error", "memorization_error")):
        for pool in (16, 256, 4096, None):
            for distribution in ("id", "ood"):
                values = sorted([r for r in aggregates if r["capacity"] == "tiny" and r["rho"] == 0.
                                 and r["pool_size"] == pool and r["distribution"] == distribution
                                 and r["metric"] == metric], key=lambda r: r["train_updates"])
                if values:
                    ax.plot([r["train_updates"] for r in values], [r["mean"] for r in values], marker=".",
                            label=f"M={pool or 'fresh'} {distribution}")
        ax.set(xlabel="Training updates", ylabel=metric.replace("_", " "), title="rho=0; interim eval budget <=256")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=7)
    fig.savefig(root / "learning_curves.png", dpi=180)
    plt.close(fig)


def execute(args):
    root = Path(args.root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != source_digest():
        raise ValueError("Source changed since manifest generation; use a new experiment root")
    # OS releases the advisory lock after crashes; it also works on Windows.
    lock = acquire_lock(root / "scheduler.lock")
    deadline = datetime.fromisoformat(args.deadline).timestamp() if args.deadline else None
    active, finished, failed = {}, [], []
    pending = []
    for run in manifest["runs"]:
        marker = Path(run["out_dir"]) / "completed.json"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved["source_sha256"] != manifest["source_sha256"]:
                raise ValueError(f"Completed run source differs: {run['name']}")
            finished.append(run["name"])
        else:
            pending.append(run)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while pending or active:
        while pending and len(active) < args.workers and not stopping and (deadline is None or time.time() < deadline):
            if source_digest() != manifest["source_sha256"]:
                raise ValueError("Source changed while scheduling; stop and use a new experiment root")
            run = pending.pop(0)
            log_path = root / "logs" / f"{run['name']}.log"
            log_path.parent.mkdir(exist_ok=True)
            log = log_path.open("ab")
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                       MPLBACKEND="Agg", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
            command = [sys.executable, str(Path(__file__)), "worker", "--config", run["config"],
                       "--source-sha256", manifest["source_sha256"]]
            process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env)
            active[run["name"]] = (process, log, run)
            print(f"Started {run['name']} pid={process.pid}", flush=True)
        changed = False
        for name, (process, log, run) in list(active.items()):
            code = process.poll()
            if code is not None:
                log.close()
                del active[name]
                if code == 0:
                    finished.append(name)
                else:
                    failed.append({"name": name, "exit_code": code})
                    # Stop launching after a failure; retain pending work for
                    # review and resume rather than wasting the entire grid.
                    stopping = True
                print(f"Finished {name} exit={code}", flush=True)
                changed = True
        atomic_json(root / "status.json", {"updated_utc": datetime.now(timezone.utc).isoformat(),
                    "scheduler_pid": os.getpid(), "total": len(manifest["runs"]),
                    "completed": finished, "active": {name: p.pid for name, (p, _, _) in active.items()},
                    "failed": failed, "pending": [r["name"] for r in pending],
                    "deadline": args.deadline, "stopping": stopping})
        if changed:
            summarize(root)
        if not active and (stopping or (deadline is not None and time.time() >= deadline)):
            break
        time.sleep(5)
    summarize(root)
    if failed:
        raise RuntimeError(f"Worker failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--root", default="experiments/pool_sweep")
    gen.add_argument("--steps", type=int, default=100000)
    gen.add_argument("--eval-tasks", type=int, default=1024)
    gen.add_argument("--grid", choices=("core", "full"), default="full")
    run = sub.add_parser("run")
    run.add_argument("--root", default="experiments/pool_sweep")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--deadline", help="Stop launching new runs after an ISO time with timezone; active runs finish")
    work = sub.add_parser("worker")
    work.add_argument("--config", required=True)
    work.add_argument("--source-sha256")
    report = sub.add_parser("summarize")
    report.add_argument("--root", default="experiments/pool_sweep")
    args = parser.parse_args()
    if args.action == "generate":
        if args.steps < 1 or args.eval_tasks < 1:
            parser.error("steps and eval-tasks must be positive")
        generate(args)
    elif args.action == "run":
        if args.workers < 1:
            parser.error("workers must be positive")
        if args.deadline and datetime.fromisoformat(args.deadline).tzinfo is None:
            parser.error("deadline must include timezone")
        execute(args)
    elif args.action == "worker":
        worker(args)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
