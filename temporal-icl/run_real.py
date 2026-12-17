"""Real-dataset Temporal-ICL runner (ETTh1 or custom multivariate CSV).

Reuses GargModel from run.py and evaluates the exact same scientific hypothesis
on real temporally correlated time-series data:
  - Sequential query (h=1) vs. Independent far query (|dt| >= min_far_gap)
  - Mixing independent queries during training (mix=0.0 vs 0.5 vs 1.0)
  - Full-context Ridge and Last-point persistence baselines
  - Anchor controls (Preserving Anchor shuffle_delta vs Moving Anchor anchor_delta)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from real_data import (
    DEFAULT_FAR_GAP,
    RealTemporalSplits,
    query_at_index,
    ridge_baselines,
    sample_real_batch,
)
from run import GargModel, atomic, gen, metadata


def source_identity_real() -> dict[str, str]:
    return {
        p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
        for p in ("run_real.py", "real_data.py", "run.py")
    }


def load_splits(args) -> RealTemporalSplits:
    if args.csv:
        return RealTemporalSplits.from_csv(Path(args.csv))
    cache_dir = Path(args.data_dir)
    return RealTemporalSplits.from_dataset(args.dataset, cache_dir)


@torch.inference_mode()
def emit_real_eval(
    out: Path,
    model: nn.Module,
    series: torch.Tensor,
    cfg: dict,
    device: torch.device,
    seed: int,
    step: int,
    split_name: str,
) -> dict[str, float]:
    model.eval()
    horizons: list[int] = cfg["eval_horizons"]
    max_h = max(horizons)
    rng = gen(device, seed, f"real_eval:{split_name}")
    order_rng = gen(device, seed, f"real_eval:{split_name}:order")
    lam = cfg["dim"] * (cfg["noise"] ** 2) if cfg["task_mode"] == "real_features" else 1.0

    rows: dict[str, list[np.ndarray]] = {}
    for offset in range(0, cfg["eval_tasks"], cfg["batch"]):
        b = min(cfg["batch"], cfg["eval_tasks"] - offset)
        x_ctx, y_ctx, t0, t_far, task_param, _ = sample_real_batch(
            series=series,
            batch=b,
            context=cfg["context"],
            task_mode=cfg["task_mode"],
            noise=cfg["noise"],
            min_far_gap=cfg["min_far_gap"],
            max_horizon=max_h,
            generator=rng,
        )
        m = x_ctx.shape[1]
        keep = torch.cat(
            (
                torch.randperm(m - 1, generator=order_rng, device=device),
                torch.tensor([m - 1], device=device),
            )
        )
        move = torch.cat((keep[-1:], keep[1:-1], keep[:1]))

        eval_specs: list[tuple[str, torch.Tensor]] = [
            (f"h{h}", t0 + (m - 1 + h)) for h in horizons
        ] + [("indep", t_far)]

        for tag, q_idx in eval_specs:
            x_q, y_clean = query_at_index(series, q_idx, cfg["task_mode"], task_param)
            pred = model(x_ctx, y_ctx, x_q)
            ridge_pred, last_pred = ridge_baselines(x_ctx, y_ctx, x_q, lam=lam)

            raw_mse = (pred - y_clean).square()
            ridge_mse = (ridge_pred - y_clean).square()
            last_mse = (last_pred - y_clean).square()
            excess_ridge = (pred - ridge_pred).square()

            rows.setdefault(f"{tag}_clean", []).append(raw_mse.cpu().numpy())
            rows.setdefault(f"{tag}_ridge", []).append(ridge_mse.cpu().numpy())
            rows.setdefault(f"{tag}_last", []).append(last_mse.cpu().numpy())
            rows.setdefault(f"{tag}_excess_ridge", []).append(excess_ridge.cpu().numpy())

            if tag in ("h1", "indep"):
                p_keep = model(x_ctx[:, keep], y_ctx[:, keep], x_q)
                p_move = model(x_ctx[:, move], y_ctx[:, move], x_q)
                rows.setdefault(f"{tag}_shuffle_delta", []).append(
                    ((p_keep - y_clean).square() - raw_mse).cpu().numpy()
                )
                rows.setdefault(f"{tag}_anchor_delta", []).append(
                    ((p_move - y_clean).square() - raw_mse).cpu().numpy()
                )

    records = {k: np.concatenate(v) for k, v in rows.items()}
    atomic(out / f"metrics-{step:08d}.npz", lambda f: np.savez_compressed(f, **records))
    return {f"eval/{k}": float(v.mean()) for k, v in records.items()}


def eval_schedule(steps: int, checkpoint_every: int) -> set[int]:
    pts = {0, steps}
    s = 1
    while s < steps:
        pts.add(s)
        if s < 100:
            s = min(steps, s * 2 if s >= 10 else s + 1)
        elif s < 1000:
            s += 250
        else:
            s += checkpoint_every
    for k in range(checkpoint_every, steps, checkpoint_every):
        pts.add(k)
    return pts


def train_real(args) -> dict:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args)
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for local smoke tests")

    train_series = splits.to_tensor("train", device)
    eval_split = args.eval_split
    eval_series = splits.to_tensor(eval_split, device)

    dim = train_series.shape[1] if args.task_mode == "real_features" else train_series.shape[1] - 1
    min_far_gap = args.min_far_gap if args.min_far_gap > 0 else DEFAULT_FAR_GAP.get(args.dataset, 168)
    cfg = {
        "dataset": Path(args.csv).name if args.csv else args.dataset,
        "columns": splits.columns,
        "rho1_train_mean": float(splits.rho1_train.mean()),
        "rho1_test_mean": float(splits.rho1_test.mean()),
        "task_mode": args.task_mode,
        "dim": dim,
        "context": args.context,
        "batch": args.batch,
        "noise": args.noise,
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
        "lr": args.lr,
        "steps": args.steps,
        "mix_independent": args.mix_independent,
        "min_far_gap": min_far_gap,
        "eval_horizons": args.eval_horizons,
        "eval_tasks": args.eval_tasks,
        "eval_split": eval_split,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "checkpoint_every": args.checkpoint_every,
        "precision": args.precision,
        "device": args.device,
        "source_sha256": source_identity_real(),
    }

    manifest = out / "config.json"
    latest = out / "latest.pt"
    if manifest.exists() and not args.resume:
        raise ValueError(f"Output {out} already exists; pass --resume to continue or use a new --output")
    if not manifest.exists():
        metadata(manifest, cfg)

    torch.manual_seed(args.seed)
    rng = gen(device, args.seed, "real_train:data")
    mix_rng = gen(device, args.seed, "real_train:mix")

    model = GargModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    step = 0
    history: list[dict] = []

    if args.resume and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = int(state["step"])
        history = state.get("history", [])

    schedule = eval_schedule(args.steps, args.checkpoint_every)
    use_bf16 = args.precision == "bf16" and device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    t_start = time.time()
    if step == 0 and 0 in schedule:
        metrics = emit_real_eval(out, model, eval_series, cfg, device, args.eval_seed, 0, eval_split)
        metrics["step"] = 0
        history.append(metrics)
        print(
            f"[step=0] indep={metrics['eval/indep_clean']:.4f} "
            f"(ridge={metrics['eval/indep_ridge']:.4f}) | "
            f"h1={metrics['eval/h1_clean']:.4f} (last={metrics['eval/h1_last']:.4f})",
            flush=True,
        )

    while step < args.steps:
        if args.deadline_seconds and (time.time() - t_start) >= args.deadline_seconds:
            break
        model.train()
        x_ctx, y_ctx, t0, t_far, task_param, _ = sample_real_batch(
            series=train_series,
            batch=args.batch,
            context=args.context,
            task_mode=args.task_mode,
            noise=args.noise,
            min_far_gap=min_far_gap,
            max_horizon=1,
            generator=rng,
        )
        t_seq = t0 + args.context  # next timestep (h=1)
        if args.mix_independent <= 0.0:
            q_idx = t_seq
        elif args.mix_independent >= 1.0:
            q_idx = t_far
        else:
            use_indep = torch.rand(args.batch, generator=mix_rng, device=device) < args.mix_independent
            q_idx = torch.where(use_indep, t_far, t_seq)

        x_q, y_clean = query_at_index(train_series, q_idx, args.task_mode, task_param)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            pred = model(x_ctx, y_ctx, x_q)
            loss = (pred - y_clean).square().mean()
        loss.backward()
        opt.step()
        step += 1

        if step in schedule:
            metrics = emit_real_eval(out, model, eval_series, cfg, device, args.eval_seed, step, eval_split)
            metrics["step"] = step
            metrics["train_loss"] = float(loss.item())
            history.append(metrics)
            atomic(
                latest,
                lambda f: torch.save(
                    {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history},
                    f,
                ),
            )
            print(
                f"[step={step}] loss={loss.item():.4f} | "
                f"indep={metrics['eval/indep_clean']:.4f} | "
                f"h1={metrics['eval/h1_clean']:.4f} | "
                f"h1_anchor_d={metrics['eval/h1_anchor_delta']:+.4f}",
                flush=True,
            )

    summary_path = out / "history.json"
    metadata(summary_path, {"config": cfg, "history": history})
    return {"output": str(out), "step": step, "last_metrics": history[-1] if history else {}}


def plot_real_pilot(root: Path, output_png: Path) -> None:
    """Plot 3-panel comparison across mix=0.0, 0.5, 1.0 runs under `root`."""
    arms: dict[float, list[dict]] = {}
    horizons: list[int] = []
    dataset_name = "Real"
    task_mode = ""

    for hist_file in sorted(root.glob("*/history.json")):
        payload = json.loads(hist_file.read_text(encoding="utf-8"))
        cfg = payload["config"]
        mix = float(cfg["mix_independent"])
        horizons = cfg["eval_horizons"]
        dataset_name = cfg.get("dataset", "Real")
        task_mode = cfg.get("task_mode", "")
        arms.setdefault(mix, []).append(payload["history"])

    if not arms:
        raise ValueError(f"No history.json files found under {root}")

    colors = {0.0: "#d62728", 0.5: "#1f77b4", 1.0: "#2ca02c"}
    labels = {
        0.0: "0% indep. (mix=0.0, seq only)",
        0.5: "50% indep. (mix=0.5)",
        1.0: "100% indep. (mix=1.0)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160)

    # Panel 1 & 2: Learning curves for indep & h1
    for ax, key, title in [
        (axes[0], "eval/indep_clean", "Independent Far Query (MSE)"),
        (axes[1], "eval/h1_clean", "Sequential Next-Step h=1 (MSE)"),
    ]:
        ridge_ref, last_ref = None, None
        for mix in sorted(arms):
            runs = arms[mix]
            steps = [h["step"] for h in runs[0]]
            mat = np.array([[h[key] for h in r] for r in runs], dtype=float)
            mean = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
            c = colors.get(mix, "#555555")
            lbl = labels.get(mix, f"mix={mix}")
            for row in mat:
                ax.plot(steps, row, color=c, alpha=0.22, lw=1.0)
            ax.plot(steps, mean, color=c, marker="o", ms=3.5, lw=2.0, label=lbl)
            if len(runs) > 1:
                ax.fill_between(steps, mean - sd, mean + sd, color=c, alpha=0.14)
            if ridge_ref is None:
                base_prefix = "eval/indep" if "indep" in key else "eval/h1"
                ridge_ref = float(runs[0][-1][f"{base_prefix}_ridge"])
                last_ref = float(runs[0][-1][f"{base_prefix}_last"])
        if ridge_ref is not None:
            ax.axhline(ridge_ref, color="black", ls="--", lw=1.2, label=f"Full Ridge ({ridge_ref:.3f})")
        if last_ref is not None:
            ax.axhline(last_ref, color="gray", ls=":", lw=1.2, label=f"Last-point ({last_ref:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Clean MSE (held-out)")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=8)

    # Panel 3: Horizon decay profile at final step
    ax3 = axes[2]
    tags = [f"h{h}" for h in horizons] + ["indep"]
    x_pos = np.arange(len(tags))
    ridge_vals, last_vals = None, None
    for mix in sorted(arms):
        runs = arms[mix]
        mat = np.array([[r[-1][f"eval/{t}_clean"] for t in tags] for r in runs], dtype=float)
        mean = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
        c = colors.get(mix, "#555555")
        lbl = labels.get(mix, f"mix={mix}")
        ax3.errorbar(x_pos, mean, yerr=sd, color=c, marker="o", lw=2.0, capsize=3, label=lbl)
        if ridge_vals is None:
            ridge_vals = [runs[0][-1][f"eval/{t}_ridge"] for t in tags]
            last_vals = [runs[0][-1][f"eval/{t}_last"] for t in tags]
    if ridge_vals is not None:
        ax3.plot(x_pos, ridge_vals, color="black", ls="--", lw=1.2, label="Full Ridge")
        ax3.plot(x_pos, last_vals, color="gray", ls=":", lw=1.2, label="Last-point")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(tags)
    ax3.set_title("Final Checkpoint vs. Query Horizon")
    ax3.set_xlabel("Query horizon (steps ahead)")
    ax3.set_ylabel("Clean MSE (held-out)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(frameon=False, fontsize=8)

    fig.suptitle(f"Real-Data Temporal ICL — {dataset_name} ({task_mode})", fontsize=12)
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Real-dataset Temporal-ICL runner")
    sub = parser.add_subparsers(dest="action", required=True)

    def add_common(p):
        p.add_argument("--dataset", choices=["etth1", "exchange", "weather"], default="etth1")
        p.add_argument("--csv", type=str, default="", help="Optional path to custom CSV; overrides --dataset")
        p.add_argument("--data-dir", type=str, default="real_data", help="Cache directory for built-in datasets")
        p.add_argument("--task-mode", choices=["real_features", "real_target"], default="real_features")
        p.add_argument("--context", type=int, default=40)
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--noise", type=float, default=0.1)
        p.add_argument("--width", type=int, default=64)
        p.add_argument("--layers", type=int, default=3)
        p.add_argument("--heads", type=int, default=2)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--steps", type=int, default=500)
        p.add_argument("--min-far-gap", type=int, default=0, help="Min step gap for far query (0 = dataset default)")
        p.add_argument("--eval-horizons", type=int, nargs="+", default=[1, 2, 4, 8, 24, 72])
        p.add_argument("--eval-tasks", type=int, default=256)
        p.add_argument("--eval-split", choices=["val", "test"], default="val")
        p.add_argument("--eval-seed", type=int, default=2000001)
        p.add_argument("--checkpoint-every", type=int, default=100)
        p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--deadline-seconds", type=float, default=0.0)
        p.add_argument("--resume", action="store_true")

    p_train = sub.add_parser("train")
    add_common(p_train)
    p_train.add_argument("--output", type=str, required=True)
    p_train.add_argument("--mix-independent", type=float, default=0.0)
    p_train.add_argument("--seed", type=int, default=0)

    p_pilot = sub.add_parser("pilot")
    add_common(p_pilot)
    p_pilot.add_argument("--root", type=str, required=True)
    p_pilot.add_argument("--mixes", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p_pilot.add_argument("--seeds", type=int, nargs="+", default=[0])

    p_plot = sub.add_parser("plot")
    p_plot.add_argument("--root", type=str, required=True)
    p_plot.add_argument("--output", type=str, required=True)

    args = parser.parse_args()
    if args.action == "train":
        train_real(args)
    elif args.action == "pilot":
        root = Path(args.root)
        root.mkdir(parents=True, exist_ok=True)
        for mix in args.mixes:
            for seed in args.seeds:
                run_dir = root / f"mix-{mix}_seed-{seed}"
                if (run_dir / "history.json").exists() and not args.resume:
                    print(f"Skipping completed run {run_dir}", flush=True)
                    continue
                print(f"\n=== Running {run_dir.name} ===", flush=True)
                args.output = str(run_dir)
                args.mix_independent = mix
                args.seed = seed
                train_real(args)
        out_png = root / "real-icl-summary.png"
        plot_real_pilot(root, out_png)
        print(f"\nSaved summary plot to {out_png}", flush=True)
    elif args.action == "plot":
        plot_real_pilot(Path(args.root), Path(args.output))


if __name__ == "__main__":
    main()
