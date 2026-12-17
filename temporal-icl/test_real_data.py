"""Tests for real-dataset Temporal-ICL data pipeline and leakage guards."""

from pathlib import Path
import numpy as np
import torch

from real_data import RealTemporalSplits, query_at_index, ridge_baselines, sample_real_batch


def _make_synthetic_real_splits(n: int = 1000, c: int = 7) -> RealTemporalSplits:
    rng = np.random.default_rng(42)
    x = np.zeros((n, c), dtype=np.float32)
    for t in range(1, n):
        x[t] = 0.95 * x[t - 1] + np.sqrt(1 - 0.95**2) * rng.standard_normal(c)
    return RealTemporalSplits(x, [f"c{i}" for i in range(c)])


def test_chronological_splits_and_standardization():
    splits = _make_synthetic_real_splits(1000, 7)
    assert splits.splits["train"].shape == (700, 7)
    assert splits.splits["val"].shape == (150, 7)
    assert splits.splits["test"].shape == (150, 7)
    # Train split is standardized to ~0 mean and ~1 std
    assert np.allclose(splits.splits["train"].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(splits.splits["train"].std(axis=0), 1.0, atol=1e-5)
    assert float(splits.rho1_train.mean()) > 0.85


def test_far_gap_and_both_task_modes():
    splits = _make_synthetic_real_splits(1200, 7)
    dev = torch.device("cpu")
    series = splits.to_tensor("train", dev)
    g = torch.Generator(device=dev).manual_seed(0)

    for mode, expected_d in [("real_features", 7), ("real_target", 6)]:
        x_ctx, y_ctx, t0, t_far, param, _ = sample_real_batch(
            series, batch=32, context=40, task_mode=mode,
            noise=0.1, min_far_gap=168, max_horizon=24, generator=g,
        )
        assert x_ctx.shape == (32, 40, expected_d)
        assert y_ctx.shape == (32, 40)
        anchor = t0 + 39
        assert bool(((t_far - anchor).abs() >= 168).all())

        x_q, y_clean = query_at_index(series, t_far, mode, param)
        assert x_q.shape == (32, expected_d)
        assert y_clean.shape == (32,)

        ridge_p, last_p = ridge_baselines(x_ctx, y_ctx, x_q, lam=0.5)
        assert ridge_p.shape == (32,)
        assert last_p.shape == (32,)
        assert torch.isfinite(ridge_p).all() and torch.isfinite(last_p).all()
