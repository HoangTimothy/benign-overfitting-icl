"""Finite-pool membership, posterior semantics and real GPU resume acceptance."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from phase2 import Phase2Classification, validate_phase2_config
from phase2_eval import EvaluationSettings, evaluate_phase2, evaluate_run, pool_clean_probability, pool_fingerprint
from runtime import capture_rng_state, configure_reproducibility
from tasks import get_task_sampler
from test_compatibility import config
from test_phase2 import ReferenceCopyModule, test_phase2_resume_is_identical as resume_reference
from test_reproducibility import assert_identical, run_segment
from models import build_model


def test_pool_is_fixed_private_and_sampled_with_replacement():
    rng = capture_rng_state()
    small = Phase2Classification.generate_pool_dict(20, 16, pool_seed=7)
    large = Phase2Classification.generate_pool_dict(20, 256, pool_seed=7)
    assert_identical(capture_rng_state(), rng)
    torch.testing.assert_close(small["w"], large["w"][:16], rtol=0, atol=0)
    other = Phase2Classification.generate_pool_dict(20, 16, pool_seed=8)
    assert pool_fingerprint(small) != pool_fingerprint(other)
    torch.manual_seed(111)
    sampler = get_task_sampler("phase2_classification", 20, 2000, pool_dict=small)
    task = sampler()
    assert task.w_b.shape == (2000, 20, 1)
    torch.testing.assert_close(task.w_b, small["w"][task.pool_indices], rtol=0, atol=0)
    counts = torch.bincount(task.pool_indices, minlength=16)
    assert counts.min() > 75 and counts.max() < 180
    # The weight repeats, but features/noise are not cached.
    one = {"w": torch.ones(1, 20, 1)}
    task = Phase2Classification(20, 64, pool_dict=one)
    xs = torch.ones(64, 20, 20)
    assert not torch.equal(task.sample_labels(xs).observed, task.sample_labels(xs).observed)


@pytest.mark.parametrize("corruption", ["flip", "probit"])
def test_discrete_posterior_matches_two_task_analytic_result(corruption):
    kwargs = {"eta": .1} if corruption == "flip" else {"noise_std": 1.}
    task = Phase2Classification(1, 1, corruption=corruption, **kwargs)
    pool = {"w": torch.tensor([[[1.]], [[-1.]]])}
    x = torch.ones(1, 1, 1)
    y, q = torch.ones(1, 1), torch.ones(1, 1)
    expected = .9 if corruption == "flip" else torch.special.ndtr(torch.tensor(1., dtype=torch.float64)).item()
    for chunk in (1, 2, 9):
        p = pool_clean_probability(x, y, q, task, pool, chunk_size=chunk)
        assert p.item() == pytest.approx(expected, abs=1e-8)
        complement = pool_clean_probability(x, y, -q, task, pool, chunk_size=chunk)
        assert (p + complement).item() == pytest.approx(1.)


def test_id_and_ood_are_distinct_and_do_not_change_rng_or_model():
    args = config("phase2.yaml")
    args.training.num_tasks = 3
    validate_phase2_config(args)
    pool = Phase2Classification.generate_pool_dict(20, 3)
    model = ReferenceCopyModule().train()
    settings = EvaluationSettings(num_tasks=7, batch_size=3, query_chunk_size=4)
    rng = capture_rng_state()
    with patch("phase2_eval.resolve_device", return_value=torch.device("cpu")):
        ood = evaluate_phase2(model, args, settings, pool)
        inside = evaluate_phase2(model, args, replace(settings, task_distribution="train_pool"), pool)
    assert_identical(capture_rng_state(), rng)
    assert model.training
    assert "id_bayes_clean_risk" not in ood["metrics"]
    assert inside["metrics"]["id_bayes_clean_risk"]["mean"] >= 0
    assert "task_pool_index" not in inside["metrics"]
    assert all(0 <= r["task_pool_index"] < 3 for r in inside["per_task"])
    assert all("task_pool_index" not in r for r in ood["per_task"])
    assert inside["metadata"]["training_pool_sha256"] == pool_fingerprint(pool)
    assert inside["metrics"]["memorization_error"]["mean"] == 0
    with patch("phase2_eval.resolve_device", return_value=torch.device("cpu")):
        with pytest.raises(ValueError, match="actual saved"):
            evaluate_phase2(model, args, replace(settings, task_distribution="train_pool"))


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["phase2.yaml", "phase2_markov.yaml", "phase2_probit.yaml"])
def test_finite_phase2_resume_matches_uninterrupted(tmp_path, variant):
    # Reuse the strong trajectory/RNG/optimizer equality checks with a small pool
    # smaller than the batch, exercising replacement and actual pool restoration.
    original = config(variant)
    original.training.num_tasks = 1
    original.training.task_kwargs.pool_seed = 123
    with patch("test_phase2.config", return_value=original):
        resume_reference(tmp_path, variant)


@pytest.mark.cuda
def test_saved_pool_id_ood_and_cache_roundtrip(tmp_path):
    args = config("phase2_smoke.yaml")
    args.training.num_tasks = 3
    args.out_dir = str(tmp_path)
    configure_reproducibility(args.seed)
    model = build_model(args.model)
    run_segment(args, model)
    saved = evaluate_run(tmp_path)
    assert saved == evaluate_run(tmp_path)
    assert "id_evaluation" in saved
    checkpoint = torch.load(tmp_path / "state.pt", weights_only=True, map_location="cpu")
    assert saved["metadata"]["training_pool_sha256"] == pool_fingerprint(checkpoint["task_pool_dict"])
    assert saved["id_evaluation"]["metadata"]["task_distribution"] == "train_pool"
    assert saved["metrics"]["clean_excess_risk_estimate"] is None
    # A rejected resume must leave the config describing the old checkpoint.
    config_before = (tmp_path / "config.yaml").read_bytes()
    args.training.learning_rate *= 2
    with pytest.raises(ValueError, match="configuration changed"):
        run_segment(args, model)
    assert (tmp_path / "config.yaml").read_bytes() == config_before
