"""CPU checks for sampler and Bayes weights."""

import math

import pytest
import torch

from protocol import posterior, query, sample


def draw(rho, sigma=0.4):
    return sample(8000, 2, 4, rho, sigma, torch.Generator().manual_seed(101), "cpu")


def test_stationary_ar_and_query_covariances():
    x, y, w, z = draw(0.8)
    assert (x.square().mean(dim=(0, 2)) - 1).abs().max().item() < 0.04
    assert (x[:, 0] * x[:, 2]).mean().item() == pytest.approx(0.8**2, abs=0.025)
    assert (x[:, -1] * query(x, z, 0)).mean().item() == pytest.approx(0, abs=0.025)
    correlated = query(x, z, 0.7)
    assert correlated.square().mean().item() == pytest.approx(1, abs=0.035)
    assert (x[:, -1] * correlated).mean().item() == pytest.approx(0.7, abs=0.025)
    assert w.square().mean().item() == pytest.approx(0.5, abs=0.02)
    label_noise = y - (x * w[:, None, :]).sum(dim=-1)
    assert label_noise.std().item() == pytest.approx(0.4, abs=0.01)


def test_same_seed_pairs_arms_and_query_innovation_matches_teacher():
    x, _, w, z = draw(0.0)
    _, _, matched_w, matched_z = draw(0.9)
    torch.testing.assert_close(w, matched_w, rtol=0, atol=0)
    torch.testing.assert_close(z, matched_z, rtol=0, atol=0)
    a = 0.75
    paired = (query(x, z, a) - query(x, -z, a)) / 2
    torch.testing.assert_close((paired * w).sum(-1), math.sqrt(1-a**2) * (z * w).sum(-1))


@pytest.mark.parametrize("m,d", [(7, 3), (3, 7)])
def test_posterior_matches_reference_and_is_invariant_to_permutation(m, d):
    x, y, _, _ = sample(5, d, m, 0.9, 0.3, torch.Generator().manual_seed(7), "cpu")
    x, y = x.double(), y.double()
    full, last = posterior(x, y, 0.3)
    xt = x.transpose(1, 2)
    precision = xt @ x + d * 0.3**2 * torch.eye(d, dtype=x.dtype)
    ref = (torch.linalg.inv(precision) @ xt @ y[..., None]).squeeze(-1)
    torch.testing.assert_close(full, ref)
    torch.testing.assert_close(posterior(x.flip(1), y.flip(1), 0.3)[0], full)
    expected_last = x[:, -1] * y[:, -1, None] / (x[:, -1].square().sum(-1, keepdim=True) + d * 0.3**2)
    torch.testing.assert_close(last, expected_last)


def test_noiseless_rank_deficient_posterior():
    x = torch.tensor([[[1., 0.], [1., 0.]]])
    y = torch.tensor([[2., 2.]])
    full, last = posterior(x, y, 0)
    torch.testing.assert_close(full, torch.tensor([[2., 0.]]))
    torch.testing.assert_close(last, full)
