"""Gaussian task generator and matched posterior predictors for temporal ICL."""

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _coefficients(m, rho, device, dtype):
    idx = torch.arange(m, device=device)
    lag = idx[:, None] - idx
    coefficients = (rho ** lag.clamp_min(0)).masked_fill(lag < 0, 0).to(dtype)
    coefficients[:, 1:] *= math.sqrt(1 - rho**2)
    return coefficients


def sample(batch, d, m, rho, sigma, generator, device):
    """Draw fresh w, stationary demonstrations, observed labels and independent z.

    Returns (x, y, w, z), with shapes [batch,m,d], [batch,m], [batch,d],
    and [batch,d]. The supplied generator must live on the supplied device.
    Reusing its initial state across arms supplies matched random innovations.
    """
    if min(batch, d, m) < 1:
        raise ValueError("batch, dimension and context length must be positive")
    if not -1 < rho < 1:
        raise ValueError("rho must lie strictly between -1 and 1")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")

    innovations = torch.randn(batch, m, d, generator=generator, device=device)
    if rho:
        # Closed form of x_i = rho*x_(i-1) + sqrt(1-rho**2)*innovation_i.
        # The first innovation has unit scale to start the process in stationarity.
        x = _coefficients(m, rho, innovations.device, innovations.dtype) @ innovations
    else:
        x = innovations
    w = torch.randn(batch, d, generator=generator, device=device) / math.sqrt(d)
    noise = torch.randn(batch, m, generator=generator, device=device)
    y = (x * w[:, None, :]).sum(dim=-1) + sigma * noise
    z = torch.randn(batch, d, generator=generator, device=device)
    return x, y, w, z


def query(x, z, a):
    """Couple a query with the final demonstration while preserving its marginal."""
    if not -1 <= a <= 1:
        raise ValueError("query coupling must lie in [-1, 1]")
    return a * x[:, -1, :] + math.sqrt(1 - a**2) * z


def posterior(x, y, sigma):
    """Return full-context and final-demonstration posterior mean weights.

    Assumes w ~ N(0,I/d) and independent label noise with SD sigma.
    Solves in the smaller of context or feature space. In the zero-noise
    limit the posterior mean is the minimum-norm solution on the observed
    subspace, including when the design is rank deficient.
    """
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    # The baseline is a reference calculation and must remain out of autocast.
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, y = x.to(dtype), y.to(dtype).unsqueeze(-1)
        _, m, d = x.shape
        xt = x.transpose(1, 2)
        lam = d * sigma**2
        if not sigma:
            full = torch.linalg.pinv(x) @ y
        elif m < d:
            eye = torch.eye(m, device=x.device, dtype=dtype)
            full = xt @ torch.linalg.solve(x @ xt + lam * eye, y)
        else:
            eye = torch.eye(d, device=x.device, dtype=dtype)
            full = torch.linalg.solve(xt @ x + lam * eye, xt @ y)
        last_x = x[:, -1, :]
        denom = last_x.square().sum(-1, keepdim=True) + lam
        last = last_x * y[:, -1, :] / denom.clamp_min(torch.finfo(dtype).tiny)
    return full.squeeze(-1), last
