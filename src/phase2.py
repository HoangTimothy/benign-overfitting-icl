"""Noisy linear classification with fresh tasks or a fixed Gaussian weight pool.

Labels are sampled once per prompt and retained for every evaluation protocol.
The two corruption mechanisms are mutually exclusive. sign(0) is defined as +1;
ties have probability zero under the continuous data-generating distribution.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


def binary_labels(scores):
    return torch.where(scores >= 0, torch.ones_like(scores), -torch.ones_like(scores))


def classification_error(logits, labels):
    return (binary_labels(logits) != labels).float()


def classification_bce(logits, labels):
    return F.binary_cross_entropy_with_logits(logits, (labels + 1) / 2)


@dataclass
class ClassificationLabels:
    observed: torch.Tensor
    clean: torch.Tensor
    corrupted: torch.Tensor
    margins: torch.Tensor


class Phase2Classification:
    def __init__(
        self, n_dims, batch_size, pool_dict=None, seeds=None,
        corruption="flip", eta=None, noise_std=None, bias=0.0, pool_seed=2000003,
    ):
        if n_dims < 1 or batch_size < 1:
            raise ValueError("n_dims and batch_size must be positive")
        if seeds is not None:
            raise ValueError("Per-example seeds are disabled; use a fixed weight pool instead")
        if isinstance(pool_seed, bool) or not isinstance(pool_seed, int) or not 0 <= pool_seed < 2**63:
            raise ValueError("pool_seed must be an integer in [0,2**63)")
        self.pool_dict = pool_dict
        self.pool_indices = None
        if not math.isfinite(bias):
            raise ValueError("bias must be finite")
        self.n_dims, self.b_size = n_dims, batch_size
        self.corruption, self.bias = corruption, float(bias)
        self.eta, self.noise_std = None, None
        if corruption == "flip":
            if noise_std is not None:
                raise ValueError("Do not combine label flips and probit noise")
            self.eta = 0.1 if eta is None else float(eta)
            if not 0 < self.eta < 0.5:
                raise ValueError("flip eta must lie strictly between 0 and 0.5")
        elif corruption == "probit":
            if eta is not None:
                raise ValueError("Do not combine probit noise and label flips")
            self.noise_std = 1.0 if noise_std is None else float(noise_std)
            if not math.isfinite(self.noise_std) or self.noise_std <= 0:
                raise ValueError("probit noise_std must be finite and positive")
        else:
            raise ValueError("corruption must be 'flip' or 'probit'")
        # Eq. (7): do not normalize to the sphere; the prior is Gaussian I_d/d.
        if pool_dict is None:
            self.w_b = torch.randn(batch_size, n_dims, 1) / math.sqrt(n_dims)
        else:
            weights = pool_dict.get("w")
            if (not isinstance(weights, torch.Tensor) or weights.ndim != 3
                    or weights.shape[1:] != (n_dims, 1) or len(weights) < 1
                    or weights.device.type != "cpu" or weights.dtype != torch.float32
                    or not torch.isfinite(weights).all()):
                raise ValueError("Pool w must be finite CPU FP32 with shape (M,d,1), M>=1")
            # Uniform WITH replacement: correct even when M < batch_size.
            self.pool_indices = torch.randint(len(weights), (batch_size,))
            self.w_b = weights[self.pool_indices]

    @staticmethod
    def generate_pool_dict(n_dims, num_tasks, pool_seed=2000003, **kwargs):
        if isinstance(num_tasks, bool) or not isinstance(num_tasks, int) or num_tasks < 1:
            raise ValueError("num_tasks must be a positive integer")
        if isinstance(pool_seed, bool) or not isinstance(pool_seed, int) or not 0 <= pool_seed < 2**63:
            raise ValueError("pool_seed must be an integer in [0,2**63)")
        generator = torch.Generator().manual_seed(pool_seed)
        return {"w": torch.randn(num_tasks, n_dims, 1, generator=generator) / math.sqrt(n_dims)}

    def sample_labels(self, xs):
        if xs.shape[0] != self.b_size or xs.shape[-1] != self.n_dims:
            raise ValueError("Feature batch/dimension does not match the task")
        margins = (xs @ self.w_b.to(xs.device))[:, :, 0] + self.bias
        clean = binary_labels(margins)
        if self.corruption == "flip":
            flipped = torch.rand_like(margins) < self.eta
            observed = torch.where(flipped, -clean, clean)
        else:
            observed = binary_labels(margins + self.noise_std * torch.randn_like(margins))
        return ClassificationLabels(observed, clean, observed != clean, margins)

    def evaluate(self, xs):
        return self.sample_labels(xs).observed

    @staticmethod
    def get_metric():
        return classification_error

    @staticmethod
    def get_training_metric():
        return classification_bce


def validate_phase2_config(args):
    """Fixed d,m; fresh prompts, optionally sampled from a fixed task pool."""
    if args.training.task != "phase2_classification":
        return
    if args.training.data != "gaussian" or set(args.training.data_kwargs or {}) - {"rho"}:
        raise ValueError("Phase II uses stationary standard Gaussian features; only rho is configurable")
    rho = (args.training.data_kwargs or {}).get("rho", 0.0)
    if not 0 <= rho < 1:
        raise ValueError("Phase II rho must lie in [0,1)")
    if args.training.num_training_examples is not None:
        raise ValueError("Phase II requires fresh features/noise, even with a fixed weight pool")
    size = args.training.num_tasks
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
        raise ValueError("num_tasks must be null (fresh) or a positive pool size")
    dims, points = args.training.curriculum.dims, args.training.curriculum.points
    if dims.start != args.model.n_dims or dims.end != args.model.n_dims:
        raise ValueError("Phase II must use the full, fixed input dimension d")
    if points.start != points.end or points.end < 2:
        raise ValueError("Phase II requires a fixed sequence length m+1 >= 2")
    if points.end > args.model.n_positions:
        raise ValueError("Model positions must accommodate m context examples plus one query")
    # Fail on invalid/noise-combining options before a long run starts, without
    # consuming RNG that would change the initialized model or data stream.
    state = torch.get_rng_state()
    try:
        Phase2Classification(args.model.n_dims, 1, **args.training.task_kwargs)
    finally:
        torch.set_rng_state(state)
