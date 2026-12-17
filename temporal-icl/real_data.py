"""Real multivariate time-series dataset loader and temporal ICL task sampler.

Supports built-in real-world benchmarks across 3 distinct domains:
  - etth1:    Energy / Power Grid (Informer ETTh1, hourly, 7 channels, target=OT)
  - exchange: Finance / Economics (Lai et al. Exchange Rate, daily, 8 currencies, target=SGD)
  - weather:  Meteorology / Climate (Max Planck Jena Climate 2009-2016, hourly, 14 channels, target=T (degC))
Or any user-provided numeric CSV via --csv.

Enforces strict chronological train/val/test splits (70/15/15) with train-only
standardization to prevent any future leakage.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import torch


ETTH1_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
EXCHANGE_URL = (
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
    "master/exchange_rate/exchange_rate.txt.gz"
)
WEATHER_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"

DEFAULT_FAR_GAP = {
    "etth1": 168,     # 168 hours = 1 week
    "weather": 168,   # 168 hours = 1 week
    "exchange": 60,   # 60 trading days ~ 3 months
}


def ensure_etth1(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "ETTh1.csv"
    if not csv_path.exists():
        tmp = csv_path.with_suffix(".csv.tmp")
        urllib.request.urlretrieve(ETTH1_URL, tmp)
        tmp.replace(csv_path)
    return csv_path


def ensure_exchange(cache_dir: Path) -> Path:
    """Download Exchange Rate dataset (8 currencies, daily, 7,588 steps) and cache as CSV."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "exchange_rate.csv"
    if not csv_path.exists():
        gz_path = cache_dir / "exchange_rate.txt.gz"
        if not gz_path.exists():
            tmp_gz = gz_path.with_suffix(".gz.tmp")
            urllib.request.urlretrieve(EXCHANGE_URL, tmp_gz)
            tmp_gz.replace(gz_path)
        cols = ["AUD", "GBP", "CAD", "CHF", "CNY", "JPY", "NZD", "SGD"]
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with gzip.open(gz_path, "rt", encoding="utf-8") as fin, tmp_csv.open(
            "w", encoding="utf-8", newline=""
        ) as fout:
            fout.write(",".join(cols) + "\n")
            for line in fin:
                s = line.strip()
                if s:
                    fout.write(s + "\n")
        tmp_csv.replace(csv_path)
    return csv_path


def ensure_weather(cache_dir: Path) -> Path:
    """Download Jena Climate 2009-2016, subsample to hourly, and place T (degC) as last column."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "weather_jena_hourly.csv"
    if not csv_path.exists():
        zip_path = cache_dir / "jena_climate_2009_2016.csv.zip"
        if not zip_path.exists():
            tmp_zip = zip_path.with_suffix(".zip.tmp")
            urllib.request.urlretrieve(WEATHER_URL, tmp_zip)
            tmp_zip.replace(zip_path)
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with zipfile.ZipFile(zip_path, "r") as zf:
            inner_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(inner_name, "r") as raw_in:
                reader = csv.reader(io.TextIOWrapper(raw_in, encoding="utf-8"))
                header = [h.strip() for h in next(reader)]
                # Skip Date Time (col 0), place T (degC) as the final target column
                target_col = "T (degC)"
                num_indices = [i for i in range(1, len(header))]
                if target_col in header:
                    t_idx = header.index(target_col)
                    ordered = [i for i in num_indices if i != t_idx] + [t_idx]
                else:
                    ordered = num_indices
                with tmp_csv.open("w", encoding="utf-8", newline="") as fout:
                    writer = csv.writer(fout)
                    writer.writerow([header[i] for i in ordered])
                    # Subsample every 6th row (10-min -> 1-hour)
                    for row_idx, row in enumerate(reader):
                        if row_idx % 6 != 0:
                            continue
                        if len(row) != len(header):
                            continue
                        writer.writerow([row[i].strip() for i in ordered])
        tmp_csv.replace(csv_path)
    return csv_path


def load_csv_series(csv_path: Path) -> tuple[np.ndarray, list[str]]:
    """Load numeric columns from a CSV file (skipping timestamp/non-numeric columns)."""
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        raw_rows = [r for r in reader if len(r) == len(header)]

    numeric_cols = []
    col_names = []
    for col_idx, name in enumerate(header):
        try:
            vals = np.array([float(r[col_idx]) for r in raw_rows], dtype=np.float32)
        except ValueError:
            continue
        if np.all(np.isfinite(vals)):
            numeric_cols.append(vals)
            col_names.append(name)

    if len(numeric_cols) < 2:
        raise ValueError(f"Expected at least 2 numeric columns in {csv_path}, found {len(numeric_cols)}")

    data = np.stack(numeric_cols, axis=1)  # [T, C]
    return data, col_names


def lag1_autocorr(arr: np.ndarray) -> np.ndarray:
    """Compute empirical lag-1 autocorrelation per channel."""
    x0 = arr[:-1] - arr[:-1].mean(axis=0, keepdims=True)
    x1 = arr[1:] - arr[1:].mean(axis=0, keepdims=True)
    num = (x0 * x1).sum(axis=0)
    den = np.sqrt((x0**2).sum(axis=0) * (x1**2).sum(axis=0)).clip(min=1e-12)
    return num / den


class RealTemporalSplits:
    """Chronologically split and train-standardized real multivariate time series."""

    def __init__(
        self,
        data: np.ndarray,
        columns: list[str],
        train_frac: float = 0.70,
        val_frac: float = 0.15,
    ):
        n = len(data)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        if n_train < 200 or n_val < 100 or (n - n_train - n_val) < 100:
            raise ValueError(f"Time series too short ({n} rows) for 70/15/15 split")

        self.columns = columns
        self.mean = data[:n_train].mean(axis=0, keepdims=True)
        self.std = data[:n_train].std(axis=0, keepdims=True).clip(min=1e-6)
        norm = (data - self.mean) / self.std

        self.splits: dict[str, np.ndarray] = {
            "train": norm[:n_train].astype(np.float32),
            "val": norm[n_train : n_train + n_val].astype(np.float32),
            "test": norm[n_train + n_val :].astype(np.float32),
        }
        self.rho1_train = lag1_autocorr(self.splits["train"])
        self.rho1_test = lag1_autocorr(self.splits["test"])

    @classmethod
    def from_dataset(cls, name: str, cache_dir: Path) -> "RealTemporalSplits":
        key = name.lower()
        if key == "etth1":
            csv_path = ensure_etth1(cache_dir)
        elif key == "exchange":
            csv_path = ensure_exchange(cache_dir)
        elif key == "weather":
            csv_path = ensure_weather(cache_dir)
        else:
            raise ValueError(f"Unknown built-in dataset '{name}'; choose from etth1, exchange, weather")
        data, cols = load_csv_series(csv_path)
        return cls(data, cols)

    @classmethod
    def from_etth1(cls, cache_dir: Path) -> "RealTemporalSplits":
        return cls.from_dataset("etth1", cache_dir)

    @classmethod
    def from_csv(cls, csv_path: Path) -> "RealTemporalSplits":
        data, cols = load_csv_series(csv_path)
        return cls(data, cols)

    def to_tensor(self, split: str, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(self.splits[split]).to(device=device, dtype=torch.float32)


def sample_real_batch(
    series: torch.Tensor,
    batch: int,
    context: int,
    task_mode: str,
    noise: float,
    min_far_gap: int,
    max_horizon: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a batch of real temporal windows with matched sequential & far queries."""
    device = series.device
    T, C = series.shape
    max_start = T - context - max_horizon
    if max_start < 1:
        raise ValueError(
            f"Split length {T} is too short for context={context} and max_horizon={max_horizon}"
        )

    t0 = torch.randint(0, max_start, (batch,), generator=generator, device=device)
    offsets = torch.arange(context, device=device)
    win_idx = t0[:, None] + offsets[None, :]  # [B, m]

    anchor = t0 + (context - 1)
    t_far = torch.randint(0, T, (batch,), generator=generator, device=device)
    for _ in range(12):
        too_close = (t_far - anchor).abs() < min_far_gap
        if not too_close.any():
            break
        resample = torch.randint(0, T, (int(too_close.sum().item()),), generator=generator, device=device)
        t_far[too_close] = resample

    if task_mode == "real_features":
        d = C
        x_ctx = series[win_idx]  # [B, m, d]
        w = torch.randn(batch, d, generator=generator, device=device) / math.sqrt(d)
        eps = torch.randn(batch, context, generator=generator, device=device)
        y_ctx = (x_ctx * w[:, None, :]).sum(dim=-1) + noise * eps
        task_param = w
    elif task_mode == "real_target":
        x_ctx = series[win_idx, :-1]  # [B, m, C-1]
        y_raw = series[win_idx, -1]   # [B, m]
        signs = torch.where(
            torch.rand(batch, generator=generator, device=device) < 0.5,
            torch.tensor(-1.0, device=device),
            torch.tensor(1.0, device=device),
        )
        mag = 0.5 + torch.rand(batch, generator=generator, device=device)  # U[0.5, 1.5]
        scale = signs * mag
        shift = 0.25 * torch.randn(batch, generator=generator, device=device)
        y_ctx = scale[:, None] * y_raw + shift[:, None]
        if noise > 0:
            y_ctx = y_ctx + noise * torch.randn(batch, context, generator=generator, device=device)
        task_param = torch.stack((scale, shift), dim=-1)  # [B, 2]
    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")

    return x_ctx, y_ctx, t0, t_far, task_param, torch.tensor(x_ctx.shape[-1], device=device)


def query_at_index(
    series: torch.Tensor,
    idx: torch.Tensor,
    task_mode: str,
    task_param: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (x_q, y_clean) at given indices `idx` for the sampled tasks."""
    if task_mode == "real_features":
        x_q = series[idx]  # [B, d]
        y_clean = (x_q * task_param).sum(dim=-1)
    elif task_mode == "real_target":
        x_q = series[idx, :-1]  # [B, C-1]
        y_raw = series[idx, -1]
        scale, shift = task_param[:, 0], task_param[:, 1]
        y_clean = scale * y_raw + shift
    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")
    return x_q, y_clean


def ridge_baselines(
    x_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    x_q: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (full_context_ridge_pred, last_point_persistence_pred) on x_q."""
    dtype = torch.float64
    with torch.autocast(device_type=x_ctx.device.type, enabled=False):
        x = x_ctx.to(dtype)
        y = y_ctx.to(dtype).unsqueeze(-1)
        q = x_q.to(dtype)
        B, m, d = x.shape
        ones_ctx = torch.ones(B, m, 1, device=x.device, dtype=dtype)
        ones_q = torch.ones(B, 1, device=x.device, dtype=dtype)
        x_aug = torch.cat((x, ones_ctx), dim=-1)
        q_aug = torch.cat((q, ones_q), dim=-1)
        xt = x_aug.transpose(1, 2)
        reg = torch.eye(d + 1, device=x.device, dtype=dtype) * max(lam, 1e-6)
        reg[-1, -1] = 1e-6
        w_hat = torch.linalg.solve(xt @ x_aug + reg, xt @ y).squeeze(-1)
        full_pred = (w_hat * q_aug).sum(dim=-1).to(x_ctx.dtype)
        last_pred = y_ctx[:, -1]
    return full_pred, last_pred
