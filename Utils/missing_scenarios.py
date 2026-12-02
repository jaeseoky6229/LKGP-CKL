"""Artificial missing-data scenarios (Fig. 5) and the data of one combination (dataset, scenario, input, seed).

Scenarios (one cell = one mode at one hour):
  exp1a     : one 720 h block (30 days) removed in one mode (first mode; second mode in the example);
              the start is random (seed)
  exp1b     : one 720 h block removed in every mode (independent random start per mode)
  *_p30     : as exp1a / exp1b, plus 30 % of the cells of every mode removed at random from the training data
              (not evaluated)
  exp2_r**  : 24 h bins removed at random per mode, without replacement; 12 / 33 / 52 / 73 % missing
Evaluated cells = removed cells that were observed (natural gaps are neither trained on nor evaluated).

Inputs ("base"): freq_only = without temperature, X = [time]; freq_temp = with temperature, X = [time, temperatures].
The frequencies of every mode are standardized with the mean and standard deviation of its training cells only.
"""
from __future__ import annotations

import numpy as np
import torch

from .data_loader import load_dataset

EXPS = ["exp1a", "exp1a_p30", "exp1b", "exp1b_p30", "exp2_r12", "exp2_r33", "exp2_r52", "exp2_r73"]
BASES = ["freq_only", "freq_temp"]
DATASETS = ["kw51", "z24"]          # datasets of the paper ("all"); "example" = numerical example
EXP1A_MODE = {"kw51": 0, "z24": 0, "example": 1}

BLOCK_H = 720          # block length [cells = hours]
BIN_H = 24             # bin length of exp2
P30_RATIO = 0.30       # training-only removals of the *_p30 scenarios
# exp2: number of usable 24 h bins and of removed bins per mode
#   KW51 q = 5448 = 24 × 227 bins;  Z24 q = 4845 = 24 × 201 bins + 21 cells (never removed);  example q = 24 × 121
EXP2_BINS = {
    "kw51": {"n_bins": 227, "exp2_r12": 28, "exp2_r33": 74, "exp2_r52": 119, "exp2_r73": 165},
    "z24": {"n_bins": 201, "exp2_r12": 25, "exp2_r33": 66, "exp2_r52": 106, "exp2_r73": 146},
    "example": {"n_bins": 121, "exp2_r12": 15, "exp2_r33": 39, "exp2_r52": 63, "exp2_r73": 88},
}


def make_missing_mask(q: int, p: int, exp: str, seed: int, dataset: str):
    """(block_mask, point_mask): evaluated removals and training-only removals (p30), fully determined by the seed."""
    rng = np.random.default_rng(seed)
    block = np.zeros((q, p), dtype=bool)
    point = np.zeros((q, p), dtype=bool)
    if exp in ("exp1a", "exp1a_p30", "exp1b", "exp1b_p30"):
        modes = [EXP1A_MODE[dataset]] if exp.startswith("exp1a") else range(p)
        for ch in modes:
            start = int(rng.integers(0, q - BLOCK_H + 1))
            block[start:start + BLOCK_H, ch] = True
        if exp.endswith("_p30"):
            n = int(round(P30_RATIO * q))
            for ch in range(p):
                point[rng.choice(q, n, replace=False), ch] = True
    elif exp.startswith("exp2"):
        cfg = EXP2_BINS[dataset]
        for ch in range(p):
            for b in rng.choice(cfg["n_bins"], size=cfg[exp], replace=False):
                block[b * BIN_H:(b + 1) * BIN_H, ch] = True
    else:
        raise ValueError(f"unknown scenario {exp!r} (allowed: {EXPS})")
    return block, point


def _zscore(v, mask=None):
    """Mean and population standard deviation of the observed values (std 0 → 1)."""
    v = v[mask] if mask is not None else v
    v = v[np.isfinite(v)]
    if v.size <= 1:
        return 0.0, 1.0
    s = v.std()
    return v.mean(), (s if s > 1e-12 else 1.0)


def prepare_combination(dataset: str, exp: str, base: str, seed: int,
                        device: str = "cpu", dtype: torch.dtype = torch.float64) -> dict:
    """Model inputs and evaluation masks of one combination.

    Returns dict:
        X (q, d), Y (q, p), T (p,), mask_train (q, p)  — torch tensors for the LKGP (Y = 0 at untrained cells)
        Y_true (q, p)      : standardized frequencies, NaN at natural gaps
        mask_eval (q, p)   : evaluated cells (removed ∩ observed);  mask_p30 : training-only removals
        mean, std (p,)     : standardization of every mode (Hz = mean + std × standardized value)
        Y_noise_free (q, p): standardized noise-free frequencies (example only, else None)
        datenum, modes, input_dim, p, q
    """
    raw = load_dataset(dataset)
    F, t = raw["F"], raw["t"]
    q, p = F.shape
    nat = ~np.isnan(F)

    # 1) standardization with all observed cells, then 2) with the training cells (as in the paper runs)
    m0 = np.array([_zscore(F[:, c], nat[:, c])[0] for c in range(p)])
    s0 = np.array([_zscore(F[:, c], nat[:, c])[1] for c in range(p)])
    Z = (F - m0[None, :]) / s0[None, :]
    Z_clean = Z.copy()
    Z_clean[~nat] = 0.0

    block, point = make_missing_mask(q, p, exp, seed, dataset)
    mask_test = (block | point) & nat
    mask_eval = block & nat
    mask_p30 = (point & ~block) & nat
    mask_train = nat & ~mask_test

    Z_true = Z.copy()
    Z_true[~nat] = np.nan
    a = np.zeros(p)
    b = np.ones(p)
    for c in range(p):
        a[c], b[c] = _zscore(Z_true[:, c], mask_train[:, c])
    Y_true = (Z_true - a[None, :]) / b[None, :]
    Y = np.where(nat, (Z_clean - a[None, :]) / b[None, :], 0.0)

    # GP input: standardized time [, standardized temperatures]
    t_ = t.reshape(-1, 1)
    X = (t_ - t_.mean()) / t_.std()
    if base == "freq_temp":
        Tm = raw["temp"]
        sd = Tm.std(axis=0)
        sd[sd < 1e-12] = 1.0
        X = np.concatenate([X, (Tm - Tm.mean(axis=0)[None, :]) / sd[None, :]], axis=1)
    elif base != "freq_only":
        raise ValueError(f"base must be one of {BASES}, got {base!r}")

    return dict(
        X=torch.from_numpy(X).to(dtype=dtype, device=device),
        Y=torch.from_numpy(Y).to(dtype=dtype, device=device),
        T=torch.arange(p, dtype=torch.float64).to(dtype=dtype, device=device),
        mask_train=torch.from_numpy(mask_train).to(device=device),
        Y_true=Y_true, mask_eval=mask_eval, mask_p30=mask_p30, mask_nat=nat,
        mean=m0 + s0 * a, std=s0 * b,
        Y_noise_free=((raw["F_true"] - (m0 + s0 * a)) / (s0 * b)) if "F_true" in raw else None,
        datenum=raw["datenum"], modes=raw["modes"], input_dim=X.shape[1], p=p, q=q,
        dataset=dataset, exp=exp, base=base, seed=int(seed))


def evaluate(d: dict, pred_mean, pred_std=None) -> dict:
    """RMSE / MaxAE on the evaluated cells (standardized and Hz); 95 % coverage and CRPS if pred_std is given."""
    from scipy import stats
    m = d["mask_eval"]
    y = d["Y_true"][m]
    mu = np.asarray(pred_mean, float)[m]
    s = np.broadcast_to(d["std"], d["Y_true"].shape)[m]
    e = mu - y
    r = dict(rmse=float(np.sqrt(np.mean(e ** 2))), maxae=float(np.max(np.abs(e))),
             rmse_hz=float(np.sqrt(np.mean((e * s) ** 2))), maxae_hz=float(np.max(np.abs(e * s))),
             n_eval=int(m.sum()))
    if pred_std is not None:
        sd = np.asarray(pred_std, float)[m]
        z = e / sd
        crps = sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
        r.update(crps=float(np.mean(crps)), coverage95=float(np.mean(np.abs(e) <= 1.959963984540054 * sd)))
    return r
