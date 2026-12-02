"""LKGP-CKL: overall procedure of the proposed method (Fig. 4 of the paper).

  Step 1  CKL kernel search : best-first tree search over sums and products of 7 base kernels
                              (SE, RQ, ME3, ME5, LIN, CON, PER), depth ≤ 3, scored by BIC   → ckl_search.py
  Step 2  Rank selection    : rank R = 1, …, p of the mode-correlation matrix B, same BIC    → rank_selector.py
  Step 3  Final fit         : LKGP with the selected kernel and rank, one noise variance per mode
                                                                                   → lkgp_fit.py, lkgp_permode.py
  Step 4  Imputation        : predictive mean and standard deviation at every cell

BIC = 2 · NLL + k · ln n, with the NLL averaged over 5 fixed random probe sets at the final parameters (bic_eval.py).

impute()                 : steps 1–4 on a frequency matrix with missing values (for your own data)
search_kernel_and_rank() : steps 1–2,  fit_predict(): steps 3–4  (used by Main_Run_LKGP_CKL.py)
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .ckl_search import ckl_search, make_base_kernels, KernelExpr
from .gp_restart_utils import restart_seed
from .lkgp_fit import fit_eval_lkgp, fit_eval_lkgp_with_restarts
from .rank_selector import select_rank_by_bic

# Settings of the paper
SEARCH_EPOCHS = 80        # Adam epochs per candidate (kernel search and rank selection)
MAX_DEPTH = 3             # maximum depth of the kernel search
FINAL_EPOCHS = 100        # Adam epochs of the final fit
LR = 0.1                  # Adam learning rate
NOISE_MODE = "per_mode"   # one noise variance per mode, σ² ≥ 0.01 (standardized units)
BIC_EVAL = "final_probe"  # NLL of the BIC: mean over 5 probe seeds at the final parameters


def setup_torch(device: str = "cuda", threads: int = 16):
    """Numerical settings of the paper: float64, TF32 off. Returns the dtype."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(threads)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available. Use device='cpu' (much slower).")
        torch.cuda.set_per_process_memory_fraction(0.95)
    return torch.float64


def kernel_from_name(name: str, input_dim: int) -> KernelExpr:
    """Rebuild a kernel expression from its name, e.g. "((RQ*CON)+SE)"."""
    base = {b.name: b for b in make_base_kernels(input_dim)}

    def parse(s):
        s = s.strip()
        if s in base:
            return base[s]
        if s.startswith("(") and s.endswith(")"):
            depth = 0
            for i, ch in enumerate(s):
                depth += (ch == "(") - (ch == ")")
                if depth == 0:
                    if i == len(s) - 1:
                        return parse(s[1:-1])
                    break
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += (s[i] == ")") - (s[i] == "(")
            if depth == 0 and s[i] in "+*":
                left, right = parse(s[:i]), parse(s[i + 1:])
                return left + right if s[i] == "+" else left * right
        raise ValueError(f"cannot parse kernel name {s!r}")

    return parse(name)


def search_kernel_and_rank(X, Y, T, mask_train, seed: int = 0, device: str = "cuda",
                           dtype=torch.float64, verbose: bool = False) -> dict:
    """Steps 1–2: CKL kernel search and rank selection on the training cells.

    Every candidate is trained with the same random seed, so that all candidates are compared with the same random
    probe vectors of the log-determinant estimate.
    Returns dict(kernel=KernelExpr, kernel_name, rank, search_sec, rank_sec).
    """
    p = int(T.shape[0])
    s = restart_seed(seed, 0)

    def fit_eval(kernel_expr):                      # one candidate: LKGP fit(k, R = p) → (NLL, n, k)
        torch.manual_seed(s)
        nll, n_obs, n_params, _ = fit_eval_lkgp(
            X, Y, T, mask_train, data_kernel=kernel_expr.build(), rank=p,
            n_epochs=SEARCH_EPOCHS, lr=LR, device=device, dtype=dtype,
            noise_mode=NOISE_MODE, bic_eval=BIC_EVAL)
        if verbose:
            print(f"    {kernel_expr.name:<28s} BIC = {2 * nll + n_params * np.log(max(n_obs, 1)):.1f}")
        return nll, n_obs, n_params

    t0 = time.monotonic()
    kernel, _ = ckl_search(fit_eval_fn=fit_eval, base_kernels=make_base_kernels(int(X.shape[1])),
                           max_depth=MAX_DEPTH, early_stop_no_improve=True, verbose=False)
    t1 = time.monotonic()
    rank, _ = select_rank_by_bic(X=X, Y_full=Y, T=T, mask=mask_train, data_kernel_builder=kernel.builder,
                                 n_epochs=SEARCH_EPOCHS, lr=LR, device=device, dtype=dtype, verbose=verbose,
                                 seed=s, noise_mode=NOISE_MODE, bic_eval=BIC_EVAL)
    return dict(kernel=kernel, kernel_name=kernel.name, rank=int(rank),
                search_sec=t1 - t0, rank_sec=time.monotonic() - t1)


def fit_predict(X, Y, T, mask_train, kernel: KernelExpr, rank: int, seed: int = 0, device: str = "cuda",
                dtype=torch.float64):
    """Steps 3–4: final fit with the selected kernel and rank → predictive mean and std (q, p), standardized."""
    q, p = int(X.shape[0]), int(T.shape[0])
    mean, std, *_ = fit_eval_lkgp_with_restarts(
        X, Y, T, mask_train, kernel_expr=kernel, rank=rank, n_epochs=FINAL_EPOCHS, lr=LR,
        n_restarts=1, restart_seed_base=seed, device=device, dtype=dtype,
        return_predictions=True, noise_mode=NOISE_MODE)
    return (mean.reshape(q, p).detach().cpu().numpy(), std.reshape(q, p).detach().cpu().numpy())


def impute(F, time_stamps, temperature=None, kernel: str = None, rank: int = None, seed: int = 0,
           device: str = "cuda", verbose: bool = False) -> dict:
    """Impute the missing natural frequencies of one structure with LKGP-CKL (steps 1–4).

    Args:
        F            : (q, p) natural frequencies of p modes at q time steps, NaN = missing
        time_stamps  : (q,) time of each row (any unit, e.g. hours or MATLAB datenum)
        temperature  : optional (q, k) fully observed temperatures as additional GP inputs
        kernel, rank : skip the search and use this kernel name (e.g. "((RQ*CON)+SE)") and rank
    Returns dict:
        mean, std (q, p) : predictive mean and standard deviation in the units of F (std includes the noise)
        kernel, rank     : selected (or given) kernel name and rank
    """
    dtype = setup_torch(device)
    F = np.asarray(F, dtype=np.float64)
    obs = np.isfinite(F)
    m = np.array([F[obs[:, c], c].mean() for c in range(F.shape[1])])
    s = np.array([F[obs[:, c], c].std() for c in range(F.shape[1])])
    s[s < 1e-12] = 1.0
    Y = np.where(obs, (F - m) / s, 0.0)
    t = np.asarray(time_stamps, dtype=np.float64).reshape(-1, 1)
    X = (t - t.mean()) / t.std()
    if temperature is not None:
        Tm = np.asarray(temperature, dtype=np.float64).reshape(len(t), -1)
        sd = Tm.std(axis=0)
        sd[sd < 1e-12] = 1.0
        X = np.concatenate([X, (Tm - Tm.mean(axis=0)) / sd], axis=1)
    to = lambda a: torch.from_numpy(a).to(dtype=dtype, device=device)  # noqa: E731
    Xt, Yt, Tt = to(X), to(Y), to(np.arange(F.shape[1], dtype=np.float64))
    mask = torch.from_numpy(obs).to(device=device)

    if kernel is None or rank is None:
        sel = search_kernel_and_rank(Xt, Yt, Tt, mask, seed=seed, device=device, dtype=dtype, verbose=verbose)
        k_expr, rank = sel["kernel"], sel["rank"]
    else:
        k_expr = kernel_from_name(kernel, X.shape[1])
    mu, sd = fit_predict(Xt, Yt, Tt, mask, k_expr, int(rank), seed=seed, device=device, dtype=dtype)
    return dict(mean=m + s * mu, std=s * sd, kernel=k_expr.name, rank=int(rank))
