"""Rank selection of the ICM task covariance B (IndexKernel) by BIC.

An LKGP is trained for every rank r ∈ {1, …, p} with the time kernel selected by the CKL search;
the rank with the smallest BIC is returned.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import gpytorch
import torch

from .gp_restart_utils import raise_if_cuda_dead
from .lkgp_fit import fit_eval_lkgp


class AllRanksFailed(RuntimeError):
    """All rank candidates failed → the run of LKGP-CKL fails.
    history holds the failure of each rank."""

    def __init__(self, msg: str, history: list):
        super().__init__(msg)
        self.history = history


def _bic(nll: float, n_obs: int, n_params: int) -> float:
    return 2.0 * nll + n_params * math.log(max(n_obs, 1))


def select_rank_by_bic(
    X: torch.Tensor,
    Y_full: torch.Tensor,
    T: torch.Tensor,
    mask: torch.Tensor,
    data_kernel_builder,             # callable: () -> kernel (a fresh kernel for every rank)
    rank_candidates: Optional[List[int]] = None,
    n_epochs: int = 100,
    lr: float = 0.1,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
    progress_cb=None,
    seed: Optional[int] = None,
    noise_mode: str = "shared",
    bic_eval: str = "last_loss",
    record: Optional[list] = None,
) -> Tuple[int, List[dict]]:
    """Select the ICM rank by BIC.

    Args:
        seed                : if given, torch.manual_seed(seed) right before each rank is trained, so that all ranks
                              are evaluated with the same random probes (fair comparison, reproducible).
        data_kernel_builder : callable returning a fresh kernel for each rank (e.g. KernelExpr.builder)
        rank_candidates     : default [1, 2, ..., p]
        progress_cb         : called as (rank, bic or None) after each rank
        noise_mode, bic_eval: passed to fit_eval_lkgp (paper: "per_mode", "final_probe")
        record              : if a list is given, the bic_info of each rank (+ rank, failure info) is appended

    Returns:
        best_rank : rank with the smallest BIC
        history   : BIC of each rank; failed ranks carry error / error_type

    A failed rank is skipped (like a failed kernel candidate). If all ranks fail, AllRanksFailed is raised.
    """
    p = int(T.shape[0])
    if rank_candidates is None:
        rank_candidates = list(range(1, p + 1))
    rank_candidates = [r for r in rank_candidates if 1 <= r <= p]

    history = []
    best_rank = rank_candidates[0]
    best_bic = float("inf")

    if verbose:
        print(f"  [Rank] testing ranks {rank_candidates} for ICM (p={p})...")

    for r in rank_candidates:
        try:
            if seed is not None:
                torch.manual_seed(seed)
            data_kernel = data_kernel_builder()
            info = {} if record is not None else None
            nll, n_obs, n_params, used_jitter = fit_eval_lkgp(
                X, Y_full, T, mask,
                data_kernel=data_kernel,
                rank=r,
                n_epochs=n_epochs, lr=lr,
                device=device, dtype=dtype,
                return_predictions=False, verbose=False,
                noise_mode=noise_mode, bic_eval=bic_eval, bic_info=info,
            )
            bic = _bic(nll, n_obs, n_params)
            if record is not None:
                record.append(dict(info, rank=r, nll=nll, bic=bic, failed=False))
            history.append({"rank": r, "bic": bic, "nll": nll,
                            "n_obs": n_obs, "n_params": n_params})
            if verbose:
                print(f"     rank={r:2d}  BIC={bic:>12.2f}  NLL={nll:>10.2f}  params={n_params}")
            if bic < best_bic:
                best_bic, best_rank = bic, r
            if progress_cb is not None:
                progress_cb(r, bic)
        except Exception as e:
            raise_if_cuda_dead(e)       # a broken GPU stops the process instead of skipping the rank
            if verbose:
                print(f"     rank={r:2d}  FAILED: {type(e).__name__}: {e}")
            history.append({"rank": r, "bic": float("inf"), "error": str(e),
                            "error_type": type(e).__name__})
            if record is not None:
                record.append(dict(rank=r, failed=True, error_type=type(e).__name__,
                                   error=" ".join(str(e).split())[:300]))
            if progress_cb is not None:
                progress_cb(r, None)

    if best_bic == float("inf"):
        raise AllRanksFailed(f"all {len(rank_candidates)} rank candidates failed", history)

    if verbose:
        print(f"  [Rank] BEST rank = {best_rank}  (BIC={best_bic:.2f})")

    return best_rank, history
