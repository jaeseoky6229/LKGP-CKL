"""LKGP fit(k, R): train an LKGP with a time kernel k and a rank R of the mode-correlation matrix (Fig. 2).

Used by the CKL search (every candidate kernel), the rank selection (every rank) and the final fit of LKGP-CKL.
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch
import gpytorch
from gpytorch.constraints import GreaterThan
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.kernels import IndexKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from linear_operator.utils.errors import NotPSDError


# Noise floor (GPyTorch noise = σ², standardized units): σ ≥ 0.1, i.e. σ² ≥ 0.01, a conservative lower bound for
# the measurement / identification noise of natural frequencies. The same floor is used by all GP wrappers.
DEFAULT_NOISE_FLOOR: float = 0.01

# LKGP class of Lin et al. (2025). Their models.py imports computation_aware_gp, which is not needed here → stub
_LKGP_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),   # Utils/Latent-Kronecker-GPs
    "Latent-Kronecker-GPs",
)
if _LKGP_DIR not in sys.path:
    sys.path.insert(0, _LKGP_DIR)

import types as _types
if "computation_aware_gp" not in sys.modules:
    _stub = _types.ModuleType("computation_aware_gp")
    class _Unused:
        def __init__(self, *a, **k):
            raise RuntimeError("CaGP stubbed in this env.")
    _stub.ComputationAwareGP = _Unused
    _stub.ComputationAwareELBO = _Unused
    _stub.CaGPKernelLCBench = _Unused
    _stub.CaGPKernelNGCD = _Unused
    sys.modules["computation_aware_gp"] = _stub

from models import LKGP  # noqa: E402

from .gp_restart_utils import (restart_seed, perturb_hyperparameters, is_finite_loss,
                               NonFiniteLoss, stage, report_param_dtype, raise_if_cuda_dead)


def fit_eval_lkgp(
    X: torch.Tensor,
    Y_full: torch.Tensor,
    T: torch.Tensor,
    mask: torch.Tensor,
    data_kernel: gpytorch.kernels.Kernel,
    rank: Optional[int] = None,
    n_epochs: int = 100,
    lr: float = 0.1,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    return_predictions: bool = False,
    verbose: bool = False,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    noise_mode: str = "shared",
    bic_eval: str = "last_loss",
    bic_info: Optional[dict] = None,
):
    """Train an LKGP with time kernel data_kernel and an ICM task kernel of the given rank; return the NLL,
    the number of observations and parameters (and the predictions).

    noise_mode : "shared" (σ²I) | "per_mode" (σ_c² per mode, Utils/lkgp_permode.py; paper)
    bic_eval   : definition of the returned NLL. "last_loss" (last training loss × n) |
                 "final_probe" (mean NLL over 5 common probe seeds at the final parameters, Utils/bic_eval.py; paper)
    bic_info   : if a dict is given, it is filled with the per-probe NLLs, last-loss NLL, noise and floor flags

    GPyTorch default jitter, no retries. A failure (NotPSDError, NaN loss, ...) raises: in the CKL search the
    candidate is skipped, in the final fit the run is recorded as failed.

    Args:
        rank : IndexKernel rank (None = full rank p)
        return_predictions : also return (mean, std)

    Returns:
        if return_predictions:
            (Y_pred_mean (q*p,), Y_pred_std (q*p,), final_nll, n_observed, n_params, None)
        else:
            (final_nll, n_observed, n_params, None)
        The last element (formerly the jitter used) is always None.
    """
    p = int(T.shape[0])
    if rank is None:
        rank = p
    rank = max(1, min(rank, p))

    Y_train = Y_full.clone().contiguous()
    Y_train[~mask] = float("nan")
    X = X.contiguous()
    T = T.contiguous()

    # data_kernel must be a fresh kernel instance (built by the caller)
    task_kernel = IndexKernel(num_tasks=p, rank=rank)
    if noise_mode == "shared":
        likelihood = GaussianLikelihood(noise_constraint=GreaterThan(noise_floor))
        model = LKGP(X, Y_train, T, data_kernel, task_kernel, likelihood)
    elif noise_mode == "per_mode":
        from .lkgp_permode import build_lkgp_permode
        model, likelihood = build_lkgp_permode(X, Y_train, T, data_kernel, task_kernel, noise_floor)
    else:
        raise ValueError(f"noise_mode={noise_mode!r}")
    model = model.to(dtype=dtype, device=device)
    report_param_dtype(model, "LKGP-CKL")
    mll = ExactMarginalLogLikelihood(likelihood, model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_obs = Y_train.view(-1)[model.idx_valid]

    try:
        with model.context_manager():
            with stage("train"):
                model.train()
                last_loss = float("nan")
                for epoch in range(n_epochs):
                    opt.zero_grad()
                    output = model(X)
                    loss = -mll(output, y_obs)
                    loss.backward()
                    opt.step()
                    last_loss = loss.item()
                    if verbose and (epoch + 1) % 25 == 0:
                        print(f"      [LKGP-fit] ep{epoch+1}/{n_epochs} loss={last_loss:.4f}")
                if not is_finite_loss(last_loss):
                    raise NonFiniteLoss(f"non-finite final loss: {last_loss}")

                n_obs = int(y_obs.numel())
                nll = last_loss * n_obs           # mll is per data point → total NLL
                n_params = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
                if bic_eval != "last_loss" or bic_info is not None:
                    info = _bic_eval_lkgp(model, likelihood, X, y_obs, bic_eval,
                                          {} if bic_info is None else bic_info,
                                          nll, n_obs, n_params, noise_floor)
                    if bic_eval == "final_probe":
                        nll = info["nll_mean"]

            if return_predictions:
                with stage("predict"):
                    model.eval()
                    with torch.no_grad():
                        pmean, pstd = model.predict(X)
                return pmean, pstd, nll, n_obs, n_params, None
        return nll, n_obs, n_params, None
    finally:
        del model, likelihood, mll, opt
        if device == "cuda":
            torch.cuda.empty_cache()


def _bic_eval_lkgp(model, likelihood, X, y_obs, bic_eval, info, last_nll, n_obs, n_params,
                   noise_floor):
    """NLL evaluation for bic_eval="final_probe" and the record; random states are preserved (Utils/bic_eval.py)."""
    from .bic_eval import BIC_EVAL_MODES, EVAL_PROBE_SEEDS, probe_nll, noise_values, floor_active
    if bic_eval not in BIC_EVAL_MODES:
        raise ValueError(f"bic_eval={bic_eval!r}")
    if bic_eval == "final_probe":
        with stage("bic_eval"):
            nlls = probe_nll(model, likelihood, X, y_obs, model.context_manager, EVAL_PROBE_SEEDS)
        if not all(is_finite_loss(v) for v in nlls):
            raise NonFiniteLoss(f"non-finite probe NLL: {nlls}")
        info.update(probe_seeds=list(EVAL_PROBE_SEEDS), nll_probes=nlls,
                    nll_mean=float(sum(nlls) / len(nlls)))
    nz = noise_values(likelihood)
    info.update(bic_eval=bic_eval, last_loss_nll=float(last_nll), n_obs=n_obs, n_params=n_params,
                noise=nz, noise_floor_active=floor_active(nz, noise_floor))
    return info


# -----------------------------------------------------------------------------
# Multi-restart version
# -----------------------------------------------------------------------------
def fit_eval_lkgp_with_restarts(
    X: torch.Tensor,
    Y_full: torch.Tensor,
    T: torch.Tensor,
    mask: torch.Tensor,
    kernel_expr,                          # KernelExpr — .build() for every restart
    rank: Optional[int] = None,
    n_epochs: int = 100,
    lr: float = 0.1,
    n_restarts: int = 5,
    restart_seed_base: int = 0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    return_predictions: bool = False,
    verbose: bool = False,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    noise_mode: str = "shared",
):
    """LKGP-CKL with n_restarts independent restarts; the restart with the best training NLL is kept.

    The paper uses n_restarts=1 (seed restart_seed(restart_seed_base, 0)). If all restarts fail, the last exception is
    raised so that its type (e.g. NotPSDError) is recorded.

    Args:
        kernel_expr     : KernelExpr (fresh kernel via build() for every restart)
        n_restarts      : number of restarts (default 5; paper: 1)
        restart_seed_base: base seed (the experiment seed)

    Returns:
        Same shape as fit_eval_lkgp's return.
    """
    best_nll = float("inf")
    best_result = None
    last_err: Optional[BaseException] = None

    for r in range(n_restarts):
        rseed = restart_seed(restart_seed_base, r)
        torch.manual_seed(rseed)

        # Fresh kernel for this restart
        data_kernel = kernel_expr.build()

        try:
            result = fit_eval_lkgp(
                X=X, Y_full=Y_full, T=T, mask=mask,
                data_kernel=data_kernel,
                rank=rank,
                n_epochs=n_epochs, lr=lr,
                device=device, dtype=dtype,
                return_predictions=return_predictions,
                verbose=False,
                noise_floor=noise_floor,
                noise_mode=noise_mode,
            )

            # Unpack NLL
            if return_predictions:
                pmean, pstd, nll, n_obs, n_params, jitter = result
            else:
                nll, n_obs, n_params, jitter = result

            if verbose:
                print(f"    [LKGP-CKL restart {r}] NLL={nll:.4f}")

            if is_finite_loss(nll) and nll < best_nll:
                best_nll = nll
                best_result = result

        except Exception as e:
            raise_if_cuda_dead(e)
            last_err = e
            if verbose:
                print(f"    [LKGP-CKL restart {r}] FAILED: {type(e).__name__}: {e}")
            continue

    if best_result is None:
        if last_err is not None:
            raise last_err
        raise NonFiniteLoss(f"All {n_restarts} LKGP-CKL restarts gave non-finite NLL "
                            f"(kernel={kernel_expr.name}).")

    if verbose:
        print(f"    [LKGP-CKL] best NLL={best_nll:.4f}")

    if device == "cuda":
        torch.cuda.empty_cache()
    return best_result
