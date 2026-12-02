"""Compositional Kernel Learning (CKL) — best-first kernel search with BIC.

Reference: S.-S. Jin (2021), "Accelerating Gaussian process surrogate modeling using compositional kernel learning
and multi-stage sampling framework", Applied Soft Computing (following Duvenaud et al., 2013).

The time kernel of LKGP (data covariance) is built from 7 base kernels by sums and products.

Best-first (greedy) search:
  depth 1 : the 7 base kernels alone → the one with the smallest BIC
  depth 2 : best ⊕ base_i, ⊕ ∈ {+, ×} → 14 candidates → smallest BIC
  depth 3 : the same again
The search stops early when the best BIC of a depth does not improve on the previous depth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import gpytorch
import numpy as np
import torch
from gpytorch.kernels import (
    ConstantKernel,
    LinearKernel,
    MaternKernel,
    PeriodicKernel,
    ProductKernel,
    RBFKernel,
    RQKernel,
    ScaleKernel,
)
from linear_operator import to_dense

from .gp_restart_utils import raise_if_cuda_dead


class AllCandidatesFailed(RuntimeError):
    """All depth-1 candidates failed — the kernel search of this combination failed (recorded as a failed run)."""


class DenseProductKernel(ProductKernel):
    """Product kernel computed as the element-wise product of the dense n × n factor matrices.

    When neither factor is dense (e.g. the low-rank LIN kernel, or a sum containing LIN such as (ME3+LIN)*LIN),
    GPyTorch's ProductKernel builds a MulLinearOperator that assembles the product from root decompositions of the
    factors at every CG matrix-vector product. With exact (Cholesky) roots — which the CG settings of Lin et al.
    (covar_root_decomposition=False) enforce — the intermediate tensors are n × n × (number of vectors), i.e. O(n³)
    memory; with Lanczos roots the memory is small but the product is approximate.

    Here both factors are first made dense and multiplied element-wise: the same matrix without approximation and with
    O(n²) memory. The solver, CG settings and jitter are unchanged; for two dense factors GPyTorch computes the
    product the same way. Diagonal requests and cross-covariances (x1 ≠ x2) use the default behaviour.
    """

    def forward(self, x1, x2, diag: bool = False, **params):
        if diag or not torch.equal(x1, x2):
            return super().forward(x1, x2, diag=diag, **params)
        res = to_dense(self.kernels[0](x1, x2, **params))
        for kern in self.kernels[1:]:
            res = res * to_dense(kern(x1, x2, **params))
        return res


# -----------------------------------------------------------------------------
# Kernel expression — name + builder closure (to track the search tree)
# -----------------------------------------------------------------------------
@dataclass
class KernelExpr:
    """Lazy kernel expression; a new kernel instance is built for every fit."""
    name: str
    builder: Callable[[], gpytorch.kernels.Kernel]
    depth: int = 1

    def __add__(self, other: "KernelExpr") -> "KernelExpr":
        return KernelExpr(
            name=f"({self.name}+{other.name})",
            builder=lambda s=self.builder, o=other.builder: s() + o(),
            depth=max(self.depth, other.depth) + 1,
        )

    def __mul__(self, other: "KernelExpr") -> "KernelExpr":
        return KernelExpr(
            name=f"({self.name}*{other.name})",
            # instead of GPyTorch's s() * o() (ProductKernel) — see DenseProductKernel
            builder=lambda s=self.builder, o=other.builder: DenseProductKernel(s(), o()),
            depth=max(self.depth, other.depth) + 1,
        )

    def build(self) -> gpytorch.kernels.Kernel:
        return self.builder()


# -----------------------------------------------------------------------------
# The 7 base kernels of Jin (2021): SE, RQ, ME3 (Matérn 3/2), ME5 (Matérn 5/2), LIN, CON, PER.
# -----------------------------------------------------------------------------
def make_base_kernels(input_dim: int = 1) -> List[KernelExpr]:
    """The 7 base kernels for an input of dimension input_dim.

    With X = [time | temperature] (input_dim = 2) the SE / RQ / Matérn / PER kernels use ARD (one lengthscale per
    input dimension); LIN and CON handle several dimensions natively.
    """
    d = int(input_dim)
    return [
        KernelExpr("SE",  lambda d=d: ScaleKernel(RBFKernel(ard_num_dims=d))),
        KernelExpr("RQ",  lambda d=d: ScaleKernel(RQKernel(ard_num_dims=d))),
        KernelExpr("ME3", lambda d=d: ScaleKernel(MaternKernel(nu=1.5, ard_num_dims=d))),
        KernelExpr("ME5", lambda d=d: ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))),
        KernelExpr("LIN", lambda: ScaleKernel(LinearKernel())),
        KernelExpr("CON", lambda: ConstantKernel()),
        KernelExpr("PER", lambda d=d: ScaleKernel(PeriodicKernel(ard_num_dims=d))),
    ]


def _base_kernels() -> List[KernelExpr]:
    return make_base_kernels(1)


BASE_KERNELS = make_base_kernels(1)


# -----------------------------------------------------------------------------
# BIC
# -----------------------------------------------------------------------------
def _compute_bic(neg_log_likelihood: float, n_observed: int, n_params: int) -> float:
    """BIC = 2 * NLL + n_params * log(n_observed), with NLL = -mll * n_observed (GPyTorch's mll is per data point)."""
    return 2.0 * neg_log_likelihood + n_params * math.log(max(n_observed, 1))


def _count_kernel_params(model: torch.nn.Module) -> int:
    """Number of trainable hyperparameters (including the likelihood noise)."""
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n


# -----------------------------------------------------------------------------
# CKL search
# -----------------------------------------------------------------------------
def ckl_search(
    fit_eval_fn: Callable[[KernelExpr], Tuple[float, int, int]],
    base_kernels: Optional[List[KernelExpr]] = None,
    max_depth: int = 3,
    early_stop_no_improve: bool = True,
    verbose: bool = True,
    on_fail: Optional[Callable[[int, str, BaseException], None]] = None,
) -> Tuple[KernelExpr, List[dict]]:
    """Best-first compositional kernel search.

    Args:
        fit_eval_fn : (kernel_expr) -> (neg_log_likelihood, n_observed, n_params);
                      trains an LKGP with kernel_expr as its time kernel and returns the NLL
        base_kernels: default: the 7 base kernels (SE, RQ, ME3, ME5, LIN, CON, PER)
        max_depth   : maximum depth (default 3)
        early_stop_no_improve: stop when the best BIC does not improve with depth
        on_fail     : called as (depth, candidate name, exception) when a candidate fails; the failed candidate is
                      skipped, the callback records it

    Raises:
        AllCandidatesFailed : all depth-1 candidates failed

    Returns:
        best_kernel_expr : the selected kernel
        history          : best candidate and BICs of each depth (for reporting)
    """
    if base_kernels is None:
        base_kernels = BASE_KERNELS

    history: List[dict] = []
    best_global: Optional[KernelExpr] = None
    best_global_bic: float = float("inf")

    # ---- Depth 1 ----
    if verbose:
        print(f"  [CKL d=1] testing {len(base_kernels)} base kernels...")
    candidates_d1 = list(base_kernels)
    cand_results = []
    for cand in candidates_d1:
        try:
            nll, n_obs, n_params = fit_eval_fn(cand)
            bic = _compute_bic(nll, n_obs, n_params)
            cand_results.append((cand, bic, nll, n_params))
            if verbose:
                print(f"     {cand.name:6s}  BIC={bic:>12.2f}  NLL={nll:>10.2f}  params={n_params}")
        except Exception as e:
            raise_if_cuda_dead(e)       # a broken GPU stops the process instead of skipping the candidate
            if on_fail is not None:
                on_fail(1, cand.name, e)
            if verbose:
                print(f"     {cand.name:6s}  FAILED: {type(e).__name__}: {e}")
            continue

    if not cand_results:
        raise AllCandidatesFailed(f"All {len(candidates_d1)} depth-1 candidates failed.")

    cand_results.sort(key=lambda x: x[1])  # by BIC
    best_d, best_d_bic, _, _ = cand_results[0]
    best_global, best_global_bic = best_d, best_d_bic
    history.append({
        "depth": 1,
        "best_name": best_d.name,
        "best_bic": best_d_bic,
        "all_results": [(c.name, b) for c, b, _, _ in cand_results],
    })
    if verbose:
        print(f"  [CKL d=1] BEST: {best_d.name}  BIC={best_d_bic:.2f}")

    # ---- Depth 2, 3, ... ----
    current = best_d
    for depth in range(2, max_depth + 1):
        candidates = []
        for base in base_kernels:
            candidates.append(current + base)
            candidates.append(current * base)

        if verbose:
            print(f"  [CKL d={depth}] testing {len(candidates)} candidates "
                  f"on top of {current.name}...")

        cand_results = []
        for cand in candidates:
            try:
                nll, n_obs, n_params = fit_eval_fn(cand)
                bic = _compute_bic(nll, n_obs, n_params)
                cand_results.append((cand, bic, nll, n_params))
                if verbose:
                    print(f"     {cand.name:50s}  BIC={bic:>12.2f}")
            except Exception as e:
                raise_if_cuda_dead(e)
                if on_fail is not None:
                    on_fail(depth, cand.name, e)
                if verbose:
                    print(f"     {cand.name:50s}  FAILED: {type(e).__name__}")
                continue

        if not cand_results:
            if verbose:
                print(f"  [CKL d={depth}] all FAILED, stop.")
            break

        cand_results.sort(key=lambda x: x[1])
        best_d, best_d_bic, _, _ = cand_results[0]
        history.append({
            "depth": depth,
            "best_name": best_d.name,
            "best_bic": best_d_bic,
            "all_results": [(c.name, b) for c, b, _, _ in cand_results],
        })

        if best_d_bic < best_global_bic:
            best_global, best_global_bic = best_d, best_d_bic
            current = best_d
            if verbose:
                print(f"  [CKL d={depth}] BEST: {best_d.name}  BIC={best_d_bic:.2f}  (improved)")
        else:
            if verbose:
                print(f"  [CKL d={depth}] BEST: {best_d.name}  BIC={best_d_bic:.2f}  (no improve)")
            if early_stop_no_improve:
                break
            current = best_d  # continue from the best of this depth

    if verbose:
        print(f"  [CKL] FINAL BEST: {best_global.name}  BIC={best_global_bic:.2f}")

    return best_global, history
