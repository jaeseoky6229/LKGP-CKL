"""Per-mode observation noise for LKGP (noise_mode="per_mode", used in the paper).

The original LKGP (Latent-Kronecker-GPs/models.py) has one noise variance, σ²I. Here
    Σ_noise = I_q ⊗ diag(σ_1², …, σ_p²).
Outputs are flattened time-major (Y.view(-1), index = t·p + c), so cell i belongs to task i % p and the observed
cells to the tasks (arange(q·p) % p)[idx_valid].

Changes (as a subclass and new classes; the original class is not modified):
  1. marginal likelihood — PerModeGaussianLikelihood adds DiagLinearOperator(σ²[task]) over the observed cells
                           (the AddedDiagLinearOperator preconditioner of linear_operator 0.6.1 supports a
                           non-constant diagonal)
  2. _sample_posterior   — the noise in eps and in H uses the per-cell σ_c
  3. predict             — the predictive std adds the noise variance of each column (task)
Each mode has the floor GreaterThan(noise_floor); the initial value equals the shared-noise model (raw_noise = 0).
noise_mode="shared" does not use this module at all.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from gpytorch.constraints import GreaterThan
from gpytorch.likelihoods.gaussian_likelihood import _GaussianLikelihoodBase
from gpytorch.likelihoods.noise_models import Noise
from linear_operator.operators import (DiagLinearOperator, KroneckerProductLinearOperator,
                                       MaskedLinearOperator, DenseLinearOperator)

from models import LKGP  # noqa: E402 — imported after the wrappers put Latent-Kronecker-GPs on sys.path

NOISE_MODES = ("shared", "per_mode")


class PerTaskNoise(Noise):
    """One σ_c² per task (mode). forward returns the diagonal for the observed (training) cells or all q·p cells."""

    def __init__(self, num_tasks: int, task_idx_train: Tensor, noise_constraint=None):
        super().__init__()
        if noise_constraint is None:
            noise_constraint = GreaterThan(1e-4)
        self.num_tasks = int(num_tasks)
        self.register_parameter("raw_noise", torch.nn.Parameter(torch.zeros(self.num_tasks)))
        self.register_constraint("raw_noise", noise_constraint)
        self.register_buffer("task_idx_train", task_idx_train.long())

    @property
    def noise(self) -> Tensor:
        return self.raw_noise_constraint.transform(self.raw_noise)

    @noise.setter
    def noise(self, value) -> None:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_noise)
        self.initialize(raw_noise=self.raw_noise_constraint.inverse_transform(value))

    def cell_noise(self, n: int) -> Tensor:
        """σ² vector for a cell ordering of length n."""
        if n == self.task_idx_train.numel():
            idx = self.task_idx_train
        elif n % self.num_tasks == 0:
            idx = torch.arange(n, device=self.raw_noise.device) % self.num_tasks
        else:
            raise ValueError(f"PerTaskNoise: number of cells {n} is neither the number of training cells "
                             f"({self.task_idx_train.numel()}) nor a multiple of {self.num_tasks}")
        return self.noise[idx]

    def forward(self, *params: Any, shape: torch.Size | None = None, **kwargs: Any) -> DiagLinearOperator:
        if shape is None:
            p = params[0] if torch.is_tensor(params[0]) else params[0][0]
            shape = p.shape if len(p.shape) == 1 else p.shape[:-1]
        return DiagLinearOperator(self.cell_noise(int(shape[-1])))


class PerModeGaussianLikelihood(_GaussianLikelihoodBase):
    def __init__(self, num_tasks: int, task_idx_train: Tensor, noise_constraint=None):
        super().__init__(noise_covar=PerTaskNoise(num_tasks, task_idx_train, noise_constraint))

    @property
    def noise(self) -> Tensor:
        return self.noise_covar.noise

    @noise.setter
    def noise(self, value) -> None:
        self.noise_covar.noise = value


class LKGPPerMode(LKGP):
    """Same as models.LKGP except for the per-mode noise. forward is unchanged (the likelihood adds the noise)."""

    def predict(self, x: Tensor):
        samples = self._sample_posterior(x)
        f_pred_var, Y_pred_mean = torch.var_mean(samples, dim=0)
        Y_pred_std = torch.sqrt(f_pred_var + self.likelihood.noise_covar.cell_noise(f_pred_var.shape[-1]))
        return Y_pred_mean, Y_pred_std

    # copy of models.LKGP._sample_posterior; only the two noise terms (eps, noise_covar) are per mode
    def _sample_posterior(self, x: Tensor, n_samples: int = 64):
        X_train: Tensor = self.train_inputs[0]
        Y_train: Tensor = self.train_targets
        n_train_full = X_train.shape[-2] * self.T.shape[-1]
        n_train = Y_train.shape[-1]
        n_test = x.shape[-2] * self.T.shape[-1]

        eps_base = torch.randn(n_samples, n_train, dtype=x.dtype, device=x.device)
        w_train = torch.randn(n_samples, n_train_full, dtype=x.dtype, device=x.device)
        w_test = torch.randn(n_samples, n_test, dtype=x.dtype, device=x.device)

        noise_train = self.likelihood.noise_covar.cell_noise(n_train)      # (n_train,) σ²_{c(i)}
        eps = torch.sqrt(noise_train) * eps_base

        K_T = self.task_covar_module(self.T.unsqueeze(-1))

        m_train = self.mean_module(X_train).view(-1)[self.idx_valid]

        K_train_train_X = self.data_covar_module(X_train)
        L_train_train_X = K_train_train_X.cholesky(upper=False)
        L_T = K_T.cholesky(upper=False)

        L_train_train = KroneckerProductLinearOperator(L_train_train_X, L_T)

        f_prior_train = L_train_train @ w_train.unsqueeze(-1)
        f_prior_train = m_train + f_prior_train.squeeze(-1)[..., self.idx_valid]

        K_train_train = KroneckerProductLinearOperator(K_train_train_X, K_T)
        K_train_train = MaskedLinearOperator(
            K_train_train,
            row_mask=self.idx_valid,
            col_mask=self.idx_valid,
        )
        noise_covar = DiagLinearOperator(noise_train.to(dtype=x.dtype, device=x.device))
        H = K_train_train + noise_covar

        v: Tensor = self.train_targets - (f_prior_train + eps)
        H_inv_v = torch.zeros(n_samples, n_train_full, dtype=x.dtype, device=x.device)
        H_inv_v[..., self.idx_valid] = H.solve(v.unsqueeze(-1)).squeeze(-1)

        m_test = self.mean_module(x).view(-1)

        K_train_test_X: DenseLinearOperator = self.data_covar_module(
            X_train, x
        ).evaluate_kernel()
        K_test_test_X: DenseLinearOperator = self.data_covar_module(x).evaluate_kernel()

        L_train_test_X = L_train_train_X.solve_triangular(
            K_train_test_X.to_dense(), upper=False
        )
        L_test_test_X = (
            K_test_test_X - L_train_test_X.transpose(-2, -1) @ L_train_test_X
        ).cholesky(upper=False)

        L_test_train = KroneckerProductLinearOperator(
            L_train_test_X.transpose(-2, -1), L_T
        )

        L_test_test = KroneckerProductLinearOperator(L_test_test_X, L_T)

        f_prior_test = L_test_train @ w_train.unsqueeze(-1)
        f_prior_test = f_prior_test + L_test_test @ w_test.unsqueeze(-1)
        f_prior_test = m_test + f_prior_test.squeeze(-1)

        K_train_test = KroneckerProductLinearOperator(K_train_test_X, K_T)
        samples = K_train_test.transpose(-2, -1) @ H_inv_v.unsqueeze(-1)
        samples = samples + f_prior_test.unsqueeze(-1)
        return samples.squeeze(-1)


def build_lkgp_permode(X: Tensor, Y_train: Tensor, T: Tensor, data_kernel, task_kernel,
                       noise_floor: float):
    """Y_train: (q, p) with NaN for missing cells. Returns (model, likelihood); the caller moves them to dtype/device."""
    p = int(T.shape[0])
    idx_valid = ~torch.isnan(Y_train.reshape(-1))
    task_idx = (torch.arange(idx_valid.numel(), device=idx_valid.device) % p)[idx_valid]
    likelihood = PerModeGaussianLikelihood(p, task_idx, noise_constraint=GreaterThan(noise_floor))
    model = LKGPPerMode(X, Y_train, T, data_kernel, task_kernel, likelihood)
    return model, likelihood
