"""NLL for the BIC, evaluated at the final parameters with common probe seeds (bic_eval="final_probe").

bic_eval="last_loss" (not used in the paper): NLL = last training loss × n_obs. That loss is computed with the
parameters *before* the last optimizer step, and for more than 800 cells the log-determinant is estimated with
random probe vectors.
bic_eval="final_probe" (paper): the trained parameters are fixed and the NLL is evaluated once per probe seed; the
same seeds are used for every kernel candidate and rank, so all candidates are compared with the same probes. The
mean NLL enters the BIC; the per-probe values are kept for reporting.

The random states (CPU, CUDA, numpy, random) are saved and restored around the evaluation, so inserting it does not
change the random numbers used afterwards (the predictions do not depend on bic_eval).
"""
from __future__ import annotations

import random
from typing import Callable, List, Sequence

import numpy as np
import torch
from gpytorch.mlls import ExactMarginalLogLikelihood

BIC_EVAL_MODES = ("last_loss", "final_probe")
EVAL_PROBE_SEEDS = (9001, 9002, 9003, 9004, 9005)


def rng_save():
    return (torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
            np.random.get_state(), random.getstate())


def rng_restore(st) -> None:
    torch.set_rng_state(st[0])
    if st[1] is not None:
        torch.cuda.set_rng_state_all(st[1])
    np.random.set_state(st[2])
    random.setstate(st[3])


def probe_nll(model, likelihood, X, y, context: Callable, seeds: Sequence[int] = EVAL_PROBE_SEEDS) -> List[float]:
    """Total NLL (= -mll · n) at fixed parameters, once per probe seed. The model stays in training mode.

    context : function returning the same CG-settings context as in training (e.g. model.context_manager)
    """
    st = rng_save()
    was_training = model.training
    try:
        model.train(); likelihood.train()
        mll = ExactMarginalLogLikelihood(likelihood, model)
        n = int(y.numel())
        out = []
        with torch.no_grad(), context():
            for s in seeds:
                torch.manual_seed(int(s))
                out.append(-float(mll(model(X), y)) * n)
        return out
    finally:
        model.train(was_training); likelihood.train(was_training)
        rng_restore(st)


def noise_values(likelihood) -> List[float]:
    with torch.no_grad():
        return [float(v) for v in likelihood.noise.detach().reshape(-1).cpu()]


def floor_active(noise: Sequence[float], floor: float, rel: float = 1e-3) -> List[bool]:
    """True where the noise variance sits at its floor (noise / floor − 1 < rel)."""
    return [bool(v / floor - 1 < rel) for v in noise]
