"""Utilities of the LKGP fit: restart seeds, failure handling and dtype reporting.

The marginal likelihood optimized by Adam can have local optima. The wrappers therefore support several independent
restarts and keep the best training NLL (Rasmussen & Williams, 2006, Ch. 5). The paper uses one restart
(n_restarts = 1) with the seed restart_seed(seed, 0).
"""
from __future__ import annotations

import contextlib

import torch


def restart_seed(base_seed: int, restart_idx: int) -> int:
    """Deterministic initialization seed from the experiment seed and the restart index (base_seed * 1000 + idx)."""
    return int(base_seed) * 1000 + int(restart_idx)


def perturb_hyperparameters(model: torch.nn.Module,
                             seed: int,
                             scale: float = 0.5) -> None:
    """Add Gaussian noise to all raw hyperparameters (used for restarts > 0; restart 0 keeps the default init).

    Args:
        model : GPyTorch model. Raw hyperparameters pass through a softplus/exp constraint, so noise added in raw
                space acts roughly as a multiplicative factor exp(±scale) (scale = 0.5 → about 0.6–1.6).
        seed  : seed of this perturbation
        scale : noise standard deviation in raw space
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            noise = torch.randn(param.shape, generator=g, dtype=param.dtype) * scale
            noise = noise.to(device=param.device)
            param.add_(noise)


def is_finite_loss(value) -> bool:
    """True if the loss / NLL is a finite number (not None, NaN or ±inf)."""
    if value is None:
        return False
    try:
        v = float(value)
    except (ValueError, TypeError):
        return False
    if v != v:           # NaN
        return False
    if v == float("inf") or v == float("-inf"):
        return False
    return True


# ---------------------------------------------------------------------------
# Failure handling: a failed candidate is skipped in the search; a failed final fit is a failed run.
# ---------------------------------------------------------------------------
class NonFiniteLoss(RuntimeError):
    """The training loss became NaN/inf — counted as a failure."""


@contextlib.contextmanager
def stage(name: str):
    """Attach the stage (search/train/predict/...) to an exception raised in this block; the innermost one is kept."""
    try:
        yield
    except BaseException as e:
        if getattr(e, "fail_stage", None) is None:
            try:
                e.fail_stage = name
            except Exception:  # noqa: BLE001 — some exceptions do not accept attributes
                pass
        raise


_DTYPE_SEEN: set = set()


def report_param_dtype(model: torch.nn.Module, tag: str) -> None:
    """Print the dtype of the parameters and training inputs once per tag and process (checks that all is float64)."""
    if tag in _DTYPE_SEEN:
        return
    _DTYPE_SEEN.add(tag)
    params = sorted({str(p.dtype).replace("torch.", "")
                     for p in model.parameters() if p.is_floating_point()})
    inputs = sorted({str(t.dtype).replace("torch.", "")
                     for t in (getattr(model, "train_inputs", None) or ())
                     if torch.is_tensor(t) and t.is_floating_point()})
    print(f"  [dtype] {tag}: parameters={','.join(params) or '-'}"
          f" | train_inputs={','.join(inputs) or '-'}", flush=True)


class CudaContextLost(RuntimeError):
    """The CUDA context is broken; no further GPU computation is possible in this process."""


def raise_if_cuda_dead(exc: BaseException) -> None:
    """Call before an exception is recorded as a failure or skipped: stop if the GPU itself is broken.

    Errors such as a driver reset or an illegal memory access stick to the CUDA context, after which every GPU
    operation fails. Without this check the CKL search would skip all remaining candidates as "failed" and cache a
    wrong kernel/rank, and all later cells would be recorded as failures. The device is probed directly
    (synchronize + a small operation); ordinary failures (NotPSDError, NaN loss) and OOM leave the device usable and
    are not caught here.
    """
    if isinstance(exc, CudaContextLost):
        raise exc
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return
    try:
        torch.cuda.synchronize()
        torch.ones(1, device="cuda").add_(1).item()
    except torch.cuda.OutOfMemoryError:
        return
    except Exception as probe:  # noqa: BLE001
        raise CudaContextLost(
            f"CUDA context lost after {type(exc).__name__}: {exc} "
            f"| probe: {type(probe).__name__}: {probe}") from exc
