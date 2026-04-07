"""apex compatibility shims for AMD/ROCm environments.

NVIDIA's apex library (https://github.com/NVIDIA/apex) is not available on AMD
GPUs.  This module exposes drop-in replacements for the apex APIs that
Megatron-LM uses, backed by pure-PyTorch or triton implementations.

Usage
-----
Call :func:`patch_apex` early in your training script (before any Megatron
imports) or rely on :func:`megatron_bridge.apply_patches` which calls it
automatically when a ROCm device is detected::

    import megatron_bridge
    megatron_bridge.apply_patches()  # idempotent

What is patched
---------------
* ``apex.normalization.fused_layer_norm.FusedLayerNormAffineFunction``
* ``apex.contrib.layer_norm.layer_norm.FastLayerNormFN``
* ``apex.optimizers.FusedAdam``  (→ ``torch.optim.AdamW``)
* ``apex.optimizers.FusedSGD``   (→ ``torch.optim.SGD``)
* ``apex.multi_tensor_apply.multi_tensor_applier``
* ``apex.clip_grad.clip_grad_norm_fp32``
"""

from __future__ import annotations

import sys
import types
import logging
from typing import Any, Iterable

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_PATCHED: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_module(name: str, parent: str | None = None) -> types.ModuleType:
    """Create a stub module and register it in ``sys.modules``."""
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    if parent and parent in sys.modules:
        short = name.split(".")[-1]
        setattr(sys.modules[parent], short, mod)
    return mod


# ---------------------------------------------------------------------------
# FusedLayerNorm / FastLayerNorm replacements
# ---------------------------------------------------------------------------


class _FusedLayerNormAffineFunction(torch.autograd.Function):
    """Pure-PyTorch drop-in for apex's FusedLayerNormAffineFunction.

    Accepts an optional ``memory_efficient`` keyword argument that apex
    exposes but that is not needed here.
    """

    @staticmethod
    def forward(ctx, input, weight, bias, normalized_shape, eps, memory_efficient=False):
        output = F.layer_norm(input, normalized_shape, weight, bias, eps)
        ctx.save_for_backward(input, weight, bias)
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        # Rely on PyTorch autograd to compute gradients via the forward path.
        input = input.detach().requires_grad_(True)
        weight = weight.detach().requires_grad_(True)
        bias = bias.detach().requires_grad_(True)
        with torch.enable_grad():
            out = F.layer_norm(input, ctx.normalized_shape, weight, bias, ctx.eps)
        torch.autograd.backward(out, grad_output)
        return input.grad, weight.grad, bias.grad, None, None, None


class _FastLayerNormFN(torch.autograd.Function):
    """Drop-in for apex.contrib.layer_norm.FastLayerNormFN.

    Accepts an optional ``memory_efficient`` kwarg for API parity.
    """

    @staticmethod
    def forward(ctx, input, weight, bias, eps, memory_efficient=False):
        normalized_shape = (input.shape[-1],)
        output = F.layer_norm(input, normalized_shape, weight, bias, eps)
        ctx.save_for_backward(input, weight, bias)
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        input = input.detach().requires_grad_(True)
        weight = weight.detach().requires_grad_(True)
        bias = bias.detach().requires_grad_(True)
        with torch.enable_grad():
            out = F.layer_norm(input, ctx.normalized_shape, weight, bias, ctx.eps)
        torch.autograd.backward(out, grad_output)
        return input.grad, weight.grad, bias.grad, None, None


# ---------------------------------------------------------------------------
# multi_tensor_applier replacement
# ---------------------------------------------------------------------------


def _multi_tensor_applier(op, noop_flag_buffer, tensor_lists, *args):
    """Pure-Python fallback for apex's multi_tensor_applier.

    apex's implementation dispatches to a CUDA kernel; here we iterate over
    the per-parameter lists and call the underlying torch operation directly.
    """
    for tensors in zip(*tensor_lists):
        op(noop_flag_buffer, [list(tensors)], *args)


# ---------------------------------------------------------------------------
# clip_grad_norm_fp32 replacement
# ---------------------------------------------------------------------------


def _clip_grad_norm_fp32(parameters, max_norm, norm_type=2.0):
    """FP32 grad-norm clipping without apex.

    Mirrors the apex.clip_grad.clip_grad_norm_fp32 signature.
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    max_norm = float(max_norm)
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.0)
    device = parameters[0].grad.device
    if norm_type == float("inf"):
        norms = [p.grad.detach().abs().max().to(device) for p in parameters]
        total_norm = norms[0] if len(norms) == 1 else torch.max(torch.stack(norms))
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach().float(), norm_type) for p in parameters]),
            norm_type,
        )
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            p.grad.detach().mul_(clip_coef.to(p.grad.device))
    return total_norm


# ---------------------------------------------------------------------------
# Optimiser shims
# ---------------------------------------------------------------------------


class _FusedAdam(torch.optim.AdamW):
    """AdamW drop-in for apex.optimizers.FusedAdam."""

    def __init__(self, params, lr=1e-3, bias_correction=True, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0, amsgrad=False, set_grad_none=True, **kwargs):
        super().__init__(params, lr=lr, betas=betas, eps=eps,
                         weight_decay=weight_decay, amsgrad=amsgrad)
        self._set_grad_none = set_grad_none

    def zero_grad(self, set_to_none=None):
        if set_to_none is None:
            set_to_none = self._set_grad_none
        super().zero_grad(set_to_none=set_to_none)


class _FusedSGD(torch.optim.SGD):
    """SGD drop-in for apex.optimizers.FusedSGD."""


# ---------------------------------------------------------------------------
# Main patch function
# ---------------------------------------------------------------------------


def patch_apex() -> None:
    """Inject apex compatibility stubs into ``sys.modules``.

    Safe to call multiple times (idempotent).
    """
    global _PATCHED
    if _PATCHED:
        return

    # If real apex is already installed and importable, leave it alone.
    try:
        import apex  # noqa: F401

        logger.debug("apex is installed; skipping apex compatibility patches.")
        _PATCHED = True
        return
    except ImportError:
        pass

    logger.info("apex not found; installing ROCm-compatible apex stubs.")

    # ---- apex ----
    apex_mod = _make_module("apex")

    # ---- apex.normalization ----
    apex_norm = _make_module("apex.normalization", "apex")
    apex_fln = _make_module("apex.normalization.fused_layer_norm", "apex.normalization")
    apex_fln.FusedLayerNormAffineFunction = _FusedLayerNormAffineFunction
    apex_norm.FusedLayerNormAffineFunction = _FusedLayerNormAffineFunction

    # ---- apex.contrib.layer_norm ----
    apex_contrib = _make_module("apex.contrib", "apex")
    apex_contrib_ln = _make_module("apex.contrib.layer_norm", "apex.contrib")
    apex_contrib_ln_mod = _make_module(
        "apex.contrib.layer_norm.layer_norm", "apex.contrib.layer_norm"
    )
    apex_contrib_ln_mod.FastLayerNormFN = _FastLayerNormFN
    apex_contrib_ln.FastLayerNormFN = _FastLayerNormFN

    # ---- apex.multi_tensor_apply ----
    apex_mta = _make_module("apex.multi_tensor_apply", "apex")
    apex_mta.multi_tensor_applier = _multi_tensor_applier
    apex_mod.multi_tensor_applier = _multi_tensor_applier

    # ---- apex.clip_grad ----
    apex_cg = _make_module("apex.clip_grad", "apex")
    apex_cg.clip_grad_norm_fp32 = _clip_grad_norm_fp32

    # ---- apex.optimizers ----
    apex_opt = _make_module("apex.optimizers", "apex")
    apex_opt.FusedAdam = _FusedAdam
    apex_opt.FusedSGD = _FusedSGD
    apex_mod.optimizers = apex_opt

    # ---- apex.transformer (used by some Megatron versions) ----
    _make_module("apex.transformer", "apex")

    _PATCHED = True
    logger.info("apex compatibility stubs installed successfully.")
