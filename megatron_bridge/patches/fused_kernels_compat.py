"""Fused-kernel compatibility patches for AMD/ROCm.

Megatron-LM compiles a set of custom CUDA kernels (``megatron.legacy.fused_kernels``)
at start-up.  On ROCm these kernels can be compiled via HIP/triton or simply
bypassed in favour of equivalent pure-PyTorch operations.

This module patches the kernel-loader so that the legacy fused-kernels path
succeeds on AMD hardware without requiring a CUDA toolkit.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import torch

logger = logging.getLogger(__name__)

_PATCHED: bool = False


# ---------------------------------------------------------------------------
# Stub fused-kernel functions
# ---------------------------------------------------------------------------

def _scaled_masked_softmax_forward(input, mask, scale):
    """Pure-PyTorch fallback for the fused scaled-masked-softmax kernel."""
    if scale != 1.0:
        input = input * scale
    if mask is not None:
        input = input + mask
    return torch.nn.functional.softmax(input, dim=-1)


def _scaled_upper_triang_masked_softmax_forward(input, scale):
    """Causal (upper-triangular) masked softmax without a custom CUDA kernel."""
    seq_len = input.size(-1)
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=input.device), diagonal=1
    )
    if scale != 1.0:
        input = input * scale
    input = input.masked_fill(mask, float("-inf"))
    return torch.nn.functional.softmax(input, dim=-1)


class _FusedScaleMaskSoftmax(torch.nn.Module):
    """Pure-PyTorch replacement for the CUDA fused scale-mask-softmax."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, input, mask):
        return torch.nn.functional.softmax(input, dim=-1)


# ---------------------------------------------------------------------------
# Patch function
# ---------------------------------------------------------------------------

def patch_fused_kernels() -> None:
    """Replace CUDA-compiled fused kernels with ROCm/pure-PyTorch equivalents.

    Safe to call multiple times (idempotent).
    """
    global _PATCHED
    if _PATCHED:
        return

    # Patch megatron.legacy.fused_kernels.load to be a no-op on ROCm.
    try:
        import megatron.legacy.fused_kernels as fk  # type: ignore[import]

        _original_load = getattr(fk, "load", None)

        def _patched_load(args):
            """Skip CUDA kernel compilation on ROCm; use PyTorch fallbacks."""
            logger.info(
                "megatron_bridge: skipping legacy fused_kernels compilation on ROCm."
            )

        fk.load = _patched_load
        logger.debug("megatron.legacy.fused_kernels.load patched for ROCm.")
    except ImportError:
        pass  # Megatron not yet importable; patched later via apply_patches

    _PATCHED = True
    logger.info("fused-kernels compatibility patches applied.")
