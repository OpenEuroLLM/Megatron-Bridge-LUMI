"""Megatron-Bridge: run Megatron-LM on AMD ROCm GPUs.

Quick start
-----------
Add the following two lines at the top of your training script *before* any
Megatron imports::

    import megatron_bridge
    megatron_bridge.apply_patches()

The call is idempotent and is a no-op on non-ROCm (NVIDIA CUDA) environments,
so the same script works on both GPU families.
"""

from __future__ import annotations

import logging
import os

from megatron_bridge.rocm_utils import is_rocm_available, set_rocm_environment

__version__ = "0.1.0"

logger = logging.getLogger(__name__)

_PATCHES_APPLIED: bool = False


def apply_patches(force: bool = False) -> None:
    """Apply all AMD/ROCm compatibility patches for Megatron-LM.

    Parameters
    ----------
    force:
        Re-apply patches even if they have already been applied once.  Mostly
        useful for testing.

    Notes
    -----
    On non-ROCm (NVIDIA CUDA) environments the function is a no-op unless
    *force* is ``True``.
    """
    global _PATCHES_APPLIED

    if _PATCHES_APPLIED and not force:
        return

    if not is_rocm_available() and not force:
        logger.debug(
            "megatron_bridge.apply_patches(): not a ROCm build – skipping patches."
        )
        _PATCHES_APPLIED = True
        return

    logger.info("megatron_bridge %s: applying AMD/ROCm patches …", __version__)

    # 1. Set recommended ROCm environment variables.
    set_rocm_environment()

    # 2. Install apex compatibility stubs.
    from megatron_bridge.patches.apex_compat import patch_apex
    patch_apex()

    # 3. Install Transformer Engine compatibility stubs.
    from megatron_bridge.patches.te_compat import patch_transformer_engine
    patch_transformer_engine()

    # 4. Patch fused-kernel loader.
    from megatron_bridge.patches.fused_kernels_compat import patch_fused_kernels
    patch_fused_kernels()

    _PATCHES_APPLIED = True
    logger.info("megatron_bridge: all AMD/ROCm patches applied.")


__all__ = [
    "__version__",
    "apply_patches",
    "is_rocm_available",
]
