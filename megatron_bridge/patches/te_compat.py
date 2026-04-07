"""Transformer Engine (TE) compatibility stubs for AMD/ROCm.

NVIDIA's Transformer Engine is not available on AMD GPUs.  Megatron-LM
conditionally imports ``transformer_engine`` in several places and gracefully
degrades when it is absent (``is_te_min_version`` returns False, etc.).

This module ensures that:
1. ``import transformer_engine`` does not raise ``ImportError`` when running on
   AMD hardware.
2. Helper utilities from ``megatron.core.utils`` such as ``get_te_version`` and
   ``is_te_min_version`` return values that keep Megatron on its non-TE code
   paths.

Usage
-----
Called automatically by :func:`megatron_bridge.apply_patches` on ROCm devices.
"""

from __future__ import annotations

import sys
import types
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_PATCHED: bool = False


def _make_module(name: str, parent: str | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], name.split(".")[-1], mod)
    return mod


# ---------------------------------------------------------------------------
# Minimal transformer_engine stub
# ---------------------------------------------------------------------------

_TE_VERSION_STUB = "0.0.0"  # intentionally below every real TE version


def _install_te_stub() -> None:
    """Create an importable ``transformer_engine`` package stub."""
    te_mod = _make_module("transformer_engine")
    te_mod.__version__ = _TE_VERSION_STUB

    for sub in [
        "transformer_engine.common",
        "transformer_engine.pytorch",
        "transformer_engine.pytorch.attention",
        "transformer_engine.pytorch.module",
        "transformer_engine.jax",
    ]:
        _make_module(sub)

    logger.debug("transformer_engine stub installed (version %s).", _TE_VERSION_STUB)


# ---------------------------------------------------------------------------
# Patch megatron.core.utils TE helpers
# ---------------------------------------------------------------------------


def _patch_megatron_te_utils() -> None:
    """Override TE version-check helpers in megatron.core.utils if present.

    When these functions are already defined (Megatron-LM is importable) we
    replace them so they always return values indicating TE is *absent*.  This
    prevents Megatron from entering TE-specific code paths.
    """
    try:
        import megatron.core.utils as mcu  # type: ignore[import]
    except ImportError:
        return

    def get_te_version() -> Optional[object]:
        return None

    def is_te_min_version(version: str, check_equality: bool = False) -> bool:  # noqa: ARG001
        return False

    def is_torch_min_version(version: str, check_equality: bool = False) -> bool:
        import torch
        from packaging.version import Version

        try:
            torch_ver = Version(torch.__version__.split("+")[0])
            req_ver = Version(version)
            if check_equality:
                return torch_ver == req_ver
            return torch_ver >= req_ver
        except Exception:
            return False

    mcu.get_te_version = get_te_version
    mcu.is_te_min_version = is_te_min_version
    # Only override is_torch_min_version if it isn't already defined
    if not hasattr(mcu, "is_torch_min_version"):
        mcu.is_torch_min_version = is_torch_min_version

    logger.debug("megatron.core.utils TE helpers patched for ROCm.")


# ---------------------------------------------------------------------------
# Main patch function
# ---------------------------------------------------------------------------


def patch_transformer_engine() -> None:
    """Install a TE stub and patch Megatron's TE version helpers.

    Safe to call multiple times (idempotent).
    """
    global _PATCHED
    if _PATCHED:
        return

    # If a real TE is already present, leave it untouched.
    try:
        import transformer_engine  # noqa: F401

        logger.debug(
            "transformer_engine %s is installed; skipping TE compatibility patches.",
            getattr(transformer_engine, "__version__", "unknown"),
        )
        _PATCHED = True
        return
    except ImportError:
        pass

    logger.info(
        "transformer_engine not found; installing ROCm-compatible TE stub."
    )
    _install_te_stub()
    _patch_megatron_te_utils()
    _PATCHED = True
    logger.info("transformer_engine stub installed successfully.")
