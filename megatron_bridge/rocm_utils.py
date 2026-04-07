"""ROCm / HIP detection and environment helpers for AMD GPU support."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional


def is_rocm_available() -> bool:
    """Return True when the current PyTorch build targets ROCm (AMD GPUs)."""
    try:
        import torch

        return torch.version.hip is not None
    except Exception:
        return False


def get_rocm_version() -> Optional[str]:
    """Return the ROCm version string, or None if not on AMD."""
    try:
        import torch

        return torch.version.hip
    except Exception:
        return None


def get_amd_gpu_count() -> int:
    """Return the number of visible AMD GPUs."""
    try:
        import torch

        if is_rocm_available():
            return torch.cuda.device_count()
    except Exception:
        pass
    return 0


def set_rocm_environment() -> None:
    """Apply recommended AMD-GPU environment variable defaults.

    These mirror the values used in the LUMI cluster configuration from
    oellm-autoexp and are safe no-ops when the variable is already set.
    """
    defaults: dict[str, str] = {
        # Disable SDMA for better intra-node bandwidth on MI2xx/MI3xx
        "HSA_ENABLE_SDMA": "0",
        # RCCL interface selection – match the LUMI high-speed network
        "NCCL_SOCKET_IFNAME": "hsn0,hsn1,hsn2,hsn3",
        # GPU-Direct RDMA topology hint
        "NCCL_NET_GDR_LEVEL": "PHB",
        # Reduce Transformer Engine noise (TE is not used on ROCm)
        "NVTE_DEBUG": "0",
        "NVTE_DEBUG_LEVEL": "0",
        # Disable flash-attention's CUDA graph path on ROCm
        "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
        # Use Triton-based flash attention backend on AMD
        "FLASH_ATTENTION_INTERNAL_USE_EXPERIMENTAL_TRITON_IMPL": "1",
        # Workaround for JIT cache issues on multi-node ROCm runs
        "AITER_JIT_DIR": f"/tmp/{os.environ.get('USER', 'user')}/aiter_jit_dir",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def assert_rocm_environment() -> None:
    """Raise RuntimeError if the environment is not a ROCm build."""
    if not is_rocm_available():
        raise RuntimeError(
            "megatron_bridge requires a ROCm-enabled PyTorch installation. "
            "Install PyTorch with ROCm support (e.g. torch+rocm6.2) or use "
            "the provided container definition."
        )


def rocm_device_properties(device_index: int = 0) -> dict:
    """Return a dict with basic properties of the given AMD GPU device."""
    try:
        import torch

        if not is_rocm_available() or device_index >= torch.cuda.device_count():
            return {}
        props = torch.cuda.get_device_properties(device_index)
        return {
            "name": props.name,
            "total_memory_gb": props.total_memory / (1024**3),
            "multi_processor_count": props.multi_processor_count,
        }
    except Exception:
        return {}


def print_rocm_info() -> None:
    """Print a human-readable summary of the ROCm environment."""
    import torch

    version = get_rocm_version()
    if version is None:
        print("ROCm: not available (CUDA build?)")
        return
    n_gpus = get_amd_gpu_count()
    print(f"ROCm version : {version}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Visible GPUs : {n_gpus}")
    for i in range(n_gpus):
        props = rocm_device_properties(i)
        mem = props.get("total_memory_gb", 0)
        name = props.get("name", "unknown")
        print(f"  GPU {i}: {name}  ({mem:.1f} GB)")
