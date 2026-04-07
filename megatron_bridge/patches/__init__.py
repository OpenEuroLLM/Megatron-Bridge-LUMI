"""megatron_bridge patches sub-package."""

from megatron_bridge.patches.apex_compat import patch_apex
from megatron_bridge.patches.te_compat import patch_transformer_engine
from megatron_bridge.patches.fused_kernels_compat import patch_fused_kernels

__all__ = [
    "patch_apex",
    "patch_transformer_engine",
    "patch_fused_kernels",
]
