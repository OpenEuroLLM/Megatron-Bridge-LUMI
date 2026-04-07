#!/usr/bin/env bash
# setup_rocm_env.sh — Configure the shell environment for AMD/ROCm Megatron training.
#
# Source this file (do NOT execute it directly):
#   source scripts/setup_rocm_env.sh
#
# Optionally pass the number of GPUs per node as the first argument:
#   source scripts/setup_rocm_env.sh 8

set -euo pipefail

NGPUS_PER_NODE="${1:-$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 8)}"

echo "[megatron_bridge] Setting up ROCm environment …"
echo "[megatron_bridge]   GPUs per node : $NGPUS_PER_NODE"

# ---------------------------------------------------------------------------
# ROCm / HIP tuning
# ---------------------------------------------------------------------------

# Disable SDMA (slow DMA engine on MI2xx/MI3xx) for better P2P bandwidth.
export HSA_ENABLE_SDMA=0

# Use high-speed inter-node NICs for RCCL.
export NCCL_SOCKET_IFNAME="hsn0,hsn1,hsn2,hsn3"

# GPU-Direct RDMA topology hint (PHB = PCIe Host Bridge).
export NCCL_NET_GDR_LEVEL=PHB

# Suppress Transformer Engine warnings (TE is not used on ROCm).
export NVTE_DEBUG=0
export NVTE_DEBUG_LEVEL=0

# Enable Triton-based Flash Attention for AMD GPUs.
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export FLASH_ATTENTION_INTERNAL_USE_EXPERIMENTAL_TRITON_IMPL=1

# JIT cache directory for aiter (AMD iterative tuning).
export AITER_JIT_DIR="/tmp/${USER:-user}/aiter_jit_dir"
mkdir -p "$AITER_JIT_DIR"

# ---------------------------------------------------------------------------
# Distributed training variables (set by the SLURM launcher in cluster jobs;
# provided here for local / interactive testing).
# ---------------------------------------------------------------------------

if [[ -z "${MASTER_ADDR:-}" ]]; then
    export MASTER_ADDR="localhost"
fi
if [[ -z "${MASTER_PORT:-}" ]]; then
    export MASTER_PORT="29500"
fi
if [[ -z "${WORLD_SIZE:-}" ]]; then
    export WORLD_SIZE="$NGPUS_PER_NODE"
fi
if [[ -z "${RANK:-}" ]]; then
    export RANK="0"
fi
if [[ -z "${LOCAL_RANK:-}" ]]; then
    export LOCAL_RANK="0"
fi

# ---------------------------------------------------------------------------
# Print summary
# ---------------------------------------------------------------------------

echo "[megatron_bridge] Environment:"
echo "   HSA_ENABLE_SDMA               = $HSA_ENABLE_SDMA"
echo "   NCCL_SOCKET_IFNAME            = $NCCL_SOCKET_IFNAME"
echo "   NCCL_NET_GDR_LEVEL            = $NCCL_NET_GDR_LEVEL"
echo "   FLASH_ATTENTION_TRITON_AMD_ENABLE = $FLASH_ATTENTION_TRITON_AMD_ENABLE"
echo "   MASTER_ADDR / PORT            = $MASTER_ADDR:$MASTER_PORT"
echo "   WORLD_SIZE / RANK             = $WORLD_SIZE / $RANK"
echo "[megatron_bridge] Done."
