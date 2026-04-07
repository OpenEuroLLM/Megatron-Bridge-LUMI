# Megatron-Bridge

AMD/ROCm compatibility layer for [Megatron-LM](https://github.com/NVIDIA/Megatron-LM).

Megatron-Bridge provides the patches, container definitions, and SLURM
configurations needed to run Megatron-LM pre-training on AMD GPUs (ROCm).
It is designed to work alongside
[oellm-autoexp](https://github.com/OpenEuroLLM/oellm-autoexp) and targets
AMD MI250X / MI300X GPUs found on EuroHPC systems such as
[LUMI](https://docs.lumi-supercomputer.eu/).

---

## What is patched?

| Concern | NVIDIA-only dependency | AMD replacement |
|---------|------------------------|-----------------|
| Layer normalisation | `apex.normalization.FusedLayerNormAffineFunction` | Pure-PyTorch `F.layer_norm` autograd function |
| Persistent layer norm | `apex.contrib.layer_norm.FastLayerNormFN` | Pure-PyTorch `F.layer_norm` autograd function |
| Optimiser | `apex.optimizers.FusedAdam` | `torch.optim.AdamW` |
| Optimiser | `apex.optimizers.FusedSGD` | `torch.optim.SGD` |
| Grad clipping | `apex.clip_grad.clip_grad_norm_fp32` | Pure-PyTorch implementation |
| Multi-tensor ops | `apex.multi_tensor_apply` | Pure-Python loop |
| Transformer Engine | `transformer_engine` | Stub module (`version=0.0.0`) |
| Fused kernels | `megatron.legacy.fused_kernels.load` (CUDA) | No-op on ROCm |

All patches are **opt-in** and **idempotent**: on NVIDIA CUDA builds the
module is a no-op.

---

## Installation

```bash
# Clone this repo alongside Megatron-LM
git clone https://github.com/OpenEuroLLM/Megatron-Bridge.git
cd Megatron-Bridge
pip install -e .

# For AMD-specific requirements:
pip install -r requirements_amd.txt \
    --extra-index-url https://download.pytorch.org/whl/rocm6.2
```

---

## Usage

Add the following two lines at the top of your training script **before any
Megatron imports**:

```python
import megatron_bridge
megatron_bridge.apply_patches()
```

The call is idempotent.  On NVIDIA CUDA builds it is a no-op, so the same
script runs on both GPU families without code changes.

### Environment setup (interactive / debugging)

```bash
source scripts/setup_rocm_env.sh [ngpus_per_node]
```

---

## Container (Singularity / Apptainer)

### LUMI (AMD MI250X, ROCm 6.2)

```bash
# Set paths and build
export REPO_ROOT=$(pwd)
export MEGATRON_LM_ROOT=./submodules/Megatron-LM
singularity build MegatronBridgeAMD.sif container/MegatronTrainingAMD.def.in
```

### Generic AMD container

```bash
export ROCM_BASE_IMAGE=rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0
export REPO_ROOT=$(pwd)
export MEGATRON_LM_ROOT=./submodules/Megatron-LM
singularity build MegatronBridgeAMD.sif container/MegatronTrainingAMD_generic.def.in
```

---

## LUMI SLURM configuration

The file `config/slurm/lumi.yaml` provides a ready-to-use SLURM configuration
for the LUMI supercomputer.  It sets the AMD-specific environment variables
(`HSA_ENABLE_SDMA`, `NCCL_SOCKET_IFNAME`, etc.) and the Singularity bind
mounts required on LUMI.

Use it with [oellm-autoexp](https://github.com/OpenEuroLLM/oellm-autoexp):

```bash
python scripts/run_autoexp.py \
    --config-name experiments/my_experiment \
    slurm=lumi container=lumi backend=megatron_amd
```

---

## AMD/ROCm key notes

* **PyTorch with ROCm** is required.  Install from the official PyTorch index:
  ```
  pip install torch --extra-index-url https://download.pytorch.org/whl/rocm6.2
  ```
* **Flash Attention** — use the Triton-based AMD backend:
  ```
  FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
  ```
* **RCCL** (AMD's NCCL drop-in) is bundled with ROCm PyTorch.  The environment
  variables `NCCL_SOCKET_IFNAME` / `NCCL_NET_GDR_LEVEL` are respected by RCCL.
* **apex** is not required.  Megatron-Bridge provides compatible stubs.
* **Transformer Engine** is not required on ROCm.  Megatron-Bridge provides a
  version-`0.0.0` stub that keeps Megatron on its non-TE code paths.

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).