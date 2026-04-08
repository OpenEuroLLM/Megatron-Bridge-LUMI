# Quickstart: Running Megatron-Bridge on LUMI

## Container

```
/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif
```

---

## 1. Install extra packages
We create a python-packages directory to install extra packages into as we cannot modify the container.
```bash
git clone --recurse-submodules https://github.com/OpenEuroLLM/Megatron-Bridge-LUMI
cd Megatron-Bridge-LUMI
SIF=/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif

# Install required packages
singularity exec -B $PWD $SIF pip install --target python-packages omegaconf pulp
singularity exec -B $PWD $SIF pip install --no-deps --target python-packages nvidia-modelopt
```
---

Run it inside the container:

```bash
# Launch into a singularity shell on a GPU node with your volume binds. You need to bind `~` or wherever your hf and triton caches live.

## SIF=/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif
# I don't like how this is a bit hacky but it does work.
export PYTHONPATH=$(pwd)/python-packages:$(pwd)/3rdparty/Megatron-LM:$(pwd)/src:$PYTHONPATH

# To import a HF model:
singularity exec $SIF \
    python examples/conversion/convert_checkpoints.py import \
    --hf-model <hf-model-id> \
    --megatron-path <megatron-export-path>

# To export a megatron model:
singularity exec $SIF \
    python examples/conversion/convert_checkpoints.py export \
    --hf-model <hf-model-id> \
    --megatron-path <megatron-ckpt-path> \
    --hf-path <hf-export-path>

# Example import of Qwen3-0.6B:
python examples/conversion/convert_checkpoints.py import --hf-model Qwen/Qwen3-0.6B --megatron-path Qwen3-0.6B-test
```

