# Quickstart: Running Megatron-Bridge on LUMI

## Container

```
/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif
```

---

## 1. Create the overlay and install extra packages

The overlay is a persistent ext3 image that layers extra packages on top of the
container without modifying it. Create it once; reuse it every time.

```bash
cd /scratch/project_462000963/users/avirtanen/Megatron-Bridge

SIF=/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif

# Create a 2 GB overlay image
singularity overlay create --size 256 overlay.img

# Install required packages into the overlay
singularity exec --overlay overlay.img:rw $SIF pip install omegaconf
singularity exec --overlay overlay.img:rw $SIF pip install --no-deps nvidia-modelopt
singularity exec --overlay overlay.img:rw $SIF pip install pulp
```

To add or update packages later, repeat the last pattern with `:rw` on the overlay.

---

## 2. Export a Megatron checkpoint to HuggingFace format

`export_with_custom_tokenizer_standalone.sh` takes four required arguments:

```
<megatron_path>   directory containing the Megatron checkpoint
<hf_path>         output directory for the exported HF model
<hf_model>        HF model ID for architecture reference (e.g. Qwen/Qwen3-0.6B)
<tokenizer_path>  HF tokenizer ID or local path to use in the exported model
```

Run it inside the container with the overlay mounted:

```bash
REPO=/scratch/project_462000963/users/avirtanen/Megatron-Bridge
SIF=/scratch/project_462000963/containers/laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif

singularity exec --overlay $REPO/overlay.img $SIF \
    bash $REPO/export_with_custom_tokenizer_standalone.sh \
        /path/to/megatron_checkpoint \
        /path/to/hf_output \
        Qwen/Qwen3-0.6B \
        Qwen/Qwen3-0.6B
```

