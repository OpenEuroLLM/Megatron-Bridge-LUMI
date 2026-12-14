# Quickstart: Qwen3.5 checkpoint conversion on TensorWave

The conversion scripts in [`tw-tools/`](tw-tools/) are Slurm launchers for the TensorWave
MI325X cluster. They run inside the cluster's ROCm container, so no extra package
installation is needed.

## 1. Clone

```bash
git clone --recurse-submodules -b feat/qwen3.5_conv https://github.com/OpenEuroLLM/Megatron-Bridge-LUMI
cd Megatron-Bridge-LUMI
mkdir -p logs-convert
```

Run all commands below from the repository root.

## 2. HF to Megatron

Creates a text-only Megatron checkpoint (vision tower stripped) for continued pretraining.

```bash
sbatch tw-tools/import_hf_to_megatron.sh \
    Qwen/Qwen3.5-35B-A3B \
    <path_to_megatron_ckpt>/Qwen3.5-35B-A3B
```

## 3. Continued pretraining

Run `pretrain_gpt.py` from the Megatron-LM submodule (`3rdparty/Megatron-LM`) with your data
and the imported checkpoint as `--load`. The training config must match the bridge's RMSNorm
convention, otherwise the weights are interpreted incorrectly:

```yaml
normalization: RMSNorm
layernorm_epsilon: 1e-6
layernorm_zero_centered_gamma: true
```

## 4. Megatron to HF

Re-wraps a trained text-only Megatron checkpoint into a VL checkpoint (vision weights are
taken from the original HF model) and exports it to a Hugging Face directory.

```bash
sbatch tw-tools/rewrap_text_to_vl_and_export.sh \
    <path_to_trained_megatron_ckpt> \
    <path_to_original_hf_model_or_hub_id> \
    <path_to_output_hf_dir>
```

For Qwen3.5-35B-A3B the second argument is `Qwen/Qwen3.5-35B-A3B` (or a local copy of it).
