# Token-Adaptive Burst Phase Coding for Low Latency Spiking Large Language Models

Code release for the **all-op block-burst** search + eval pipeline (budget → spike_up → multi-PPL / lm-eval), plus raw ANN multi-PPL (`ann_ppl.py`).

## Setting up environment

```bash
conda create -n snnllm python=3.11 -y
conda activate snnllm

pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128

pip install ninja packaging
# Prebuilt wheel below is for Linux x86_64 + Python 3.11 + torch 2.10 + CUDA 12.
# For other OS / torch / CUDA / Python versions, pick a matching wheel from
# https://github.com/Dao-AILab/fast-hadamard-transform/releases or build from source.
pip install https://github.com/Dao-AILab/fast-hadamard-transform/releases/download/v1.1.0.post2/fast_hadamard_transform-1.1.0+cu12torch2.10cxx11abiTRUE-cp311-cp311-linux_x86_64.whl

pip install \
  "accelerate>=1.0.0" \
  "transformers==4.48.3" \
  "datasets==3.5.0" \
  "lm-eval==0.4.9.1" \
  "huggingface-hub>=0.34.0" \
  "safetensors>=0.5.3" \
  "sentencepiece>=0.2.0" \
  "bitsandbytes>=0.47.0" \
  "peft>=0.14.0" \
  termcolor matplotlib
```

Hugging Face cache defaults to `./hf_cache` (`--cache_dir`; created automatically on first run). Override as needed.
Gated models (Llama) require `huggingface-cli login`.

## Supported models

| Tag | HF ID | Blocks |
|-----|-------|--------|
| `Llama-3-8B` | `meta-llama/Meta-Llama-3-8B` | 32 |
| `Llama-2-7B` | `meta-llama/Llama-2-7B-hf` | 32 |
| `Llama-2-13B` | `meta-llama/Llama-2-13B-hf` | 40 |
| `Qwen2-7B` | `Qwen/Qwen2-7B` | 28 |

Optional local cache (if `/cache/model/...` exists on that host):

```bash
export MODEL_CACHE_HOSTS="$(hostname)"
```

## Reproduce: block-burst all-op

Target ops: `q,k,v,silu,softmax,in_norm,post_norm,o_proj,down_proj` (plus `model.norm` fixed at `cmax_max`).

```bash
cd run_scripts

# one (T, r) cell: budget → search → eval
bash run_block_burst.sh 0 Llama-3-8B 4 0.2

# table grid: T ∈ {4,6,8} × r ∈ {0.2, 0.3}
bash run_block_burst_sweep.sh 0 Llama-3-8B
```

Defaults: `PPL_DATASETS=wikitext2,c4,redpajama,pile`,
`EVAL_TASKS=piqa,arc_easy,arc_challenge,winogrande` (hellaswag excluded),
`SKIP_EXISTING=1`.

Logs under `run_scripts/log/block_burst_all/`.

## Raw ANN multi-PPL

```bash
conda activate snnllm
CUDA_VISIBLE_DEVICES=0 python ann_ppl.py --model_tag Llama-3-8B
```

## Layout

| Path | Role |
|------|------|
| `phase_main_block_burst.py` | Budget + spike_up search |
| `phase_main_block_burst_eval.py` | Multi-PPL + lm-eval |
| `ann_ppl.py` | Raw HF ANN multi-PPL |
| `phase/` | Block-burst + phase SNN modules |
| `utils/`, `quantize/`, `SNN/` | Shared loaders / quant / spike ops |
| `run_scripts/run_block_burst.sh` | One-cell runner |
| `run_scripts/run_block_burst_sweep.sh` | T×r grid |

## Tests

```bash
PYTHONPATH=. python -m unittest test_block_burst_search.py
```
