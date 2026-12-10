#!/usr/bin/env bash
# One (model, T, r): all-op budget → spike_up search → multi-PPL + lm-eval.
# Usage: bash run_block_burst.sh [GPU] [MODEL_TAG] [T] [RATIO]
#   bash run_block_burst.sh 0 Llama-3-8B 4 0.2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${SCRIPT_DIR}"

GPU="${1:?Usage: bash run_block_burst.sh GPU MODEL_TAG T RATIO}"
MODEL="${2:?}"
T="${3:?}"
RATIO="${4:?}"

TRAIN_SIZE="${TRAIN_SIZE:-16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CMAX_MAX="${CMAX_MAX:-8}"
MAX_MEMORY="${MAX_MEMORY:-20GiB}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
PPL_DATASETS="${PPL_DATASETS:-wikitext2,c4,redpajama,pile}"
EVAL_TASKS="${EVAL_TASKS:-piqa,arc_easy,arc_challenge,winogrande}"
TARGET_OPS="q,k,v,silu,softmax,in_norm,post_norm,o_proj,down_proj"

RATIO_TOK="$(python3 -c 'import sys; print(f"{float(sys.argv[1]):g}")' "${RATIO}")"

case "${MODEL}" in
  Llama-3-8B)
    HF_ID="meta-llama/Meta-Llama-3-8B"
    CACHE_PATH="/cache/model/Meta-Llama-3-8B/"
    ;;
  Llama-2-7B)
    HF_ID="meta-llama/Llama-2-7B-hf"
    CACHE_PATH="/cache/model/Llama-2-7B-hf/"
    ;;
  Llama-2-13B)
    HF_ID="meta-llama/Llama-2-13B-hf"
    CACHE_PATH="/cache/model/Llama-2-13B-hf/"
    ;;
  Qwen2-7B)
    HF_ID="Qwen/Qwen2-7B"
    CACHE_PATH="/cache/model/Qwen2-7B/"
    ;;
  *)
    echo "Unknown MODEL_TAG: ${MODEL}" >&2
    echo "Expected: Llama-3-8B Llama-2-7B Llama-2-13B Qwen2-7B" >&2
    exit 2
    ;;
esac

if [[ -n "${MODEL_CACHE_HOSTS:-}" ]]; then
  host="$(hostname)"
  for cache_host in ${MODEL_CACHE_HOSTS}; do
    if [[ "${host}" == "${cache_host}" ]]; then
      HF_ID="${CACHE_PATH}"
      break
    fi
  done
fi

ROOT="./log/block_burst_all/${MODEL}/calib_wikitext2/train${TRAIN_SIZE}"
BUDGET_JSON="${ROOT}/budget_T${T}.json"
RESULT_JSON="${ROOT}/cmax_spike_up_T${T}_r${RATIO_TOK}.json"
EVAL_JSON="${RESULT_JSON%.json}_eval.json"
mkdir -p "${ROOT}"

if [[ "${SKIP_EXISTING}" == "1" && -f "${EVAL_JSON}" ]]; then
  echo "skip existing eval: ${EVAL_JSON}"
  exit 0
fi

echo "=== all-op ${MODEL} T=${T} r=${RATIO_TOK} ==="

if [[ ! -f "${BUDGET_JSON}" ]]; then
  CUDA_VISIBLE_DEVICES="${GPU}" python "${REPO_ROOT}/phase_main_block_burst.py" \
    --model_path "${HF_ID}" \
    --model_name "${MODEL}" \
    --output_dir "${ROOT}" \
    --wbits 8 \
    --mse_init \
    --pre_rotate \
    --down_online_had \
    --qk_online_had \
    --set_prefixed_tokens \
    --max_memory "${MAX_MEMORY}" \
    --T "${T}" \
    --phase budget \
    --calib_dataset wikitext2 \
    --budget_json "${BUDGET_JSON}" \
    --target_ops "${TARGET_OPS}" \
    --cmax_min 1 \
    --cmax_max "${CMAX_MAX}" \
    --train_size "${TRAIN_SIZE}" \
    --batch_size "${BATCH_SIZE}" \
    --training_seqlen 512 \
    --budget_mode relative_base \
    --budget_cap_comp \
    --fix_model_norm \
    --budget_ratio 0.3
fi

if [[ ! -f "${RESULT_JSON}" ]]; then
  CUDA_VISIBLE_DEVICES="${GPU}" python "${REPO_ROOT}/phase_main_block_burst.py" \
    --model_path "${HF_ID}" \
    --model_name "${MODEL}" \
    --output_dir "${ROOT}" \
    --wbits 8 \
    --mse_init \
    --pre_rotate \
    --down_online_had \
    --qk_online_had \
    --set_prefixed_tokens \
    --max_memory "${MAX_MEMORY}" \
    --T "${T}" \
    --phase search \
    --calib_dataset wikitext2 \
    --budget_json "${BUDGET_JSON}" \
    --result_json "${RESULT_JSON}" \
    --search_method greedy \
    --search_direction spike_up \
    --budget_ratio "${RATIO_TOK}" \
    --trace_r_max "${RATIO_TOK}" \
    --solution_ratio "${RATIO_TOK}" \
    --budget_mode relative_base \
    --budget_cap_comp \
    --fix_model_norm \
    --target_ops "${TARGET_OPS}" \
    --cmax_min 1 \
    --cmax_max "${CMAX_MAX}" \
    --train_size "${TRAIN_SIZE}" \
    --batch_size "${BATCH_SIZE}" \
    --training_seqlen 512
else
  echo "skip existing search: ${RESULT_JSON}"
fi

CUDA_VISIBLE_DEVICES="${GPU}" python "${REPO_ROOT}/phase_main_block_burst_eval.py" \
  --model_path "${HF_ID}" \
  --model_name "${MODEL}" \
  --output_dir "${ROOT}" \
  --result_json "${RESULT_JSON}" \
  --calib_dataset wikitext2 \
  --wbits 8 \
  --mse_init \
  --pre_rotate \
  --down_online_had \
  --qk_online_had \
  --set_prefixed_tokens \
  --lm_eval_add_bos_token false \
  --max_memory "${MAX_MEMORY}" \
  --T "${T}" \
  --target_ops "${TARGET_OPS}" \
  --ppl_seqlen 2048 \
  --eval_batch_size 16 \
  --eval_ppl \
  --ppl_datasets "${PPL_DATASETS}" \
  --eval_tasks "${EVAL_TASKS}" \
  --count_spikes

echo "=== done: ${EVAL_JSON} ==="
