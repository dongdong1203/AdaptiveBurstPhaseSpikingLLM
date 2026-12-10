#!/usr/bin/env bash
# Table grid: T∈{4,6,8} × r∈{0.2,0.3} (override with TS / TABLE_RATIOS).
# Usage: bash run_block_burst_sweep.sh [GPU] [MODEL_TAG]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:?Usage: bash run_block_burst_sweep.sh GPU MODEL_TAG}"
MODEL="${2:?}"

if [[ -n "${TS:-}" ]]; then
  # shellcheck disable=SC2206
  TS_ARR=(${TS})
else
  TS_ARR=(4 6 8)
fi
# shellcheck disable=SC2206
RATIO_ARR=(${TABLE_RATIOS:-0.2 0.3})

echo "=== sweep ${MODEL} T=${TS_ARR[*]} r=${RATIO_ARR[*]} ==="
for t in "${TS_ARR[@]}"; do
  for r in "${RATIO_ARR[@]}"; do
    bash "${SCRIPT_DIR}/run_block_burst.sh" "${GPU}" "${MODEL}" "${t}" "${r}"
  done
done
echo "=== sweep done: ${MODEL} ==="
