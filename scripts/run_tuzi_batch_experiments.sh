#!/usr/bin/env bash
set -euo pipefail

# 这个脚本用于运行 TUZI 供应商的一整套批量实验。
# 它本质上是对 run_27_experiments.sh 的封装：
# - 固定 VENDOR=tuzi
# - 自动读取 infer/.env 中的 TUZI_BASE_URL / TUZI_API_KEY / TUZI_MODEL
# - 当前 TUZI_MODEL 约定为 deepseek-ai/DeepSeek-V3
#
# 用法示例：
#   bash infer/scripts/run_tuzi_batch_experiments.sh
#   NUM_ITEMS=20 bash infer/scripts/run_tuzi_batch_experiments.sh
#   NUM_WORKERS=4 bash infer/scripts/run_tuzi_batch_experiments.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="$SCRIPT_DIR/run_27_experiments.sh"

if [[ ! -f "$BASE_SCRIPT" ]]; then
  echo "[ERROR] Base batch script not found: $BASE_SCRIPT" >&2
  exit 1
fi

VENDOR=tuzi bash "$BASE_SCRIPT"
