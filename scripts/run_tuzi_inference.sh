#!/usr/bin/env bash
set -euo pipefail

# 这个脚本用于运行 TUZI 供应商对应的推理任务。
# 默认会调用 infer/main.py，并固定使用 --vendor tuzi。
# 你可以把其它参数继续附加在命令后面，例如：
#   bash infer/scripts/run_tuzi_inference.sh --tasks all --shots 0 --num-workers 8
#   bash infer/scripts/run_tuzi_inference.sh --model-name deepseek-ai/DeepSeek-V3 --tasks all
#   bash infer/scripts/run_tuzi_inference.sh --model-name Qwen/Qwen3-32B --tasks all
#
# 当前约定：
# - TUZI_MODEL 对应 deepseek-ai/DeepSeek-V3 和 Qwen/Qwen3-32B
# - TUZI_BASE_URL / TUZI_API_KEY 从 infer/.env 读取

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$INFER_DIR/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

cd "$INFER_DIR"
MPLCONFIGDIR="${MPLCONFIGDIR:-$INFER_DIR/.cache/matplotlib}" "$PYTHON_BIN" main.py --vendor tuzi "$@"
