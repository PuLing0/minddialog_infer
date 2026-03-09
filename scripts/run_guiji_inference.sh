#!/usr/bin/env bash
set -euo pipefail

# 这个脚本用于运行 GUIJI 供应商对应的推理任务。
# 默认会调用 infer/main.py，并固定使用 --vendor guiji。
# 你可以把其它参数继续附加在命令后面，例如：
#   bash infer/scripts/run_guiji_inference.sh --tasks all --shots 0 --num-workers 8
#
# 当前约定：
# - GUIJI_MODEL 对应 internlm/internlm2_5-7b-chat
# - GUIJI_BASE_URL / GUIJI_API_KEY 从 infer/.env 读取

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$INFER_DIR/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

cd "$INFER_DIR"
MPLCONFIGDIR="${MPLCONFIGDIR:-$INFER_DIR/.cache/matplotlib}" "$PYTHON_BIN" main.py --vendor guiji "$@"
