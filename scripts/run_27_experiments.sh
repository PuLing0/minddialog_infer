#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$INFER_DIR/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

MPLCONFIGDIR="${MPLCONFIGDIR:-$INFER_DIR/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

NUM_WORKERS="${NUM_WORKERS:-8}"
LABEL_SOURCE="${LABEL_SOURCE:-gold}"
NUM_ITEMS="${NUM_ITEMS:-}"
VENDOR="${VENDOR:-tuzi}"

TASK_IDS=(cei cap csa cra dtc dtr cer csr crr)

# 按你要求的实验设计：
# - 3-shot 不是 prompt × seed 的乘法展开
# - 而是：3 个 prompt（固定 seed） + 3 个 seed（固定 prompt） = 6 组 / model
# - 再加上 0-shot 的 3 个 prompt = 3 组 / model
# - 3 个模型总共 = 27 组
THREE_SHOT_PROMPT_SWEEP_PROMPTS=(
  prompt_04_paraphrase_d
  prompt_07_paraphrase_g
  prompt_10_paraphrase_j
)
THREE_SHOT_PROMPT_SWEEP_FIXED_SEED="${THREE_SHOT_PROMPT_SWEEP_FIXED_SEED:-42}"

THREE_SHOT_SEED_SWEEP_PROMPT="${THREE_SHOT_SEED_SWEEP_PROMPT:-prompt_04_paraphrase_d}"
THREE_SHOT_SEED_SWEEP_SEEDS=(42 52 62)

ZERO_SHOT_PROMPTS=(
  prompt_04_paraphrase_d
  prompt_07_paraphrase_g
  prompt_10_paraphrase_j
)

MODEL_FILE="$(mktemp)"
trap 'rm -f "$MODEL_FILE"' EXIT

(
  cd "$INFER_DIR"
  VENDOR_ENV="$VENDOR" "$PYTHON_BIN" - <<'PY' > "$MODEL_FILE"
import os
from settings import load_settings
for model_name in load_settings(vendor_name=os.environ["VENDOR_ENV"]).model_names:
    print(model_name)
PY
)

MODELS=()
while IFS= read -r model_name; do
  [[ -n "$model_name" ]] || continue
  MODELS+=("$model_name")
done < "$MODEL_FILE"

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "[ERROR] No models found in infer/.env for vendor $VENDOR." >&2
  exit 1
fi

slugify() {
  printf '%s' "$1" | tr '/: ' '___' | tr -cd '[:alnum:]_.-'
}

run_one() {
  local model_name="$1"
  local shots="$2"
  local seed="$3"
  local prompt_id="$4"
  local group_name="$5"

  local model_slug
  model_slug="$(slugify "$model_name")"
  local output_dir="$INFER_DIR/results/batch_27_tasks/$model_slug/$group_name"
  mkdir -p "$output_dir"

  local cmd=(
    "$PYTHON_BIN" main.py
    --vendor "$VENDOR"
    --tasks "${TASK_IDS[@]}"
    --model-name "$model_name"
    --shots "$shots"
    --num-workers "$NUM_WORKERS"
    --label-source "$LABEL_SOURCE"
    --output-dir "$output_dir"
    --prompt-ids "$prompt_id"
  )

  if [[ -n "$seed" ]]; then
    cmd+=(--seed "$seed")
  fi

  if [[ -n "$NUM_ITEMS" ]]; then
    cmd+=(--num-items "$NUM_ITEMS")
  fi

  echo
  echo "[RUN] vendor=$VENDOR | model=$model_name | group=$group_name | shots=$shots | seed=${seed:-none} | prompt=$prompt_id"
  (
    cd "$INFER_DIR"
    MPLCONFIGDIR="$MPLCONFIGDIR" "${cmd[@]}"
  )
}

three_shot_prompt_sweep_runs=${#THREE_SHOT_PROMPT_SWEEP_PROMPTS[@]}
three_shot_seed_sweep_runs=${#THREE_SHOT_SEED_SWEEP_SEEDS[@]}
three_shot_runs_per_model=$((three_shot_prompt_sweep_runs + three_shot_seed_sweep_runs))
zero_shot_runs_per_model=${#ZERO_SHOT_PROMPTS[@]}
runs_per_model=$((three_shot_runs_per_model + zero_shot_runs_per_model))
total_runs=$((runs_per_model * ${#MODELS[@]}))

echo "Vendor: $VENDOR"
echo "Configured models (${#MODELS[@]}):"
for model_name in "${MODELS[@]}"; do
  echo "- $model_name"
done
echo "3-shot prompt sweep runs per model: $three_shot_prompt_sweep_runs"
echo "3-shot seed sweep runs per model: $three_shot_seed_sweep_runs"
echo "0-shot runs per model: $zero_shot_runs_per_model"
echo "Total scheduled runs: $total_runs"

echo "3-shot prompt sweep prompts: ${THREE_SHOT_PROMPT_SWEEP_PROMPTS[*]}"
echo "3-shot prompt sweep fixed seed: $THREE_SHOT_PROMPT_SWEEP_FIXED_SEED"
echo "3-shot seed sweep fixed prompt: $THREE_SHOT_SEED_SWEEP_PROMPT"
echo "3-shot seed sweep seeds: ${THREE_SHOT_SEED_SWEEP_SEEDS[*]}"
echo "0-shot prompts: ${ZERO_SHOT_PROMPTS[*]}"

for model_name in "${MODELS[@]}"; do
  for prompt_id in "${THREE_SHOT_PROMPT_SWEEP_PROMPTS[@]}"; do
    run_one \
      "$model_name" \
      3 \
      "$THREE_SHOT_PROMPT_SWEEP_FIXED_SEED" \
      "$prompt_id" \
      "3shot/prompt_sweep/seed_${THREE_SHOT_PROMPT_SWEEP_FIXED_SEED}/${prompt_id}"
  done

  for seed in "${THREE_SHOT_SEED_SWEEP_SEEDS[@]}"; do
    run_one \
      "$model_name" \
      3 \
      "$seed" \
      "$THREE_SHOT_SEED_SWEEP_PROMPT" \
      "3shot/seed_sweep/${THREE_SHOT_SEED_SWEEP_PROMPT}/seed_${seed}"
  done

  for prompt_id in "${ZERO_SHOT_PROMPTS[@]}"; do
    run_one "$model_name" 0 "" "$prompt_id" "0shot/${prompt_id}"
  done
done

echo
echo "[DONE] All scheduled runs finished. Results root: $INFER_DIR/results/batch_27_tasks"
