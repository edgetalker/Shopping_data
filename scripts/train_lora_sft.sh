#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: BASE_MODEL=/path/to/Qwen3.5-2B bash scripts/train_lora_sft.sh [train|smoke]

The default action is train. Both actions run the tokenizer preflight first.
SHOPPING_GRPO_DIR defaults to ../shopping-grpo-longhorizon.
SFT_OUTPUT_DIR defaults to outputs/sft. Training reads data/sft/train.jsonl.
SWANLAB_PROJECT defaults to shopping-data. SWANLAB_MODE defaults to online.
Set SWANLAB_RUN_NAME to choose a run name. Authenticate with swanlab login or SWANLAB_API_KEY.
EOF
}

mode="${1:-train}"
case "$mode" in
  -h|--help) usage; exit 0 ;;
  train|smoke) ;;
  *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  usage >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
shopping_grpo="${SHOPPING_GRPO_DIR:-$root/../shopping-grpo-longhorizon}"
python="$shopping_grpo/.venv/bin/python"
trainer="$shopping_grpo/scripts/train_lora_sft.py"
output_dir="${SFT_OUTPUT_DIR:-$root/outputs/sft}"
train_data="$root/data/sft/train.jsonl"

if [[ ! -x "$python" || ! -f "$trainer" ]]; then
  printf 'ShoppingGRPO training environment is missing at %s. Run uv sync --locked --extra sft --python 3.12 there.\n' "$shopping_grpo" >&2
  exit 1
fi
if [[ -z "${BASE_MODEL:-}" || ! -f "$BASE_MODEL/config.json" ]]; then
  printf 'Set BASE_MODEL to the local Qwen3.5-2B snapshot used for base evaluation.\n' >&2
  exit 1
fi
base_model="$(cd "$BASE_MODEL" && pwd -P)"
if [[ ! -s "$train_data" ]]; then
  printf 'Missing training dataset %s. Run uv run --locked python -m teacher_agent.export_sft or copy the exported file.\n' "$train_data" >&2
  exit 1
fi

swanlab_mode="${SWANLAB_MODE:-online}"
case "$swanlab_mode" in
  online|local) ;;
  *) printf 'SWANLAB_MODE must be online or local.\n' >&2; exit 2 ;;
esac
swanlab_project="${SWANLAB_PROJECT:-shopping-data}"
run_name="${SWANLAB_RUN_NAME:-qwen35-2b-lora-sft}"

adapter="$output_dir/adapter"
preflight_args=(--model "$base_model" --train "$train_data" --max-length 24576)
training_limit=(--max-steps -1)
if [[ "$mode" == smoke ]]; then
  adapter="$output_dir/smoke-adapter"
  smoke_dir="$(mktemp -d)"
  trap 'rm -rf -- "$smoke_dir"' EXIT
  train_data="$smoke_dir/smoke.jsonl"
  preflight_args+=(--smoke-output "$train_data")
  training_limit=(--max-steps 1)
  run_name="$run_name-smoke"
fi
if [[ -e "$adapter" || -L "$adapter" ]]; then
  printf 'Output already exists at %s. Set SFT_OUTPUT_DIR to a new directory for another run.\n' "$adapter" >&2
  exit 1
fi

"$python" -B - <<'PY'
import swanlab  # Check the locked SDK before initializing the trainer.
import torch
from transformers.integrations.integration_utils import get_reporting_integration_callbacks

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("This training recipe needs a CUDA GPU with BF16 support.")
get_reporting_integration_callbacks(["swanlab"])
free, total = torch.cuda.mem_get_info()
print(f"Training GPU: {torch.cuda.get_device_name()} ({free / 2**30:.1f}/{total / 2**30:.1f} GiB free)")
PY

"$python" -B -m teacher_agent.sft_preflight "${preflight_args[@]}"

mkdir -p "$output_dir"
mkdir "$adapter"
"$python" -B -u "$trainer" \
  --model "$base_model" --train "$train_data" --output "$adapter" \
  --max-length 24576 --epochs 1 --learning-rate 5e-5 \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 8 --warmup-ratio 0.03 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --seed 42 \
  --dtype bf16 --attention-implementation sdpa --gradient-checkpointing \
  --swanlab --swanlab-project "$swanlab_project" --swanlab-run-name "$run_name" \
  --swanlab-mode "$swanlab_mode" --logging-steps 1 "${training_limit[@]}" \
  2>&1 | tee "$adapter/train.log"

if [[ ! -s "$adapter/adapter_model.safetensors" || ! -s "$adapter/train_summary.json" ]]; then
  printf 'Training did not produce the final adapter and summary at %s.\n' "$adapter" >&2
  exit 1
fi
