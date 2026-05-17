#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

DATA_DIR="${TRAIN_DATA_PATH:-${SCRIPT_DIR}/data_sample_1000_rowgroups}"
GRID_ROOT="${DIN_GRID_ROOT:-${SCRIPT_DIR}/outputs/din_pairwise_grid}"
PYTHON_BIN="${PYTHON_BIN:-conda run -n taac python}"

mkdir -p "${GRID_ROOT}"
: > "${GRID_ROOT}/manifest.jsonl"

COMMON_ARGS=(
  --data_dir "${DATA_DIR}"
  --batch_size "${BATCH_SIZE:-256}"
  --num_epochs "${NUM_EPOCHS:-1}"
  --patience "${PATIENCE:-2}"
  --num_workers "${NUM_WORKERS:-0}"
  --train_ratio "${TRAIN_RATIO:-1.0}"
  --valid_ratio "${VALID_RATIO:-0.2}"
  --ns_tokenizer_type rankmixer
  --user_ns_tokens 3
  --item_ns_tokens 4
  --num_queries 2
  --ns_groups_json ""
  --emb_skip_threshold 1000000
  --hash_bucket_size 100000
  --use_target_attention
  --num_cross_layers 2
  --cross_low_rank 64
  --use_se_net
  --use_ns_self_attn
  --use_ns_output_fusion
  --use_temporal_bias
  --use_time_gap
  --precision "${PRECISION:-fp32}"
  --lr_schedule cosine
  --warmup_steps "${WARMUP_STEPS:-50}"
  --ema_decay "${EMA_DECAY:-0.0}"
  --label_smoothing "${LABEL_SMOOTHING:-0.01}"
  --weight_decay "${WEIGHT_DECAY:-0.02}"
  --loss_type bce_pairwise
  --pairwise_lambda 0.05
)

run_one() {
  local name="$1"
  local description="$2"
  shift 2
  local out_dir="${GRID_ROOT}/${name}"
  mkdir -p "${out_dir}/checkpoints" "${out_dir}/logs" "${out_dir}/tf_events"

  python3 - "$GRID_ROOT/manifest.jsonl" "$name" "$description" "$*" <<'PY'
import json
import sys

manifest, name, description, args = sys.argv[1:5]
with open(manifest, "a") as f:
    f.write(json.dumps({
        "name": name,
        "description": description,
        "args": args,
    }, ensure_ascii=False) + "\n")
PY

  echo "===== ${name}: ${description} ====="
  ${PYTHON_BIN} "${SCRIPT_DIR}/train.py" \
    "${COMMON_ARGS[@]}" \
    --ckpt_dir "${out_dir}/checkpoints" \
    --log_dir "${out_dir}/logs" \
    --tf_events_dir "${out_dir}/tf_events" \
    "$@"
}

run_one "din_strong_gate2" "保留主干，强化现有 DIN 分支，gate_init=-2.0" \
  --din_attention_variant strong \
  --target_match_gate_init -2.0

run_one "din_strong_gate15" "保留主干，强化现有 DIN 分支，gate_init=-1.5" \
  --din_attention_variant strong \
  --target_match_gate_init -1.5

run_one "din_mlp_blocks2" "使用 DIN+MLP 替换 sequence self-attn，2 blocks" \
  --seq_encoder_type din_mlp \
  --din_attention_variant basic

run_one "din_mlp_blocks1" "使用 DIN+MLP 替换 sequence self-attn，1 block" \
  --seq_encoder_type din_mlp \
  --num_hyformer_blocks 1 \
  --din_attention_variant basic

run_one "din_query_pool" "用 DIN 替换 QueryGenerator 的 mean pooling" \
  --use_din_query_pooling \
  --din_attention_variant basic

run_one "din_query_pool_strong" "DIN query pooling + 强化 DIN residual" \
  --use_din_query_pooling \
  --din_attention_variant strong \
  --target_match_gate_init -2.0

${PYTHON_BIN} "${SCRIPT_DIR}/collect_auc.py" --root "${GRID_ROOT}" | tee "${GRID_ROOT}/auc_table.md"
