#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

DATA_DIR="${TRAIN_DATA_PATH:-${SCRIPT_DIR}/data_sample_1000_rowgroups}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/din_top1_strong_gate15}"
PYTHON_BIN="${PYTHON_BIN:-conda run -n taac python}"

mkdir -p "${OUT_DIR}/checkpoints" "${OUT_DIR}/logs" "${OUT_DIR}/tf_events"

${PYTHON_BIN} "${SCRIPT_DIR}/train.py" \
  --data_dir "${DATA_DIR}" \
  --ckpt_dir "${OUT_DIR}/checkpoints" \
  --log_dir "${OUT_DIR}/logs" \
  --tf_events_dir "${OUT_DIR}/tf_events" \
  --batch_size "${BATCH_SIZE:-256}" \
  --num_epochs "${NUM_EPOCHS:-1}" \
  --patience "${PATIENCE:-2}" \
  --num_workers "${NUM_WORKERS:-0}" \
  --train_ratio "${TRAIN_RATIO:-1.0}" \
  --valid_ratio "${VALID_RATIO:-0.2}" \
  --ns_tokenizer_type rankmixer \
  --user_ns_tokens 3 \
  --item_ns_tokens 4 \
  --num_queries 2 \
  --ns_groups_json "" \
  --emb_skip_threshold 1000000 \
  --hash_bucket_size 100000 \
  --use_target_attention \
  --num_cross_layers 2 \
  --cross_low_rank 64 \
  --use_se_net \
  --use_ns_self_attn \
  --use_ns_output_fusion \
  --use_temporal_bias \
  --use_time_gap \
  --precision "${PRECISION:-fp32}" \
  --lr_schedule cosine \
  --warmup_steps "${WARMUP_STEPS:-50}" \
  --ema_decay "${EMA_DECAY:-0.0}" \
  --label_smoothing "${LABEL_SMOOTHING:-0.01}" \
  --weight_decay "${WEIGHT_DECAY:-0.02}" \
  --loss_type bce_pairwise \
  --pairwise_lambda 0.05 \
  --din_attention_variant strong \
  --target_match_gate_init -1.5 \
  "$@"
