#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
# time_dense_feats adds one NS token, so user_ns_tokens=4 keeps
# T=num_queries*4+num_ns=16 when num_queries=2 and d_model=64.
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 4 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With time_dense_feats enabled, num_ns=13 (7 user_int + 1 user_dense
# + 4 item_int + 1 time_dense), so use --rank_mixer_mode ffn_only with
# d_model=64 because full token mixing would require d_model % T == 0.
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --rank_mixer_mode ffn_only \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     "$@"
