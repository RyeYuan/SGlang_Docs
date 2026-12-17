#!/usr/bin/env bash
# Prefill on the first 8 HCUs of one host (CP8 / EP8). Run separately from the EP32 pair.
# MOE_MODE=deepep|megamoe   DRY_RUN=1|check|0
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/dpsk-v41-int4-common.sh"

role=prefill
moe=${MOE_MODE:-deepep}
port=${1:-10015}
model=${2:-$default_model}
location=${EPLB_LOCATION:-$expert_dir/C-r32-ht.pt}
chunk=${CHUNK_SIZE:-32768}
capacity=${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-4096}
init_host "$@"

args=(
    "${common_args[@]}"
    --tp-size 8 --attn-cp-size 8 --ep 8 --ep-num-redundant-experts 32
    --enable-prefill-cp --cp-strategy interleave --enable-cp-cache-layer-split
    --max-running-requests "${MAX_RUNNING_REQUESTS:-64}"
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.80}"
    --chunked-prefill-size "$chunk" --max-prefill-tokens "${MAX_PREFILL_TOKENS:-$chunk}"
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5
    --moe-a2a-backend "$moe" --speculative-moe-a2a-backend "$moe"
)
configure_moe
run_or_preview
