#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

usage() {
    cat <<'EOF'
用法:
  [ENV_VARS...] bash run_benchmark_decode.sh [benchmark_decode.py CLI 覆盖参数...]

常用环境变量 (CLI 透传参数优先级更高):
  BASE_URL=<URL>            目标服务地址 (默认 http://127.0.0.1:10016)
  MODEL=<PATH_OR_NAME>      模型路径/名称 (默认 /module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8)
  DP_SIZE=<INT>             Attention DP 并发分组数 (未指定时自动探测 /server_info，失败回退 HCU_NUM 或 32)
  MIN_BS=<INT>              每 DP rank 最小 local bs (默认 1)
  MAX_BS=<INT>              每 DP rank 最大 local bs (默认 10)
  BS_STEP=<INT>             local bs 步长 (默认 1)
  MIN_INPUT_K=<FLOAT>       最小输入长度 K (默认 110)
  MAX_INPUT_K=<INT>         最大输入长度 K (默认 110)
  MAX_KVCACHE_K=<INT>       每 rank 最大 KV token 预算 K (默认 1500)
  OTHER_OUT=<INT>           背景请求输出长度 (默认 1024)
  TARGET_OUT=<INT>          目标请求输出长度 (默认 512)
  NUM_REPEATS=<INT>         重复轮数 (默认 3)
  SAVE_PATH=<DIR>           结果保存目录 (默认 ./decode_results)
  PLOT=0|1                  是否绘图 (venv 无 matplotlib，默认 0 传 --no-plot)
  DRY_RUN=0|1               1: 仅打印实际执行命令不运行

Profiling 开关 (也可直接传 --profile / --profile-bs ...):
  PROFILE=0|1               1: 开启 /start_profile trace 抓取 (默认 0)
  PROFILE_OUTPUT_DIR=<DIR>  多机共享 trace 目录 (默认 /home/proj_sglang_open/profile/decode_bench_traces)
  PROFILE_STEPS=<INT>       抓取步数 (默认 8; <=0 时 wave 结束调 /stop_profile)
  PROFILE_BS=<CSV>          仅抓取指定 local bs (如 "8,10")
  PROFILE_INPUT_LEN=<CSV>   仅抓取指定 prompt_len (如 "111596")
  PROFILE_REPEAT=<INT>      抓取第几轮 repeat (默认 0; -1 表示全抓)
  PROFILE_DELAY=<FLOAT>     稳态确认后延迟秒数 (默认 0.65)
  PROFILE_TAG=<STR>         trace 子目录前缀

示例:
  bash run_benchmark_decode.sh --profile --profile-bs 8 --min-batch-size 8 --max-batch-size 8 --num-repeats 1
  PROFILE=1 PROFILE_BS=8,10 bash run_benchmark_decode.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

USER_HCU_NUM=${HCU_NUM:-}
if [[ -f /opt/open-sglang/env.sh ]]; then
    source /opt/open-sglang/env.sh >/dev/null 2>&1 || source /opt/open-sglang/env.sh
fi
PYTHON_BIN=${OPEN_SGLANG_PYTHON:-$(command -v python3)}

BASE_URL=${BASE_URL:-http://127.0.0.1:10016}
MODEL=${MODEL:-/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}
MIN_INPUT_K=${MIN_INPUT_K:-110}
MAX_INPUT_K=${MAX_INPUT_K:-110}
STEP_INPUT_K=${STEP_INPUT_K:-32}
MAX_KVCACHE_K=${MAX_KVCACHE_K:-1500}
MIN_BS=${MIN_BS:-1}
MAX_BS=${MAX_BS:-10}
BS_STEP=${BS_STEP:-1}
OTHER_OUT=${OTHER_OUT:-1024}
TARGET_OUT=${TARGET_OUT:-512}
NUM_REPEATS=${NUM_REPEATS:-3}
SAVE_PATH=${SAVE_PATH:-./decode_results}
FAKE_PREFILL=${FAKE_PREFILL:-1}
PLOT=${PLOT:-0}
DRY_RUN=${DRY_RUN:-0}

PROFILE=${PROFILE:-0}
PROFILE_OUTPUT_DIR=${PROFILE_OUTPUT_DIR:-}
PROFILE_STEPS=${PROFILE_STEPS:-}
PROFILE_BS=${PROFILE_BS:-}
PROFILE_INPUT_LEN=${PROFILE_INPUT_LEN:-}
PROFILE_REPEAT=${PROFILE_REPEAT:-}
PROFILE_DELAY=${PROFILE_DELAY:-}
PROFILE_TAG=${PROFILE_TAG:-}

# 若 CLI 透传了 --base-url 或 --dp-size，优先用于代理旁路与服务探测
EFFECTIVE_BASE_URL="$BASE_URL"
CLI_HAS_DP=0
cli_args=("$@")
for ((idx = 0; idx < ${#cli_args[@]}; idx++)); do
    case "${cli_args[$idx]}" in
        --base-url)
            if (( idx + 1 < ${#cli_args[@]} )); then
                EFFECTIVE_BASE_URL="${cli_args[$((idx + 1))]}"
            fi
            ;;
        --base-url=*)
            EFFECTIVE_BASE_URL="${cli_args[$idx]#--base-url=}"
            ;;
        --dp-size|--dp-size=*)
            CLI_HAS_DP=1
            ;;
    esac
done

URL_HOST=$(printf '%s' "$EFFECTIVE_BASE_URL" | sed -E 's#^https?://([^/:]+).*#\1#')
for _host in 127.0.0.1 localhost "$URL_HOST"; do
    [[ -n "$_host" ]] || continue
    if [[ ",${no_proxy:-}," != *",${_host},"* ]]; then
        no_proxy="${no_proxy:+${no_proxy},}${_host}"
    fi
done
export no_proxy
export NO_PROXY="${no_proxy}"

DP_SIZE=${DP_SIZE:-}
if [[ -z "$DP_SIZE" && "$CLI_HAS_DP" == "0" ]]; then
    if [[ "$DRY_RUN" != "1" ]] && command -v curl >/dev/null 2>&1; then
        DP_SIZE=$(
            curl -sf -m 3 "${EFFECTIVE_BASE_URL%/}/server_info" 2>/dev/null | "$PYTHON_BIN" -S -c '
import json, sys
try:
    d = json.load(sys.stdin)
    dp = int(d.get("attn_dp_size") or d.get("dp_size") or 0)
    if dp > 0:
        print(dp)
except Exception:
    pass
' 2>/dev/null || true
        )
    fi
    DP_SIZE=${DP_SIZE:-${USER_HCU_NUM:-32}}
fi

CMD=(
    "$PYTHON_BIN" "$SCRIPT_DIR/benchmark_decode.py"
    --base-url "$BASE_URL"
    --model "$MODEL"
    --dp-size "${DP_SIZE:-${USER_HCU_NUM:-32}}"
    --min-input-length-k "$MIN_INPUT_K"
    --max-input-length-k "$MAX_INPUT_K"
    --max-input-length-step-k "$STEP_INPUT_K"
    --max-total-kvcache-length-k "$MAX_KVCACHE_K"
    --min-batch-size "$MIN_BS"
    --max-batch-size "$MAX_BS"
    --max-batch-size-step "$BS_STEP"
    --other-request-output-length "$OTHER_OUT"
    --target-request-output-length "$TARGET_OUT"
    --num-repeats "$NUM_REPEATS"
    --save_path "$SAVE_PATH"
)

if [[ "$FAKE_PREFILL" == "1" ]]; then
    CMD+=(--fake-prefill)
else
    CMD+=(--no-fake-prefill)
fi

if [[ "$PLOT" == "1" ]]; then
    CMD+=(--plot)
else
    CMD+=(--no-plot)
fi

if [[ "$PROFILE" == "1" ]]; then
    CMD+=(--profile)
fi
[[ -n "$PROFILE_OUTPUT_DIR" ]] && CMD+=(--profile-output-dir "$PROFILE_OUTPUT_DIR")
[[ -n "$PROFILE_STEPS" ]] && CMD+=(--profile-steps "$PROFILE_STEPS")
[[ -n "$PROFILE_BS" ]] && CMD+=(--profile-bs "$PROFILE_BS")
[[ -n "$PROFILE_INPUT_LEN" ]] && CMD+=(--profile-input-len "$PROFILE_INPUT_LEN")
[[ -n "$PROFILE_REPEAT" ]] && CMD+=(--profile-repeat "$PROFILE_REPEAT")
[[ -n "$PROFILE_DELAY" ]] && CMD+=(--profile-delay "$PROFILE_DELAY")
[[ -n "$PROFILE_TAG" ]] && CMD+=(--profile-tag "$PROFILE_TAG")

CMD+=("$@")

if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
