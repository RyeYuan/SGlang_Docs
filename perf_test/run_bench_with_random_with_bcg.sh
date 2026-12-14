#!/bin/bash
# Random token + BCG prefix-cache benchmark runner (supports PD router /generate and single-node /v1/completions).
# Row format: "input_tokens output_tokens cache_hit_pct concurrency [concurrency ...]"
# Release runs after sourcing /opt/open-sglang/env.sh:
# BENCH_PROFILE=prefill BENCH_API=generate bash run_bench_with_random_with_bcg.sh
# BENCH_PROFILE=decode FAKE_PREFILL=1 HCU_NUM=8 bash run_bench_with_random_with_bcg.sh
# Set HCU_NUM=16 on the EP16 leader. Add DECODE_CASES=110k for the extra sweep.
# For 90% requested prefix reuse start P with PC_ENABLE=1 and set PREFILL_CACHE_HIT=90.
# Override cases via:
#   1) Editing DEFAULT_PD_CASES below
#   2) Positional args: bash run_bench_with_random_with_bcg.sh "4096 16 0 4 8" "51200 1 0 4"
#   3) Env var CASES (newline-delimited rows)
set -euo pipefail

# ==============================================================================
# Editable PD test cases (active when BENCH_PROFILE=pd and no CLI/CASES override)
# Format: "input_tokens output_tokens cache_hit_pct concurrency [concurrency ...]"
# ==============================================================================
DEFAULT_PD_CASES=(
    "131072 1 0 256"
    # "4096 1 0 4 8 16 32"
    # "51200 1 0 4 8 16"
    # "4096 256 0 8 16 32"
    # "4096 16 90 4 8 16"   # Use only when radix cache is enabled on the server
)

# Ensure local router/worker calls bypass any external HTTP proxy.
for _host in 127.0.0.1 localhost; do
    if [[ ",${no_proxy:-}," != *",${_host},"* ]]; then
        no_proxy="${no_proxy:+${no_proxy},}${_host}"
    fi
done
export no_proxy
export NO_PROXY="${no_proxy}"

profile=${BENCH_PROFILE:-}
if [[ -z "${profile}" ]]; then
    if [[ "${BASE_URL:-}" == *":30000"* ]] || {
        [[ -z "${BASE_URL:-}" && -z "${PD_MODE:-}" ]] &&
        curl -sf -m 2 http://127.0.0.1:30000/health >/dev/null 2>&1
    }; then
        profile=pd
    elif [[ "${PD_MODE:-}" == decode ]] || [[ "${BASE_URL:-}" == *":10016"* ]] || {
        [[ -z "${BASE_URL:-}" && -z "${PD_MODE:-}" ]] &&
        ! curl -sf -m 2 http://127.0.0.1:10015/health >/dev/null 2>&1 &&
        curl -sf -m 2 http://127.0.0.1:10016/health >/dev/null 2>&1
    }; then
        profile=decode
    else
        probe_model=${MODEL:-/module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/}
        probe_model=${probe_model%/}
        if [[ ${probe_model##*/} == DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head ]]; then
            profile=prefill
        else
            profile=decode
        fi
    fi
fi

case "${profile}" in
    pd)
        BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
        BENCH_API=${BENCH_API:-generate}
        SAVE_ROOT=${SAVE_ROOT:-./results_pd}
        cases=("${DEFAULT_PD_CASES[@]}")
        ;;
    prefill)
        BASE_URL=${BASE_URL:-http://127.0.0.1:10015}
        BENCH_API=${BENCH_API:-completions}
        SAVE_ROOT=${SAVE_ROOT:-./results_prefill}
        # Select 90 on a prefix-cache-enabled service for the warm-prefix sheet rows.
        hit=${PREFILL_CACHE_HIT:-0}
        # Final sheet: 4K, 50K, 64K, 128K x seven concurrency levels.
        cases=()
        for input in 4096 51200 65536 131072; do
            cases+=("${input} 1 ${hit} 4 8 16 32 64 128 512")
        done
        ;;
    decode)
        BASE_URL=${BASE_URL:-http://127.0.0.1:10016}
        BENCH_API=${BENCH_API:-generate}  # /generate returns spec_accept_length
        SAVE_ROOT=${SAVE_ROOT:-./results_fakep}
        # Final sheet uses global concurrency. For the additional 110K sweep,
        # compare both equal per-DP loads and equal global concurrency.
        case "${DECODE_CASES:-sheet}" in
            sheet)
                cases=()
                for input in 4096 51200 65536 131072; do
                    cases+=("$input 1024 0 8 16 32 64 128 256")
                done
                ;;
            110k)
                case "${HCU_NUM:-8}" in
                    8)  cases=("112640 1024 0 8 16 24 32 40 48 64 80") ;;
                    16) cases=("112640 1024 0 16 32 48 64 80") ;;
                    *) echo "110k requires HCU_NUM=8 or 16" >&2; exit 2 ;;
                esac
                ;;
            *) echo "Expected DECODE_CASES=sheet|110k" >&2; exit 2 ;;
        esac
        ;;
    *) echo "Unknown BENCH_PROFILE: ${profile}" >&2; exit 2 ;;
esac

if [[ -z "${MODEL:-}" ]]; then
    detected_model=$(
        curl -sf -m 3 "${BASE_URL%/}/v1/models" 2>/dev/null | python3 -S -c '
import json, sys
try:
    data = json.load(sys.stdin).get("data") or []
    if data and isinstance(data[0], dict) and data[0].get("id"):
        print(data[0]["id"])
except Exception:
    pass
' 2>/dev/null || true
    )
    if [[ -n "${detected_model}" ]]; then
        MODEL="${detected_model}"
    elif [[ -d /module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head ]]; then
        MODEL="/module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/"
    else
        MODEL="/public/opendas/DL_DATA/llm-models/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/"
    fi
fi
TOKENIZER_PATH=${TOKENIZER_PATH:-${MODEL}}

fake_prefill=${FAKE_PREFILL:-}
if [[ -z "${fake_prefill}" ]]; then
    disagg_mode=$(
        curl -sf -m 3 "${BASE_URL%/}/get_model_info" 2>/dev/null | python3 -S -c '
import json, sys
try:
    print(json.load(sys.stdin).get("disaggregation_mode") or "")
except Exception:
    pass
' 2>/dev/null || true
    )
    if [[ "${disagg_mode}" == "decode" ]]; then
        fake_prefill=1
    else
        fake_prefill=0
    fi
fi

hcu_num=${HCU_NUM:-}
if [[ -z "${hcu_num}" ]]; then
    hcu_num=$(
        curl -sf -m 3 "${BASE_URL%/}/server_info" 2>/dev/null | python3 -S -c '
import json, sys
try:
    d = json.load(sys.stdin)
    tp = int(d.get("tp_size") or 0)
    dp = int(d.get("dp_size") or 1)
    print(max(tp, dp) if tp else "")
except Exception:
    pass
' 2>/dev/null || true
    )
fi

if (( $# )); then
    cases=("$@")
elif [[ -n "${CASES:-}" ]]; then
    mapfile -t cases <<< "${CASES}"
fi

RUN_TS=${RUN_TS:-$(date +"%Y-%m-%d-%H-%M-%S")}
CSV_PATH=${CSV_PATH:-${SAVE_ROOT}/${RUN_TS}_all_cases_prefix_cache_benchmark.csv}
request_multiplier=${REQUEST_MULTIPLIER:-4}
if [[ ! "${request_multiplier}" =~ ^[1-9][0-9]*$ ]]; then
    echo "REQUEST_MULTIPLIER must be a positive integer" >&2; exit 2
fi
CASE_WARMUP_REPEATS=${CASE_WARMUP_REPEATS:-1}
HTTP_WARMUP_REQUESTS=${HTTP_WARMUP_REQUESTS:-4}

run_case() {
    local input_len=$1
    local output_len=$2
    local cache_hit=$3
    local concurrency=$4
    local case_multiplier=$request_multiplier
    # Historical single-P runs use one wave of 512 requests at concurrency 512.
    if [[ ${profile} == prefill && ${concurrency} == 512 && -z ${REQUEST_MULTIPLIER:-} ]]; then
        case_multiplier=1
    fi
    local num_prompts=$((concurrency * case_multiplier))

    local prefix_warmup_requests=16
    if [[ "${cache_hit}" == "0" || "${cache_hit}" == "0.0" ]]; then
        prefix_warmup_requests=0
    fi

    local namespace="bcg-${input_len}-${concurrency}"
    if [[ ${profile} == prefill || ${profile} == pd || ${profile} == decode ]]; then
        # Distinct runs must not collide in JSON report lookup or warm random suffixes.
        namespace="bcg-${RUN_TS}-${input_len}-${cache_hit}-${concurrency}"
    fi
    local case_name="in${input_len}_out${output_len}_hit${cache_hit}_np${concurrency}"
    local case_save_root="${SAVE_ROOT}/${case_name}"
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        echo "profile=${profile} api=${BENCH_API} url=${BASE_URL} model=${MODEL} fake_prefill=${fake_prefill} input=${input_len} output=${output_len} hit=${cache_hit} concurrency=${concurrency} num_prompts=${num_prompts}"
        return
    fi
    mkdir -p "${case_save_root}" "$(dirname "${CSV_PATH}")"

    echo "===================================================="
    echo "profile=${profile}, api=${BENCH_API}, base_url=${BASE_URL}"
    echo "input=${input_len}, output=${output_len}, radix_cache_hit=${cache_hit}%, num_prompts=${num_prompts}"
    echo "concurrency=${concurrency}, request_multiplier=${case_multiplier}"
    echo "save_path=${case_save_root}"
    echo "csv_path=${CSV_PATH}"
    echo "===================================================="

    local -a transport_args=()
    if [[ ${profile} == prefill || ${profile} == pd || ${profile} == decode ]]; then
        transport_args+=(--fresh-http-connections --prompt-seed-namespace "bcg-${input_len}-${cache_hit}-${concurrency}")
    fi
    if [[ ${fake_prefill} == 1 ]]; then
        transport_args+=(--fake-prefill)
    fi
    python3 "$(dirname "${BASH_SOURCE[0]}")/bcg_prefix_cache_benchmark.py" \
        --api "${BENCH_API}" \
        "${transport_args[@]}" \
        --prompt-namespace "${namespace}" --mode fixed \
        --base-url "${BASE_URL}" \
        --model "${MODEL}" \
        --input-lengths "${input_len}" \
        --output-length "${output_len}" \
        --prefix-cache-hit "${cache_hit}" \
        --concurrency-list "${concurrency}" \
        --request-multiplier "${case_multiplier}" \
        --http-warmup-requests "${HTTP_WARMUP_REQUESTS}" \
        --case-warmup-repeats "${CASE_WARMUP_REPEATS}" \
        --prefix-dp-size 8 \
        --prefix-block-size 256 \
        --prefix-align-policy floor \
        --prefix-warmup-requests "${prefix_warmup_requests}" \
        --tokenizer-path "${TOKENIZER_PATH}" \
        --save-path "${case_save_root}" \
        --csv-path "${CSV_PATH}"

    if [[ ${profile} == prefill || ${profile} == pd || ${profile} == decode ]]; then
        python3 -S - "${case_save_root}" "${namespace}" "${num_prompts}" "${hcu_num}" <<'PYRESULT'
import json
import sys
from pathlib import Path

root, namespace, expected, hcu_num = sys.argv[1:]
rows = []
for report in Path(root).glob("*_prefix_cache_benchmark.json"):
    data = json.loads(report.read_text())
    if data["args"]["prompt_namespace"] == namespace:
        rows.extend(r for r in data["rows"] if r["phase"] == "bench")
if len(rows) != 1:
    raise SystemExit(f"Expected one benchmark row for {namespace} in {root}, got {len(rows)}")
row = rows[0]
if row["failed_requests"] or row["completed_requests"] != int(expected):
    raise SystemExit(f"Incomplete benchmark for {namespace}; check {root}")
if row["total_input_tokens"] != row["input"] * int(expected) or row["total_generated_tokens"] != row["output"] * int(expected):
    raise SystemExit(f"Token totals differ from the requested shape for {namespace}")
in_tps = row["total_input_tokens"] / row["duration_s"]
out_tps = row["total_generated_tokens"] / row["duration_s"]
per_card = f" ({out_tps / int(hcu_num):.2f} tok/s/card)" if hcu_num.isdigit() and int(hcu_num) > 0 else ""
print(
    f"Input throughput: {in_tps:.2f} tok/s | "
    f"Output throughput: {out_tps:.2f} tok/s{per_card} | "
    f"Mean TTFT: {row['mean_ttft_ms']:.2f} ms | "
    f"Mean TPOT: {row['mean_tpot_ms']:.2f} ms | "
    f"P95 TPOT: {row['p95_tpot_ms']:.2f} ms | "
    f"Mean E2E: {row['mean_e2e_latency_ms']:.2f} ms"
    + (f" | Accept length: {row['mean_accept_length']:.3f}" if "mean_accept_length" in row else "")
)
PYRESULT
    fi
}

for case_desc in "${cases[@]}"; do
    # Trim leading whitespace and skip blank/comment rows (useful when CASES comes from env).
    trimmed="${case_desc#"${case_desc%%[![:space:]]*}"}"
    if [[ -z "${trimmed}" || "${trimmed}" == \#* ]]; then
        continue
    fi
    read -r -a fields <<< "${trimmed}"

    if (( ${#fields[@]} < 4 )); then
        echo "ERROR: case missing concurrency list: ${case_desc}" >&2
        exit 1
    fi

    input_len="${fields[0]}"
    output_len="${fields[1]}"
    cache_hit="${fields[2]}"

    if [[ ! ${input_len} =~ ^[1-9][0-9]*$ || ! ${output_len} =~ ^[1-9][0-9]*$ || ! ${cache_hit} =~ ^([0-9]|[1-9][0-9])([.][0-9]+)?$|^100([.]0+)?$ ]]; then
        echo "Invalid input/output length or cache percentage: ${case_desc}" >&2; exit 2
    fi
    for concurrency in "${fields[@]:3}"; do
        if [[ ! ${concurrency} =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid concurrency: ${concurrency}" >&2; exit 2
        fi
        run_case "${input_len}" "${output_len}" "${cache_hit}" "${concurrency}"
    done
done
