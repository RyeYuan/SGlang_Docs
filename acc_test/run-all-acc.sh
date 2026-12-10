#!/usr/bin/env bash
# 用 evalscope 对已启动的 sglang 服务（OpenAI 兼容接口）跑精度评测。
#
# 用法:
#   [limit=N|all] [batch=N] bash run-all-acc.sh <model_path> <port> [dataset=a,b,...]
# 例:
#   limit=200 bash run-all-acc.sh /module/DeepSeek-V4.1-Flash-Channel-FP8 10015 dataset=aa_lcr,humaneval
#   limit=all bash run-all-acc.sh /module/DeepSeek-V4.1-Flash-Channel-FP8 10015 dataset=gpqa_diamond
#
#   limit    每个 subset 评测前 N 条（0~1 的小数表示比例）；all 或不设 = 全量
#   batch    并发请求数，默认 64
#   dataset  逗号分隔，取 eval_datas/ 下的目录名，默认 humaneval
#   DATA_DIR 数据集根目录，默认 /home/scripts/acc_test/eval_datas
#
# 每个数据集单独跑一次 evalscope，跑之前把完整命令打印到终端，最后汇总分数。
set -uo pipefail
export PATH=/usr/local/bin:$PATH

DATA_DIR=${DATA_DIR:-/home/scripts/acc_test/eval_datas}

# ==================== 生成参数 ====================
# 思考开关：DeepSeek-V4.x 读 chat_template_kwargs.thinking，Qwen/GLM 读 enable_thinking，两个都带上。
THINK='{"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.05, "max_tokens": 131072,
        "timeout": 7200, "reasoning_effort": "max", "stream": true,
        "extra_body": {"chat_template_kwargs": {"thinking": true, "enable_thinking": true}}}'
NO_THINK='{"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "timeout": 7200, "stream": true,
           "extra_body": {"chat_template_kwargs": {"thinking": false, "enable_thinking": false}}}'

# 每个数据集用哪套生成参数；后面的 JSON 覆盖个别字段
gen_config_of() {
    case "$1" in
        gpqa_diamond) json_merge "$THINK" ;;
        math_500)     json_merge "$NO_THINK" '{"max_tokens": 20480}' ;;
        *)            json_merge "$NO_THINK" ;;   # humaneval / gsm8k / mmmu / aa_lcr
    esac
}

# 数据集专属参数（dataset_id 自动指向 $DATA_DIR/<dataset>，这里只写额外的）
dataset_extra_of() {
    case "$1" in
        humaneval) echo '{"review_timeout": 30, "filters": {"remove_until": "</think>"}}' ;;
        # 文档目录（AA-LCR_extracted-text.zip 解压出的 lcr/），不指定会联网下载
        aa_lcr)    echo "{\"extra_params\": {\"text_dir\": \"$DATA_DIR/aa_lcr/extracted_text/lcr\"}}" ;;
        # 本地可能只拷了部分学科：只评测已有 validation 文件的学科
        mmmu)      echo "{\"max_image_bytes\": 5242880, \"subset_list\": $(subsets_with_split "$DATA_DIR/mmmu" validation)}" ;;
        *)         echo '{}' ;;
    esac
}

# 只能用 LLM 裁判打分的数据集（evalscope JUDGE_ONLY）
JUDGE_DATASETS=(aa_lcr)
JUDGE_MODEL_ARGS='{"model_id":"glm-5.1-int4-01","api_url":"http://itokens.sourcefind.cn:10087/v1","api_key":"sk-hyq11-08fa2f136a019b4aaeb5b27a98de5a9c"}'

# ==================== 工具函数 ====================
# 深度合并若干 JSON 对象，输出单行 JSON
json_merge() {
    python3 - "$@" <<'PY'
import json, sys

def merge(a, b):
    for k, v in b.items():
        a[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a

out = {}
for s in sys.argv[1:]:
    out = merge(out, json.loads(s))
print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
PY
}

# 含 <split>-*.parquet 文件的子目录名 → JSON 数组
subsets_with_split() {
    python3 -c 'import glob, json, os, sys; d, split = sys.argv[1:3]; print(json.dumps(sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(d, "*", split + "-*.parquet"))})))' "$1" "$2"
}

# 把命令按 "一个参数一行" 打印出来，可直接复制运行（裁判 api_key 打码）
print_cmd() {
    local arg
    printf '%s %s' "$1" "$2"
    for arg in "${@:3}"; do
        if [[ $arg == --* ]]; then
            printf ' \\\n    %s' "$arg"
        else
            [[ $arg =~ ^[A-Za-z0-9_./:,=-]+$ ]] || arg="'$arg'"
            printf ' %s' "$arg"
        fi
    done
    printf '\n'
}

# 汇总 work_dir/reports 下的主指标分数，如 "Pass@1=93.3% (n=164)"
print_scores() {
    python3 - "$1" <<'PY'
import glob, json, os, sys

files = sorted(glob.glob(os.path.join(sys.argv[1], "reports", "*", "*.json")))
if not files:
    print("-")
for f in files:
    r = json.load(open(f))
    metrics = r.get("metrics") or []
    primary = [m for m in metrics if m.get("identity") == r.get("primary_metric_identity")]
    for m in (primary or metrics[:1]):
        sem = m.get("semantics") or {}
        name = sem.get("display_name") or sem.get("metric_name") or m["identity"]["name"]
        if "k" in m["identity"].get("dimensions", {}):
            name = name.replace("@k", f"@{m['identity']['dimensions']['k']}")
        score = f"{m['score'] * 100:.1f}%" if sem.get("display_unit") == "%" else f"{m['score']:.4f}"
        errored = (r.get("execution_summary") or {}).get("errored")
        print(f"{name}={score} (n={m['num']}" + (f", errored={errored})" if errored else ")"))
PY
}

# ==================== 参数解析 ====================
model_path=${1:?用法: [limit=N|all] bash run-all-acc.sh <model_path> <port> [dataset=a,b,...]}
port=${2:?缺少端口}
datasets=(humaneval)
for arg in "${@:3}"; do
    case "$arg" in
        dataset=*|datasets=*) IFS=',' read -ra datasets <<< "${arg#*=}" ;;
        *) echo "错误: 未知参数 '$arg'（只支持 dataset=a,b,c）"; exit 1 ;;
    esac
done

limit=${limit:-all}
batch=${batch:-64}
case "$limit" in
    all|ALL|None|none) limit_args=() ;;
    *)                 limit_args=(--limit "$limit") ;;
esac

model=$(basename "$model_path")
api_url=http://127.0.0.1:${port}/v1
host=$(hostname | sed 's/[0-9].*//' | tr -cd 'A-Za-z')
run_dir=./${host}_${model}/$(date +%Y%m%d_%H%M%S)
log=$run_dir/eval.log

# 先确认服务可用，免得每个数据集都超时一遍
served=$(curl -s --noproxy '*' -m 10 "$api_url/models" |
         python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null) || {
    echo "错误: $api_url 不可用，请确认 sglang 服务已在端口 $port 启动"
    exit 1
}
[ -e "$model_path" ] || echo "[WARN] 本地没有 $model_path（只作为请求里的模型名，不影响评测）"

mkdir -p "$run_dir"
{
    echo "==================== evalscope 精度评测 ===================="
    echo "服务     : $api_url  (served model: $served)"
    echo "模型名   : $model_path"
    echo "数据集   : ${datasets[*]}"
    echo "limit    : $limit$([ ${#limit_args[@]} -gt 0 ] && echo '（每个 subset）')"
    echo "并发     : $batch"
    echo "输出目录 : $run_dir"
} | tee -a "$log"

# ==================== 逐个数据集评测 ====================
declare -A status
n=0
for ds in "${datasets[@]}"; do
    n=$((n + 1))
    echo | tee -a "$log"
    echo "==================== [$n/${#datasets[@]}] $ds ====================" | tee -a "$log"

    if [ ! -d "$DATA_DIR/$ds" ]; then
        echo "[跳过] $DATA_DIR/$ds 不存在，可选: $(ls "$DATA_DIR" | tr '\n' ' ')" | tee -a "$log"
        status[$ds]=MISSING
        continue
    fi

    dataset_args=$(json_merge "{\"$ds\": {\"dataset_id\": \"$DATA_DIR/$ds\"}}" "{\"$ds\": $(dataset_extra_of "$ds")}") &&
        gen_config=$(gen_config_of "$ds") || {
        echo "[失败] $ds 的参数 JSON 不合法" | tee -a "$log"
        status[$ds]=BAD_CONFIG
        continue
    }

    cmd=(evalscope eval
        --model "$model_path"
        --api-url "$api_url"
        --api-key EMPTY
        --eval-type openai_api
        --datasets "$ds"
        --dataset-args "$dataset_args"
        --generation-config "$gen_config"
        --eval-batch-size "$batch"
        "${limit_args[@]}"
        --seed 42
        --no-timestamp
        --work-dir "$run_dir/$ds")
    if [[ " ${JUDGE_DATASETS[*]} " == *" $ds "* ]]; then
        cmd+=(--judge-model-args "$JUDGE_MODEL_ARGS")
    fi

    print_cmd "${cmd[@]}" | sed -E 's/("api_key":")[^"]+/\1***/' | tee -a "$log"
    echo "------------------------------------------------------------" | tee -a "$log"

    "${cmd[@]}" 2>&1 | tee -a "$log"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then status[$ds]=OK; else status[$ds]=FAIL; fi
done

# ==================== 汇总 ====================
{
    echo
    echo "==================== 结果汇总 ===================="
    for ds in "${datasets[@]}"; do
        printf '%-14s %-10s %s\n' "$ds" "${status[$ds]}" "$(print_scores "$run_dir/$ds" | paste -sd ';' -)"
    done
    echo "完整日志: $log"
} | tee -a "$log"

for ds in "${datasets[@]}"; do
    [ "${status[$ds]}" = OK ] || exit 1
done
