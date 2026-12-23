#!/usr/bin/env bash
# ==============================================================================
# DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 | 64CU 超节点 EP32 DP32 Decode 启动脚本
# 运行位置: super-node-1 (pod2c1, NODE_RANK=0) & super-node-2 (pod2c2, NODE_RANK=1)
# 对齐基准:
#   1. 72CU 超节点实测脚本 (dpsk-v41-int4-72cu.sh)
#   2. gfx938 W4A8 Decode GEMM 调优配置
#   3. SGLang v0.5.22 + hcu_sglang / hcu_adapter (支持 DeepEP / MegaMoE + CUDA Graph + Weight-Cache)
#
# 用法示例:
#   bash dpsk-v41-int4-best-start-d.sh --help
#   DRY_RUN=1 MOE_MODE=megamoe bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=1 MOE_MODE=megamoe WEIGHT_CACHE=daemon bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=1 MOE_MODE=megamoe WEIGHT_CACHE=client bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=check MOE_MODE=megamoe WEIGHT_CACHE=daemon bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=check MOE_MODE=megamoe WEIGHT_CACHE=client bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=daemon bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=client bash dpsk-v41-int4-best-start-d.sh
#   DRY_RUN=shapes MOE_MODE=megamoe bash dpsk-v41-int4-best-start-d.sh
#   # 64CU BS=32 最优预设 (MegaMoE MLS + Draft EPLB + mHC tf32 + hybrid GEMM + DeepGEMM FP4 + AITER Gather, ~74.7 ms/step):
#   DRY_RUN=0 FAKE_P=1 bash dpsk-v41-int4-best-start-d.sh
# ==============================================================================
set -eo pipefail
ulimit -c 0

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "[INT4-Decode] ERROR: $*" >&2; exit 2; }

usage() {
    cat <<'EOF'
用法:
  [ENV_VARS...] bash dpsk-v41-int4-best-start-d.sh [OPTIONS] [PORT [MODEL_PATH]]

选项:
  -h, --help                 显示本帮助并退出
  --model-path <PATH>        指定模型目录 (默认: /module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8)
  --prefetch-checkpoints     兼容 72cu 习惯参数 (v0.5.22 已不支持旧 --weight-loader-prefetch-checkpoints，脚本将提示后忽略)

核心环境变量:
  DRY_RUN=1|check|0|shapes   1: 预览配置 | check: 校验 CLI/模型/EPLB/算子/IPC | 0: 启动服务 | shapes: 导出 MegaMoE Shape (默认 1)
  MOE_MODE=deepep|megamoe    Target/DSpark MoE 通信与计算后端 (默认 megamoe; 两者均开启 Decode CUDA Graph)
  DISAGG_MODE=decode|none|off      PD 模式: decode (默认, PD 分离) | none/off (统一 PD, 用于精度评测; 支持 PD_OPEN=0 别名)
  CHUNKED_PREFILL_SIZE=<INT>       统一 PD 下 --chunked-prefill-size (默认 8192 = 256/rank across DP32)
  MAX_PREFILL_TOKENS=<INT>         统一 PD 下 --max-prefill-tokens (默认 8192)
  WEIGHT_CACHE=off|daemon|client   Weight-Cache 模式 (兼容 WEIGHT_CACHE_MODE 别名; 默认 off; 统一 PD 仅支持 off)
  WEIGHT_CACHE_DIST_INIT_METHOD=<tcp://HOST:PORT>   daemon 分布式初始化地址 (默认按 DIST_INIT_ADDR 端口+100 自动派生)
  WEIGHT_CACHE_SOCKET=<PATH>       可选自定义 weight-cache Unix socket 路径
  WEIGHT_CACHE_TIMEOUT=<SECS>      可选 weight-cache 超时时间
  WEIGHT_CACHE_FORCE=0|1           1: daemon 清理旧 socket/.ready 后启动 (默认 0)
  SGLANG_HCU_DSV41_DECODE_GEMM=blas|hybrid  默认 hybrid，仅对选中的尺寸启用手写 GEMM，blas 使用调优后的 BLAS
  GEMM_TUNING_ROOT=<DIR>     GEMM 调优结果目录 (默认 /home/daishiqiang/sglang-ws/gemm_1221_64cu/result; 传 none 可禁用)
  FAKE_P=0|1                 1: 启用模拟接受长度 (默认 SGLANG_SIMULATE_ACC_LEN=3.7, match-expected; 默认 0)
  EP_STATIC_DISPATCH_POLICY=<POLICY>   Static 专家副本策略: striped (默认) | locality_fair | nearest
  DRAFT_EPLB_MAP=<PATH|off>  Draft Static EPLB 映射 .pt (默认 /home/proj_sglang_open/expert_dist/draft_ep32_bs30_r32.pt; 传 off 可关闭)
  MEM_FRACTION_STATIC=<FLOAT>          静态显存比例 (decode 默认 0.79，统一 PD 默认 0.83)
  SGLANG_HCU_MHC_MIX_DOT_PRECISION=tf32|fp32   mHC 边界混合 dot 精度 (默认 tf32)
  SIMULATE_ACC_LEN=<FLOAT>   直接指定模拟接受长度 (设置且非 0/off 时生效)
  PROFILE_MODE=0|1           0: 正常性能/SLA 模式 (默认); 1: 开启 GPU kernel + cpu_op trace 抓取环境
  SGLANG_TORCH_PROFILER_DIR=<DIR>   PROFILE_MODE=1 时默认 trace 根目录 (默认 /home/proj_sglang_open/profile/decode_bench_traces)
  SGLANG_DSV41_HCU_INT8_INDEXER=0|1   0: 使用默认 FP4 Indexer (对齐 72cu); 1: 强制 INT8 Indexer (默认 0)
  SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND=deepgemm|lightop   FP4 paged MQA logits 后端 (默认 deepgemm)
  DG_FP4_PAGED_MQA_KERNEL=auto|row_reuse|bf8   DeepGEMM FP4 内核选择 (默认 auto)
  SGLANG_DSV4_HCU_BF16_GATHER_BACKEND=aiter|lightop   DSV4 FP8->BF16 KV gather 后端 (默认 aiter)
  SGLANG_DSV41_SWIGLU_QUANT_BACKEND=aiter|lightop     PR #261 SwiGLU d=2304 INT8 量化后端 (默认 aiter)
  SGLANG_HCU_DSV41_MHC_BLOCK32=0|1                  mHC boundary block32 路径 (默认 1)
  SGLANG_HCU_LIGHTOP_MHC_BOUNDARY=0|4               mHC boundary AITER wave4/packed_verify (默认 4)
  SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN=0|1          mHC RMSNorm+INT8+Sinkhorn 单 launch (默认 1)
  SGLANG_HCU_MHC_PACK120=0|1                        mHC packed_verify 权重重排 (默认 1，覆盖 BS 1..32)
  SGLANG_HCU_FAST_CANDIDATE_TOPK=0|1                PR #347 快速候选 TopK (默认 1)
  SGLANG_DSV4_HCU_VERIFY_COMPACT_DEDUP=0|1          PR #347 verify compact gather 去重 (默认 1)
  DEEP_EP_NORMAL_MNVL=0|1             0: 对齐 72cu Decode low_latency 默认关闭; 1: 显式开启 (默认 0)
  LOG_TO_FILE=1|0            DRY_RUN=0 时是否自动写入 $LOG_DIR/decode_rank*.log (默认 1)
EOF
}

# 解析 CLI 选项与位置参数 [PORT [MODEL_PATH]]
POSITIONAL_ARGS=()
MODEL_PATH_OVERRIDE=""
while (($#)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --model-path)
            (($# >= 2)) && [[ -n "${2:-}" && "${2:-}" != -* ]] || die "$1 requires a non-empty path"
            MODEL_PATH_OVERRIDE=$2
            shift 2
            ;;
        --prefetch-checkpoints)
            echo "[INT4-Decode] NOTICE: --prefetch-checkpoints 对应旧版 --weight-loader-prefetch-checkpoints，当前 SGLang v0.5.22 未提供该参数，已忽略。" >&2
            shift
            ;;
        -*)
            die "Unknown option: $1 (use --help)"
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift
            ;;
    esac
done
((${#POSITIONAL_ARGS[@]} <= 2)) || die "Usage: $0 [OPTIONS] [PORT [MODEL_PATH]]"

# ==============================================================================
# 1. 核心可配置参数 (均支持外部环境变量覆盖)
# ==============================================================================
DRY_RUN=${DRY_RUN:-1}                                                     # 1: 预览 | check: 校验 | 0: 启动 | shapes: 导出 Shape
PORT=${POSITIONAL_ARGS[0]:-10016}
MODEL_PATH=${MODEL_PATH_OVERRIDE:-${POSITIONAL_ARGS[1]:-/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}}

# --- MoE 后端开关 (同时控制 Target 模型与 DSPARK Draft 模型) ---
MOE_MODE=${MOE_MODE:-megamoe}                                             # deepep | megamoe
DSPARK_MOE_MODE=${DSPARK_MOE_MODE:-$MOE_MODE}
MOE_RUNNER_BACKEND=${MOE_RUNNER_BACKEND:-deep_gemm}                       # deep_gemm
DSPARK_MOE_RUNNER_BACKEND=${DSPARK_MOE_RUNNER_BACKEND:-$MOE_RUNNER_BACKEND}
DEEPEP_MODE=${DEEPEP_MODE:-low_latency}                                   # low_latency | auto
DEEPEP_MAX_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-256}
MEGA_MOE_RUNTIME=${SGLANG_HCU_MEGA_MOE_RUNTIME:-deep_gemm}
MEGA_MOE_PEER_MEMORY=${DG_MEGA_PEER_MEMORY:-rpc}
MEGA_MOE_MAX_TOKENS_PER_RANK=${MEGA_MOE_MAX_TOKENS_PER_RANK:-${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-256}}
W4A8_HIPC_TUNING=${SGLANG_HCU_DSV41_W4A8_HIPC_TUNING:-1}

# --- 集群与并行拓扑 ---
TP_SIZE=${TP_SIZE:-32}
ATTN_DP_SIZE=${ATTN_DP_SIZE:-32}
EP_SIZE=${EP_SIZE:-32}
NNODES=${NNODES:-2}
LOCAL_HCUS=${LOCAL_HCUS:-16}
MASTER_IP=${MASTER_IP:-10.243.1.5}
PEER2_IP=${PEER2_IP:-10.243.1.6}
DIST_INIT_ADDR=${DIST_INIT_ADDR:-${MASTER_IP}:6244}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
DIST_TIMEOUT=${DIST_TIMEOUT:-1800}

# --- PD 模式 (需在 source env.sh 之前读取用户显式传入的 PD_OPEN=0) ---
if [[ -n "${DISAGG_MODE:-}" ]]; then
    DISAGG_MODE="$DISAGG_MODE"
elif [[ "${PD_OPEN:-}" == "0" ]]; then
    DISAGG_MODE="none"
else
    DISAGG_MODE="decode"
fi
CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-8192}
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-8192}

# --- 服务容量 / 显存 / 投机采样 / EPLB / Weight-Cache ---
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-1024}
if [[ "$DISAGG_MODE" == "none" || "$DISAGG_MODE" == "off" ]]; then
    MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.83}
else
    MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.79}
fi
CUDA_GRAPH_MAX_BS_DECODE=${CUDA_GRAPH_MAX_BS_DECODE:-32}
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-0}
WEIGHT_CACHE=${WEIGHT_CACHE:-${WEIGHT_CACHE_MODE:-off}}                    # off | daemon | client
WEIGHT_CACHE_DIST_INIT_METHOD=${WEIGHT_CACHE_DIST_INIT_METHOD:-}
WEIGHT_CACHE_DIST_PORT=${WEIGHT_CACHE_DIST_PORT:-}
WEIGHT_CACHE_SOCKET=${WEIGHT_CACHE_SOCKET:-}
WEIGHT_CACHE_TIMEOUT=${WEIGHT_CACHE_TIMEOUT:-}
WEIGHT_CACHE_FORCE=${WEIGHT_CACHE_FORCE:-0}
TOKENIZER_WORKER_NUM=${TOKENIZER_WORKER_NUM:-4}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-5}
EPLB_DISPATCH=${EPLB_DISPATCH:-static}
EPLB_REDUNDANT=${EPLB_REDUNDANT:-32}
EPLB_LOCATION=${EPLB_LOCATION:-/home/proj_sglang_open/expert_dist/ep32_1120_selected_r32.pt}
DRAFT_EPLB_MAP=${DRAFT_EPLB_MAP:-/home/proj_sglang_open/expert_dist/draft_ep32_bs30_r32.pt}
LPLB_HIP_SOLVER=${SGLANG_LPLB_HIP_SOLVER:-}
LOAD_BALANCE_METHOD=${LOAD_BALANCE_METHOD:-round_robin}
EXPERT_RECORDER_MODE=${EXPERT_RECORDER_MODE:-}
EXPERT_RECORDER_DIR=${SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR:-/home/proj_sglang_open/expert_dist/w4a8_ep32_rec_raw}
TARGET_LM_HEAD_VP_SIZE=${TARGET_LM_HEAD_VP_SIZE:-${SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE:-1}}
DRAFT_LM_HEAD_VP_SIZE=${DRAFT_LM_HEAD_VP_SIZE:-1}

# --- 精度/调试/Profiling 可控开关 (默认与 72cu 实测行为对齐) ---
FAKE_P=${FAKE_P:-1}                                                       # 1: 启用模拟接受长度 (默认 3.7, match-expected)
SIMULATE_ACC_LEN=${SIMULATE_ACC_LEN:-}
PROFILE_MODE=${PROFILE_MODE:-0}                                           # 0: 性能模式 | 1: 抓 GPU kernel + cpu_op trace 模式
INT8_INDEXER=${SGLANG_DSV41_HCU_INT8_INDEXER:-0}                          # 0: 默认 FP4 Indexer (对齐 72cu); 1: 强制 INT8 Indexer
FP4_INDEXER_BACKEND=${SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND:-deepgemm} # deepgemm (默认最优) | lightop
DG_FP4_PAGED_MQA_KERNEL=${DG_FP4_PAGED_MQA_KERNEL:-auto}                   # auto (默认: dense decode bf8, 其余 row_reuse/req6) | row_reuse | bf8
BF16_GATHER_BACKEND=${SGLANG_DSV4_HCU_BF16_GATHER_BACKEND:-aiter}          # aiter (默认最优, PR #60) | lightop
SWIGLU_QUANT_BACKEND=${SGLANG_DSV41_SWIGLU_QUANT_BACKEND:-aiter}          # aiter (默认最优, PR #261) | lightop
MHC_BLOCK32=${SGLANG_HCU_DSV41_MHC_BLOCK32:-1}                            # 1: mHC block32
MHC_BOUNDARY_MODE=${SGLANG_HCU_LIGHTOP_MHC_BOUNDARY:-4}                   # 4: AITER hc_boundary_partial_wave4_out (packed_verify)
MHC_RMS_INT8_SINKHORN=${SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN:-1}          # 1: AITER rmsnorm_int8_sinkhorn_out (q11)
MHC_PACK120=${SGLANG_HCU_MHC_PACK120:-1}                                  # 1: packed_verify 权重缓存重排 (BS 1..32)
FAST_CANDIDATE_TOPK=${SGLANG_HCU_FAST_CANDIDATE_TOPK:-1}                  # PR #347 可选开关 (默认 1)
VERIFY_COMPACT_DEDUP=${SGLANG_DSV4_HCU_VERIFY_COMPACT_DEDUP:-1}           # PR #347 可选开关 (默认 1)
ENABLE_DEEP_EP_NORMAL_MNVL=${DEEP_EP_NORMAL_MNVL:-0}                      # 0: 对齐 72cu Decode low_latency 默认关闭; 1: 显式开启

# --- 网络 (16 张全量 ACTIVE RoCE 网卡) & 64CU W4A8 GEMM 调优包 ---
DEFAULT_IB_DEVICES="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11,mlx5_12,mlx5_13,mlx5_14,mlx5_15"
IB_DEVICES=${IB_DEVICES:-$DEFAULT_IB_DEVICES}
SOCKET_IFNAME=${SOCKET_IFNAME:-roce01}
GEMM_TUNING_ROOT=${GEMM_TUNING_ROOT:-/home/daishiqiang/sglang-ws/gemm_1221_64cu/result}
ENGRAM_HOST_TABLE_LAYOUT=${ENGRAM_HOST_TABLE_LAYOUT:-${SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT:-shared}}
EP_STATIC_DISPATCH_POLICY=${EP_STATIC_DISPATCH_POLICY:-${HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY:-striped}}

# --- 日志落盘 ---
LOG_TO_FILE=${LOG_TO_FILE:-1}
LOG_DIR=${LOG_DIR:-$SCRIPT_DIR/log}

# ==============================================================================
# 2. 参数与环境前置校验
# ==============================================================================
case "$DRY_RUN" in 1|check|0|shapes) ;; *) die "Invalid DRY_RUN=$DRY_RUN (expected 1|check|0|shapes)" ;; esac
case "$MOE_MODE" in deepep|megamoe) ;; *) die "MOE_MODE must be 'deepep' or 'megamoe', got: $MOE_MODE" ;; esac
[[ "$DSPARK_MOE_MODE" == "$MOE_MODE" ]] || die "Target ($MOE_MODE) and DSpark ($DSPARK_MOE_MODE) MOE_MODE must match"
case "$DISAGG_MODE" in decode|none|off) ;; *) die "DISAGG_MODE must be 'decode', 'none', or 'off', got: $DISAGG_MODE" ;; esac
case "$WEIGHT_CACHE" in off|daemon|client) ;; *) die "WEIGHT_CACHE must be 'off', 'daemon', or 'client', got: $WEIGHT_CACHE" ;; esac
if [[ "$DISAGG_MODE" == "none" || "$DISAGG_MODE" == "off" ]]; then
    [[ "$WEIGHT_CACHE" == "off" ]] || die "Unified PD (DISAGG_MODE=$DISAGG_MODE) requires WEIGHT_CACHE=off (got WEIGHT_CACHE=$WEIGHT_CACHE; see hcu_sglang/weight_cache/protocol.py:113)"
fi
case "$WEIGHT_CACHE_FORCE" in 0|1) ;; *) die "WEIGHT_CACHE_FORCE must be 0 or 1, got: $WEIGHT_CACHE_FORCE" ;; esac
case "$PROFILE_MODE" in 0|1) ;; *) die "PROFILE_MODE must be 0 or 1, got: $PROFILE_MODE" ;; esac
case "$FP4_INDEXER_BACKEND" in lightop|deepgemm) ;; *) die "SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND must be 'lightop' or 'deepgemm', got: $FP4_INDEXER_BACKEND" ;; esac
case "$DG_FP4_PAGED_MQA_KERNEL" in auto|row_reuse|bf8) ;; *) die "DG_FP4_PAGED_MQA_KERNEL must be 'auto', 'row_reuse', or 'bf8', got: $DG_FP4_PAGED_MQA_KERNEL" ;; esac
case "$BF16_GATHER_BACKEND" in lightop|aiter) ;; *) die "SGLANG_DSV4_HCU_BF16_GATHER_BACKEND must be 'lightop' or 'aiter', got: $BF16_GATHER_BACKEND" ;; esac
case "$SWIGLU_QUANT_BACKEND" in lightop|aiter) ;; *) die "SGLANG_DSV41_SWIGLU_QUANT_BACKEND must be 'lightop' or 'aiter', got: $SWIGLU_QUANT_BACKEND" ;; esac
case "$MHC_BLOCK32" in 0|1) ;; *) die "SGLANG_HCU_DSV41_MHC_BLOCK32 must be 0 or 1, got: $MHC_BLOCK32" ;; esac
case "$MHC_BOUNDARY_MODE" in 0|4) ;; *) die "SGLANG_HCU_LIGHTOP_MHC_BOUNDARY must be 0 or 4, got: $MHC_BOUNDARY_MODE" ;; esac
case "$MHC_RMS_INT8_SINKHORN" in 0|1) ;; *) die "SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN must be 0 or 1, got: $MHC_RMS_INT8_SINKHORN" ;; esac
case "$MHC_PACK120" in 0|1) ;; *) die "SGLANG_HCU_MHC_PACK120 must be 0 or 1, got: $MHC_PACK120" ;; esac
case "$FAST_CANDIDATE_TOPK" in 0|1) ;; *) die "SGLANG_HCU_FAST_CANDIDATE_TOPK must be 0 or 1, got: $FAST_CANDIDATE_TOPK" ;; esac
case "$VERIFY_COMPACT_DEDUP" in 0|1) ;; *) die "SGLANG_DSV4_HCU_VERIFY_COMPACT_DEDUP must be 0 or 1, got: $VERIFY_COMPACT_DEDUP" ;; esac

# 公共静态拓扑与投机采样参数 (服务与离线 Shape 分析共享)
DECODE_TOPOLOGY_ARGS=(
    --tp-size "$TP_SIZE"
    --attn-dp-size "$ATTN_DP_SIZE"
    --ep "$EP_SIZE"
    --ep-num-redundant-experts "$EPLB_REDUNDANT"
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size "$DSPARK_BLOCK_SIZE"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --moe-a2a-backend "$MOE_MODE"
    --speculative-moe-a2a-backend "$DSPARK_MOE_MODE"
)

if [[ "$DRY_RUN" == "shapes" ]]; then
    [[ "$MOE_MODE" == "megamoe" ]] || die "Offline shape report requires MOE_MODE=megamoe"
    exec python3 -S "$SCRIPT_DIR/dpsk-v41-int4-shapes.py" \
        --config "$MODEL_PATH/config.json" \
        "${DECODE_TOPOLOGY_ARGS[@]}" \
        --capacity "$MEGA_MOE_MAX_TOKENS_PER_RANK" \
        --input 112640 \
        --output 1024 \
        --bs 16 32 64 128 256 512 \
        --out "${SHAPE_DIR:-./int4-ep32-shapes}"
fi

source /opt/open-sglang/env.sh
set -u

case "$(hostname -s)" in
    pod2c1) AUTO_RANK=0 ;;
    pod2c2) AUTO_RANK=1 ;;
    *) die "Expected hostname pod2c1 or pod2c2, got $(hostname -s)" ;;
esac
NODE_RANK=${NODE_RANK:-$AUTO_RANK}
[[ "$NODE_RANK" == "$AUTO_RANK" ]] || die "Expected NODE_RANK=$AUTO_RANK on $(hostname -s), got $NODE_RANK"

[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && ((PORT <= 65535 && PORT != 6244 && PORT != BOOTSTRAP_PORT)) || die "Invalid or conflicting PORT=$PORT"
[[ -s "$MODEL_PATH/config.json" && -s "$MODEL_PATH/model.safetensors.index.json" ]] || die "Missing checkpoint at $MODEL_PATH"
[[ -s "$EPLB_LOCATION" ]] || die "Missing EPLB file $EPLB_LOCATION"
[[ $(cat "/sys/class/net/$SOCKET_IFNAME/operstate") == "up" ]] || die "Network interface $SOCKET_IFNAME is down"

# 与 72cu 脚本一致: 从 SOCKET_IFNAME 实时读取本节点可路由 RoCE IPv4 地址
LOCAL_HOST_IP=${SGLANG_HOST_IP_OVERRIDE:-$(python3 -S - "$SOCKET_IFNAME" <<'PYIP'
import fcntl, socket, struct, sys
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    print(socket.inet_ntoa(fcntl.ioctl(
        sock.fileno(), 0x8915, struct.pack('256s', sys.argv[1].encode()[:15])
    )[20:24]))
PYIP
)} || die "Failed to read IPv4 address for $SOCKET_IFNAME"
[[ -n "$LOCAL_HOST_IP" ]] || die "Empty IPv4 address for $SOCKET_IFNAME"

[[ $IB_DEVICES =~ ^mlx5_([0-9]|1[0-5])(,mlx5_([0-9]|1[0-5]))*$ ]] || die "Invalid IB_DEVICES=$IB_DEVICES"
IFS=, read -ra IB_PORTS <<<"$IB_DEVICES"
declare -A SEEN_NICS=()
for nic in "${IB_PORTS[@]}"; do
    [[ -z ${SEEN_NICS[$nic]:-} ]] && grep -q '^4: ACTIVE' "/sys/class/infiniband/$nic/ports/1/state" || die "Inactive or duplicate IB device: $nic"
    SEEN_NICS[$nic]=1
done

# 按本地 HCU PCI BDF 顺序自动推导 16 卡 NUMA 绑定 (避免宿主机 sysctl 改动)
NUMA_NODES=()
while read -r dev_id bdf; do
    [[ "$dev_id" == "HCU[${#NUMA_NODES[@]}]" && $bdf =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]] || die "Unexpected HCU order: $dev_id $bdf"
    numa_id=$(cat "/sys/bus/pci/devices/$bdf/numa_node")
    [[ $numa_id =~ ^[0-9]+$ && -d "/sys/devices/system/node/node$numa_id" ]] || die "Invalid NUMA node for $bdf: $numa_id"
    NUMA_NODES+=("$numa_id")
done < <(hy-smi --showbus | awk '/HCU\[.*PCI Bus:/{print $1,$5}')
((${#NUMA_NODES[@]} >= LOCAL_HCUS)) || die "Expected >= $LOCAL_HCUS HCUs, found ${#NUMA_NODES[@]}"
NUMA_NODES=("${NUMA_NODES[@]:0:$LOCAL_HCUS}")

# ==============================================================================
# 3. 环境变量总览 (Adapter / 超节点通信 / W4A8 算子优化 / MoE 开关)
# ==============================================================================

# --- [3.1] Adapter & Plugin 基础入口 (PYTHONPATH 保持 Python 3.12 环境，不引入 64cu 包内 py3.10 lightop_runtime) ---
export HCU_ADAPTER_HOST=sglang
export SGLANG_PLUGINS=hcu
export HCU_DEEPEP_BRIDGE=0
export PYTHONPATH="$OPEN_SGLANG_PYTHONPATH"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
unset NCCL_TOPO_FILE
unset SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR   # 不启用 EPLB recorder
export SGLANG_ENABLE_EPLB_BALANCEDNESS_METRIC="${SGLANG_ENABLE_EPLB_BALANCEDNESS_METRIC:-0}"

# --- [3.2] 超节点通信、设备与线程环境 (对齐 72cu 16-NIC + RoCE 拓扑) ---
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((LOCAL_HCUS - 1)))
export SGLANG_HOST_IP="$LOCAL_HOST_IP"
export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
export NO_PROXY="${NO_PROXY:-},localhost,127.0.0.1,$LOCAL_HOST_IP,$MASTER_IP,$PEER2_IP,pod2c1,pod2c2"
export no_proxy="$NO_PROXY"

export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="$IB_DEVICES"
export MC_ALLOWED_IBV_DEVICES="$IB_DEVICES"
export UCX_NET_DEVICES="${IB_DEVICES//,/:1,}:1"
export MC_ENABLE_DEST_DEVICE_AFFINITY=1

export ROCSHMEM_IPC_MNVL=1
export ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export HIP_BUFFER_EXTRA_SIZE=0
export DEEPEP_CPU_TIMEOUT_SECS=300
export GPU_MAX_HW_QUEUES=4
export TOKENIZERS_PARALLELISM=false
if [[ "$PROFILE_MODE" == "1" ]]; then
    export HIP_GRAPH_ACCUMULATE_DISPATCH=0
    export HIP_GRAPH_USE_CMD_CACHE=0
    export SGLANG_TORCH_PROFILER_DIR="${SGLANG_TORCH_PROFILER_DIR:-/home/proj_sglang_open/profile/decode_bench_traces}"
else
    export HIP_GRAPH_ACCUMULATE_DISPATCH="${HIP_GRAPH_ACCUMULATE_DISPATCH:-1}"
    export HIP_GRAPH_USE_CMD_CACHE="${HIP_GRAPH_USE_CMD_CACHE:-1}"
fi

if [[ "$ENABLE_DEEP_EP_NORMAL_MNVL" == "1" ]]; then
    export DEEP_EP_NORMAL_MNVL=1
else
    unset DEEP_EP_NORMAL_MNVL
fi

export SGLANG_HEALTH_CHECK_TIMEOUT=10000
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=180
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

# --- [3.3] W4A8-INT4 算子与基础性能优化 (对齐 72cu 实测配置) ---
unset SGLANG_USE_FP8_W8A8_MOE
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD
if [[ -n "${DRAFT_EPLB_MAP:-}" && "$DRAFT_EPLB_MAP" != "off" && "$DRAFT_EPLB_MAP" != "none" && "$DRAFT_EPLB_MAP" != "0" ]]; then
    [[ -f "$DRAFT_EPLB_MAP" ]] || die "Missing DRAFT_EPLB_MAP: $DRAFT_EPLB_MAP"
    export HCU_PLUGIN_EP_DRAFT_MAP="$DRAFT_EPLB_MAP"
elif [[ -n "${HCU_PLUGIN_EP_DRAFT_MAP:-}" && "${DRAFT_EPLB_MAP:-}" != "off" && "${DRAFT_EPLB_MAP:-}" != "none" && "${DRAFT_EPLB_MAP:-}" != "0" ]]; then
    [[ -f "$HCU_PLUGIN_EP_DRAFT_MAP" ]] || die "Missing HCU_PLUGIN_EP_DRAFT_MAP: $HCU_PLUGIN_EP_DRAFT_MAP"
else
    unset HCU_PLUGIN_EP_DRAFT_MAP HCU_PLUGIN_EP_DRAFT_SHA256
fi
if [[ -n "$EP_STATIC_DISPATCH_POLICY" ]]; then
    export HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY="$EP_STATIC_DISPATCH_POLICY"
else
    unset HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY
fi
if [[ "$EPLB_DISPATCH" == "lp" || "$EPLB_DISPATCH" == "load_aware" ]]; then
    export SGLANG_LPLB_HIP_SOLVER="${LPLB_HIP_SOLVER:-device}"
else
    unset SGLANG_LPLB_HIP_SOLVER
fi
if [[ -n "$EXPERT_RECORDER_MODE" ]]; then
    export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR="$EXPERT_RECORDER_DIR"
else
    unset SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR
fi
if (( TARGET_LM_HEAD_VP_SIZE > 1 )); then
    export SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE="$TARGET_LM_HEAD_VP_SIZE"
else
    unset SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE
fi

export LIGHTOP_GEMM_W8A8_SMOOTH=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_DSV41_INT8_SERVICE_OPT=1
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false

if [[ "$INT8_INDEXER" == "1" || "$INT8_INDEXER" == "true" ]]; then
    export SGLANG_DSV41_HCU_INT8_INDEXER=1
else
    unset SGLANG_DSV41_HCU_INT8_INDEXER
fi

export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0

export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED="${SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED:-1}"
export SGLANG_OPT_DSV41_SMALL_OP_FUSION=1

export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=$ENGRAM_HOST_TABLE_LAYOUT
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_HCU_OPT_ENGRAM_GATE=1
export SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER=1
export SGLANG_DSV41_PAGED_MQA_LOGITS_FP4_BACKEND="$FP4_INDEXER_BACKEND"
export DG_FP4_PAGED_MQA_KERNEL="$DG_FP4_PAGED_MQA_KERNEL"
export SGLANG_DSV4_HCU_BF16_GATHER_BACKEND="$BF16_GATHER_BACKEND"
export SGLANG_DSV41_SWIGLU_QUANT_BACKEND="$SWIGLU_QUANT_BACKEND"
export SGLANG_HCU_DSV41_MHC_BLOCK32="$MHC_BLOCK32"
export SGLANG_HCU_LIGHTOP_MHC_BOUNDARY="$MHC_BOUNDARY_MODE"
export SGLANG_HCU_LIGHTOP_RMS_INT8_SINKHORN="$MHC_RMS_INT8_SINKHORN"
export SGLANG_HCU_MHC_PACK120="$MHC_PACK120"
export SGLANG_HCU_FAST_CANDIDATE_TOPK="$FAST_CANDIDATE_TOPK"
export SGLANG_DSV4_HCU_VERIFY_COMPACT_DEDUP="$VERIFY_COMPACT_DEDUP"

export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export SGLANG_HCU_FUSED_MHC_BOUNDARY=1
export SGLANG_HCU_DISABLE_TRITON_SMALL_COPY="${SGLANG_HCU_DISABLE_TRITON_SMALL_COPY:-1}"
export SGLANG_HCU_FAST_DSPARK_DRAFT_META="${SGLANG_HCU_FAST_DSPARK_DRAFT_META:-1}"
export SGLANG_HCU_DSV4_FAST_DRAFT_METADATA="${SGLANG_HCU_DSV4_FAST_DRAFT_METADATA:-1}"
export SGLANG_HCU_FUSE_MEGA_MOE_SHARED_ADD="${SGLANG_HCU_FUSE_MEGA_MOE_SHARED_ADD:-1}"
export SGLANG_HCU_FUSED_MHC_MIX_STATS="${SGLANG_HCU_FUSED_MHC_MIX_STATS:-1}"
export SGLANG_HCU_MHC_MIX_DOT_PRECISION="${SGLANG_HCU_MHC_MIX_DOT_PRECISION:-tf32}"
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_KVALLOC_KERNEL=0

case "$FAKE_P" in
    0|1) ;;
    *) die "FAKE_P must be 0 or 1, got $FAKE_P" ;;
esac
if [[ "$FAKE_P" == "1" ]] || [[ -n "$SIMULATE_ACC_LEN" && "$SIMULATE_ACC_LEN" != "0" && "$SIMULATE_ACC_LEN" != "off" && "$SIMULATE_ACC_LEN" != "none" ]]; then
    export SGLANG_SIMULATE_ACC_LEN="${SIMULATE_ACC_LEN:-3.7}"
    export SGLANG_SIMULATE_ACC_METHOD="${SGLANG_SIMULATE_ACC_METHOD:-match-expected}"
fi

# --- Decode GEMM ---
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=cublas
unset ROCBLAS_TENSILE_LIBPATH ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
unset HIPBLASLT_TENSILE_LIBPATH HIPBLASLT_TUNING_OVERRIDE_FILE HIPBLASLT_USE_TUNING HIPBLASLT_TUNING_FILE
unset SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG
export SGLANG_DSV41_INT8_SERVICE_ALGO_CONFIG=auto
export SGLANG_HCU_OPT_WO_A_TOKEN_MAJOR=1
case "${SGLANG_HCU_DSV41_DECODE_GEMM:-hybrid}" in
    blas|0|false) export SGLANG_HCU_DSV41_DECODE_GEMM=blas ;;
    hybrid|1|true|blas+triton|blas+手写) export SGLANG_HCU_DSV41_DECODE_GEMM=hybrid ;;
    *) die "Invalid SGLANG_HCU_DSV41_DECODE_GEMM (expected blas or hybrid)" ;;
esac
if [[ "$GEMM_TUNING_ROOT" != "none" && "$GEMM_TUNING_ROOT" != "off" && "$GEMM_TUNING_ROOT" != "0" ]]; then
    export GEMM_TUNING_ROOT
    export ROCBLAS_TENSILE_LIBPATH="$GEMM_TUNING_ROOT/rocblas/library_gpu6"
    export HIPBLASLT_TUNING_OVERRIDE_FILE="$GEMM_TUNING_ROOT/hipblaslt.config"
    [[ -d "$ROCBLAS_TENSILE_LIBPATH" && -s "$HIPBLASLT_TUNING_OVERRIDE_FILE" ]] || die "Incomplete GEMM tuning directory: $GEMM_TUNING_ROOT"
    grep -qE '^[[:space:]]*N,N,0,.*i8_r,i8_r,i32_r,i32_r,i32_r,' "$HIPBLASLT_TUNING_OVERRIDE_FILE" || die "hipblaslt.config 缺少 NN INT8 调优结果"
fi

# --- [3.4] MoE 后端可配分支 (通过 MOE_MODE=deepep|megamoe 统一切换，均开启 Decode CUDA Graph) ---
unset DEEPEP_ENABLE_LL_LAYERED_OPT DEEPEP_ENABLE_LL_LAYERED_DEVELOP
unset SGLANG_HCU_DEEPEP_DECODE_RAILS SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT
MOE_CLI_ARGS=()

if [[ "$MOE_MODE" == "deepep" ]]; then
    unset SGLANG_HCU_MEGA_MOE_RUNTIME DG_MEGA_PEER_MEMORY SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK DG_W4A8_MLS_DECODE_BF16 DG_W4A8_MLS_DECODE DG_W4A8_MLS_PULL_CTAS DG_W4A8_MLS_PULL_HOT_CTAS DG_W4A8_MLS_GRID DG_W4A8_MLS_DECODE_GRID DG_W4A8_MLS_L1_SCHED DG_W4A8_MLS DG_W4A8_MLS_FORCE_GENERIC DG_W4A8_FAST_MATH

    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="$DEEPEP_MAX_TOKENS_PER_RANK"
    export SGLANG_USE_W4A8_MASKED_HIPC=1
    export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=0
    export SGLANG_HCU_DSV41_W4A8_HIPC_TUNING="$W4A8_HIPC_TUNING"

    MOE_CLI_ARGS=(
        --deepep-mode "$DEEPEP_MODE"
        --moe-runner-backend "$MOE_RUNNER_BACKEND"
        --speculative-moe-runner-backend "$DSPARK_MOE_RUNNER_BACKEND"
        --enable-single-batch-overlap
    )
else
    unset SGLANG_USE_W4A8_MASKED_HIPC SGLANG_USE_W4A8_CONTIGUOUS_HIPC SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK
    unset SGLANG_HCU_DSV41_W4A8_HIPC_TUNING

    export SGLANG_HCU_MEGA_MOE_RUNTIME="$MEGA_MOE_RUNTIME"
    # Fabric
    export DG_MEGA_PEER_MEMORY="$MEGA_MOE_PEER_MEMORY"
    # 启用 MLS
    export DG_W4A8_MLS="${DG_W4A8_MLS:-1}"
    # 强制使用 Prefill Fused Kernel
    export DG_W4A8_MLS_DECODE="${DG_W4A8_MLS_DECODE:-0}"
    # Grid 和 Pull CTA
    export DG_W4A8_MLS_GRID="${DG_W4A8_MLS_GRID:-128}"
    export DG_W4A8_MLS_PULL_CTAS="${DG_W4A8_MLS_PULL_CTAS:-18}"
    export DG_W4A8_MLS_PULL_HOT_CTAS="${DG_W4A8_MLS_PULL_HOT_CTAS:-48}"
    # 模型特化
    export DG_W4A8_MLS_FORCE_GENERIC="${DG_W4A8_MLS_FORCE_GENERIC:-0}"
    export DG_W4A8_MLS_L1_SCHED="${DG_W4A8_MLS_L1_SCHED:-0}"
    export DG_W4A8_FAST_MATH="${DG_W4A8_FAST_MATH:-1}"
    # 关键配置
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="$MEGA_MOE_MAX_TOKENS_PER_RANK"

    # DeepGEMM W4A8 MegaMoE 已支持 Decode CUDA Graph，不再传 --cuda-graph-backend-decode disabled
    MOE_CLI_ARGS=()
fi

# --- [3.5] Weight-Cache (off / daemon / client) ---
LAUNCH_ARGS=("$OPEN_SGLANG_PYTHON" -m hcu_sglang)
WC_CLI_ARGS=()
LOG_SUFFIX=""
WC_DIST_INIT_METHOD=""

if [[ "$WEIGHT_CACHE" != "off" ]]; then
    HCU_ADAPTER_HOST=none PYTHONPATH="$OPEN_SGLANG_PYTHONPATH" "$OPEN_SGLANG_PYTHON" -S -c \
        'from importlib.util import find_spec; assert find_spec("hcu_sglang.weight_cache.launcher")' \
        || die "WEIGHT_CACHE=$WEIGHT_CACHE requires hcu_sglang.weight_cache.launcher in $OPEN_SGLANG_PYTHONPATH"
    if [[ -n "$WEIGHT_CACHE_SOCKET" ]]; then
        WC_CLI_ARGS+=(--weight-cache-socket "$WEIGHT_CACHE_SOCKET")
    fi
    if [[ -n "$WEIGHT_CACHE_TIMEOUT" ]]; then
        WC_CLI_ARGS+=(--weight-cache-timeout "$WEIGHT_CACHE_TIMEOUT")
    fi
fi

case "$WEIGHT_CACHE" in
    off)
        WC_CLI_ARGS+=(
            --weight-cache-mode off
            --tokenizer-worker-num "$TOKENIZER_WORKER_NUM"
        )
        ;;
    client)
        LOG_SUFFIX="_wcclient"
        WC_CLI_ARGS+=(
            --weight-cache-mode client
            --tokenizer-worker-num "$TOKENIZER_WORKER_NUM"
        )
        ;;
    daemon)
        LAUNCH_ARGS=("$OPEN_SGLANG_PYTHON" -m hcu_sglang.weight_cache)
        LOG_SUFFIX="_wcdaemon"
        if (( NNODES > 1 )); then
            WC_DIST_INIT_METHOD="$WEIGHT_CACHE_DIST_INIT_METHOD"
            if [[ -z "$WC_DIST_INIT_METHOD" ]]; then
                WC_HOST=${DIST_INIT_ADDR%:*}
                WC_BASE_PORT=${DIST_INIT_ADDR##*:}
                [[ -n "$WC_HOST" && "$WC_BASE_PORT" =~ ^[0-9]+$ ]] \
                    || die "WEIGHT_CACHE=daemon with NNODES=$NNODES requires valid host:port in DIST_INIT_ADDR (got: $DIST_INIT_ADDR)"
                WC_PORT=${WEIGHT_CACHE_DIST_PORT:-$((WC_BASE_PORT + 100))}
                WC_DIST_INIT_METHOD="tcp://${WC_HOST}:${WC_PORT}"
            fi
            WC_CLI_ARGS+=(--dist-init-method "$WC_DIST_INIT_METHOD")
        fi
        if [[ "$WEIGHT_CACHE_FORCE" == "1" ]]; then
            WC_CLI_ARGS+=(--force)
        fi
        ;;
esac

# ==============================================================================
# 4. 完整 CLI 启动参数列表 (对齐 SGLang v0.5.22 + hcu_sglang 插件接口)
# ==============================================================================
DISAGG_CLI_ARGS=()
if [[ "$DISAGG_MODE" == "decode" ]]; then
    DISAGG_CLI_ARGS=(
        --disaggregation-mode decode
        --disaggregation-transfer-backend mooncake
        --disaggregation-ib-device "$IB_DEVICES"
        --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
    )
else
    DISAGG_CLI_ARGS=(
        --skip-server-warmup
        --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
        --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    )
fi

CLI_ARGS=(
    # 模型与分布式
    --model-path "$MODEL_PATH"
    --trust-remote-code
    --host 0.0.0.0
    --port "$PORT"
    --nnodes "$NNODES"
    --node-rank "$NODE_RANK"
    --dist-init-addr "$DIST_INIT_ADDR"
    --dist-timeout "$DIST_TIMEOUT"

    # 并行与 EPLB 拓扑 (EP32 / DP32)
    "${DECODE_TOPOLOGY_ARGS[@]}"
    --enable-dp-attention-local-control-broadcast
    --enable-dp-lm-head
    --ep-dispatch-algorithm "$EPLB_DISPATCH"
    --init-expert-location "$EPLB_LOCATION"
    --disable-custom-all-reduce

    # PD 模式 (decode 分离或 unified 精度评测)
    "${DISAGG_CLI_ARGS[@]}"

    # 显存、Graph、NUMA 与系统选项
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --cpu-offload-gb "$CPU_OFFLOAD_GB"
    --cuda-graph-backend-prefill disabled
    --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS_DECODE"
    --disable-radix-cache
    --reasoning-parser auto
    --tool-call-parser auto
    --numa-node "${NUMA_NODES[@]}"

    # Weight-Cache 参数
    "${WC_CLI_ARGS[@]}"

    --load-balance-method "$LOAD_BALANCE_METHOD"

    # MoE 后端专属参数 (由 Section 3.4 动态生成)
    "${MOE_CLI_ARGS[@]}"
)
if [[ -n "$EXPERT_RECORDER_MODE" ]]; then
    CLI_ARGS+=(--expert-distribution-recorder-mode "$EXPERT_RECORDER_MODE")
fi
if (( DRAFT_LM_HEAD_VP_SIZE > 1 )); then
    CLI_ARGS+=(--speculative-draft-lm-head-vp-size "$DRAFT_LM_HEAD_VP_SIZE")
fi

# ==============================================================================
# 5. 预览 / 校验 / 启动执行
# ==============================================================================
print_summary() {
    echo "================================================================================"
    echo "[INT4-Decode] Host=$(hostname -s) | NODE_RANK=$NODE_RANK | IP=$SGLANG_HOST_IP | Port=$PORT"
    echo "[INT4-Decode] DISAGG_MODE=$DISAGG_MODE | MEM_FRACTION_STATIC=$MEM_FRACTION_STATIC | MOE_MODE=$MOE_MODE | DSPARK_MOE_MODE=$DSPARK_MOE_MODE | WEIGHT_CACHE=$WEIGHT_CACHE | PROFILE_MODE=$PROFILE_MODE | DRY_RUN=$DRY_RUN | FAKE_P=$FAKE_P (ACC=${SGLANG_SIMULATE_ACC_LEN:-off})"
    if [[ "$PROFILE_MODE" == "1" ]]; then
        echo "[INT4-Decode] Profiling: GPU_kernel+cpu_op=on (HIP_GRAPH_ACCUMULATE_DISPATCH=0, HIP_GRAPH_USE_CMD_CACHE=0, dir=$SGLANG_TORCH_PROFILER_DIR)"
    fi
    echo "[INT4-Decode] HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES | IB=${#IB_PORTS[@]} NICs ($IB_DEVICES)"
    echo "[INT4-Decode] NUMA=(${NUMA_NODES[*]}) | GEMM_TUNING_ROOT=${GEMM_TUNING_ROOT:-disabled}"
    echo "[INT4-Decode] FP4_INDEXER_BACKEND=$FP4_INDEXER_BACKEND (kernel=$DG_FP4_PAGED_MQA_KERNEL) | BF16_GATHER_BACKEND=$BF16_GATHER_BACKEND"
    echo "[INT4-Decode] SWIGLU_QUANT_BACKEND=$SWIGLU_QUANT_BACKEND | mHC=(blk32=$MHC_BLOCK32, bnd=$MHC_BOUNDARY_MODE, sink=$MHC_RMS_INT8_SINKHORN, pack120=$MHC_PACK120) | PR347=(fast_topk=$FAST_CANDIDATE_TOPK, dedup=$VERIFY_COMPACT_DEDUP)"
    if [[ "$MOE_MODE" == "deepep" ]]; then
        echo "[INT4-Decode] DeepEP mode=$DEEPEP_MODE | runner=$MOE_RUNNER_BACKEND | max_tokens/rank=$DEEPEP_MAX_TOKENS_PER_RANK | HIPC_TUNING=$SGLANG_HCU_DSV41_W4A8_HIPC_TUNING | SBO=on | decode_graph=on (max_bs=$CUDA_GRAPH_MAX_BS_DECODE)"
    else
        echo "[INT4-Decode] MegaMoE runtime=$MEGA_MOE_RUNTIME | peer_mem=$MEGA_MOE_PEER_MEMORY | cap=$MEGA_MOE_MAX_TOKENS_PER_RANK | decode_graph=on (max_bs=$CUDA_GRAPH_MAX_BS_DECODE)"
    fi
    if [[ "$WEIGHT_CACHE" == "daemon" ]]; then
        echo "[INT4-Decode] WeightCacheDaemon dist_init_method=${WC_DIST_INIT_METHOD:-local} | force=$WEIGHT_CACHE_FORCE"
    elif [[ "$WEIGHT_CACHE" == "client" ]]; then
        echo "[INT4-Decode] WeightCacheClient socket=${WEIGHT_CACHE_SOCKET:-auto} | timeout=${WEIGHT_CACHE_TIMEOUT:-default}"
    fi
    echo "--------------------------------------------------------------------------------"
    echo "# 关键生效环境变量:"
    env | grep -E '^(HCU_|SGLANG_|SGLANG_LPLB_|LIGHTOP_|W8A8_|NCCL_|GLOO_|UCX_|MC_|ROCSHMEM_|DEEP_EP_|DG_MEGA_|DG_W4A8_|DG_FP4_|GPU_MAX_HW_QUEUES|TOKENIZERS_PARALLELISM|HIP_VISIBLE_DEVICES|HIP_BUFFER_EXTRA_SIZE|HIP_GRAPH_|DEEPEP_CPU_TIMEOUT_SECS|HSA_USERPTR_FOR_PAGED_MEM|ROCBLAS_|HIPBLASLT_|GEMM_TUNING_ROOT|PYTHONPATH|NO_PROXY)[^=]*=' \
        | sort | sed 's/^/  export /'
    echo "--------------------------------------------------------------------------------"
    echo "# 完整 CLI 命令:"
    printf '  %q' "${LAUNCH_ARGS[0]}"
    for arg in "${LAUNCH_ARGS[@]:1}"; do
        printf ' %q' "$arg"
    done
    printf ' \\\n'
    local i=0
    while (( i < ${#CLI_ARGS[@]} )); do
        if [[ "${CLI_ARGS[$i]}" == --* ]] && (( i + 1 < ${#CLI_ARGS[@]} )) && [[ "${CLI_ARGS[$((i+1))]}" != --* ]]; then
            local vals=()
            local j=$((i + 1))
            while (( j < ${#CLI_ARGS[@]} )) && [[ "${CLI_ARGS[$j]}" != --* ]]; do
                vals+=("${CLI_ARGS[$j]}")
                ((j++))
            done
            printf '    %s %s \\\n' "${CLI_ARGS[$i]}" "${vals[*]}"
            i=$j
        else
            printf '    %s \\\n' "${CLI_ARGS[$i]}"
            ((i++))
        fi
    done | sed '$ s/ \\$//'
    echo "================================================================================"
}

run_check() {
    "$OPEN_SGLANG_PYTHON" - "$SCRIPT_DIR/dpsk-v41-int4-check.py" "$WEIGHT_CACHE" "${CLI_ARGS[@]}" <<'PYCHECK'
import argparse
import os
import runpy
import sys
from unittest.mock import patch

check_script = sys.argv[1]
wc_mode = sys.argv[2]
raw_argv = sys.argv[3:]

if wc_mode == "daemon":
    from hcu_sglang.compat.aiter import bootstrap_aiter_compat
    bootstrap_aiter_compat()
    from sglang.srt.plugins import load_plugins
    load_plugins()
    from sglang.srt.weight_cache import daemon as wc_daemon

    parser = argparse.ArgumentParser(add_help=False)
    wc_daemon.WeightCacheDaemonArgs.add_cli_args(parser)
    options, remaining = parser.parse_known_args(raw_argv)
    worker = wc_daemon.WeightCacheDaemonArgs.from_cli_args(options)
    if "--nnodes" in remaining:
        nnodes = int(remaining[remaining.index("--nnodes") + 1])
        if nnodes > 1:
            assert worker.dist_init_method, "daemon requires --dist-init-method when nnodes > 1"
    check_argv = remaining + ["--tokenizer-worker-num", os.environ.get("TOKENIZER_WORKER_NUM", "4")]
else:
    check_argv = raw_argv

sys.argv = [check_script, *check_argv]
ns = runpy.run_path(check_script, run_name="__main__")
v = ns["v"]
cfg = ns["cfg"]

if v.moe_a2a_backend == "megamoe":
    assert v.cuda_graph_backend_decode != "disabled", (
        f"Expected decode CUDA graph enabled for megamoe, got {v.cuda_graph_backend_decode}"
    )

if wc_mode != "off":
    from types import SimpleNamespace
    from hcu_sglang.weight_cache.protocol import check_ipc_quant_support, is_hcu_dsv41_w4a8_ipc

    with (
        patch("sglang.srt.runtime_context.get_exec", return_value=SimpleNamespace(moe=v)),
        patch("sglang.srt.runtime_context.get_disagg", return_value=SimpleNamespace(disaggregation_mode=v.disaggregation_mode)),
        patch("hcu_sglang.utils.detection.is_hcu", return_value=True),
    ):
        arch = (cfg.get("architectures") or ["DeepseekV4ForCausalLM"])[0]
        assert is_hcu_dsv41_w4a8_ipc("compressed-tensors", cfg["quantization_config"], arch)
        check_ipc_quant_support(
            "compressed-tensors",
            cfg["quantization_config"],
            where=wc_mode,
            model_arch=arch,
        )
    print(f"WEIGHT_CACHE CHECK OK mode={wc_mode} moe={v.moe_a2a_backend} decode_graph={v.cuda_graph_backend_decode}")
else:
    print(f"DECODE_GRAPH CHECK OK moe={v.moe_a2a_backend} decode_graph={v.cuda_graph_backend_decode}")
PYCHECK
}

case "$DRY_RUN" in
    1)
        print_summary
        exit 0
        ;;
    check)
        print_summary
        run_check
        ;;
    0)
        if [[ "$LOG_TO_FILE" == "1" ]]; then
            mkdir -p "$LOG_DIR"
            LOG_FILE="$LOG_DIR/decode_rank${NODE_RANK}_${MOE_MODE}${LOG_SUFFIX}_$(date +%Y%m%d_%H%M%S).log"
            print_summary | tee -a "$LOG_FILE"
            echo "[INT4-Decode] Logging to $LOG_FILE" >&2
            "${LAUNCH_ARGS[@]}" "${CLI_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
        else
            print_summary
            exec "${LAUNCH_ARGS[@]}" "${CLI_ARGS[@]}"
        fi
        ;;
esac
