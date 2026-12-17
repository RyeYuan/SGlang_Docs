#!/usr/bin/env bash

set -euo pipefail
ulimit -c 0

# DeepSeek V4.1 W4A8 decode：超节点 32 张 DCU，TP32 / DP32 / EP32
positional_args=()
model_path_override=""
weight_loader_args=()

fail() { echo "ERROR: $*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prefetch-checkpoints) weight_loader_args=(--weight-loader-prefetch-checkpoints); shift ;;
        --model-path)
            (($# >= 2)) || fail "$1 缺少值"
            [[ -n "$2" && "$2" != -* ]] || fail "$1 缺少值"
            model_path_override=$2
            shift 2 ;;
        -*) fail "未知参数: $1；请使用 --help" ;;
        *) positional_args+=("$1"); shift ;;
    esac
done
((${#positional_args[@]} <= 2)) || fail '最多接受 PORT 和 MODEL_PATH 两个位置参数'

readonly PORT="${positional_args[0]:-30001}"
readonly MODEL_PATH="${model_path_override:-${positional_args[1]:-/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}}"
readonly CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-0}"
readonly DIST_TIMEOUT="${DIST_TIMEOUT:-1800}"
readonly BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"

[[ -r "$MODEL_PATH/config.json" ]] || fail "无法读取模型配置：$MODEL_PATH/config.json"
command -v sglang >/dev/null || fail '未找到 sglang，请在 decode 容器内执行'

SGLANG_PYTHON=/opt/sglang/python #sglang源码的位置
export PYTHONPATH=${SGLANG_PYTHON}:${PYTHONPATH:-}


export GEMM_TUNING_ROOT=/opt/dtk/gemm_tuned_1205/v1-roc-rollback20
unset ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
export ROCBLAS_TENSILE_LIBPATH=$GEMM_TUNING_ROOT/rocblas/library_gpu6
export HIPBLASLT_TENSILE_LIBPATH=$GEMM_TUNING_ROOT/hipblaslt/library
export HIPBLASLT_TUNING_OVERRIDE_FILE=$GEMM_TUNING_ROOT/hipblaslt.config
export SGLANG_DSV41_INT8_SERVICE_ALGO_CONFIG=$GEMM_TUNING_ROOT/service-int8.json
export SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG=$GEMM_TUNING_ROOT/wo-a.json



export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0
# export SGLANG_HCU_OPT_INDEXER_PREP=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
#export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank #1120去掉
export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export SGLANG_HCU_OPT_ENGRAM_GATE=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
export SGLANG_HCU_FUSED_MHC_BOUNDARY=1
export HSA_USERPTR_FOR_PAGED_MEM=0
# BW1300 gfx938: override the image default library for gfx936.
# export ROCBLAS_TENSILE_LIBPATH=/opt/dtk/lib/rocblas/library_gpu6
# Use the validated packed layout and select algorithms for the current GPU.
export SGLANG_DSV41_INT8_SERVICE_OPT=1

readonly HOST_IP=0.0.0.0
readonly SOCKET_IFNAME=bond1
readonly RDMA_DEVICES=mlx5_bond_0,mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8,mlx5_bond_9,mlx5_bond_10,mlx5_bond_11,mlx5_bond_12,mlx5_bond_13,mlx5_bond_14,mlx5_bond_15
readonly DIST_INIT_HOST="${DIST_INIT_HOST:-28.89.24.4}"
readonly DIST_PORT="${DIST_PORT:-6000}"
readonly DIST_INIT_ADDR="${DIST_INIT_HOST}:${DIST_PORT}"

# Advertise this node's routable IB address; HOST_IP remains the HTTP bind address.
SGLANG_HOST_IP=$(python3 - "$SOCKET_IFNAME" <<'PYIP'
import fcntl, socket, struct, sys
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    print(socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915,
          struct.pack('256s', sys.argv[1].encode()[:15]))[20:24]))
PYIP
) || fail "无法读取 $SOCKET_IFNAME 的 IPv4 地址"
export SGLANG_HOST_IP
# The image ships an 8-GPU topology for another host; discover this 16-GPU host.
unset NCCL_TOPO_FILE
export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"

export UCX_NET_DEVICES="${RDMA_DEVICES//,/:1,}:1"
export MC_ALLOWED_IBV_DEVICES="$RDMA_DEVICES"

export ROCSHMEM_MAX_NUM_CONTEXTS=48
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export SGLANG_HEALTH_CHECK_TIMEOUT=10000


# export DEEP_EP_NORMAL_MNVL=1
export ROCSHMEM_IPC_MNVL=1
export HIP_BUFFER_EXTRA_SIZE=0
export ROCSHMEM_GDR_DISABLE_XDP=1
export DEEPEP_CPU_TIMEOUT_SECS=300
export NCCL_IB_DISABLE=0
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=0
export SGLANG_KVALLOC_KERNEL=0
export W8A8_SUPPORT_METHODS=3

#1120add
export LIGHTOP_GEMM_W8A8_SMOOTH=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=lightop
export SGLANG_OPT_DSV41_SMALL_OP_FUSION=1
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200

export SGLANG_SIMULATE_ACC_LEN=3.7
export SGLANG_SIMULATE_ACC_METHOD=match-expected

# export SGLANG_DSV41_HCU_INT8_INDEXER=1
export SGLANG_HCU_DSV41_W4A8_HIPC_TUNING=1 #HIPC tuning 的特殊分支未触发：当前源码限定 gfx936 特定形状

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly LOG_DIR="$SCRIPT_DIR/log"
mkdir -p "$LOG_DIR"
readonly LOG_FILE="$LOG_DIR/decode_rank1_$(date +%Y%m%d_%H%M%S).log"
printf '[INFO] W4A8 supernode TP32/DP32/EP32 local-roce=%s port=%s\n' \
    "$SGLANG_HOST_IP" "$PORT" | tee -a "$LOG_FILE"

export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=./eplb_record_decode

sglang serve \
    --model-path "$MODEL_PATH" \
    --tp-size 32 \
    --dp 32 \
    --ep 32 \
    --host "$HOST_IP" \
    --dist-init-addr "$DIST_INIT_ADDR" \
    --nnodes 2 --node-rank 1 \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --enable-single-batch-overlap \
    --host "$HOST_IP" \
    --port "$PORT" \
    --trust-remote-code \
    --disable-radix-cache \
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}" \
    --cpu-offload-gb "$CPU_OFFLOAD_GB" \
    --dist-timeout "$DIST_TIMEOUT" \
    --max-running-requests 1024 \
    --moe-runner-backend deep_gemm \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --disable-custom-all-reduce \
    --cuda-graph-max-bs-decode 32 \
    --speculative-algorithm DSPARK \
    --speculative-dspark-block-size 5 \
    --speculative-moe-a2a-backend deepep \
    --speculative-moe-runner-backend deep_gemm \
    --disaggregation-ib-device "$RDMA_DEVICES" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --ep-num-redundant-experts 32 \
    --ep-dispatch-algorithm static \
    --init-expert-location /opt/config/selected.pt \
    --tokenizer-worker-num 4 \
    --max-running-requests 1024 \
    "${weight_loader_args[@]}" \
    2>&1 | tee -a "$LOG_FILE"
#   --init-expert-location /workspace/dpsk4.1_flash_int4/eplb_record_decode/dp32_eplb_record_1796731976.0429766.pt \