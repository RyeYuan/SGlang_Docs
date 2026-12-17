#!/bin/bash
# Cookbook 3 / FP8 / 1120 / Decode-EP32DP32, adapted to pod2c1 + pod2c2.
# Source anchor UBZtdgrX7ojekexmn4WcnC19nxz, Feishu DeepSeek-V4.1-Flash(Cookbook).
# This entry starts a foreground service with no weight-cache daemon. Preview by default.
set -eo pipefail
source /opt/open-sglang/env.sh
set -u
die() { printf '%s\n' "$*" >&2; exit 2; }
check_file() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status || die "Missing or changed file $2"; }
case "$(hostname -s)" in
    pod2c1) rank=0 ;;
    pod2c2) rank=1 ;;
    *) die "Expected pod2c1 or pod2c2" ;;
esac
case ${1:-} in
 -h|--help)
    echo 'V41_PROFILE=ep32-1120 DRY_RUN=1|check|0 bash run_dpsk-v41.sh 10016 [MODEL [RANK [MASTER]]]'
    echo 'ep32-1120 uses DSPARK, DeepEP low_latency + DeepGEMM and static R32 on 2 x 16 cards.'
    echo 'EP32_BLAS_TUNING=lt (1120 baseline) or both (add custom rocBLAS Tensile tables)'
    echo 'Default IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4, MAX_RUNNING_REQUESTS=1024.'
    exit 0 ;;
esac
B=/home/proj_sglang_open
L=$B/profile/ep32-sla-20261214
V=$L/verify
T=/dev/shm/rye-ep32
model=/public_models2/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head
overlay=$V/single/fpdraft/source
location=$B/expert_dist/ep32_1120_selected_r32.pt
json=$B/configs/deepep_IntraConfig.json
tuning=$B/configs/hipblaslt_dpskv41_prefill_1_16384.config
master=10.243.1.5
ib=${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4}
limit=${MAX_RUNNING_REQUESTS:-1024}
mode=${DRY_RUN:-1}
case "$mode" in 1|check|0) ;; *) die 'DRY_RUN must be 1, check or 0' ;; esac
[[ $# -le 4 && ${1:-10016} == 10016 && ${2:-$model} == "$model" && ${3:-$rank} == "$rank" ]] || die 'Unexpected port, model or rank'
[[ ${4:-$master} == "$master" || ${4:-} == pod2c1 ]] || die 'Master is pod2c1 / 10.243.1.5'
[[ ${NODE_RANK:-$rank} == "$rank" && ${NNODES:-2} == 2 && ${SOCKET_IFNAME:-roce01} == roce01 ]] || die 'Bad host, rank or network setting'
[[ ${MOE_MODE:-deepep} == deepep && ${DSPARK_MOE_MODE:-deepep} == deepep && ${WEIGHT_CACHE:-off} == off ]] || die 'Use dual DeepEP with WEIGHT_CACHE=off'
[[ ${EPLB_LOCATION:-$location} == "$location" && ${EPLB_REDUNDANT:-32} == 32 && ${EPLB_DISPATCH:-static} == static ]] || die 'Expected matched selected.pt counts + static R32'
[[ ${MEM_FRACTION_STATIC:-0.85} == 0.85 && ${SGLANG_SIMULATE_ACC_LEN:-4} == 4 ]] || die 'Profile requires 0.85 and acc_len=4'
[[ $limit =~ ^[1-9][0-9]{1,3}$ ]] && ((limit<=1024 && limit%32==0)) || die 'Use a multiple of 32 in [32,1024]'
[[ $ib =~ ^mlx5_([0-9]|1[0-5])(,mlx5_([0-9]|1[0-5]))*$ ]] || die 'Invalid mlx5 device list'
IFS=, read -ra ports <<<"$ib"
declare -A seen=()
for d in "${ports[@]}"; do
    [[ -z ${seen[$d]:-} ]] && grep -q '^4: ACTIVE' "/sys/class/infiniband/$d/ports/1/state" || die "Inactive or repeated port $d"
    seen[$d]=1
done
[[ $(cat /sys/class/net/roce01/operstate) == up ]] || die 'roce01 is down'
[[ -f "$model/config.json" && -s "$model/model.safetensors.index.json" ]] || die 'Missing model'
check_file 309b7cf2ca05f83cbbaeacd7c6ac1bbceb0e2879c849bc8cc191c0280d4c51b6 "$location"
check_file f388e9fee09d7eee15970ddc7c4cc3a2e1de5ac332be4063b00278a72f5381cf "$json"
check_file 276f0b1760d24a2abbe3a4c15641fc645785c90a6513a1734aa1f120be247ad8 "$tuning"
check_file 475acd28706406fe5f943ca7023ab4577e3f731ef6bcb57ea7a9a90342316f8a "$overlay/hcu_sglang/speculative_dspark_worker.py"
check_file d4d0e8eb41a828609f787c49633113d5483349e5801f4249c8d85fa922d86a0b "$overlay/hcu_sglang/layers/moe/deepep_current.py"
# --numa-node is indexed by local HCU id. Never use the old four-entry topology on a 16-card host.
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
export HIP_VISIBLE_DEVICES=$(seq -s, 0 15)
numa=()
while read -r id bdf; do
    [[ "$id" == "HCU[${#numa[@]}]" && $bdf =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]] || die 'Invalid HCU bus order'
    node=$(cat "/sys/bus/pci/devices/$bdf/numa_node")
    [[ "$node" =~ ^[0-9]+$ && -d /sys/devices/system/node/node$node ]] || die 'Missing NUMA locality'
    numa+=("$node")
done < <(hy-smi --showbus | awk '/HCU\[.*PCI Bus:/{print $1,$5}')
((${#numa[@]}==16)) || die 'Expected sixteen visible HCUs'
# Remove inherited single-host, layered GDA and MegaMoE experiments.
unset DG_MEGA_PEER_MEMORY DG_MEGA_EP16_TUNE DG_MEGA_EP32_TUNE DG_MEGA_CFG_LOG DG_MEGA_DECODE_BM DG_MEGA_DECODE_VARIANT
unset SGLANG_HCU_MEGA_MOE_RUNTIME SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
unset DEEPEP_ENABLE_LL_LAYERED_OPT DEEPEP_ENABLE_LL_LAYERED_DEVELOP DEEP_EP_NORMAL_MNVL
unset ROCSHMEM_GDA_RAIL_ONLY ROCSHMEM_ALLOWED_IBV_DEVICES ROCSHMEM_BACKEND ROCSHMEM_DISABLE_IPC ROCSHMEM_TOPO_FILE_FORCE
unset SGLANG_HCU_DEEPEP_DECODE_RAILS SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT
unset HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY HCU_PLUGIN_EP_DRAFT_MAP HCU_PLUGIN_EP_DRAFT_SHA256 HCU_PLUGIN_SKIP_MEGA_PADDING
unset ROCBLAS_TENSILE_LIBPATH ROCSHMEM_DISABLE_HDP_FLUSH SGLANG_HCU_SHARED_COMBINE_OVERLAP SGLANG_RAGGED_VERIFY_MODE
unset SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED HSA_USERPTR_FOR_PAGED_MEM
export OPEN_SGLANG_PYTHONPATH=$overlay:$OPEN_SGLANG_PYTHONPATH
export HCU_NUM=32 PD_MODE=decode PD_OPEN=1 FAKE_P=1 V41_PROFILE=ep32-1120 WEIGHT_CACHE=off
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=180
export TMPDIR=$T/tmp TRITON_CACHE_DIR=$T/triton TORCHINDUCTOR_CACHE_DIR=$T/inductor
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,10.243.1.5,10.243.1.6,pod2c1,pod2c2"
export no_proxy="$NO_PROXY"
env_vars=(
    "NCCL_SOCKET_IFNAME=roce01"
    "GLOO_SOCKET_IFNAME=roce01"
    "SGLANG_TORCH_PROFILER_DIR=$L/traces"
    "SGLANG_OPT_SWIGLU_CLAMP_FUSION=false"
    "SGLANG_USE_AITER_AG=0"
    "SGLANG_USE_LIGHTOP=1"
    "SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1"
    "SGLANG_USE_DEEPGEMM_MOE=1"
    "SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1"
    "SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1"
    "SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1"
    "SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1"
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256"
    "SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4=1"
    "SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1"
    "NCCL_SIMPLE_CHANNELS=32"
    "NCCL_IB_HCA=$ib"
    "ROCSHMEM_MAX_NUM_CONTEXTS=48"
    "MC_ENABLE_DEST_DEVICE_AFFINITY=1"
    "UCX_NET_DEVICES=$ib"
    "MC_ALLOWED_IBV_DEVICES=$ib"
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200"
    "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1"
    "SGLANG_USE_FP8_W8A8_MOE=1"
    "SGLANG_HCU_FUSED_MHC_BOUNDARY=1"
    "SGLANG_SIMULATE_ACC_LEN=4"
    "SGLANG_SIMULATE_ACC_METHOD=match-expected"
    "ROCSHMEM_IPC_MNVL=1"
    "HIP_BUFFER_EXTRA_SIZE=0"
    "ROCSHMEM_GDR_DISABLE_XDP=1"
    "DEEPEP_CPU_TIMEOUT_SECS=300"
    "NCCL_IB_DISABLE=0"
    "HIP_GRAPH_ACCUMULATE_DISPATCH=1"
    "HIP_GRAPH_USE_CMD_CACHE=0"
    "SGLANG_OPT_DSV41_SMALL_OP_FUSION=1"
    "SGLANG_HCU_ROCBLAS_NN=1"
    "HIPBLASLT_TUNING_OVERRIDE_FILE=$tuning"
    "SGLANG_HCU_OPT_INDEXER_PREP=1"
    "SGLANG_HCU_OPT_QNORM_STRIDED=1"
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO=lightop"
)
# The 1120 text comments out ROCBLAS_TENSILE_LIBPATH. Keep that default, and
# explicitly opt into the dual override for the matched EP32 experiment.
case "${EP32_BLAS_TUNING:-lt}" in
    lt) ;;
    both)
        tensile=$B/configs/dpsk-v41-dp8ep8-lib
        check_file 270ce425f0ff77773b2350cdcba97c4feb034cde1b0c338405aef7564adf7069 "$tensile/TensileLibrary_lazy_gfx938.dat"
        env_vars+=("ROCBLAS_TENSILE_LIBPATH=$tensile") ;;
    *) die 'EP32_BLAS_TUNING must be lt or both for ep32-1120' ;;
esac
printf '%s\n' "host=$(hostname -s) rank=$rank topology=2x16 profile=ep32-1120 cache=off"
for kv in "${env_vars[@]}"; do export "$kv"; printf 'export %s\n' "$kv"; done
args=(
    --model-path "$model"
    --tp-size 32
    --host 0.0.0.0
    --port 10016
    --trust-remote-code
    --dist-timeout 10000
    --watchdog-timeout 3600
    --cuda-graph-backend-prefill disabled
    --skip-server-warmup
    --mem-fraction-static 0.85
    --max-running-requests "$limit"
    --cuda-graph-max-bs-decode 32
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 5
    --reasoning-parser auto
    --tool-call-parser auto
    --chunked-prefill-size 32768
    --dist-init-addr "$master:6244"
    --nnodes 2
    --node-rank "$rank"
    --attn-dp-size 32
    --enable-dp-attention-local-control-broadcast
    --enable-dp-lm-head
    --ep 32
    --moe-a2a-backend deepep
    --deepep-config "$json"
    --deepep-mode low_latency
    --moe-runner-backend deep_gemm
    --enable-single-batch-overlap
    --speculative-moe-a2a-backend deepep
    --speculative-moe-runner-backend deep_gemm
    --disaggregation-ib-device "$ib"
    --disaggregation-mode decode
    --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port 8998
    --disable-radix-cache
    --init-expert-location "$location"
    --ep-dispatch-algorithm static
    --ep-num-redundant-experts 32
    --eplb-algorithm auto
    --expert-balancedness-report-mode off
    --random-seed 702423669
    --numa-node "${numa[@]}"
    --tokenizer-worker-num 4
)
# env.sh supplies a shell function. Its direct Python equivalent is safe with exec.
export HCU_ADAPTER_HOST=sglang PYTHONPATH="$OPEN_SGLANG_PYTHONPATH"
printf 'export HCU_ADAPTER_HOST=sglang\nexport PYTHONPATH=%s\n' "$PYTHONPATH"
printf 'export HIP_VISIBLE_DEVICES=%s\nexport SGLANG_PLUGINS=%s\n' "$HIP_VISIBLE_DEVICES" "$SGLANG_PLUGINS"
printf 'export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=180\n'
printf '%q -m hcu_sglang' "$OPEN_SGLANG_PYTHON";printf ' %q' "${args[@]}";echo
case "$mode" in
  1) exit 0;;
  check)
    mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
    exec "$OPEN_SGLANG_PYTHON" - "${args[@]}" <<'PYCHECK'
import sys,os,json
import hcu_sglang.launch_server
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.arg_groups.overrides import resolving_view
load_plugins()
a=prepare_server_args(sys.argv[1:])
a.resolve_once()
v=resolving_view(a)
keys='tp_size attn_dp_size ep_size dp_size nnodes node_rank dist_init_addr speculative_algorithm speculative_dspark_block_size moe_a2a_backend moe_runner_backend speculative_moe_a2a_backend speculative_moe_runner_backend deepep_mode enable_single_batch_overlap deepep_config init_expert_location ep_dispatch_algorithm ep_num_redundant_experts eplb_algorithm expert_balancedness_report_mode enable_eplb random_seed numa_node tokenizer_worker_num max_running_requests mem_fraction_static disaggregation_ib_device disaggregation_mode enable_encoder_swa_bounded_replay'.split()
d={k:getattr(v,k) for k in keys}
print('RESOLVED '+json.dumps(d,sort_keys=True,default=str))
assert d['tp_size']==d['ep_size']==d['attn_dp_size']==32 and d['nnodes']==2 and len(d['numa_node'])==16
assert d['moe_a2a_backend']==d['speculative_moe_a2a_backend']=='deepep'
assert d['moe_runner_backend']==d['speculative_moe_runner_backend']=='deep_gemm'
assert d['deepep_mode']=='low_latency' and d['enable_single_batch_overlap']
assert d['ep_dispatch_algorithm']=='static' and d['ep_num_redundant_experts']==32 and d['eplb_algorithm']=='auto' and not d['enable_eplb']
assert d['random_seed']==702423669 and d['speculative_algorithm']=='DSPARK' and d['speculative_dspark_block_size']==5
assert float(os.environ['SGLANG_SIMULATE_ACC_LEN'])==4 and d['tokenizer_worker_num']==4
assert d['max_running_requests']==int(sys.argv[sys.argv.index('--max-running-requests')+1])
print('CHECK OK')
PYCHECK
    ;;
  0)
    test -z "$(pgrep -f '^sglang::scheduler' || :)" || die 'A scheduler is already active'
    hy-smi --showuse --showmeminfo vram | awk '/Used/{if($NF>300)bad++;n++}/use \(%\)/{if ($NF>2)busy++}END{if(n!=16||bad||busy)exit 1}' || die 'Not all HCUs are idle'
    mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$L/traces"
    exec "$OPEN_SGLANG_PYTHON" -m hcu_sglang "${args[@]}" ;;
esac
