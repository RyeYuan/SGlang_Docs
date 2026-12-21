#!/bin/bash

# DeepSeek-V4.1 launcher, modelled after run_dpsk-v4.sh:
#   - echoes every environment variable it exports and the final CLI line
#   - PD_MODE=none|prefill|decode picks TP / P-side CP+EP / D-side DP+EP args
#   - PD_OPEN=1 adds the disaggregation transport on top of that topology;
#     PD_OPEN=0 (default) runs the same topology standalone on one node
#   - HCU_NUM>8 switches to a multi-node launch (NNODES / NODE_RANK)
#
# 需要新增 / 修改「指令」或「环境变量」时，只改下面 OPT-BEGIN 那个登记处。

# Opt-in reference on super-node-{1,2}. Read-only preview unless DRY_RUN=0.
# V41_PROFILE=ep32-1120 DRY_RUN=1 bash run_dpsk-v41.sh 10016
# Use ep32 for the independent MegaMoE profile.
if [[ ${V41_PROFILE:-} == ep32-1120 ]]; then
    exec bash "$(dirname "${BASH_SOURCE[0]}")/run_ep32_1120.sh" "$@"
fi

set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/pd-script/network-common.sh" || exit 1

# ===========================================================================
#  动态优化点登记处
#
#  以后要新增 / 修改「指令」或「环境变量」，只改这一段，下面任何代码都不用动。
#  区块内每一行都是注释，写错也不影响脚本运行。
#
#  格式：
#      #env NAME=VALUE        追加一个环境变量
#      #arg --flag value      追加一段启动指令
#      把行首的 # 改成 ## 即可临时停用该行（保留记录，不生效）
#
#  规则：
#      - 按日期分组，用  # ---- YYYYMMDD ----  这样的注释行隔开，便于看清
#        每个优化点是哪天加进去的
#      - 这里只写字面值，不支持 $变量、不支持条件判断。需要按 PD_MODE /
#        PD_OPEN / MOE_MODE 等条件才生效的开关，请写进下面的 bash 逻辑里
#        （见 env_vars 构建处）
#      - 不要删掉 BEGIN / END 两行标记，脚本靠它们定位这一段
# ===========================================================================
# >>> OPT-BEGIN
#
# ---- Common Optimizations ----
#env SGLANG_TORCH_PROFILER_DIR=/home/proj_sglang/profile
#env SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
#env SGLANG_USE_AITER_AG=0
#env SGLANG_USE_LIGHTOP=1
#env SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
#env SGLANG_USE_DEEPGEMM_MOE=1
#env SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
#env SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
#env SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
#env SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
#env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256
#env SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4=1
#
# ---- 20261009 Optimizations ----
##DEEPEP_ENABLE_LL_LAYERED_OPT=1, ROCSHMEM_DISABLE_HDP_FLUSH=1, --enable-dp-attention-local-control-broadcast only in decode
##arg --enable-cp-cache-layer-split, work only in prefill or ifb but no spec
#env SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
#
# ---- 20261010 Optimizations ----
#env ROCBLAS_TENSILE_LIBPATH=/home/proj_sglang_open/configs/dpsk-v41-dp8ep8-lib
# 
# ---- 20261013 Optimizations ----
##arg --enable-single-batch-overlap work only in prefill or ifb but no spec
#
# ---- 20261014 Optimizations ----
##--enable-cp-cache-layer-split in dspark, works only in prefill or ifb but no spec
#
# ---- 20261019 Optimizations ----
##env SGLANG_HCU_OPT_DSV41_PAIR_PARTNERS. default as 1
#env NCCL_SIMPLE_CHANNELS=32
##arg --enable-dp-attention-local-control-broadcast, work only in decode
##arg --enable-decoder-swa-bounded-replay, work only in prefill or ifb
#
# ---- 20261020 Optimizations ----
##env SGLANG_HCU_PREFILL_PAGED_SPARSE=1, work only in prefill or ifb, to control the mqa logits, default as 1
##env SGLANG_HCU_PREFILL_SPARSE_FUSION=1, work only in prefill or ifb, to control the mqa logits fusion, default as 1
##arg --enable-single-batch-overlap, both prefill and decode support SBO but has to be disabled in megamoe mode.
#
# ---- 20261027 Optimizations ----
#env HSA_USERPTR_FOR_PAGED_MEM=0
#
# ---- 20261030 Optimizations ----
#env SGLANG_HCU_FUSED_MHC_BOUNDARY=1
##EPLB_LOCATION=/home/proj_sglang_open/expert_dist/eplb_fp8_runB64_r32.pt
##EPLB_REDUNDANT=32
##SGLANG_LPLB_HIP_SOLVER=device
##EPLB_DISPATCH=lp
#
# ---- 20261103 Optimizations ----
##env SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE=8, only work in decode, default as 1
##arg --speculative-draft-lm-head-vp-size 8, only work in decode, default as 1
#
# ---- 20261112 Optimizations ----
##env SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1, only work in prefill, default as 0
#
# ---- 20261117 Optimizations ----
##env SGLANG_OPT_DSV41_SMALL_OP_FUSION=1, only work in decode, default as 0
#
# ---- 20261118 Optimizations ----
#env HIPBLASLT_TUNING_OVERRIDE_FILE=/home/proj_sglang_open/configs/hipblaslt_dpskv41_prefill_1_16384.config
#env SGLANG_HCU_ROCBLAS_NN=1
#
# ---- 20261119 Optimizations ----
#env SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED=1
#
# ---- 20261124 Optimizations(switch to 'main' branch) ----
##arg --enable-encoder-swa-bounded-replay, work only in real PD disaggregation prefill and decode, or standalone prefill but only single batch
#
# ---- 20261212 Optimizations (plugin release 0.5.22) ----
# source /opt/open-sglang/env.sh
# MODEL=/module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/
# Start each daemon first. Repeat the same command with WEIGHT_CACHE=client
# after all ranks report ready. Stop both processes before changing topology.
# V41_PROFILE=single-p WEIGHT_CACHE=daemon bash run_dpsk-v41.sh 10015 "$MODEL"
# V41_PROFILE=ep8 WEIGHT_CACHE=daemon bash run_dpsk-v41.sh 10016 "$MODEL"
# For single-node 16-HCU supernodes use the following command with daemon, then client.
# V41_PROFILE=ep16-super WEIGHT_CACHE=daemon bash run_dpsk-v41.sh 10016
# EP16_SUPER_MOE=deepep selects the single-host DeepEP reference. Rebuild the weight cache when switching.
# V41_PROFILE=ep16 WEIGHT_CACHE=daemon bash run_dpsk-v41.sh 10016 "$MODEL" 0 node4
# On nmz35 use 1 node4. EP16 uses the nmz4/35 NIC map, not a portable default.
# Single P: EPLB_DISPATCH=lp, DSPARK=0, PC_ENABLE=0 (use 1 for the warm-prefix suite).
# Prefill CP: SGLANG_DSV4_CP_OUTPUT_INPLACE=1, SGLANG_DSV4_CP_OUTPUT_INPLACE_MAX_CYCLE=128,
# SGLANG_DSV4_HC_BF16X3_MIN_ROWS=128. Real P keeps PD_OPEN=1 DSPARK=1 and LayerSplit.
# EP8: MOE_MODE=megamoe DSPARK_MOE_MODE=megamoe, SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm.
# EP16: MOE_MODE=deepep DSPARK_MOE_MODE=deepep. SGLANG_HCU_DEEPEP_DECODE_RAILS selects
# the ordered DeepEP ports independently from NCCL/Mooncake. Both nodes must match.
# Fake D: FAKE_P=1 selects decode disaggregation, static verify and simulated
# acceptance length 4. EP8 uses MegaMoE. EP16 uses DeepEP with eight matched
# rails and shared DSpark layout. Override the latter with
# SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT=0 on both nodes to compare.
# Without V41_PROFILE the existing explicit launch settings still apply.
#
# ---- 20261214 Optimizations (2 x 16 HCU supernode, fake Decode) ----
# source /opt/open-sglang/env.sh
# MODEL=/public_models2/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head
# DRY_RUN=1 V41_PROFILE=ep32 WEIGHT_CACHE=daemon bash run_dpsk-v41.sh 10016 "$MODEL" 0 pod2c1
# On pod2c2 use rank 1 and the same master. Validate WEIGHT_CACHE=client too.
# MegaMoE target + draft use DeepGEMM RPC over the fabric. The socket interface
# is for rendezvous. No EP16 rails or shared layout. Static EP32 placement from 32-rank logical counts.
# R32 defaults to locality_fair. Set EPLB_REDUNDANT=0 for the historical R0 map.
# Explicit EPLB_LOCATION="" selects native placement. Match daemon/client options.
# Decode sweep: BENCH_PROFILE=decode HCU_NUM=32 FAKE_PREFILL=1 DECODE_CASES=ep32-sla
# MODEL="$MODEL" bash perf_test/run_bench_with_random_with_bcg.sh
# <<< OPT-END
#
#  ---- 以下是解析逻辑，不需要修改 ----
OPT_ENV=()
OPT_ARGS=()
while IFS= read -r _opt_line; do
    case "$_opt_line" in
        "#env "*) OPT_ENV+=("${_opt_line#\#env }") ;;
        "#arg "*) OPT_ARGS+=("${_opt_line#\#arg }") ;;
    esac
done < <(sed -n '/^# >>> OPT-BEGIN$/,/^# <<< OPT-END$/p' "${BASH_SOURCE[0]}")

# export PYTHONPATH=/home/proj_dpsk-v4/sglang-das/python:${PYTHONPATH:-}

# Also recognize the explicit fake-D command on these two supernodes.
if [[ -z ${V41_PROFILE:-} && ${HCU_NUM:-} == 32 && ${PD_MODE:-} == decode && ${FAKE_P:-0} == 1 ]]; then
    case "$(hostname -s)" in pod2c1|pod2c2) V41_PROFILE=ep32 ;; esac
fi
case "${V41_PROFILE:-}" in
    "") ;;
    ep32)
        HCU_NUM=32 NNODES=${NNODES:-2}
        PD_MODE=decode PD_OPEN=1 FAKE_P=1 DSPARK=1 PC_ENABLE=0
        MOE_MODE=${MOE_MODE:-megamoe}
        DSPARK_MOE_MODE=${DSPARK_MOE_MODE:-megamoe}
        SGLANG_HCU_MEGA_MOE_RUNTIME=${SGLANG_HCU_MEGA_MOE_RUNTIME:-deep_gemm}
        MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-1024}
        MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.85}
        : "${SOCKET_IFNAME:=roce01}" "${IB_DEVICES:=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11,mlx5_12,mlx5_13,mlx5_14,mlx5_15}"
        # Explicit native placement and custom files keep zero redundancy unless specified.
        if [[ ! -v EPLB_LOCATION ]]; then
            : "${EPLB_REDUNDANT:=32}"
            EPLB_LOCATION="/home/proj_sglang_open/expert_dist/eplb_decode_ep32_r${EPLB_REDUNDANT}.pt"
        fi
        : "${EPLB_REDUNDANT:=0}"
        if [[ -n ${EPLB_LOCATION:-} ]]; then
            : "${EPLB_DISPATCH:=static}"
        fi
        ;;
    single-p|ep8|ep16|ep16-super)
        ep16_super_location=${EPLB_LOCATION:-/home/proj_sglang_open/expert_dist/eplb_decode_ep16_r32.pt}
        EPLB_REDUNDANT=32
        EPLB_LOCATION=/home/proj_sglang_open/expert_dist/C-r32-ht.pt
        SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm
        HCU_NUM=8 NNODES=1 MOE_MODE=megamoe
        if [[ "$V41_PROFILE" == single-p ]]; then
            PD_MODE=prefill PD_OPEN=0 FAKE_P=0 DSPARK=0 EPLB_DISPATCH=lp
            MAX_RUNNING_REQUESTS=64 MAX_PREFILL_TOKENS=32768 CHUNK_SIZE=32768 MEM_FRACTION_STATIC=0.80
        else
            PD_MODE=decode PD_OPEN=1 FAKE_P=1 DSPARK=1 PC_ENABLE=0 EPLB_DISPATCH=static
            MAX_RUNNING_REQUESTS=256 MEM_FRACTION_STATIC=0.85
            if [[ "$V41_PROFILE" == ep16 ]]; then
                HCU_NUM=16 NNODES=2 MOE_MODE=deepep
                EPLB_LOCATION=/home/proj_sglang_open/expert_dist/eplb_decode_ep16_r32.pt
                : "${IB_DEVICES:=mlx5_1}"
            elif [[ "$V41_PROFILE" == ep16-super ]]; then
                HCU_NUM=16 NNODES=1 MOE_MODE=${EP16_SUPER_MOE:-megamoe}
                case "$MOE_MODE" in
                    megamoe|deepep) ;;
                    *) echo 'EP16_SUPER_MOE must be megamoe or deepep' >&2; exit 2 ;;
                esac
                EPLB_LOCATION=$ep16_super_location
                : "${IB_DEVICES:=mlx5_0}" "${SOCKET_IFNAME:=roce01}"
                unset DEEPEP_ENABLE_LL_LAYERED_OPT ROCSHMEM_GDA_RAIL_ONLY ROCSHMEM_ALLOWED_IBV_DEVICES
                unset SGLANG_HCU_DEEPEP_DECODE_RAILS SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT
            fi
        fi
        DSPARK_MOE_MODE=$MOE_MODE
        : "${IB_DEVICES:=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_8}"
        ;;
    *) echo "Expected V41_PROFILE=single-p|ep8|ep16|ep16-super|ep32" >&2; exit 2 ;;
esac

readonly DEEPEP_CONFIG=/home/proj_sglang_open/configs/deepep_IntraConfig.json
# Pick the RDMA NIC by fabric, not by its mlx5_N name (RoCE v2 GID index 3):
#   IB_RAIL=1..8  13.13.<rail>.x  nmz7/15/18/20/21/22/26/28 only (8 rails each)
#   IB_RAIL=12    12.12.12.x      every host; the only NIC of nmz104/105/107/110
# The mlx5_N numbering differs per host (rail 2 is mlx5_3 on most, mlx5_1 on
# nmz7), and the fabrics are separate subnets: P and D on different ones fail
# the mooncake handshake with "Failed to modify QP to RTR ... Connection timed
# out". Default rail 2, or 12 when this host or the PD peer (PD_PEER) has no
# 13.13 fabric. IB_DEVICES overrides all of this.
ib_device_on_rail() {
    local dev gid prefix
    if [[ "$1" == 12 ]]; then
        prefix=0000:0000:0000:0000:0000:ffff:0c0c:0c
    else
        prefix=0000:0000:0000:0000:0000:ffff:0d0d:$(printf %02x "$1")
    fi
    for dev in /sys/class/infiniband/*; do
        gid=$(cat "$dev/ports/1/gids/3" 2>/dev/null) || continue
        if [[ "$gid" == "$prefix"?? && "$(cat "$dev/ports/1/state" 2>/dev/null)" == *ACTIVE ]]; then
            basename "$dev"
            return
        fi
    done
}
default_ib_rail=2
case "${PD_PEER:-}" in
    *104|*105|*107|*110) default_ib_rail=12 ;;  # nmz104 / node104 / 12.12.12.104 ...
esac
[[ -n "$(ib_device_on_rail 2)" ]] || default_ib_rail=12
readonly IB_RAIL=${IB_RAIL:-$default_ib_rail}
default_ib_devices=$(ib_device_on_rail "$IB_RAIL")
if [[ -z "${IB_DEVICES:-}" && -z "$default_ib_devices" && -n "$(ib_device_on_rail 12)" ]]; then
    # On the zz fabric but the requested rail has no active NIC here.
    echo "ERROR: no active RDMA NIC on IB_RAIL=$IB_RAIL on $(hostname -s)" >&2
    exit 1
fi
# Hosts outside these fabrics (sz S*, sglang*) keep the old name-based default.
readonly IB_DEVICES=${IB_DEVICES:-${default_ib_devices:-mlx5_3}}
if [[ ${V41_PROFILE:-} == ep32 || ${V41_PROFILE:-} == ep16-super ]]; then
    readonly DEFAULT_MODEL_PATH=/public_models2/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head
else
    readonly DEFAULT_MODEL_PATH=/module/DeepSeek-V4.1-Flash-Channel-FP8
fi

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage:
  bash run_dpsk-v41.sh [PORT] [MODEL_PATH] [RANK_ID] [HOST]

Positional arguments:
  PORT        Service port. Default: 30000.
  MODEL_PATH  Model checkpoint. Default: DeepSeek-V4.1-Flash-Channel-FP8.
  RANK_ID     Node rank for multi-node launch; ignored on one node.
  HOST        Optional distributed-init host alias. Supported: node18, node20,
              node22, node26, node104, node107, node110, sglang2,
              sz-s1..sz-s10 (also s1..s10 / S1..S10), or an IPv4 address.
              Default: first local IP address.

Core selectors:
  V41_PROFILE=ep16-super    Single 16-HCU node, fake D, IPC for target and draft.
  EP16_SUPER_MOE=megamoe|deepep
                            Single-node ep16-super only. Default megamoe.
                            Explicit 416-expert R32 maps via EPLB_LOCATION.
                            Match these settings in the daemon and client.
                            Rebuild the cache when switching backend or placement.
  V41_PROFILE=ep32          Supernode fake Decode, 2 x 16 HCUs, MegaMoE RPC.
                            Use ranks 0 and 1 with the same rank-0 HOST.
                            pod2c1 / super-node-1 selects 10.243.1.5 on roce01.
  HCU_NUM=8                 Number of HCUs / TP size (default: 8).
  PD_MODE=none|prefill|decode
                            none    Pure TP + DSpark (default, original profile).
                            prefill CP + EP prefill topology.
                            decode  DP + EP + DP attention/LM head topology.
  PD_OPEN=0|1               Attach the PD disaggregation transport to the
                            PD_MODE=prefill/decode topology (default: 0).
                            1  Real PD separation: mooncake/UCX transfer, its
                               own --dist-init-addr port, bootstrap server.
                            0  Same topology, standalone: the P or D profile
                               runs on its own with no transfer arguments.
                            Requires PD_MODE=prefill or PD_MODE=decode.
  FAKE_P=0|1                Decode-only fake prefill mode (default: 0). When 1,
                            uses PD parameters with fake transfer.
  SGLANG_DISAGGREGATION_WAITING_TIMEOUT=N
                            Real PD decode KV completion deadline in seconds (default: 600).
  SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe|deep_gemm
                            HCU Mega implementation (default: megamoe).
                            deep_gemm requires deepgemm.mega with V4.1 DSpark TopK3.
  MEGAMOE_HCU_BACKEND=normal|auto|ll
                            Standalone defaults to normal; LL is opt-in.
  DG_MEGA_HT_EXPECTED       deep_gemm defaults to 0 (validated HT path).
  DSPARK_MOE_MODE=none|deepep|megamoe
                            D-side draft backend (default: target MOE_MODE);
                            P-side draft remains standalone triton.
  CHUNK_SIZE=N              Prefill chunk (default: 32768; Mega P: 16384).
                            Mega cap: P full chunk, D ceil(chunk/HCU_NUM).
  MOE_MODE=none|triton|deepep|megamoe|aiter|humming
                            MoE runtime for the P/D paths (default: deepep when
                            PD_MODE is set, none otherwise). P/D paths require
                            deepep or megamoe.
  BCG_ENABLE=0|1            Prefill breakable graphs (default: 0); BCG_BUCKETS or
                            BCG_MAX_TOKENS=2048; BCG_MAX_CONTEXT=16384.
  PC_ENABLE=0|1             Radix cache (default: 0). PD_OPEN=1 decode with
                            PC_ENABLE=1 enables the DSV4 decode radix path.
  DSPARK=0|1                Enable DSpark speculation (default: 1). The
                            standalone P profile (PD_OPEN=0) needs DSPARK=0:
                            DSpark + CP only runs on the PD prefill worker.
  DSPARK_BLOCK_SIZE=N       DSpark block size (default: 5).
  DSPARK_DRAFT_MODEL_PATH=P Draft checkpoint (default: MODEL_PATH).
  MEM_FRACTION_STATIC=F     KV cache memory fraction (default: 0.85; Mega P: 0.80).
  MAX_PREFILL_TOKENS=N      Optional prefill token cap on the P side.
  MAX_RUNNING_REQUESTS=N    Scheduler concurrency cap (default: 32).
  IB_RAIL=N                 RDMA fabric: 1..8 = 13.13.N.x, 12 = 12.12.12.x
                            (default 2; 12 on nmz104/105/107/110 or when
                            PD_PEER is one of them). Both PD ends must match.
  PD_PEER=HOST              The other PD end (nmz107, node107, ...); picks
                            IB_RAIL=12 when it is only on 12.12.12.x.
  IB_DEVICES=LIST           PD/distributed RDMA devices; overrides IB_RAIL
  SOCKET_IFNAME=NAME        Override the local NCCL/GLOO socket interface.
                            SZ nodes use ens30np0 when available; otherwise
                            set this explicitly for the node's data network.
  PD_NO_PROXY=LIST          Additional comma-separated direct HTTP destinations.
                            PD always bypasses proxies for all SZ nodes and
                            private IPv4 networks, preserving external proxies.
  NNODES=N                  Multi-node count (default: 2).
  NODE_RANK=N               Overrides positional RANK_ID.
  DIST_INIT_PORT=N          Generic multi-node init port (default: 6245).
  PD_PREFILL_DIST_PORT=N    PD P-side init port (default: 6144).
  PD_DECODE_DIST_PORT=N     PD D-side init port (default: 6244).
  DECODE_DIST_INIT_PORT=N   Standalone decode init port (default: PORT + 733).
  EXPERT_DIST_MODE=stat|per_pass|per_token
                            Enable the expert distribution recorder (default:
                            off). Recording is driven over HTTP:
                            /start_expert_distribution_record, then
                            /stop_... and /dump_expert_distribution_record.
  EXPERT_DIST_DIR=DIR       Recorder dump directory
                            (default: /home/proj_dpsk-v4/expert_dist).
  EXPERT_DIST_BUFFER=N      Recorder buffer size in forward passes (default: 1000).
  EPLB_LOCATION=FILE        Static expert placement for --init-expert-location
                            (.pt/.json with physical_to_logical_map or
                            logical_count; default: trivial).
  EPLB_REDUNDANT=N          --ep-num-redundant-experts with EPLB_LOCATION
                            (default: 0).
  WATERFILL=0|1             --enable-waterfill (shared expert fused as an extra
                            routed slot, balanced per batch; default: 0).
  EPLB_DISPATCH=static|dynamic|lp
                            --ep-dispatch-algorithm with EPLB_LOCATION (default:
                            server picks static). lp = per-batch LPLB replica
                            split (HCU: host water-filling, prefill only).
  WEIGHT_CACHE=off|daemon|client
                            Weight cache (default: off). Load once, restart fast:
                            daemon  Start the weight cache daemons instead of the
                                    service, with this exact environment and
                                    argument list. Keep it running.
                            client  Start the service with
                                    --weight-cache-mode client: it maps the
                                    daemon's weights instead of reading the disk.
                            Both runs must use identical settings (same env,
                            MODEL_PATH, topology, EPLB_LOCATION); restart the
                            daemon after changing any of them. With DSPARK=1,
                            the daemon caches the target model and the DSpark
                            draft loads from disk.
  DRY_RUN=1                 Print the resolved command without starting.

Adding an optimization point:
  Put its environment variables / CLI flags in the OPT-BEGIN block at the top
  of this file, grouped under a  # ---- YYYYMMDD ----  comment. They are then
  appended to the exported environment and to the `sglang serve` line. Nothing
  else in the script needs to change. Switches that must apply only for some
  topologies stay in the bash logic below (env_vars construction).

Distributed init-address precedence (exactly one --dist-init-addr is emitted):
  PD P side (PD_OPEN=1)            HOST:PD_PREFILL_DIST_PORT
  PD D side (PD_OPEN=1)            HOST:PD_DECODE_DIST_PORT
  Multi-node, PD_OPEN=0            HOST:DIST_INIT_PORT
  Single-node decode, PD_OPEN=0    127.0.0.1:DECODE_DIST_INIT_PORT
  Single-node TP (PD_MODE=none) does not set an explicit init address.

Examples:
  # Pure TP + DSpark (original profile)
  bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8

  # PD P side
  PD_OPEN=1 PD_MODE=prefill bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8

  # PD D side with radix cache
  PD_OPEN=1 PD_MODE=decode PC_ENABLE=1 \
    bash run_dpsk-v41.sh 30001 /module/DeepSeek-V4.1-Flash-Channel-FP8

  # Standalone P/D topologies: PD_OPEN defaults to 0, so the same parallel
  # setup runs as a single service with no disaggregation transport.
  PD_MODE=prefill bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8
  PD_MODE=decode bash run_dpsk-v41.sh 30001 /module/DeepSeek-V4.1-Flash-Channel-FP8

  # Generic 2-node launch (run once per node with RANK_ID 0/1)
  HCU_NUM=16 NNODES=2 bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8 0 node26
  HCU_NUM=16 NNODES=2 bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8 1 node26

  # Two-node PD: P uses 6144, D uses 6244 by default.
  # Repeat each command with RANK_ID=1 on the worker node.
  HCU_NUM=16 NNODES=2 PD_OPEN=1 PD_MODE=prefill \
    bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8 0 node26
  HCU_NUM=16 NNODES=2 PD_OPEN=1 PD_MODE=decode \
    bash run_dpsk-v41.sh 30001 /module/DeepSeek-V4.1-Flash-Channel-FP8 0 node26

  # Inspect the generated command without starting a service
  DRY_RUN=1 PD_OPEN=1 PD_MODE=prefill bash run_dpsk-v41.sh 30000 /module/DeepSeek-V4.1-Flash-Channel-FP8
EOF
}

resolve_ip() {
    local host_arg=$1 detected_ip sz_ip
    if [[ -z "$host_arg" ]]; then
        detected_ip=$(hostname -I 2>/dev/null | awk '{print $1}')
        if [[ -z "$detected_ip" ]]; then
            detected_ip=$(hostname -i 2>/dev/null | awk '{print $1}')
        fi
        [[ -n "$detected_ip" ]] || die "Could not determine the local IP address"
        echo "$detected_ip"
        return
    fi

    if sz_ip=$(pd_sz_node_ip "$host_arg"); then
        echo "$sz_ip"
        return
    fi
    case "$host_arg" in
        pod2c1|super-node-1) echo 10.243.1.5 ;;
        node4) echo 13.13.2.4 ;;
        node18) echo 13.13.2.18 ;;
        node20) echo 13.13.2.20 ;;
        node22) echo 13.13.2.22 ;;
        node26) echo 13.13.2.26 ;;
        node35) echo 13.13.2.35 ;;
        node104) echo 12.12.12.104 ;;
        node105) echo 12.12.12.105 ;;
        node107) echo 12.12.12.107 ;;
        node110) echo 12.12.12.110 ;;
        sglang2) echo 10.16.1.33 ;;
        *.*.*.*) echo "$host_arg" ;;
        *) die "Invalid HOST=$host_arg (expected a supported node alias, sz-s1..sz-s10, or IPv4 address)" ;;
    esac
}

resolve_network_interface() {
    if pd_sz_node_ip "$1" >/dev/null; then
        [[ -d /sys/class/net/ens30np0 ]] || die "No ens30np0 on $1; set SOCKET_IFNAME to its data-network interface"
        echo ens30np0
        return
    fi
    case "$1" in
        nmz4|nmz26|nmz20|nmz22|nmz21|nmz18|nmz15|nmz28|nmz35) echo ens66f1np1 ;;
        nmz7) echo ens61f1np1 ;;  # rail 2 (13.13.2.7); its ens66f1np1 is rail 4
        nmz105|nmz107|nmz104|nmz110) echo ens65f0np0 ;;
        sglang5) echo eth0 ;;
        sglang8) echo enp113s0f0np0 ;;
        sglang6) echo eth10 ;;
        *) echo ens19f0 ;;
    esac
}

require_file() {
    [[ -f "$1" ]] || die "$2: $1"
}

append_deepep_args() {
    DEFAULT_ARGS+=(
        --moe-a2a-backend deepep
        --deepep-config "$DEEPEP_CONFIG"
    )
}

append_pd_args() {
    local mode=$1
    DEFAULT_ARGS+=(
        --disaggregation-ib-device "$IB_DEVICES"
        --disaggregation-mode "$mode"
        --disaggregation-transfer-backend mooncake
        --disaggregation-bootstrap-port "$pd_bootstrap_port"
    )
}

resolve_dist_init_addr() {
    # Sole source of --dist-init-addr. A PD pair needs stable, distinct ports
    # so both services can coexist on one host; a generic multi-node group
    # uses its own port; a standalone decode keeps the historical
    # port-derived local address; plain single-node TP sets none at all.
    # Keep the if/elif shape: a bare case/AND-list would return 1 (and kill
    # the script via `|| exit`) when no branch matches.
    if [[ "$pd_open" == 1 ]]; then
        case "$pd_mode" in
            prefill) echo "$ip:$pd_prefill_dist_port" ;;
            decode) echo "$ip:$pd_decode_dist_port" ;;
            *) die "PD_OPEN=1 requires PD_MODE=prefill or PD_MODE=decode" ;;
        esac
    elif (( is_multi_node )); then
        echo "$ip:$multi_node_dist_port"
    elif [[ "$pd_mode" == decode ]]; then
        echo "127.0.0.1:$local_decode_dist_port"
    fi
}

append_distributed_init_args() {
    if (( is_multi_node )); then
        DEFAULT_ARGS+=(--nnodes "$nnodes" --node-rank "$node_rank")
    fi
    [[ -z "$dist_init_addr" ]] || DEFAULT_ARGS+=(--dist-init-addr "$dist_init_addr")
}

append_draft_moe_args() {
    # No draft model is loaded when DSPARK is off, so these speculative MoE
    # backend args would be dead configuration.
    [[ "$dspark_enable" == 1 ]] || return 0
    local mode=$dspark_moe_mode
    # [[ "$1" != decode ]] || mode=$dspark_moe_mode
    case "$mode" in
        none)
            DEFAULT_ARGS+=(--speculative-moe-a2a-backend none --speculative-moe-runner-backend triton)
            ;;
        deepep)
            DEFAULT_ARGS+=(--speculative-moe-a2a-backend deepep --speculative-moe-runner-backend deep_gemm)
            ;;
        megamoe)
            DEFAULT_ARGS+=(--speculative-moe-a2a-backend megamoe)
            ;;
    esac
}

# P side: CP + EP prefill. The DSpark draft only injects target hidden/KV
# states and must not initialize the decode-side DP/LM-head path, so the
# draft runs through the standalone triton path while the CP/EP target uses
# the selected A2A backend.
append_prefill_args() {
    DEFAULT_ARGS+=(
        --enable-prefill-cp
        --cp-strategy interleave
        --dp 1
        --attn-cp-size "$tp_size"
        --enable-decoder-swa-bounded-replay
    )
    # Cache LayerSplit persists only the layers owned by each CP rank, and the
    # decode side pulls the rest through PD transfer, so a non-PD worker (which
    # also decodes) cannot read them locally. Keep it on the PD prefill half
    # only: PD_OPEN=0 runs the same topology standalone on a single node.
    if [[ "$pd_open" == 1 ]]; then
        DEFAULT_ARGS+=(--enable-cp-cache-layer-split)
    fi
    case "$moe_mode" in
        none|triton)
            DEFAULT_ARGS+=(
                --moe-runner-backend triton
                --enable-single-batch-overlap
            )
            ;;
        aiter)
            DEFAULT_ARGS+=(
                --moe-runner-backend aiter
                --enable-single-batch-overlap
            )
            ;;
        deepep)
            append_deepep_args
            DEFAULT_ARGS+=(
                --deepep-mode auto
                --moe-runner-backend deep_gemm
                --enable-single-batch-overlap
            )
            ;;
        megamoe)
            DEFAULT_ARGS+=(--moe-a2a-backend megamoe)
            ;;
        humming)
            append_deepep_args
            DEFAULT_ARGS+=(
                --moe-runner-backend humming
                --deepep-dispatcher-output-dtype fp8
                )
            ;;
    esac
    [[ -z "${MAX_PREFILL_TOKENS:-}" ]] || DEFAULT_ARGS+=(--max-prefill-tokens "$MAX_PREFILL_TOKENS")
    append_draft_moe_args prefill
    [[ "$pd_open" != 1 ]] || append_pd_args prefill
}

# D side: DP + EP decode with DP attention and a separate LM head.
append_decode_args() {
    if [[ ${V41_PROFILE:-} == ep32 ]]; then
        DEFAULT_ARGS+=(--attn-dp-size "$dp_size")
    else
        DEFAULT_ARGS+=(--dp "$dp_size" --enable-dp-attention)
    fi
    DEFAULT_ARGS+=(
        --enable-dp-attention-local-control-broadcast
        --enable-dp-lm-head
        --ep "$tp_size"
        # --speculative-draft-lm-head-vp-size "$dp_size"
    )
    case "$moe_mode" in
        none|triton)
            DEFAULT_ARGS+=(
                --moe-runner-backend triton
                --enable-single-batch-overlap
            )
            ;;
        aiter)
            DEFAULT_ARGS+=(
                --moe-runner-backend aiter
                --enable-single-batch-overlap
            )
            ;;
        deepep)
            append_deepep_args
            DEFAULT_ARGS+=(
                --deepep-mode auto
                --moe-runner-backend deep_gemm
                --enable-single-batch-overlap
            )
            ;;
        megamoe)
            DEFAULT_ARGS+=(--moe-a2a-backend megamoe)
            ;;
        humming)
            # NOTE: was `--deepep-dispatcher-output-fp8` here, which is not a
            # real flag (the prefill branch and sglang's own error message both
            # use `--deepep-dispatcher-output-dtype`). Kept as -dtype fp8, which
            # matches the prefill branch's intent.
            DEFAULT_ARGS+=(
                --moe-runner-backend humming
                --deepep-dispatcher-output-dtype fp8
                )
            ;;
    esac
    append_draft_moe_args decode
    [[ "$pd_open" != 1 ]] || append_pd_args decode
}

print_command() {
    local index=0 arg next
    printf '%s\n' "$launch_label \\"
    while [[ $index -lt ${#FINAL_ARGS[@]} ]]; do
        arg="${FINAL_ARGS[$index]}"
        if [[ "$arg" == --* ]]; then
            next=$((index + 1))
            if [[ $next -lt ${#FINAL_ARGS[@]} && "${FINAL_ARGS[$next]}" != --* ]]; then
                printf ' %s %s \\\n' "$arg" "${FINAL_ARGS[$next]}"
                index=$((index + 2))
            else
                printf ' %s \\\n' "$arg"
                index=$((index + 1))
            fi
        else
            printf ' %s \\\n' "$arg"
            index=$((index + 1))
        fi
    done
}

print_launch_profile() {
    echo "---- Launch Profile ------"
    echo "host=$the_host ip=$ip port=$port model=$model_path"
    if [[ ${V41_PROFILE:-} == ep32 ]]; then
        echo "rdma=$IB_DEVICES socket_ifname=$net_ifname MegaMoE peer_memory=rpc"
    else
        echo "rdma=$IB_DEVICES (IB_RAIL=$IB_RAIL) socket_ifname=$net_ifname"
    fi
    echo "HCU_NUM=$tp_size PD_MODE=$pd_mode PD_OPEN=$pd_open FAKE_P=$fake_p DSPARK=$dspark_enable MOE_MODE=$moe_mode PC_ENABLE=$pc_enable"
    echo "SGLANG_HCU_MEGA_MOE_RUNTIME=$hcu_mega_moe_runtime DSPARK_MOE_MODE=$dspark_moe_mode CHUNK_SIZE=$chunk_size"
    echo "DSPARK_BLOCK_SIZE=$dspark_block_size MEM_FRACTION_STATIC=$mem_fraction_static MAX_RUNNING_REQUESTS=$max_running_requests"
    echo "NNODES=$nnodes NODE_RANK=$node_rank DIST_INIT_ADDR=${dist_init_addr:-auto}"
    [[ -z "$expert_dist_mode" ]] || echo "EXPERT_DIST_MODE=$expert_dist_mode EXPERT_DIST_DIR=$expert_dist_dir EXPERT_DIST_BUFFER=$expert_dist_buffer"
    [[ "$waterfill" != 1 ]] || echo "WATERFILL=1"
    [[ -z "$eplb_location" ]] || echo "EPLB_LOCATION=$eplb_location EPLB_REDUNDANT=$eplb_redundant EPLB_DISPATCH=${eplb_dispatch:-auto}"
}

if [[ "${1:-}" == -h || "${1:-}" == --help || "${HELP:-0}" == 1 ]]; then
    usage
    exit 0
fi

port=${1:-30000}
model_path=${2:-$DEFAULT_MODEL_PATH}
rank_id=${3:-0}  # Default multi-node rank; NODE_RANK can override it.
host_arg=${4:-}
if [[ ${V41_PROFILE:-} == ep32 ]]; then
    [[ -n ${NODE_RANK:-${3:-}} ]] || die "EP32 requires explicit node rank 0 or 1"
    [[ -z ${NODE_RANK:-} || -z ${3:-} || $NODE_RANK == "$3" ]] || die "Conflicting NODE_RANK and RANK_ID"
    : "${host_arg:=pod2c1}"
elif [[ ${V41_PROFILE:-} == ep16-super && -z $host_arg ]]; then
    case "$(hostname -s)" in
        pod2c1) host_arg=10.243.1.5 ;;
        pod2c2) host_arg=10.243.1.6 ;;
    esac
fi
ip=$(resolve_ip "$host_arg") || exit $?
the_host=$(hostname)
net_ifname=${SOCKET_IFNAME:-$(resolve_network_interface "$the_host")} || exit $?
[[ -z "${SOCKET_IFNAME:-}" || -d "/sys/class/net/$SOCKET_IFNAME" ]] || die "SOCKET_IFNAME=$SOCKET_IFNAME does not exist"
# On the 12/13.13 fabrics the socket interface follows the RDMA NIC, so a
# multi-node group on IB_RAIL=12 also talks TCP over 12.12.12.x.
if [[ -z "${SOCKET_IFNAME:-}" && -n "$default_ib_devices" && "$IB_DEVICES" == "$default_ib_devices" ]]; then
    ib_netdev=$(ls "/sys/class/infiniband/$IB_DEVICES/device/net" 2>/dev/null | head -1)
    [[ -z "$ib_netdev" ]] || net_ifname=$ib_netdev
fi

if [[ "$the_host" == nmz26 ]]; then
    export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/libibverbs:${LD_LIBRARY_PATH}
fi

tp_size=${HCU_NUM:-8}
dp_size=$tp_size
nnodes=${NNODES:-2}
node_rank=${NODE_RANK:-$rank_id}
pd_mode=${PD_MODE:-none}
pd_open=${PD_OPEN:-0}
fake_p=${FAKE_P:-0}
moe_mode=${MOE_MODE:-none}
hcu_mega_moe_runtime=${SGLANG_HCU_MEGA_MOE_RUNTIME:-megamoe}
chunk_size_default=32768
# if [[ "$pd_mode" == prefill && "$moe_mode" == megamoe ]]; then
#     # Reserve space for the NORMAL scratch buffers of the V4.1 shape.
#     chunk_size_default=16384
# fi
chunk_size=${CHUNK_SIZE:-$chunk_size_default}
if [[ "$pd_mode" != none && -z "${MOE_MODE+x}" ]]; then
    moe_mode=deepep
fi
dspark_moe_mode=${DSPARK_MOE_MODE:-$moe_mode}
# if [[ "$pd_mode" == decode ]]; then
#     dspark_moe_mode=${DSPARK_MOE_MODE:-$moe_mode}
# fi
pc_enable=${PC_ENABLE:-0}
dspark_enable=${DSPARK:-1}
dspark_block_size=${DSPARK_BLOCK_SIZE:-5}
dspark_draft_model_path=${DSPARK_DRAFT_MODEL_PATH:-$model_path}
mem_fraction_default=0.85
# V4.1 counts draft weights in the KV budget; 0.75 is below the loaded
# checkpoint minimum (~0.761). Reserve a viable cache for every MoE backend.
if [[ "$pd_mode" == prefill && "$moe_mode" == megamoe ]]; then
    mem_fraction_default=0.80
fi
mem_fraction_static=${MEM_FRACTION_STATIC:-$mem_fraction_default}
max_running_requests=${MAX_RUNNING_REQUESTS:-32}
pd_bootstrap_port=${SGLANG_DISAGGREGATION_BOOTSTRAP_PORT:-8998}
pd_prefill_dist_port=${PD_PREFILL_DIST_PORT:-6144}
pd_decode_dist_port=${PD_DECODE_DIST_PORT:-6244}
multi_node_dist_port=${DIST_INIT_PORT:-6245}
local_decode_dist_port=${DECODE_DIST_INIT_PORT:-$((port + 733))}
expert_dist_mode=${EXPERT_DIST_MODE:-}
expert_dist_dir=${EXPERT_DIST_DIR:-/home/proj_sglang_open/expert_dist}
expert_dist_buffer=${EXPERT_DIST_BUFFER:-1000}
eplb_location=${EPLB_LOCATION:-}
eplb_redundant=${EPLB_REDUNDANT:-0}
eplb_dispatch=${EPLB_DISPATCH:-}
waterfill=${WATERFILL:-0}

[[ "$tp_size" =~ ^[0-9]+$ ]] && (( tp_size > 0 )) || die "HCU_NUM must be a positive integer (got: $tp_size)"
[[ "$dspark_block_size" =~ ^[0-9]+$ ]] && (( dspark_block_size > 0 )) || die "DSPARK_BLOCK_SIZE must be a positive integer (got: $dspark_block_size)"
[[ "$max_running_requests" =~ ^[0-9]+$ ]] && (( max_running_requests > 0 )) || die "MAX_RUNNING_REQUESTS must be a positive integer (got: $max_running_requests)"
case "$pd_mode" in none|prefill|decode) ;; *) die "Invalid PD_MODE=$pd_mode (expected: none|prefill|decode)" ;; esac
case "$moe_mode" in none|triton|aiter|deepep|megamoe|humming) ;; *) die "Invalid MOE_MODE=$moe_mode (expected: none|triton|aiter|deepep|megamoe|humming)" ;; esac
case "$dspark_moe_mode" in none|triton|aiter|humming) dspark_moe_mode=none ;; deepep|megamoe) ;; *) die "Invalid DSPARK_MOE_MODE=$dspark_moe_mode (expected: none|deepep|megamoe)" ;; esac
case "$dspark_enable" in 0|1) ;; *) die "DSPARK must be 0 or 1 (got: $dspark_enable)" ;; esac
[[ "$chunk_size" =~ ^[0-9]+$ ]] && (( chunk_size > 0 )) || die "CHUNK_SIZE must be positive"
case "$pc_enable" in 0|1) ;; *) die "PC_ENABLE must be 0 or 1" ;; esac
case "$fake_p" in 0|1) ;; *) die "FAKE_P must be 0 or 1" ;; esac
case "$pd_open" in 0|1) ;; *) die "PD_OPEN must be 0 or 1" ;; esac
if [[ "$fake_p" == 1 ]]; then
    [[ "$pd_mode" == decode ]] || die "FAKE_P=1 requires PD_MODE=decode"
    pd_open=1
fi
case "$expert_dist_mode" in ""|stat|per_pass|per_token) ;; *) die "Invalid EXPERT_DIST_MODE=$expert_dist_mode (expected: stat|per_pass|per_token)" ;; esac
[[ "$expert_dist_buffer" =~ ^[0-9]+$ ]] && (( expert_dist_buffer > 0 )) || die "EXPERT_DIST_BUFFER must be a positive integer (got: $expert_dist_buffer)"
[[ "$eplb_redundant" =~ ^[0-9]+$ ]] || die "EPLB_REDUNDANT must be a non-negative integer (got: $eplb_redundant)"
[[ -z "$eplb_location" ]] || require_file "$eplb_location" "EPLB_LOCATION does not exist"
[[ -n "$eplb_location" || "$eplb_redundant" == 0 ]] || die "EPLB_REDUNDANT requires EPLB_LOCATION"
case "$waterfill" in 0|1) ;; *) die "WATERFILL must be 0 or 1" ;; esac
case "$eplb_dispatch" in ""|static|dynamic|lp) ;; *) die "Invalid EPLB_DISPATCH=$eplb_dispatch (expected: static|dynamic|lp)" ;; esac
[[ -n "$eplb_location" || -z "$eplb_dispatch" ]] || die "EPLB_DISPATCH requires EPLB_LOCATION"
if [[ "$pd_open" == 1 && "$pd_mode" == none ]]; then
    die "PD_OPEN=1 requires PD_MODE=prefill or PD_MODE=decode"
fi
# DSpark's CP path is only implemented for the PD prefill worker; a standalone
# prefill service also decodes, so the runtime rejects DSPARK + attn_cp_size>1.
if [[ "$pd_mode" == prefill && "$pd_open" == 0 && "$dspark_enable" == 1 ]] && (( tp_size > 1 )); then
    die "DSPARK + CP only runs on the PD prefill worker: use PD_OPEN=1 for real PD, or DSPARK=0 for the single-node P profile (prefill-only perf testing)."
fi
if [[ ${V41_PROFILE:-} == ep32 ]]; then
    [[ "$nnodes" == 2 ]] || die "EP32 requires NNODES=2 (16 HCUs per node)"
    [[ "$moe_mode" == megamoe && "$dspark_moe_mode" == megamoe && "$hcu_mega_moe_runtime" == deep_gemm ]] ||
        die "EP32 fake Decode requires MegaMoE target and draft with deep_gemm"
    [[ "$node_rank" == 0 || "$node_rank" == 1 ]] || die "EP32 node rank must be 0 or 1"
    if [[ "$ip" == 10.243.1.5 ]]; then
        case "$the_host:$node_rank" in
            pod2c1:1|pod2c2:0) die "For master pod2c1 use rank 0 on pod2c1 and rank 1 on pod2c2" ;;
        esac
    fi
    require_file "$model_path/config.json" "EP32 model config missing"
    require_file "$model_path/model.safetensors.index.json" "EP32 weight index missing"
    [[ "$IB_DEVICES" =~ ^mlx5_[0-9]+(,mlx5_[0-9]+)*$ ]] || die "Expected a comma-separated list of mlx5 devices"
    IFS=, read -ra ep32_devices <<< "$IB_DEVICES"
    for dev in "${ep32_devices[@]}"; do
        grep -qs '^4:' "/sys/class/infiniband/$dev/ports/1/state" || die "Inactive EP32 IB device: $dev"
    done
    (( 10#$eplb_redundant % 32 == 0 )) || die "EP32 requires EPLB_REDUNDANT divisible by 32"
fi
[[ "$moe_mode" != deepep ]] || require_file "$DEEPEP_CONFIG" "DEEPEP_CONFIG does not exist"

is_multi_node=0
if [[ ${V41_PROFILE:-} == ep16-super ]]; then
    [[ $tp_size == 16 && $nnodes == 1 && $node_rank == 0 && $moe_mode == "$dspark_moe_mode" ]] ||
        die "ep16-super requires a single 16-HCU node at rank 0 with matching target and draft backends"
elif (( tp_size > 8 )); then
    is_multi_node=1
    [[ "$nnodes" =~ ^[0-9]+$ ]] && (( nnodes >= 2 )) || die "NNODES must be an integer >= 2 (got: $nnodes)"
    [[ "$node_rank" =~ ^[0-9]+$ ]] && (( node_rank < nnodes )) || die "NODE_RANK/RANK_ID must be in [0, $((nnodes - 1))] (got: $node_rank)"
fi

dist_init_addr=$(resolve_dist_init_addr) || exit $?

env_vars=(
    "NCCL_SOCKET_IFNAME=$net_ifname"
    "GLOO_SOCKET_IFNAME=$net_ifname"
)

# Decode starts this clock when it publishes destination KV slots. It also
# covers time spent in the prefill queue for long-context bursts.
if [[ "$pd_open" == 1 && "$pd_mode" == decode && "$fake_p" == 0 ]]; then
    env_vars+=("SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}")
fi

# 动态优化点登记处里的环境变量（见文件顶部 OPT-BEGIN 区块）
for _opt_env in "${OPT_ENV[@]}"; do
    if [[ ${V41_PROFILE:-} == ep32 ]]; then
        # The supernode image has no nmz DP8/EP8 tuning bundle.
        case "$_opt_env" in
            ROCBLAS_TENSILE_LIBPATH=*|HIPBLASLT_TUNING_OVERRIDE_FILE=*) continue ;;
            SGLANG_TORCH_PROFILER_DIR=*) _opt_env="SGLANG_TORCH_PROFILER_DIR=${SGLANG_TORCH_PROFILER_DIR:-/home/proj_sglang_open/profile/decode_bench_traces}" ;;
        esac
    fi
    env_vars+=("$_opt_env")
done

# 下面这些开关跟着拓扑走，不属于「随时间新增的优化点」，所以留在代码里。
# Cross-node NCCL fabric selection. Required by ANY multi-node run, not just
# PD: this host exposes mlx5_0..mlx5_9, and with no explicit list RCCL can
# select mlx5_0/mlx5_1, which are not on the inter-node fabric. The prefill/
# decode topologies need it even standalone, since their EP paths still talk
# over ROCSHMEM.
if (( is_multi_node )) || [[ "$pd_mode" != none ]]; then
    env_vars+=(
        "NCCL_IB_HCA=$IB_DEVICES"
        "ROCSHMEM_MAX_NUM_CONTEXTS=48"
    )
fi
# DeepEP's rocSHMEM GDA opens its own RDMA queue pairs. On split RoCE
# fabrics all ranks must use devices on the same reachable rail.
if (( is_multi_node )) && { [[ "$moe_mode" == deepep ]] || [[ "$dspark_enable" == 1 && "$dspark_moe_mode" == deepep ]]; }; then
    env_vars+=("ROCSHMEM_ALLOWED_IBV_DEVICES=${ROCSHMEM_ALLOWED_IBV_DEVICES:-$IB_DEVICES}")
fi
# Disaggregation transport only. A PD_OPEN=0 prefill/decode run has no peer
# to transfer to, so the mooncake/UCX settings would be dead configuration.
if [[ "$pd_open" == 1 ]]; then
    # PD bootstrap registration and peer HTTP traffic must stay on the LAN.
    pd_no_proxy=$(pd_build_no_proxy "$ip")
    env_vars+=("no_proxy=$pd_no_proxy" "NO_PROXY=$pd_no_proxy")
    env_vars+=(
        "MC_ENABLE_DEST_DEVICE_AFFINITY=1"
        "UCX_NET_DEVICES=$IB_DEVICES"
        "MC_ALLOWED_IBV_DEVICES=$IB_DEVICES"
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200"
        "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1"
    )
fi
if [[ "$fake_p" == 1 ]]; then
    env_vars+=(
        "SGLANG_SIMULATE_ACC_LEN=${SGLANG_SIMULATE_ACC_LEN:-4}"
        "SGLANG_SIMULATE_ACC_METHOD=${SGLANG_SIMULATE_ACC_METHOD:-match-expected}"
        "SGLANG_RAGGED_VERIFY_MODE=static"
    )
fi
if [[ "$pc_enable" == 1 && "$pd_open" == 1 && "$pd_mode" == decode ]]; then
    # DSV4 uses compressed KV plus SWA. Decode-side prefix reuse therefore
    # requires the unified radix tree and the guarded DSV4 implementation.
    env_vars+=(
        "SGLANG_ENABLE_UNIFIED_RADIX_TREE=1"
        "SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1"
    )
fi
case "${moe_mode:-}" in
    triton|none)
        env_vars+=("SGLANG_ROCM_USE_AITER_MOE=0")
        ;;
    aiter)
        env_vars+=("SGLANG_USE_FP8_W8A8_MOE=0" "SGLANG_ROCM_USE_AITER_MOE=0")
        ;;
    deepep)
        env_vars+=("SGLANG_USE_FP8_W8A8_MOE=1")
        ;;
    megamoe)
        # Runtime-specific configuration is shared by target and draft below.
        :
        ;;
    humming)
        env_vars+=(
            'SGLANG_HUMMING_INPUT_QUANT_CONFIG={"dtype": "float8e4m3", "group_size": 128}'
        )
        ;;
esac

if [[ "$moe_mode" == megamoe || "$dspark_moe_mode" == megamoe ]]; then
    case "$hcu_mega_moe_runtime" in
        megamoe|deep_gemm) ;;
        *) die "Invalid SGLANG_HCU_MEGA_MOE_RUNTIME=$hcu_mega_moe_runtime" ;;
    esac
    # CP admission is per batch: reserve the unsharded chunk on the P side.
    mega_capacity_default=$(((chunk_size + tp_size - 1) / tp_size))
    mega_capacity=${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-$mega_capacity_default}
    [[ "$pd_mode" != prefill ]] || mega_capacity=$mega_capacity_default
    [[ "$pd_mode" != decode ]] || mega_capacity=${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-256}
    [[ "$mega_capacity" =~ ^[0-9]+$ ]] && (( mega_capacity > 0 )) || die "Mega token capacity must be positive"
    env_vars+=(
        "SGLANG_HCU_MEGA_MOE_RUNTIME=$hcu_mega_moe_runtime"
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=$mega_capacity"
    )
    if [[ "$hcu_mega_moe_runtime" == megamoe ]]; then
        env_vars+=(
            "SGLANG_DSV4_CHANNEL_FP8_SCALE=1"
            "MEGAMOE_HCU_BACKEND=${MEGAMOE_HCU_BACKEND:-normal}"
        )
    fi
fi

# Expert load analysis (EPLB input). The recorder writes one file per rank.
if [[ -n "$expert_dist_mode" ]]; then
    mkdir -p "$expert_dist_dir" || die "Cannot create EXPERT_DIST_DIR=$expert_dist_dir"
    env_vars+=("SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=$expert_dist_dir")
fi

if [[ "$pd_mode" == prefill ]]; then
    env_vars+=(
        "SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1"
        "SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION=1"
        "SGLANG_DSV4_CP_OUTPUT_INPLACE=${SGLANG_DSV4_CP_OUTPUT_INPLACE:-1}"
        "SGLANG_DSV4_CP_OUTPUT_INPLACE_MAX_CYCLE=${SGLANG_DSV4_CP_OUTPUT_INPLACE_MAX_CYCLE:-128}"
        "SGLANG_DSV4_HC_BF16X3_MIN_ROWS=${SGLANG_DSV4_HC_BF16X3_MIN_ROWS:-128}"
        "SGLANG_LPLB_HIP_SOLVER=device"
    )
fi

if [[ "$pd_mode" == decode ]]; then
    env_vars+=(
        "ROCSHMEM_DISABLE_HDP_FLUSH=1"
        "SGLANG_OPT_DSV41_SMALL_OP_FUSION=1"
        "SGLANG_HCU_SHARED_COMBINE_OVERLAP=1"
        "SGLANG_HCU_DISABLE_TRITON_SMALL_COPY=${SGLANG_HCU_DISABLE_TRITON_SMALL_COPY:-1}"
        "SGLANG_HCU_FAST_DSPARK_DRAFT_META=${SGLANG_HCU_FAST_DSPARK_DRAFT_META:-1}"
        "SGLANG_HCU_DSV4_FAST_DRAFT_METADATA=${SGLANG_HCU_DSV4_FAST_DRAFT_METADATA:-1}"
        "SGLANG_HCU_FUSE_MEGA_MOE_SHARED_ADD=${SGLANG_HCU_FUSE_MEGA_MOE_SHARED_ADD:-1}"
        "SGLANG_HCU_FUSED_MHC_MIX_STATS=${SGLANG_HCU_FUSED_MHC_MIX_STATS:-1}"
        "SGLANG_HCU_DSV41_DECODE_GEMM=${SGLANG_HCU_DSV41_DECODE_GEMM:-1}"
        "SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER=${SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER:-1}"
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO=${SGLANG_OPT_BF16_FP32_GEMM_ALGO:-lightop}"
        "SGLANG_ENABLE_EPLB_BALANCEDNESS_METRIC=${SGLANG_ENABLE_EPLB_BALANCEDNESS_METRIC:-0}"
        "SGLANG_KVALLOC_KERNEL=${SGLANG_KVALLOC_KERNEL:-0}"
        "GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-4}"
        "SGLANG_USE_AITER=${SGLANG_USE_AITER:-0}"
        "SGLANG_ROCM_USE_AITER_MOE=${SGLANG_ROCM_USE_AITER_MOE:-0}"
    )
    if [[ "$moe_mode" == megamoe && "$hcu_mega_moe_runtime" == deep_gemm ]]; then
        env_vars+=(
            "MEGAMOE_W8A8_DECODE_OPT_ENABLE=${MEGAMOE_W8A8_DECODE_OPT_ENABLE:-1}"
            "DG_MEGA_DISABLE_RING=${DG_MEGA_DISABLE_RING:-1}"
            "MEGAMOE_W8A8_DECODE_INTERLEAVE=${MEGAMOE_W8A8_DECODE_INTERLEAVE:-1}"
            "MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=${MEGAMOE_W8A8_DECODE_COMPACT_CARRIER:-1}"
        )
    fi
    if [[ ${V41_PROFILE:-} == ep32 ]]; then
        if [[ $eplb_dispatch == static && $eplb_redundant != 0 ]]; then
            env_vars+=("HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY=${HCU_PLUGIN_EP_STATIC_DISPATCH_POLICY:-striped}")
        fi
        # Clear inherited EP16 transport options before either process imports DeepEP.
        unset DEEPEP_ENABLE_LL_LAYERED_OPT ROCSHMEM_GDA_RAIL_ONLY ROCSHMEM_ALLOWED_IBV_DEVICES
        unset SGLANG_HCU_DEEPEP_DECODE_RAILS SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT
        unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
        ep32_profile_mode=${PROFILE_MODE:-0}
        case "$ep32_profile_mode" in
            1)
                ep32_hip_accum=0
                ep32_hip_cmd_cache=0
                ;;
            0)
                ep32_hip_accum=${HIP_GRAPH_ACCUMULATE_DISPATCH:-1}
                ep32_hip_cmd_cache=${HIP_GRAPH_USE_CMD_CACHE:-1}
                ;;
            *) die "Invalid PROFILE_MODE=$ep32_profile_mode (expected: 0|1)" ;;
        esac
        env_vars+=(
            "HIP_VISIBLE_DEVICES=$(seq -s, 0 15)"
            # Cold HCU imports can outlive Uvicorn's 10 s worker probe.
            "SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=${SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT:-180}"
            "ROCSHMEM_IPC_MNVL=1" "DEEP_EP_NORMAL_MNVL=1"
            "HIP_BUFFER_EXTRA_SIZE=0" "ROCSHMEM_GDR_DISABLE_XDP=1"
            "DEEPEP_CPU_TIMEOUT_SECS=300" "HIP_GRAPH_ACCUMULATE_DISPATCH=${ep32_hip_accum}"
            "HIP_GRAPH_USE_CMD_CACHE=${ep32_hip_cmd_cache}" "DG_MEGA_PEER_MEMORY=rpc"
        )
    elif [[ ${V41_PROFILE:-} == ep16-super ]]; then
        if [[ $moe_mode == megamoe ]]; then
            env_vars+=("DG_MEGA_PEER_MEMORY=ipc")
        else
            # IPC spans this 16-HCU host. The two-node GDA/rail and DSpark
            # shared-layout options belong exclusively to V41_PROFILE=ep16.
            unset DG_MEGA_PEER_MEMORY DEEPEP_ENABLE_LL_LAYERED_DEVELOP ROCSHMEM_DISABLE_IPC ROCSHMEM_TOPO_FILE_FORCE
            env_vars+=(
                "DEEPEP_ENABLE_LL_LAYERED_OPT=0" "DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0"
                "ROCSHMEM_IPC_MNVL=1" "DEEP_EP_NORMAL_MNVL=1" "ROCSHMEM_BACKEND=ipc"
                "ROCSHMEM_GDR_DISABLE_XDP=1" "DEEPEP_CPU_TIMEOUT_SECS=300"
                "SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT=0"
            )
        fi
        env_vars+=("SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=${SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT:-180}")
    else
        env_vars+=("DEEPEP_ENABLE_LL_LAYERED_OPT=1")
    fi
    if [[ "${V41_PROFILE:-}" == ep16 ]]; then
        env_vars+=(
            "SGLANG_HCU_DEEPEP_DECODE_RAILS=${SGLANG_HCU_DEEPEP_DECODE_RAILS-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9}"
            "SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT=${SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT:-1}"
        )
    fi
fi

echo "---- Current Env Variables Setup ------"
echo "export PYTHONPATH=$PYTHONPATH"
[[ "$the_host" != nmz26 ]] || echo "export LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
for kv in "${env_vars[@]}"; do
    export "$kv"
    echo "export $kv"
done

DEFAULT_ARGS=(
    --model-path "$model_path"
    --tp-size "$tp_size"
    --host 0.0.0.0
    --port "$port"
    --trust-remote-code
    --dist-timeout 10000
    --watchdog-timeout 3600
    --skip-server-warmup
    --mem-fraction-static "$mem_fraction_static"
    --max-running-requests "$max_running_requests"
    --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE:-32}"
    --reasoning-parser auto
    --tool-call-parser auto
    --chunked-prefill-size "$chunk_size"
)
if [[ ${V41_PROFILE:-} == ep32 ]]; then
    DEFAULT_ARGS+=(--load-balance-method "${LOAD_BALANCE_METHOD:-round_robin}")
    ep32_numa=()
    while read -r _nid _nbdf; do
        [[ "$_nid" == "HCU[${#ep32_numa[@]}]" ]] || die "Invalid HCU bus order: $_nid $_nbdf"
        ep32_numa+=("$(cat "/sys/bus/pci/devices/$_nbdf/numa_node")")
    done < <(hy-smi --showbus | awk '/HCU\[.*PCI Bus:/{print $1,$5}')
    if (( ${#ep32_numa[@]} == 16 )); then
        DEFAULT_ARGS+=(--numa-node "${ep32_numa[@]}")
    fi
fi
append_distributed_init_args

# DSpark drives speculative decoding; without it the service is a plain
# target-model server (used by the single-node P profile for prefill tests).
if [[ "$dspark_enable" == 1 ]]; then
    DEFAULT_ARGS+=(
        --speculative-algorithm DSPARK
        --speculative-dspark-block-size "$dspark_block_size"
    )
fi

# The original standalone profile runs the MoE through the triton runner;
# the P/D paths select explicit target and draft MoE backends per MOE_MODE.
if [[ "$pd_mode" == none ]]; then
    DEFAULT_ARGS+=(--moe-runner-backend triton)
    [[ "$moe_mode" != aiter ]] || DEFAULT_ARGS+=(--speculative-moe-runner-backend triton)
fi

case "$pd_mode" in
    prefill) append_prefill_args ;;
    decode) append_decode_args ;;
esac

if [[ "$pd_open" == 1 ]] || [[ ${FORCE_USE_ENCODER_SWA_BOUNDED_REPLAY:-0} == 1 ]]; then
    DEFAULT_ARGS+=(--enable-encoder-swa-bounded-replay)
fi

case "${BCG_ENABLE:-0}" in
    0) DEFAULT_ARGS+=(--cuda-graph-backend-prefill disabled) ;;
    1)
        [[ "$pd_mode" == prefill ]] || die "BCG_ENABLE requires PD_MODE=prefill"
        # Partial BCG mode, but enable bounded replay BCG
        if [[ "$moe_mode" == megamoe && "${DECODER_SWA_BOUNDED_REPLAY:-1}" == 1 ]]; then
            DEFAULT_ARGS+=(--cuda-graph-backend-prefill disabled)
            export SGLANG_HCU_BOUNDED_PREFIX_BCG="${SGLANG_HCU_BOUNDED_PREFIX_BCG:-1}"
        else # Traditional BCG prefill: full breakable prefill with optional bucketed batch sizes.
            DEFAULT_ARGS+=(--cuda-graph-backend-prefill breakable)
            if [[ -n "${BCG_BUCKETS:-}" ]]; then
                read -r -a bcg_buckets <<< "${BCG_BUCKETS//,/ }"
                DEFAULT_ARGS+=(--cuda-graph-bs-prefill "${bcg_buckets[@]}")
            else
                DEFAULT_ARGS+=(--cuda-graph-max-bs-prefill "${BCG_MAX_TOKENS:-2048}")
            fi
            export SGLANG_HCU_DSV41_BCG_CP_V2=1
            if [[ "${BCG_MAX_CONTEXT:-16384}" != 0 ]]; then
                DEFAULT_ARGS+=(--cuda-graph-prefill-max-context "${BCG_MAX_CONTEXT:-16384}")
                DEFAULT_ARGS+=(--cuda-graph-max-seq-len-prefill "${BCG_MAX_CONTEXT:-16384}")
            fi
        fi
        ;;
    *) die "BCG_ENABLE must be 0 or 1" ;;
esac
[[ "$pc_enable" != 0 ]] || DEFAULT_ARGS+=(--disable-radix-cache)
if [[ "$pc_enable" == 1 && "$pd_open" == 1 && "$pd_mode" == decode ]]; then
    DEFAULT_ARGS+=(--disaggregation-decode-enable-radix-cache)
fi
if [[ -n "$expert_dist_mode" ]]; then
    DEFAULT_ARGS+=(
        --expert-distribution-recorder-mode "$expert_dist_mode"
        --expert-distribution-recorder-buffer-size "$expert_dist_buffer"
    )
fi
if [[ -n "$eplb_location" ]]; then
    DEFAULT_ARGS+=(
        --init-expert-location "$eplb_location"
        --ep-num-redundant-experts "$eplb_redundant"
    )
    [[ -z "$eplb_dispatch" ]] || DEFAULT_ARGS+=(--ep-dispatch-algorithm "$eplb_dispatch")
fi
# Waterfill: fuse the shared expert as an extra routed slot and assign it to the
# least-loaded EP rank per batch (implies --enforce-shared-experts-fusion).
[[ "$waterfill" != 1 ]] || DEFAULT_ARGS+=(--enable-waterfill)

# 动态优化点登记处里的指令（见文件顶部 OPT-BEGIN 区块）
if (( ${#OPT_ARGS[@]} > 0 )); then
    declare -a _opt_words=()
    for _opt_arg in "${OPT_ARGS[@]}"; do
        _opt_words=()
        read -r -a _opt_words <<< "$_opt_arg"
        DEFAULT_ARGS+=("${_opt_words[@]}")
    done
fi

tokenizer_worker_num=${TOKENIZER_WORKER_NUM:-}
if [[ -z "$tokenizer_worker_num" && "$pd_mode" == decode ]]; then
    tokenizer_worker_num=4
fi
if [[ "${WEIGHT_CACHE:-off}" != daemon && -n "$tokenizer_worker_num" && "$tokenizer_worker_num" != 1 ]]; then
    DEFAULT_ARGS+=(--tokenizer-worker-num "$tokenizer_worker_num")
fi

# Weight cache: the daemon takes the very argument list the service gets, so
# both are derived here from one DEFAULT_ARGS.
weight_cache=${WEIGHT_CACHE:-off}
launch_cmd=(sglang serve)
launch_label="sglang serve"
log_suffix=""
case "$weight_cache" in
    off) ;;
    daemon|client)
        if [[ -n ${OPEN_SGLANG_PYTHON:-} && -n ${OPEN_SGLANG_PYTHONPATH:-} ]]; then
            cache_python=(env HCU_ADAPTER_HOST=sglang "PYTHONPATH=$OPEN_SGLANG_PYTHONPATH" "$OPEN_SGLANG_PYTHON")
            cache_module=hcu_sglang.weight_cache
            HCU_ADAPTER_HOST=none PYTHONPATH="$OPEN_SGLANG_PYTHONPATH" "$OPEN_SGLANG_PYTHON" -S -c \
                'from importlib.util import find_spec; assert find_spec("hcu_sglang.weight_cache.launcher")' ||
                die "WEIGHT_CACHE=$weight_cache: HCU plugin weight-cache launcher not available in $OPEN_SGLANG_PYTHONPATH"
        elif HCU_ADAPTER_HOST=none python3 -c \
            'from importlib.util import find_spec; assert find_spec("hcu_sglang.weight_cache.launcher")' 2>/dev/null; then
            cache_python=(env HCU_ADAPTER_HOST=sglang "SGLANG_PLUGINS=${SGLANG_PLUGINS:-hcu}" python3)
            cache_module=hcu_sglang.weight_cache
        else
            cache_python=(python3)
            cache_module=sglang.srt.weight_cache.daemon
            HCU_ADAPTER_HOST=none python3 -c 'import importlib.util; assert importlib.util.find_spec("sglang.srt.weight_cache.extra_state")' ||
                die "WEIGHT_CACHE=$weight_cache requires the HCU plugin environment or a framework with channel-FP8 weight-cache support"
        fi
        if [[ "$weight_cache" == daemon ]]; then
            launch_cmd=("${cache_python[@]}" -m "$cache_module")
            launch_label="${launch_cmd[*]}"
            log_suffix="_wcdaemon"
            if (( is_multi_node )); then
                wc_dist_init_method=${WEIGHT_CACHE_DIST_INIT_METHOD:-}
                if [[ -z "$wc_dist_init_method" ]]; then
                    wc_host=${dist_init_addr%:*}
                    wc_base_port=${dist_init_addr##*:}
                    [[ -n "$wc_host" && "$wc_base_port" =~ ^[0-9]+$ ]] ||
                        die "WEIGHT_CACHE=daemon with NNODES=$nnodes requires a valid host:port in DIST_INIT_ADDR (got: ${dist_init_addr:-empty})"
                    wc_dist_port=${WEIGHT_CACHE_DIST_PORT:-$((wc_base_port + 100))}
                    wc_dist_init_method="tcp://${wc_host}:${wc_dist_port}"
                fi
                DEFAULT_ARGS+=(--dist-init-method "$wc_dist_init_method")
            fi
        else
            DEFAULT_ARGS+=(--weight-cache-mode client)
        fi
        ;;
    *) die "Invalid WEIGHT_CACHE=$weight_cache (expected: off|daemon|client)" ;;
esac

FINAL_ARGS=("${DEFAULT_ARGS[@]}")
print_launch_profile
echo "---- Current Running Cmd ------"
print_command

postfix="${the_host}_${pd_mode}"
# A standalone prefill/decode service is not the same job as the PD half on
# the same host, so keep their logs apart. PD_OPEN=1 keeps the historical
# names, which existing launcher scripts and collected logs already use.
[[ "$pd_mode" == none || "$pd_open" == 1 ]] || postfix="${postfix}_nodisagg"
postfix="${postfix}${log_suffix}"
printf '%s\n' " 2>&1 | tee running_dpsk-v41_${postfix}.log"
printf '%s\n' "--------------------------------"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "DRY_RUN=1: command validated; service was not started."
    exit 0
fi

"${launch_cmd[@]}" "${FINAL_ARGS[@]}" 2>&1 | tee "running_dpsk-v41_${postfix}.log"
