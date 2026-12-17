# DeepSeek-V4.1-Flash W4A8 超节点 EP32/DP32 Decode 起服与 `run_benchmark_decode.sh` 使用指南

本文档整理了 64CU 超节点（`super-node-1` / `pod2c1` 与 `super-node-2` / `pod2c2`）上运行 **DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8** Decode 服务（`TP32 / DP32 / EP32`，端口 `10016`）以及使用 [`run_benchmark_decode.sh`](./run_benchmark_decode.sh) 进行**性能压测**与 **Perfetto Trace（GPU kernel + `cpu_op` 名称/耗时）抓取**的完整指令与参数说明。

---

## 1. 环境与脚本坐标

| 项目 | 位置 / 说明 |
| --- | --- |
| 节点与容器 | `super-node-1` (`pod2c1`, IP `10.243.1.5`, `NODE_RANK=0`)、`super-node-2` (`pod2c2`, IP `10.243.1.6`, `NODE_RANK=1`)，容器均为 `rye_sglang_adapter` |
| 运行环境 | `source /opt/open-sglang/env.sh`（脚本内部已自动加载；当前为 Python 3.12 venv，`PYTHONPATH="$OPEN_SGLANG_PYTHONPATH"`） |
| 模型路径 | `/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8` |
| 64CU 调优包 | `/home/proj_sglang_open/configs/gemm_dsv41_w4a8_gfx938_64cu_20261117` |
| 起服脚本 | `/home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh` |
| Decode 扫参脚本 | `/home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh`（调用同目录 `benchmark_decode.py`） |
| 对照整机 SLA 脚本 | `/home/scripts/SGlang_Docs/perf_test/run_bench_with_random_with_bcg.sh` |
| Trace 共享根目录 | `/home/proj_sglang_open/profile/decode_bench_traces`（位于双节点共享目录，Node 0/1 都会写入） |

> **关键注意事项**
> 1. 启动新服务前请先用 `hy-smi` 确认两节点 16 张卡均空闲；多机环境变量与端口需对齐（`10.243.1.5:6244`、`PORT=10016`）。
> 2. 若需拉取 Trace 在 Perfetto 中查看 **GPU kernel** 与 **`cpu_op` 名称/耗时**，服务侧必须以 `PROFILE_MODE=1` 启动，关闭 HIP Graph batch 累积与 cmd cache 复写（`HIP_GRAPH_ACCUMULATE_DISPATCH=0`、`HIP_GRAPH_USE_CMD_CACHE=0`）；纯测性能/SLA 时务必使用默认 `PROFILE_MODE=0`。
> 3. SGLang 原生 `/start_profile` 默认即包含 `activities=["CPU", "GPU"]`、`with_stack=True`、`record_shapes=True`，因此只需 `PROFILE_MODE=1` 即可在 Perfetto 中看到 GPU kernel 与 `cpu_op` 名称/耗时，无需额外插件补丁。

---

## 2. 起服前静态校验（推荐）

在 `super-node-1` 和 `super-node-2` 的 `rye_sglang_adapter` 容器内先预览配置和检查 CLI / 模型 / EPLB / Weight-Cache IPC / Decode CUDA Graph 契约（不占 GPU）：

```bash
# 仅预览最终环境变量与 CLI 命令（支持 PROFILE_MODE=0/1, MOE_MODE=megamoe/deepep, WEIGHT_CACHE=off/daemon/client）
DRY_RUN=1 MOE_MODE=megamoe WEIGHT_CACHE=client PROFILE_MODE=0 \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh

# 静态校验：检查 CLI 参数解析、模型目录、EPLB 文件、MegaMoE Decode CUDA Graph 未被禁用、W4A8 Weight-Cache IPC 支持
DRY_RUN=check MOE_MODE=megamoe WEIGHT_CACHE=daemon \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh

DRY_RUN=check MOE_MODE=megamoe WEIGHT_CACHE=client PROFILE_MODE=1 \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
```

---

## 3. 完整起服指令（双节点）

以下默认以当前推荐的 **`MOE_MODE=megamoe`（开启 Decode CUDA Graph）+ `WEIGHT_CACHE=daemon/client`** 为例；如需使用 `deepep` 或关闭 Weight-Cache，只需改对应环境变量。

### 3.1 可选前置：启动 Weight-Cache Daemon（推荐用于反复调参/切 Trace 模式重起）

> 若不启用 Weight-Cache，可跳过本步并在第 3.2 节中设置 `WEIGHT_CACHE=off`。
> 若此前有残留 socket 导致拉起失败，可追加 `WEIGHT_CACHE_FORCE=1`。

**节点 1 (`super-node-1 / pod2c1`) & 节点 2 (`super-node-2 / pod2c2`) 分别独立终端运行：**

```bash
DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=daemon \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
```

- 默认会在 `DIST_INIT_ADDR=10.243.1.5:6244` 基础上自动派生 `--dist-init-method tcp://10.243.1.5:6344`，日志默认写入 `/home/scripts/SGlang_Docs/best_practice/log/decode_rank{0,1}_megamoe_wcdaemon_*.log`。
- 等待两节点均输出 Weight-Cache Daemon ready 后，再在各自节点新终端启动下方的 Decode 服务。

---

### 3.2 场景 A：性能 / SLA 测试起服（`PROFILE_MODE=0`，默认）

默认配置：`HIP_GRAPH_ACCUMULATE_DISPATCH=1`、`HIP_GRAPH_USE_CMD_CACHE=0`、`CUDA_GRAPH_MAX_BS_DECODE=32`、`MOE_MODE=megamoe`（已启用 Decode CUDA Graph）。

**方式 1：对接 Weight-Cache Daemon（`WEIGHT_CACHE=client`）**

`super-node-1` 与 `super-node-2` 同时执行：

```bash
DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=client PROFILE_MODE=0 \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
```

**方式 2：不使用 Weight-Cache（`WEIGHT_CACHE=off`）**

```bash
DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=off PROFILE_MODE=0 \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
```

**可选常用开关示例：**
- 开启模拟接受长度（`FAKE_P=1` 时默认 `SGLANG_SIMULATE_ACC_LEN=3.7`、`SGLANG_SIMULATE_ACC_METHOD=match-expected`）：
  ```bash
  DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=client PROFILE_MODE=0 FAKE_P=1 \
    bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
  ```
- 切换为 DeepEP 后端（`low_latency` + `--enable-single-batch-overlap` + Decode CUDA Graph）：
  ```bash
  DRY_RUN=0 MOE_MODE=deepep WEIGHT_CACHE=off PROFILE_MODE=0 \
    bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
  ```

---

### 3.3 场景 B：Trace Profiling 抓取起服（`PROFILE_MODE=1`）

`PROFILE_MODE=1` 会自动导出：
- `HIP_GRAPH_ACCUMULATE_DISPATCH=0`
- `HIP_GRAPH_USE_CMD_CACHE=0`
- `SGLANG_TORCH_PROFILER_DIR=/home/proj_sglang_open/profile/decode_bench_traces`（可通过外部传参覆盖）

且 `SGLANG_TORCH_PROFILER_DIR` 已在 `LAYOUT_ENV_IGNORED` 白名单中，**可安全与已运行的 `WEIGHT_CACHE=daemon` 直接配合重起**，不会触发 layout env 不一致告警。

`super-node-1` 与 `super-node-2` 同时执行：

```bash
DRY_RUN=0 MOE_MODE=megamoe WEIGHT_CACHE=client PROFILE_MODE=1 \
  bash /home/scripts/SGlang_Docs/best_practice/dpsk-v41-int4-best-start-d.sh
```

> 若未使用 daemon，将 `WEIGHT_CACHE=client` 改为 `WEIGHT_CACHE=off` 即可。

---

### 3.4 服务就绪检查（在 `super-node-1` 执行）

```bash
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  curl -sf http://127.0.0.1:10016/server_info | head -c 400 && echo

NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  curl -sf "http://127.0.0.1:10016/v1/loads?include=core" | head -c 400 && echo
```

---

## 4. Benchmark 执行指令（在 `super-node-1 | rye_sglang_adapter` 执行）

`run_benchmark_decode.sh` 会自动加载 `/opt/open-sglang/env.sh`、设置本地 `no_proxy`、探测 `/server_info` 获取 `dp_size`（默认回退为 32），并默认关闭绘图（`--no-plot`，适配无 `matplotlib` 的 venv）。

### 4.1 场景 A：出性能数据（Decode TPOT / Step Time 扫参）

#### 1) 先用 `DRY_RUN=1` 检查实际拼接的 Python 命令
```bash
DRY_RUN=1 bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh
```

#### 2) 默认配置运行（110K 输入，sweep local bs = 1, 2, 3, ..., 10，每组 3 轮）
```bash
bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh
```
默认等价参数：
- `BASE_URL=http://127.0.0.1:10016`
- `MODEL=/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8`
- `MIN_INPUT_K=110`, `MAX_INPUT_K=110`, `MAX_KVCACHE_K=1500`
- `MIN_BS=1`, `MAX_BS=10`, `BS_STEP=1`（因此默认会覆盖 `local bs` = `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`，即全局并发 `bs * 32`）
- `OTHER_OUT=1024`, `TARGET_OUT=512`, `NUM_REPEATS=3`, `FAKE_PREFILL=1`
- 结果保存在 `./decode_results/<timestamp>_decode_tpot_results.json`

#### 3) 常见自定义扫参示例（2的幂/大 BS 扫参、调大 KV 上限避免长文截断）
> **重要公式**：`benchmark_decode.py` 中实际测试的最大输入长度为  
> `max_local_input_len = min(max_total_kvcache_length_k * 1024 // bs, max_input_length_k * 1024) - (other_request_output_length + 20)`。  
> 例如当 `bs=16` 且沿用默认 `MAX_KVCACHE_K=1500` 时，`1500K / 16 = 93.75K < 110K`，测试长度会被截断到约 95K；若要保证大 BS 依然测到 110K，需要同步调大 `MAX_KVCACHE_K`（确保不超过服务实际可用 KV cache 容量）。

```bash
# 例 1：测 110K 下 local bs = 1, 2, 4, 8（全局 32, 64, 128, 256）
MIN_BS=1 MAX_BS=8 BS_STEP=8 NUM_REPEATS=3 \
  SAVE_PATH=/home/proj_sglang_open/perf_results/int4_decode \
  bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh

# 例 2：定点测 local bs = 8, 16（调大 MAX_KVCACHE_K=2000 保持 ~111.6K 输入）
MIN_BS=8 MAX_BS=16 BS_STEP=8 MAX_KVCACHE_K=2000 NUM_REPEATS=2 \
  SAVE_PATH=/home/proj_sglang_open/perf_results/int4_decode \
  bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh
```

#### 4) 对照：运行整机 SLA 吞吐压测脚本（`run_bench_with_random_with_bcg.sh`）
如果需要评估 `concurrency / tok/s / output_throughput / e2e tpot` 等整机 SLA 口径，可使用：
```bash
# 例：110K 输入 / 1K 输出，全局并发 256（每卡 8），256 条请求
PORT=10016 HCU_NUM=32 MODEL=/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 \
  BENCH_PROFILE=decode FAKE_PREFILL=1 BENCH_API=generate \
  INPUT_LEN=112640 OUTPUT_LEN=1024 CONCURRENCY=256 NUM_PROMPTS=256 \
  bash /home/scripts/SGlang_Docs/perf_test/run_bench_with_random_with_bcg.sh
```

---

### 4.2 场景 B：抓 Trace（Perfetto：GPU kernel + `cpu_op` 名称/耗时）

确认服务已按 **第 3.3 节（`PROFILE_MODE=1`）** 启动后执行。

#### 1) 推荐用法：定点只抓目标 `local bs` 的第 0 轮，默认抓 8 个稳态 decode step
`--profile` 流程：
1. 发满 `(bs * dp_size)` 并发 wave（默认 `target_request_wait_time=0.1s`）
2. 轮询 `GET /v1/loads?include=core`，连续两次确认全部 `dp_size` 个 rank 达到 `running >= bs * dp_size` 且 `waiting == 0` 后，再等 `--profile-delay`（默认 `0.65s`）进入纯稳态 Decode
3. 自动发送 `POST /start_profile`，默认参数：`activities=["CPU", "GPU"]`、`with_stack=True`、`record_shapes=True`、`num_steps=8`、`merge_profiles=False`

```bash
# 仅跑 local bs=8，只跑 1 轮并抓 8 步 trace（最快速，强烈推荐）
bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh \
  --min-batch-size 8 --max-batch-size 8 --num-repeats 1 \
  --profile --profile-bs 8 --profile-steps 8 --profile-tag int4_megamoe_bs8
```

等效环境变量写法（同时抓多个 BS 中的几个指定点）：

```bash
# sweep bs = 4, 8, 12，但只抓 bs=8 和 bs=12 的第 0 轮 repeat
PROFILE=1 PROFILE_BS=8,12 PROFILE_STEPS=8 PROFILE_TAG=int4_megamoe \
  MIN_BS=4 MAX_BS=12 BS_STEP=4 NUM_REPEATS=1 \
  bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh
```

#### 2) 可选：不按固定步数，而是抓整个目标 Decode 阶段直到 wave 结束
```bash
# --profile-steps 0 时，benchmark_decode.py 会在该 wave 结束后自动 POST /stop_profile
bash /home/scripts/SGlang_Docs/perf_test/run_benchmark_decode.sh \
  --min-batch-size 8 --max-batch-size 8 --num-repeats 1 \
  --profile --profile-bs 8 --profile-steps 0 --profile-tag int4_megamoe_fullwave
```

#### 3) Trace 输出目录与 Perfetto 查看方式
- 每个命中的 wave 都会把产物写入独立子目录：
  ```text
  /home/proj_sglang_open/profile/decode_bench_traces/<profile_tag>_dp<dp>_bs<bs>_in<prompt_len>_r<repeat_idx>/
  ```
- 因为 `DP32` 跨 `super-node-1` 和 `super-node-2`，**两节点上的各个 TP/DP worker 都会把各自 rank 的 `.trace.json.gz` 写到上述共享目录**（不要把 `--profile-output-dir` 设为非共享的本地 `/tmp`，否则 node-2 的 rank 文件不会出现在 node-1）。
- 使用 [Perfetto UI](https://ui.perfetto.dev/) 打开任意目标 rank（如 rank 0 / TP rank trace）的 `.trace.json.gz`：
  - **GPU 维度**：可查看每个 GPU stream 上的具体 kernel 名称、起止时间与耗时；
  - **CPU 维度**：可查看对应的 PyTorch `cpu_op`（及 `cuda_runtime` / launch）名称与耗时分布。

---

## 5. 日志指标口径说明（`step time` vs `per_token_tpot`）

每次 wave 中最后一个 target 请求结束时，`benchmark_decode.py` 会打印类似如下日志：

```text
ttft: 123.45 ms, step time: 45.67 ms, per_token_tpot: 12.34 ms, output_len: 512, len_response_interval = 511, response_interval = [...]
```

各字段含义如下：

| 指标 | 计算方式 | 适用场景 |
| --- | --- | --- |
| `ttft` | `first_token_time - t_start` | 首字延迟（使用 `--fake-prefill` 时主要反映传输/调度开销） |
| `step time` | `median(response_interval)`（相邻 SSE chunk 时间间隔中位数） | 对应投机解码下的单步 step 耗时；结果文件 `*_decode_tpot_results.json` 中记录的 `tpot_var_len_list` 是各轮 `step time`（单位秒）的平均值 |
| `per_token_tpot` | `(last_token_time - first_token_time) / (completion_tokens - 1)` | 按输出 token 数均摊的 TPOT，便于和 SLA 的 `TPOT < 20ms` 口径直接对齐（存在投机采样时，近似满足 `step time ≈ per_token_tpot × acc_len`） |

---

## 6. 参数速查表

### 6.1 `dpsk-v41-int4-best-start-d.sh` 常用参数

| 变量 / CLI | 默认值 | 说明 |
| --- | --- | --- |
| `DRY_RUN` | `1` | `1`: 预览配置与命令；`check`: 离线契约校验；`0`: 启动服务；`shapes`: 导出 MegaMoE Shape |
| `MOE_MODE` | `deepep` | `deepep` \| `megamoe`（同时设置 Target 与 DSpark，两者均默认开启 Decode CUDA Graph） |
| `WEIGHT_CACHE` | `off` | `off` \| `daemon` \| `client`（兼容别名 `WEIGHT_CACHE_MODE`） |
| `WEIGHT_CACHE_FORCE` | `0` | `1`: `daemon` 启动前清理残留 socket/`.ready` |
| `PROFILE_MODE` | `0` | `0`: 正常性能/SLA（`HIP_GRAPH_ACCUMULATE_DISPATCH=1`）；`1`: Trace 抓取（`HIP_GRAPH_ACCUMULATE_DISPATCH=0`, `HIP_GRAPH_USE_CMD_CACHE=0`） |
| `SGLANG_TORCH_PROFILER_DIR` | `/home/proj_sglang_open/profile/decode_bench_traces` | `PROFILE_MODE=1` 时默认导出给服务进程的 trace 根目录 |
| `FAKE_P` / `SIMULATE_ACC_LEN` | `0` / 空 | `FAKE_P=1` 时默认导出 `SGLANG_SIMULATE_ACC_LEN=3.7`、`match-expected` |
| `CUDA_GRAPH_MAX_BS_DECODE` | `32` | 每 rank Decode CUDA Graph 最大捕获 BS |
| `MEM_FRACTION_STATIC` | `0.85` | KV cache 与静态显存占比 |
| `GEMM_TUNING_ROOT` | `/home/proj_sglang_open/configs/gemm_dsv41_w4a8_gfx938_64cu_20261117` | 64CU W4A8 调优包目录（传 `none` 可禁用） |
| `[PORT [MODEL_PATH]]` | `10016` `/module/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8` | 位置参数可覆盖端口与模型路径，也可传 `--model-path <PATH>` |

### 6.2 `run_benchmark_decode.sh` 常用参数（CLI 透传优先级高于环境变量）

| 环境变量 | 对应 Python CLI | 默认值 | 说明 |
| --- | --- | --- | --- |
| `BASE_URL` | `--base-url` | `http://127.0.0.1:10016` | Decode 服务地址 |
| `DP_SIZE` | `--dp-size` | 自动探测 `/server_info`（回退 32） | Attention DP 并发分组数，全局并发 = `bs * dp_size` |
| `MIN_BS` / `MAX_BS` / `BS_STEP` | `--min-batch-size` / `--max-batch-size` / `--max-batch-size-step` | `1` / `10` / `1` | 每 DP rank local bs 扫描范围与步长（`cur_bs < step` 时翻倍，之后等差递增） |
| `MIN_INPUT_K` / `MAX_INPUT_K` / `STEP_INPUT_K` | `--min-input-length-k` / `--max-input-length-k` / `--max-input-length-step-k` | `110` / `110` / `32` | 输入长度（K tokens）扫描范围 |
| `MAX_KVCACHE_K` | `--max-total-kvcache-length-k` | `1500` | 单 rank KV token 预算上限（K） |
| `OTHER_OUT` / `TARGET_OUT` | `--other-request-output-length` / `--target-request-output-length` | `1024` / `512` | 背景与观测请求输出长度（要求 `OTHER_OUT > TARGET_OUT`） |
| `NUM_REPEATS` | `--num-repeats` | `3` | 每个 `(bs, prompt_len)` 组合重复轮数 |
| `FAKE_PREFILL` | `--fake-prefill` / `--no-fake-prefill` | `1` | 注入 `bootstrap_host` 与随机 `bootstrap_room` 模拟 PD 场景 Decode |
| `PLOT` | `--plot` / `--no-plot` | `0` | 是否用 matplotlib 绘图（venv 无 matplotlib 默认关闭） |
| `SAVE_PATH` | `--save_path` | `./decode_results` | 结果 JSON 保存目录 |
| `PROFILE` | `--profile` | `0` | `1` 开启 `/start_profile` Trace 抓取 |
| `PROFILE_OUTPUT_DIR` | `--profile-output-dir` | `/home/proj_sglang_open/profile/decode_bench_traces` | 多机共享 Trace 根目录 |
| `PROFILE_STEPS` | `--profile-steps` | `8` | `/start_profile` 抓取步数（`<=0` 时在 wave 结束自动调 `/stop_profile`） |
| `PROFILE_BS` / `PROFILE_INPUT_LEN` | `--profile-bs` / `--profile-input-len` | 空（全部） | 逗号分隔筛选仅需抓取的 `bs` 或 `prompt_len` |
| `PROFILE_REPEAT` | `--profile-repeat` | `0` | 仅抓第几轮 repeat（`-1` 为全抓） |
| `PROFILE_DELAY` | `--profile-delay` | `0.65` | `/v1/loads` 确认稳态后的额外等待秒数 |
| `PROFILE_TAG` | `--profile-tag` | 时间戳 | Trace 子目录前缀 |

---

## 7. 与 `run_bench_with_random_with_bcg.sh` 的核心区别

| 维度 | `run_benchmark_decode.sh` (`benchmark_decode.py`) | `run_bench_with_random_with_bcg.sh` |
| --- | --- | --- |
| **定位** | 细粒度 **local BS / Context Length 扫参**，定位固定并发、固定长度下的单步/单 token Decode 时延 | **整机 SLA 吞吐与 TPOT 压测**，以及满足 BCG 准入规则的一键 trace 捕获 |
| **并发模型** | `local bs * dp_size` 同步并发；`other` 请求输出更长以保证 `target` 请求全程处于满 BS 稳态 Decode | `--num-prompts` 总请求 + `--max-concurrency` 连续补齐；`random` 数据集随机长度 |
| **KVCache / 输入构造** | `create_prompts` 使用共享 `global_prefix_ids` + `reserve_output_length`，避免长文 + 大 BS 超出 `max_kvcache_k` | 由 `sglang.bench_serving` 随机生成，`INPUT_LEN` 与 `CONCURRENCY` 需手工匹配容量 |
| **请求参数** | 传 `token_ids`（可选 `--str-input`）至 `/v1/completions`（OpenAI SSE 流式）；每请求生成唯一 63-bit `bootstrap_room` | 支持 `BENCH_API=generate`（`/generate`）或 `completions` |
| **主要产出指标** | `ttft`、`step time`（chunk 间隔中位数，写入 JSON）、`per_token_tpot` | `Request/Output/Total throughput (tok/s)`、E2E TPOT (`tpot_s`)、TTFT、ITL |
| **Profiling 触发机制** | 轮询 `/v1/loads?include=core` 确认全量 DP rank 进入稳态 Decode 后，向 `/start_profile` 发请求（可按 `bs` / `len` / `repeat` 精确筛选） | `BCG_TRACE=1` 时调用 `bcg_hcu_profile.py`，强制约束 `BENCH_PROFILE=decode`、`FAKE_PREFILL=1`、`BENCH_API=generate`、`BS % EP == 0`、`OUTPUT_LEN=1024`、`acc_len=4`、`GPU_COV>=60%` 等准入条件 |
