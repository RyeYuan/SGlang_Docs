import argparse
import asyncio
import json
import os
import random
import time
import uuid
from datetime import datetime

import aiohttp
import numpy as np

TIMESTAMP_FORMAT = "%Y-%m-%d-%H-%M-%S"
time_stamp = datetime.now().strftime(TIMESTAMP_FORMAT)

tokenizer = None
global_prefix_ids: list[int] | None = None


def create_prompts(
    input_len: int,
    num_req: int = 1,
    prefix_len: int = 0,
    prefix_ids: list[int] | None = None,
) -> list[list[int]]:
    if prefix_len > 0:
        assert input_len >= prefix_len
        if prefix_ids is None:
            prefix_ids = [random.randint(42, 10000) for _ in range(prefix_len)]
        else:
            assert len(prefix_ids) == prefix_len
    else:
        prefix_ids = []

    return [
        prefix_ids + [random.randint(42, 10000) for _ in range(input_len - prefix_len)]
        for _ in range(num_req)
    ]


def detokenize_to_str(token_id_list: list[int]) -> str:
    from transformers import AutoTokenizer

    global tokenizer
    if tokenizer is None:
        assert args.tokenizer_path != ""
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    return tokenizer.decode(token_id_list)


def completion_data(
    model: str,
    base_url: str,
    prompt: str | list[int],
    ouptut_len: int = 10,
):
    if args.str_input:
        prompt = detokenize_to_str(prompt)
    data_template = {
        "model": model,
        "stream": True,
        "max_tokens": ouptut_len,
        "temperature": 0.6,
        "prompt": prompt,
        "top_p": 0.95,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    if args.fake_prefill:
        data_template["bootstrap_host"] = "2.2.2.2"
        data_template["bootstrap_room"] = (uuid.uuid4().int & ((1 << 63) - 1)) or 1
    url = f"{base_url.rstrip('/')}/v1/completions"
    return data_template, url


def _parse_int_filter(spec: str) -> set[int] | None:
    items = [part.strip() for part in spec.split(",") if part.strip()]
    if not items:
        return None
    return {int(item) for item in items}


def _should_profile_wave(bs: int, prompt_len: int, repeat_idx: int) -> bool:
    if not args.profile:
        return False
    bs_filter = _parse_int_filter(args.profile_bs)
    if bs_filter is not None and bs not in bs_filter:
        return False
    len_filter = _parse_int_filter(args.profile_input_len)
    if len_filter is not None and prompt_len not in len_filter:
        return False
    if args.profile_repeat >= 0 and repeat_idx != args.profile_repeat:
        return False
    return True


def _default_profile_output_dir(save_path: str) -> str:
    if os.path.isdir("/home/proj_sglang_open"):
        return "/home/proj_sglang_open/profile/decode_bench_traces"
    return os.path.join(save_path, "traces")


async def _wait_for_steady_decode(
    session: aiohttp.ClientSession,
    base_url: str,
    dp_size: int,
    bs: int,
    target_wait_s: float,
    timeout_s: float,
    target_total: int | None = None,
    label: str = "profile",
) -> dict | None:
    if target_total is None:
        target_total = bs * dp_size
    if target_total <= 0:
        return {"mode": "skipped", "running": 0, "waiting": 0}
    if target_wait_s > 0:
        await asyncio.sleep(target_wait_s)
    loads_url = f"{base_url.rstrip('/')}/v1/loads?include=core"
    consecutive = 0
    deadline = time.monotonic() + timeout_s
    loads_supported = True

    while time.monotonic() < deadline:
        try:
            async with session.get(loads_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    loads_supported = False
                    break
                payload = await resp.json()
        except Exception:
            loads_supported = False
            break

        rows = payload if isinstance(payload, list) else payload.get("loads", [])
        if rows:
            running = sum(int(r.get("num_running_reqs", 0)) for r in rows)
            waiting = sum(int(r.get("num_waiting_reqs", 0)) for r in rows)
            balanced = len(rows) >= dp_size and running >= target_total and waiting == 0
        else:
            running = 0
            waiting = 0
            balanced = False

        consecutive = consecutive + 1 if balanced else 0
        if consecutive >= 2:
            return {"mode": "v1_loads", "ranks": len(rows), "running": running, "waiting": waiting}
        await asyncio.sleep(0.2)

    if not loads_supported:
        fallback_wait = max(args.profile_delay, 2.0)
        print(
            f"[{label}] /v1/loads unavailable, waiting {fallback_wait:.2f}s before proceeding",
            flush=True,
        )
        await asyncio.sleep(fallback_wait)
        return {"mode": "timer_fallback"}

    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for steady decode state (target running={target_total})"
    )


async def _trigger_start_profile(
    base_url: str,
    trace_dir: str,
    dp_size: int,
    bs: int,
    prompt_len: int,
    repeat_idx: int,
) -> bool:
    connector = aiohttp.TCPConnector(limit=8)
    timeout = aiohttp.ClientTimeout(total=max(args.profile_wait_timeout + 60.0, 360.0))
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        trust_env=False,
    ) as session:
        steady = await _wait_for_steady_decode(
            session,
            base_url,
            dp_size=dp_size,
            bs=bs,
            target_wait_s=args.target_request_wait_time,
            timeout_s=args.profile_wait_timeout,
        )
        if steady and steady.get("mode") == "v1_loads" and args.profile_delay > 0:
            await asyncio.sleep(args.profile_delay)

        os.makedirs(trace_dir, exist_ok=True)
        activities = [a.strip() for a in args.profile_activities.split(",") if a.strip()]
        payload = {
            "output_dir": trace_dir,
            "activities": activities or ["CPU", "GPU"],
            "with_stack": bool(args.profile_with_stack),
            "record_shapes": bool(args.profile_record_shapes),
            "merge_profiles": bool(args.profile_merge),
            "profile_prefix": f"dp{dp_size}_bs{bs}_in{prompt_len}_r{repeat_idx}",
        }
        if args.profile_steps > 0:
            payload["num_steps"] = args.profile_steps

        start_url = f"{base_url.rstrip('/')}/start_profile"
        print(
            f"[profile] POST {start_url} steady={steady} payload={json.dumps(payload)}",
            flush=True,
        )
        async with session.post(start_url, json=payload) as resp:
            body = (await resp.text()).strip()
            if resp.status != 200:
                raise RuntimeError(f"/start_profile failed: HTTP {resp.status} {body}")
            print(f"[profile] started -> {trace_dir} | resp={body[:220]}", flush=True)
            return True


async def _trigger_stop_profile(base_url: str) -> None:
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        stop_url = f"{base_url.rstrip('/')}/stop_profile"
        async with session.post(stop_url, json={}) as resp:
            body = (await resp.text()).strip()
            print(f"[profile] POST {stop_url} status={resp.status} resp={body[:220]}", flush=True)


async def single_task(
    prompt_ids: list[int],
    output_len: int = 10,
    sleep_time: float = 0,
    if_print: bool = False,
    wait_steady_bs: int = 0,
    wait_steady_target_total: int = 0,
    wait_steady_dp_size: int = 0,
):
    if wait_steady_bs > 0 and wait_steady_target_total > 0 and args.wait_steady:
        t_wait_start = time.monotonic()
        connector_w = aiohttp.TCPConnector(limit=4)
        timeout_w = aiohttp.ClientTimeout(total=max(args.steady_wait_timeout + 30.0, 120.0))
        async with aiohttp.ClientSession(
            connector=connector_w,
            timeout=timeout_w,
            trust_env=False,
        ) as session_w:
            steady_info = await _wait_for_steady_decode(
                session_w,
                args.base_url,
                dp_size=wait_steady_dp_size or args.dp_size,
                bs=wait_steady_bs,
                target_wait_s=sleep_time,
                timeout_s=args.steady_wait_timeout,
                target_total=wait_steady_target_total,
                label="steady",
            )
        elapsed_w = time.monotonic() - t_wait_start
        running_w = (steady_info or {}).get("running", "?")
        print(
            f"[steady] bs={wait_steady_bs} reached running={running_w}/{wait_steady_target_total} in {elapsed_w:.2f}s ({(steady_info or {}).get('mode', '?')})",
            flush=True,
        )
    elif sleep_time > 0:
        await asyncio.sleep(sleep_time)

    data_template, url = completion_data(
        args.model,
        args.base_url,
        prompt=prompt_ids,
        ouptut_len=output_len,
    )

    t_start = time.time()
    timeout = aiohttp.ClientTimeout(total=6000)
    connector = aiohttp.TCPConnector(limit=0)
    first_token = True
    first_token_time = t_start
    last_token_time = t_start
    response_interval: list[float] = []
    usage_data = {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": 0,
        "total_tokens": len(prompt_ids),
    }

    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        trust_env=False,
    ) as session:
        async with session.post(url, json=data_template) as response:
            if response.status != 200:
                err_body = (await response.text()).strip()
                raise RuntimeError(f"POST {url} failed: HTTP {response.status} {err_body[:500]}")
            async for chunk in response.content:
                chunk_str_raw = chunk.decode("utf-8")
                if not chunk_str_raw.startswith("data: "):
                    continue
                chunk_str = chunk_str_raw.strip()[6:].strip()
                if chunk_str != "[DONE]":
                    chunk_dict = json.loads(chunk_str)
                    if first_token:
                        first_token_time = time.time()
                        first_token = False
                        last_token_time = first_token_time
                    else:
                        current_time = time.time()
                        response_interval_time = round((current_time - last_token_time) * 1000, 2)
                        response_interval.append(response_interval_time)
                        last_token_time = current_time
                    if chunk_dict.get("usage") is not None:
                        usage_data = {
                            "prompt_tokens": chunk_dict["usage"]["prompt_tokens"],
                            "completion_tokens": chunk_dict["usage"]["completion_tokens"],
                            "total_tokens": chunk_dict["usage"]["total_tokens"],
                        }
                else:
                    last_token_time = time.time()

    ttft = first_token_time - t_start
    tpot = float(np.median(np.array(response_interval)).item()) / 1000.0 if response_interval else 0.0
    tail_arr = response_interval[len(response_interval) // 2 :] if response_interval else []
    tail50_ms = float(np.median(np.array(tail_arr)).item()) if tail_arr else 0.0
    comp_tokens = usage_data["completion_tokens"] or (len(response_interval) + (0 if first_token else 1))
    per_token_tpot = (
        max(0.0, last_token_time - first_token_time) / (comp_tokens - 1)
        if comp_tokens > 1
        else 0.0
    )

    if if_print:
        print(
            f"ttft: {ttft * 1000:.2f} ms, step time: {tpot * 1000:.2f} ms, "
            f"tail50_step_time: {tail50_ms:.2f} ms, "
            f"per_token_tpot: {per_token_tpot * 1000:.2f} ms, "
            f"output_len: {comp_tokens}, "
            f"len_response_interval = {len(response_interval)}, "
            f"response_interval = {response_interval}",
            flush=True,
        )
    return ttft, tpot


async def decode_benchmark():
    os.makedirs(args.save_path, exist_ok=True)

    bs_list = []
    max_bs_step = args.max_batch_size_step
    cur_bs = args.min_batch_size
    while cur_bs <= args.max_batch_size:
        bs_list.append(cur_bs)
        if cur_bs < max_bs_step:
            cur_bs *= 2
        else:
            cur_bs += max_bs_step

    max_kv_cache_len = args.max_total_kvcache_length_k * 1024
    min_input_len = int(args.min_input_length_k * 1024)
    max_input_len = args.max_input_length_k * 1024
    max_step_len = args.max_input_length_step_k * 1024

    num_repeats = args.num_repeats
    dp_size = args.dp_size

    assert args.other_request_output_length > args.target_request_output_length
    reserve_output_length = args.other_request_output_length + 20

    global global_prefix_ids
    random.seed(60)
    global_prefix_ids = create_prompts(max_input_len)[0]
    prompt_len = max_input_len - reserve_output_length
    print("warmup prefix start ...", flush=True)
    tasks = [
        asyncio.create_task(single_task(global_prefix_ids[:prompt_len], 1))
        for _ in range(dp_size * 2)
    ]
    await asyncio.gather(*tasks)
    print("warmup prefix finished", flush=True)

    save_path = os.path.join(args.save_path, f"{time_stamp}_decode_tpot_results.json")
    profile_root = args.profile_output_dir or _default_profile_output_dir(args.save_path)
    profile_tag = args.profile_tag or time_stamp

    tpot_var_bs_list = []
    for bs in bs_list:
        print(f"\n--- Local BS={bs} (global={bs * dp_size}) ---", flush=True)
        max_local_input_len = min(max_kv_cache_len // bs, max_input_len) - reserve_output_length
        assert max_local_input_len > 0
        prompt_len_list = []
        prompt_len = min_input_len
        while prompt_len < max_local_input_len:
            prompt_len_list.append(prompt_len)
            if prompt_len <= max_step_len:
                prompt_len *= 2
            else:
                prompt_len += max_step_len
        prompt_len_list.append(max_local_input_len)

        tpot_var_len_list = []
        for prompt_len in prompt_len_list:
            tmpt_tpot_list = []
            print(f"\nPrompt length: {prompt_len}", flush=True)
            for repeat_idx in range(num_repeats):
                prompt_ids_list = create_prompts(
                    prompt_len,
                    num_req=bs * dp_size,
                    prefix_len=prompt_len,
                    prefix_ids=global_prefix_ids[:prompt_len],
                )

                tasks = []
                total_reqs = bs * dp_size
                for req_idx, prompt_ids in enumerate(prompt_ids_list):
                    if req_idx == total_reqs - 1:
                        tasks.append(
                            asyncio.create_task(
                                single_task(
                                    prompt_ids,
                                    args.target_request_output_length,
                                    args.target_request_wait_time,
                                    if_print=True,
                                    wait_steady_bs=bs if total_reqs > 1 else 0,
                                    wait_steady_target_total=(total_reqs - 1) if total_reqs > 1 else 0,
                                    wait_steady_dp_size=dp_size,
                                )
                            )
                        )
                    else:
                        tasks.append(
                            asyncio.create_task(
                                single_task(prompt_ids, args.other_request_output_length)
                            )
                        )

                profile_task = None
                if _should_profile_wave(bs, prompt_len, repeat_idx):
                    trace_dir = os.path.abspath(
                        os.path.join(
                            profile_root,
                            f"{profile_tag}_dp{dp_size}_bs{bs}_in{prompt_len}_r{repeat_idx}",
                        )
                    )
                    profile_task = asyncio.create_task(
                        _trigger_start_profile(
                            args.base_url,
                            trace_dir,
                            dp_size=dp_size,
                            bs=bs,
                            prompt_len=prompt_len,
                            repeat_idx=repeat_idx,
                        )
                    )

                try:
                    results = await asyncio.gather(*tasks)
                finally:
                    if profile_task is not None:
                        started = False
                        if not profile_task.done():
                            profile_task.cancel()
                            try:
                                await profile_task
                            except asyncio.CancelledError:
                                print(
                                    "[profile] wave ended before /start_profile triggered; cancelled",
                                    flush=True,
                                )
                        else:
                            started = bool(profile_task.result())
                        if started and args.profile_steps <= 0:
                            await _trigger_stop_profile(args.base_url)

                tpot = results[-1][1]
                tmpt_tpot_list.append(tpot)
            avg_tpot = sum(tmpt_tpot_list) / len(tmpt_tpot_list)
            tpot_var_len_list.append(avg_tpot)

        tpot_var_bs_list.append(
            {
                "bs": bs,
                "prompt_len_list": prompt_len_list,
                "tpot_var_len_list": tpot_var_len_list,
            }
        )

        result_dict = {
            "bs_list": bs_list[: len(tpot_var_bs_list)],
            "tpot_var_bs_list": tpot_var_bs_list,
        }

        with open(save_path, "w") as f:
            json.dump(result_dict, f, indent=4)
        print(f"save result dict to {save_path}", flush=True)

        if args.plot:
            plot_results(result_dict)


def plot_results(result_dict: dict, save_path: str | None = None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(
            f"[warn] matplotlib unavailable ({exc}); skipping plot. Run with --no-plot to silence.",
            flush=True,
        )
        return

    os.makedirs(args.save_path, exist_ok=True)
    bs_list = result_dict["bs_list"]
    tpot_var_bs_list = result_dict["tpot_var_bs_list"]

    plt.figure(figsize=(10, 5))
    for i, bs in enumerate(bs_list):
        prompt_len_list = tpot_var_bs_list[i]["prompt_len_list"]
        tpot_var_len_list = np.array(tpot_var_bs_list[i]["tpot_var_len_list"]) * 1000
        plt.plot(prompt_len_list, tpot_var_len_list, marker="o", label=f"bs={bs}")

    if args.x_log_scale:
        plt.xscale("log")
    plt.ylim(bottom=0)
    plt.xlabel("Context Length")
    plt.ylabel("Step Time (ms)")
    plt.title("Decode TPOT Benchmark")
    plt.legend(bbox_to_anchor=(0.5, 1.05), loc="lower center", ncol=7)

    plt.tight_layout(pad=0.1)
    plt.grid(True)
    if save_path is None:
        save_path = os.path.join(args.save_path, f"{time_stamp}_decode_tpot.png")
    print(f"save result figure to {save_path}", flush=True)
    plt.savefig(save_path)


def replot():
    assert args.result_path != ""
    with open(args.result_path, "r") as f:
        result_dict = json.load(f)

    suffix = "_decode_tpot_results.json"
    if args.result_path.endswith(suffix):
        prefix = args.result_path.removesuffix(suffix)
    else:
        prefix = os.path.join(args.save_path, time_stamp)
    new_save_path = f"{prefix}_decode_tpot.png"
    plot_results(result_dict=result_dict, save_path=new_save_path)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Decode Step Time Benchmark")

    argparser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080")
    argparser.add_argument("--model", type=str, default="DeepSeek-V3")
    argparser.add_argument(
        "--min-input-length-k",
        type=float,
        default=1,
        help="min input length test, --min-input-length-k 1 means 1024.",
    )
    argparser.add_argument(
        "--max-input-length-k",
        type=int,
        default=0,
        help="max input length test, --max-input-length-k 128 means 128k.",
    )
    argparser.add_argument("--max-input-length-step-k", type=int, default=32)
    argparser.add_argument("--max-total-kvcache-length-k", type=int, default=32)
    argparser.add_argument("--min-batch-size", type=int, default=1)
    argparser.add_argument("--max-batch-size", type=int, default=32)
    argparser.add_argument("--max-batch-size-step", type=int, default=16)
    argparser.add_argument("--other-request-output-length", type=int, default=128)
    argparser.add_argument("--target-request-output-length", type=int, default=32)
    argparser.add_argument("--target-request-wait-time", type=float, default=0.1)
    argparser.add_argument(
        "--wait-steady",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wait for background requests to reach steady running state via /v1/loads before sending the target request.",
    )
    argparser.add_argument(
        "--steady-wait-timeout",
        type=float,
        default=300.0,
        help="Max seconds to wait for background requests to reach steady state before sending the target request.",
    )
    argparser.add_argument("--num-repeats", type=int, default=3)
    argparser.add_argument("--dp-size", type=int, default=1)
    argparser.add_argument(
        "--str-input",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Default we use token_ids_list as prompt. "
        "If inference engine does not support token_ids_list as input, "
        "we can set --str-input and we will detokenizer token_ids_list to str.",
    )
    argparser.add_argument(
        "--fake-prefill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Inject fake prefill bootstrap fields, same as "
        "sglang.bench_serving --fake-prefill. The input length ramp logic is unchanged.",
    )
    argparser.add_argument("--tokenizer-path", type=str, default="")
    argparser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    argparser.add_argument("--x-log-scale", action=argparse.BooleanOptionalAction, default=False)
    argparser.add_argument("--save_path", type=str, default="./")
    argparser.add_argument("--replot", action=argparse.BooleanOptionalAction, default=False)
    argparser.add_argument("--result-path", type=str, default="")

    argparser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Trigger /start_profile during steady-state decode waves.",
    )
    argparser.add_argument(
        "--profile-output-dir",
        type=str,
        default="",
        help="Shared trace output root directory (default: /home/proj_sglang_open/profile/decode_bench_traces if present, else <save_path>/traces).",
    )
    argparser.add_argument(
        "--profile-steps",
        type=int,
        default=8,
        help="Number of profiler steps passed to /start_profile (<=0 calls /stop_profile when wave ends).",
    )
    argparser.add_argument("--profile-activities", type=str, default="CPU,GPU")
    argparser.add_argument(
        "--profile-with-stack",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    argparser.add_argument(
        "--profile-record-shapes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    argparser.add_argument(
        "--profile-merge",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    argparser.add_argument(
        "--profile-bs",
        type=str,
        default="",
        help="Comma-separated local batch sizes to profile (empty = all swept bs).",
    )
    argparser.add_argument(
        "--profile-input-len",
        type=str,
        default="",
        help="Comma-separated prompt_len values to profile (empty = all).",
    )
    argparser.add_argument(
        "--profile-repeat",
        type=int,
        default=0,
        help="Repeat index to profile (0 = first repeat, -1 = all repeats).",
    )
    argparser.add_argument(
        "--profile-delay",
        type=float,
        default=0.65,
        help="Seconds to wait after steady-state batch is observed before /start_profile.",
    )
    argparser.add_argument("--profile-wait-timeout", type=float, default=300.0)
    argparser.add_argument("--profile-tag", type=str, default="")

    args = argparser.parse_args()

    if args.replot:
        replot()
    else:
        asyncio.run(decode_benchmark())
