"""BCG HCU Decode profile. Stdlib-only so the client does not initialize HIP.

The CLI entry point is run_bench_with_random_with_bcg.sh with BCG_TRACE=1.
Audit existing traces with python3 -S bcg_hcu_profile.py --audit DIR EP BS [STEPS].
"""
import csv
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from urllib.request import Request, build_opener, ProxyHandler

DEFAULT_DIR = "/home/proj_sglang_open/profile/ep32-sla-20261214/traces"
DEFAULT_BS = {8: 80, 16: 256, 32: 320}
NAME = re.compile(r"TP-(\d+)-DP-(\d+)-EP-(\d+)")
HTTP = build_opener(ProxyHandler({}))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def log(*args):
    print(now(), *args, flush=True)


def request(url, route, body=None, timeout=10):
    if body is None:
        with HTTP.open(url + route, timeout=timeout) as r:
            return json.load(r)
    req = Request(url + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as r:
        need(r.status == 200, f"HTTP {r.status} from {route}")
        return r.read(512).decode("utf-8", "replace")


def loads(url, ep):
    payload = request(url, "/v1/loads?include=core")
    rows = payload if isinstance(payload, list) else payload["loads"]
    by_rank = {r["dp_rank"]: r for r in rows}
    need(len(rows) == ep and set(by_rank) == set(range(ep)), "Incomplete /v1/loads DP roster")
    return [by_rank[i] for i in range(ep)]


def covered(spans, start, end):
    # Union, not the sum of durations of overlapping streams.
    right = start
    busy = 0.0
    for a, b in spans:
        if a >= end:
            break
        if b > right:
            busy += min(b, end) - max(a, right)
            right = min(b, end)
            if right == end:
                break
    return 100.0 * busy / (end - start)


def get_rank(file):
    m = NAME.search(file.name)
    need(m and len(set(m.groups())) == 1, f"Expected matching TP/DP/EP ids in {file}")
    return int(m[1])


def inspect(file, bs, steps):
    rank = get_rank(file)
    with gzip.open(file, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    spans = []
    phases = {"VERIFY": [], "DRAFT": []}
    ops = calls = sources = py = 0
    names = set()
    sample = None
    for e in events:
        cat = e.get("cat")
        op = e.get("name", "")
        dur = e.get("dur", 0)
        if cat == "kernel" and dur > 0 and op:
            spans.append((e["ts"], e["ts"] + dur))
            names.add(op)
        elif cat == "gpu_user_annotation" and dur > 1000:
            for kind in phases:
                if op.startswith("step[" + kind):
                    phases[kind].append(e)
        elif cat == "cpu_op":
            ops += 1
            stack = (e.get("args") or {}).get("Call stack", "")
            if isinstance(stack, str) and stack.strip():
                calls += 1
                if ".py" in stack and "sglang" in stack:
                    sources += 1
                    if sample is None or ("Graph" in op and "Graph" not in sample["op"]):
                        sample = dict(op=op, stack=stack, ts=e.get("ts"))
        elif cat == "python_function":
            py += 1
    spans.sort()
    row = dict(rank=rank, file=file.name, size=file.stat().st_size,
               sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
               kernels=len(spans), kernel_names=len(names), cpu_ops=ops,
               cpu_stacks=calls, sglang_stacks=sources, python_frames=py)
    for kind, seq in phases.items():
        labels = sorted({e["name"] for e in seq})
        need(labels == [f"step[{kind} bs={bs}]"] and len(seq) == steps,
             f"Rank {rank} {kind} got {labels} x{len(seq)}, expected bs={bs} x{steps}")
        cover = [covered(spans, e["ts"], e["ts"] + e["dur"]) for e in seq]
        row[kind.lower()] = [labels, len(seq), round(statistics.median(e["dur"] for e in seq) / 1000, 6)]
        row[kind.lower() + "_coverage_pct"] = round(statistics.median(cover), 4)
    need(len(spans) >= steps * 100 and len(names) >= 10 and row["verify_coverage_pct"] >= 60,
         f"Rank {rank} missing GPU compute ({row['kernels']} kernels, "
         f"{row['verify_coverage_pct']}% VERIFY). Restart every server with "
         "HIP_GRAPH_ACCUMULATE_DISPATCH=0 HIP_GRAPH_USE_CMD_CACHE=0 before graph capture.")
    need(py and sources and calls, f"Rank {rank} missing native CPU Call stack "
         f"({calls}/{ops}, SGLang={sources}, python={py}). Enable BCG_VERBOSE_STACK=1 "
         "and the diagnostic hook on every worker before server startup.")
    return row, sample


def audit(path, ep, batch, steps, prefix=None):
    files = sorted(path.glob("*.gz"), key=get_rank)
    need([get_rank(f) for f in files] == list(range(ep)), f"Expected one trace per rank in {path}")
    rows, samples = [], []
    for file in files:
        row, sample = inspect(file, batch // ep, steps)
        rows.append(row)
        samples.append(dict(rank=row["rank"], **sample))
        if row["rank"] == 0:
            log("TP0", row["kernels"], "kernels,", row["verify_coverage_pct"],
                "% VERIFY,", row["cpu_stacks"], "CPU Call stacks,", row["python_frames"], "Python events")
    if prefix:
        with open(str(prefix) + "-audit.csv", "x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(str(prefix) + "-cpu-samples.json", "x") as f:
            json.dump(samples, f, indent=2)
    log("PASSED", ep, "ranks", steps, "pairs/rank", sum(r["kernels"] for r in rows), "kernels",
        sum(r["cpu_stacks"] for r in rows), "CPU stacks", path)
    return rows


def profile(url, flags, ep, batch, inp, proc):
    consecutive = 0
    peak = 0
    start = time.monotonic()
    while proc.poll() is None:
        need(time.monotonic() - start < 300, f"Timed out waiting for batch {batch}, peak={peak}")
        state = loads(url, ep)
        n = batch // ep
        peak = max(peak, sum(r["num_running_reqs"] for r in state))
        full = all(r["num_running_reqs"] == n and r["num_used_tokens"] >= n * inp
                   and not r["num_waiting_reqs"] for r in state)
        consecutive = consecutive + 1 if full else 0
        if consecutive >= 2:
            log("Full batch on", ep, "ranks, running per rank", n, "min tokens",
                min(r["num_used_tokens"] for r in state))
            time.sleep(0.65)
            need(proc.poll() is None, "BCG stopped before /start_profile")
            txt = request(url, "/start_profile", flags, timeout=360)
            log("SGLang /start_profile", txt.strip()[:220])
            return dict(peak=peak, running=n, min_used=min(r["num_used_tokens"] for r in state),
                        elapsed_s=round(time.monotonic() - start, 3))
        time.sleep(0.35)
    raise ValueError(f"No stable window at batch {batch}, peak={peak}, BCG exit={proc.returncode}")

def benchmark(script, args):
    env = os.environ.copy()
    ep = int(env.get("HCU_NUM") or 0)
    need(ep in DEFAULT_BS, "Set HCU_NUM=8/16/32 for BCG_TRACE=1")
    for key, expected in [("BENCH_PROFILE", "decode"), ("FAKE_PREFILL", "1"), ("BENCH_API", "generate")]:
        need((env.get(key) or expected) == expected, f"BCG_TRACE requires {key}={expected}")
    if not args and env.get("CASES"):
        args = [line for line in env["CASES"].splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    if not args:
        args = ["112640 1024 0 " + env.get("BCG_TRACE_BS", str(DEFAULT_BS[ep]))]
    need(len(args) == 1 and re.fullmatch(r"\s*\d+\s+1024\s+0\s+\d+\s*", args[0]),
         'BCG_TRACE requires one case, e.g. "112640 1024 0 320"')
    inp, out, hit, batch = map(int, args[0].split())
    steps = int(env.get("BCG_TRACE_STEPS", "8"))
    need(1 <= inp <= 131072 and 0 < batch <= 1024 and batch % ep == 0 and 3 <= steps <= 32,
         "Expected input [1,131072], BS a multiple of HCU_NUM up to 1024, BCG_TRACE_STEPS=3..32")
    url = (env.get("BASE_URL") or "http://127.0.0.1:10016").rstrip("/")
    need(re.fullmatch(r"https?://[a-zA-Z0-9._-]+(:\d{1,5})?", url), "Expected BASE_URL=http://host:port")
    default = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = env.get("BCG_TRACE_TAG") or env.get("RUN_TS") or f"ep{ep}-{default}-in{inp}"
    need(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", tag), "Invalid BCG_TRACE_TAG or RUN_TS")
    name = f"{tag}-bs{batch}"
    root = Path(env.get("BCG_TRACE_ROOT") or DEFAULT_DIR)
    need(root.is_absolute(), "Use an absolute shared BCG_TRACE_ROOT")
    prefix = root / name
    trace = root / (name + "-trace")
    save = root / (name + "-bcg")
    manifest = root / (name + "-manifest.json")
    flags = dict(output_dir=str(trace), activities=["CPU", "GPU"], with_stack=True,
                 record_shapes=True, num_steps=steps, merge_profiles=False)
    guard = "withtrace_" + name
    env.update(BCG_TRACE="0", BASE_URL=url, BENCH_PROFILE="decode", DECODE_CASES="sheet",
               BENCH_API="generate", FAKE_PREFILL="1", RUN_TS=guard, SAVE_ROOT=str(save),
               CSV_PATH=str(save / "profile.csv"), CASE_WARMUP_REPEATS="0", HTTP_WARMUP_REQUESTS="4",
               REQUEST_MULTIPLIER="1", PYTHONUNBUFFERED="1")
    cmd = ["bash", str(script), f"{inp} {out} {hit} {batch}"]
    log("Profile only, excluded from SLA", f"EP{ep}", cmd[-1], json.dumps(flags))
    if env.get("DRY_RUN") == "1":
        env["MODEL"] = env.get("MODEL") or "<auto-from-server>"
        subprocess.run(cmd, env=env, check=True)
        return
    need(script.with_name("bcg_prefix_cache_benchmark.py").is_file(), "BCG Python runner missing")
    info = request(url, "/server_info", timeout=30)
    need(info["ep_size"] == info["tp_size"] == info["attn_dp_size"] == len(info["internal_states"]) == ep,
         f"Check HCU_NUM and BASE_URL, expected EP/TP/attention-DP={ep}")
    need(info.get("disaggregation_mode") == "decode" and info["speculative_algorithm"] == "DSPARK"
         and info["speculative_dspark_block_size"] == 5, "Expected DSPARK block=5 on a Decode server")
    need(batch <= info["max_running_requests"], "BS exceeds server max_running_requests")
    env["MODEL"] = env.get("MODEL") or info["model_path"]
    mutex = Path("/tmp/rye-ep32-1214-perf")
    mutex.mkdir(mode=0o700, exist_ok=True)
    lock = (mutex / "bench.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    idle = loads(url, ep)
    need(all(not (r["num_running_reqs"] or r["num_waiting_reqs"]) for r in idle), "Server busy")
    root.mkdir(parents=True, exist_ok=True)
    need(not any(root.glob(name + "-*")), f"Existing capture, use another BCG_TRACE_TAG: {prefix}")
    save.mkdir()
    trace.mkdir()
    start = now()
    log("BCG log", save / "benchmark.log")
    with (save / "benchmark.log").open("xb") as output:
        proc = subprocess.Popen(["timeout", "-k", "25", "780", *cmd], stdout=output,
                                stderr=subprocess.STDOUT, env=env)
        try:
            trigger = profile(url, flags, ep, batch, inp, proc)
        finally:
            rc = proc.wait()
            log("BCG exit", rc)
    need(rc == 0, f"See {save}/benchmark.log")
    report, = list(save.glob("*/*_prefix_cache_benchmark.json"))
    data = json.loads(report.read_text())
    r, = [r for r in data["rows"] if r["phase"] == "bench"]
    need(r["failed_requests"] == 0 and r["completed_requests"] == batch
         and r["total_input_tokens"] == inp * batch and r["total_generated_tokens"] == out * batch
         and r["total_verify_ct"] == batch * 256 and r["mean_accept_length"] == 4,
         f"Incomplete case or wrong acceptance length in {report}")
    need(data["args"]["prompt_seed_namespace"] == f"bcg-{inp}-0-{batch}"
         and data["args"]["fake_prefill"] and data["args"]["seed"] == 60, "Check BCG seed or mode")
    for _ in range(100):
        files = list(trace.glob("*.gz"))
        if len(files) >= ep and min(f.stat().st_size for f in files) > 8000:
            break
        time.sleep(1)
    rows = audit(trace, ep, batch, steps, prefix)
    meta = dict(name=name, server=env.get("BCG_SERVER_TAG"), guard=guard, ep=ep, batch=batch,
                input=inp, output=out, acc_len=4, num_prompts=batch, report=str(report),
                flags=flags, trigger=trigger, started=start, finished=now(), metadata=rows,
                source={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
                        [script, Path(__file__), script.with_name("bcg_prefix_cache_benchmark.py")]},
                mode="profile-only", server_info={k:info.get(k) for k in (
                    "max_running_requests", "moe_a2a_backend", "ep_num_redundant_experts",
                    "disaggregation_ib_device", "speculative_algorithm", "speculative_dspark_block_size")})
    with manifest.open("x") as f:
        json.dump(meta, f, indent=2)
    log("Manifest", manifest)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--audit"]:
            audit(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                  int(sys.argv[5]) if len(sys.argv) > 5 else 8)
        else:
            benchmark(Path(sys.argv[1]).resolve(), sys.argv[2:])
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, IndexError) as e:
        print(f"BCG_TRACE failed: {e}", file=sys.stderr)
        sys.exit(2)
