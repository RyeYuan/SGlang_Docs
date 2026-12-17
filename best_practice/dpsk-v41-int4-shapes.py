"""Static DSpark W4A8 decode shapes for a balanced EP32 batch. Standard library only."""
import argparse
import csv
import json
import os
from pathlib import Path


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("int4-ep32-shapes"))
    for name in ("tp-size", "attn-dp-size", "ep", "ep-num-redundant-experts",
                 "speculative-dspark-block-size", "max-running-requests", "capacity",
                 "input", "output"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--speculative-algorithm", choices=["DSPARK"], required=True)
    for name in ("moe-a2a-backend", "speculative-moe-a2a-backend"):
        p.add_argument("--" + name, choices=["megamoe"], required=True)
    p.add_argument("--bs", nargs="+", required=True, type=int)
    return p.parse_args()


def write(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main(a):
    config = json.loads(a.config.read_text())
    c = config["text_config"]
    h, inter = c["hidden_size"], c["moe_intermediate_size"]
    ep, gamma = a.ep, a.speculative_dspark_block_size
    if (a.tp_size, a.attn_dp_size, ep, h, inter) != (32, 32, 32, 5120, 2304):
        raise ValueError("Expected DSV4.1 Flash TP32/ADP32/EP32")
    if gamma != c["dspark_block_size"] or not c.get("sample_from_anchor", True):
        raise ValueError("Expected anchor-sampled DSpark matching checkpoint gamma")
    if min(a.input, a.output, *a.bs) <= 0 or a.input + a.output > c["max_position_embeddings"]:
        raise ValueError("Invalid workload or context overflow")
    if max(a.bs) > a.max_running_requests or a.ep_num_redundant_experts < 0:
        raise ValueError("Invalid batch or redundant count")
    for name in ("group_int4_routed_experts", "group_int4_mtp_experts"):
        q = config["quantization_config"]["config_groups"][name]
        if (q["weights"]["num_bits"], q["input_activations"]["num_bits"]) != (4, 8):
            raise ValueError("Expected W4A8 experts")
    if any(os.getenv(k, v) != v for k, v in
           [("W4A8_BM", "64"), ("W4A8_L1_LAYOUT", "tile256"), ("W4A8_L1_NGROUP", "1")]):
        raise ValueError("Report models the default BM64 tile256 NG1 path")
    # Runtime defaults for the 64-CU supernode, not device measurements.
    grid, dispatch = int(os.getenv("W4A8_GRID", "192")), int(os.getenv("W4A8_NDISP", "48"))
    if not 0 < dispatch < grid <= 240:
        raise ValueError("Invalid dispatch/grid")
    phases = [
        ("draft", gamma, len(c["dspark_target_layer_ids"]), c["dspark_n_routed_experts"],
         c["dspark_num_experts_per_tok"]),
        ("verify", gamma + 1, c["num_hidden_layers"], c["n_routed_experts"],
         c["num_experts_per_tok"]),
    ]
    summary, ranks, kernels = [], [], []
    print("Static, balanced, no graph padding. T is per source rank per layer.")
    print("BS   ranks     requests   draft_T  verify_T  draft_routes  verify_routes")
    for bs in a.bs:
        base, rem = divmod(bs, ep)
        # First ranks get the remainder only to illustrate one balanced placement.
        for rank in range(ep):
            requests = base + int(rank < rem)
            row = dict(bs=bs, rank=rank, node=rank // 16 + 1, local_id=rank % 16,
                       requests=requests, input_context=requests * a.input,
                       requested_output=requests * a.output)
            for phase, width, layers, experts, topk in phases:
                row[phase + "_T"] = requests * width
                row[phase + "_routes"] = requests * width * topk
            ranks.append(row)
        for start, end, requests in [(0, rem, base+1), (rem, ep, base)]:
            if start == end:
                continue
            r = ranks[-ep + start]
            group = f"{start}-{end-1}"
            print(f"{bs:<5}{group:<10}{requests:<11}{r['draft_T']:<9}{r['verify_T']:<10}"
                  f"{r['draft_routes']:<14}{r['verify_routes']}")
            for phase, width, layers, experts, topk in phases:
                t = requests * width
                local_e, leftover = divmod(experts + a.ep_num_redundant_experts, ep)
                if leftover or local_e > 64 or t > a.capacity:
                    raise ValueError("Check physical experts or per-rank token capacity")
                if (phase, topk) not in (("draft", 3), ("verify", 6)):
                    raise ValueError("Unexpected W4A8 specialization")
                summary.append(dict(bs=bs, phase=phase, example_ranks=group, requests=requests,
                                    layers=layers, tokens_per_request=width, T=t, topk=topk,
                                    sends_per_layer=t*topk, global_rows=bs*width,
                                    global_routes=bs*width*topk, mean_recv_per_rank=bs*width*topk/ep,
                                    physical_experts_per_rank=local_e, capacity=a.capacity,
                                    mean_rows_per_physical_expert=bs*width*topk/(ep*local_e),
                                    packed_w13_bytes=f"[{local_e},{2*inter},{h//2}]",
                                    packed_w2_bytes=f"[{local_e},{h},{inter//2}]",
                                    preprocess="mega_moe_preprocess_int8_kernel" if t else "skip",
                                    preprocess_ctas=t, preprocess_threads=256 if t else 0,
                                    quantized_X=f"[{t},{h}]", row_scales=f"[{t}]",
                                    fused="mega_moe_w4a8_kernel_bm64", tile_mnk="64x512x64",
                                    X=f"[{t},{h}]", ids_and_weights_each=f"[{t},{topk}]",
                                    Y=f"[{t},{h}]", grid=grid, threads=256, dispatch_ctas=dispatch))
                def op(name, m, n, k, copies, note):
                    kernels.append(dict(bs=bs, phase=phase, ranks=group, op=name, M=m, N=n, K=k,
                                        groups=copies, note=note))
                op("router",t,experts,h,1,"logical gate before replica remap")
                op("gate_up","m_e",2*inter,h,local_e,"routed W4A8, 9 N tiles x 80 K tiles")
                op("down","m_e",h,inter,local_e,"routed W4A8, 10 N tiles x 36 K tiles")
                if phase == "verify":
                    # Logical projections under attention TP=1. Fusion may change launches.
                    heads, dim = c["num_attention_heads"], c["head_dim"]
                    groups, rank = c["o_groups"], c["o_lora_rank"]
                    op("Q_A+KV",t,c["q_lora_rank"]+dim,h,1,"combined logical projection")
                    op("Q_B",t,heads*dim,c["q_lora_rank"],1,"attention TP=1")
                    op("O_A",t,rank,heads*dim//groups,groups,"grouped")
                    op("O_B",t,h,groups*rank,1,"attention TP=1")
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out/"rank_tokens.csv",ranks)
    write(a.out/"megamoe.csv",summary)
    write(a.out/"gemm.csv",kernels)
    for phase, width, layers, experts, topk in phases:
        e = (experts+a.ep_num_redundant_experts)//ep
        print(f"{phase}: {layers} layers, K_top={topk}, E/rank={e}, "
              f"packed W13=[{e},{2*inter},{h//2}], W2=[{e},{h},{inter//2}]")
    print(f"Logical MNK: gate/up=(m_e,{2*inter},{h}), down=(m_e,{h},{inter}).")
    print("Preprocess: T CTAs x 256 threads when T>0. Fused launch estimate for 64 CU:")
    print(f"BM64 tile=64x512x64, grid={grid}, threads=256, dispatch={dispatch}.")
    print("m_e is unknown until routing. Zero-row ranks still participate in EP.")
    print(a.out)


if __name__ == "__main__":
    main(parse())
