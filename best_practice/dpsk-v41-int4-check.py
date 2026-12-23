import fcntl, json, os, socket, struct, sys
from pathlib import Path
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    ip = socket.inet_ntoa(fcntl.ioctl(sock, 0x8915, struct.pack('256s', b'roce01'))[20:24])
assert ip == os.environ['SGLANG_HOST_IP'], ip
import hcu_sglang.launch_server
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.arg_groups.overrides import resolving_view
load_plugins()
args = prepare_server_args(sys.argv[1:])
args.resolve_once()
v = resolving_view(args)

model = Path(v.model_path)
cfg = json.loads((model / 'config.json').read_text())
assert cfg['model_type'] == 'deepseek_v41'
assert cfg['text_config']['n_routed_experts'] % v.ep_size == 0
groups = cfg['quantization_config']['config_groups']
for name in ('group_int4_routed_experts', 'group_int4_mtp_experts'):
    assert groups[name]['weights']['num_bits'] == 4
    assert groups[name]['input_activations']['num_bits'] == 8
shards = set(json.loads((model / 'model.safetensors.index.json').read_text())['weight_map'].values())
assert shards and all((model / f).stat().st_size > 0 for f in shards)
def flag(name):
    return sys.argv[sys.argv.index(name)+1]

import torch
backend = flag('--moe-a2a-backend')
assert v.moe_a2a_backend == v.speculative_moe_a2a_backend == backend
assert v.tp_size == v.ep_size == int(flag('--tp-size'))
expected_disagg = flag('--disaggregation-mode') if '--disaggregation-mode' in sys.argv else 'null'
assert v.disaggregation_mode == expected_disagg, (v.disaggregation_mode, expected_disagg)
assert v.ep_dispatch_algorithm == flag('--ep-dispatch-algorithm') and v.ep_num_redundant_experts == int(flag('--ep-num-redundant-experts'))
assert v.speculative_algorithm == 'DSPARK' and v.speculative_dspark_block_size == 5
assert v.disable_custom_all_reduce
assert len(v.numa_node) == v.tp_size // v.nnodes
if v.disaggregation_mode in ('decode', 'null'):
    assert v.attn_dp_size == 32 and v.nnodes == 2 and v.dp_size == 1
    assert v.node_rank == int(flag('--node-rank')) and v.dist_init_addr == '10.243.1.5:6244'
    assert v.enable_dp_lm_head and v.tokenizer_worker_num == 4
    if v.disaggregation_mode == 'null':
        assert '--chunked-prefill-size' in sys.argv and '--max-prefill-tokens' in sys.argv
else:
    assert v.attn_cp_size == 8 and v.nnodes == 1
if backend == 'deepep':
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc
    assert callable(m_grouped_w4a8_gemm_nt_masked_hipc)
    assert v.deepep_mode == flag('--deepep-mode') and v.enable_single_batch_overlap
    assert v.moe_runner_backend == v.speculative_moe_runner_backend == 'deep_gemm'
else:
    from deepgemm.mega import _C
    assert callable(_C.w4a8_mega_moe) and not v.enable_single_batch_overlap
    assert os.environ['SGLANG_HCU_MEGA_MOE_RUNTIME'] == 'deep_gemm'
layout = torch.load(v.init_expert_location, map_location='cpu', weights_only=True)
layers = cfg['text_config']['num_hidden_layers']
experts = cfg['text_config']['n_routed_experts']
if 'physical_to_logical_map' in layout:
    key = 'physical_to_logical_map'
    ids = layout[key]
    assert tuple(ids.shape) == (layers, experts + v.ep_num_redundant_experts)
    assert ids.min() >= 0 and ids.max() < experts
    assert all(row.unique().numel() == experts for row in ids)
else:
    key = 'logical_count'
    counts = layout[key]
    assert tuple(counts.shape[-2:]) == (layers, experts)
    assert torch.isfinite(counts).all() and counts.min() >= 0 and (counts.sum(-1) > 0).all()
print('EPLB', v.init_expert_location, key, tuple(layout[key].shape))
print('CLI OK', v.disaggregation_mode, backend, ip, 'TP/EP/CP/ADP',v.tp_size,v.ep_size,v.attn_cp_size,v.attn_dp_size, 'shards',len(shards))
