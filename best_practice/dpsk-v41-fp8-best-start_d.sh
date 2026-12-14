# PD disabled
PYTHONPATH=/home/proj_dpsk-v4/sglang-das/python:$PYTHONPATH \
IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_8 \
WEIGHT_CACHE=daemon EPLB_LOCATION=/home/proj_dpsk-v4/expert_dist/C-r32-ht.pt EPLB_REDUNDANT=32 EPLB_DISPATCH=static \
PD_MODE=decode PD_OPEN=0 \
MOE_MODE=megamoe DSPARK_MOE_MODE=megamoe SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm \
MAX_RUNNING_REQUESTS=256 MEM_FRACTION_STATIC=0.85 \
bash run_dpsk-v41.sh 10016 /module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/

# PD enabled
PYTHONPATH=/home/proj_dpsk-v4/sglang-das/python:$PYTHONPATH \
IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_8 \
WEIGHT_CACHE=daemon EPLB_LOCATION=/home/proj_dpsk-v4/expert_dist/C-r32-ht.pt EPLB_REDUNDANT=32 EPLB_DISPATCH=static \
PD_MODE=decode PD_OPEN=1 \
MOE_MODE=megamoe DSPARK_MOE_MODE=megamoe SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm \
MAX_RUNNING_REQUESTS=256 MEM_FRACTION_STATIC=0.85 \
bash run_dpsk-v41.sh 10016 /module/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head/
