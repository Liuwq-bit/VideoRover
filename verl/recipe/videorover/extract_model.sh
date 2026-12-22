#!/usr/bin/env bash

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
DECORD_EOF_RETRY_MAX=20480 \
VIDEO_MIN_PIXELS=3136 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=512 \
FPS=1.0 \
swift deploy \
    --model "${MODEL_PATH:-Qwen/Qwen3-VL-30B-A3B-Instruct}" \
    --model_type qwen3_vl \
    --infer_backend vllm \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_tensor_parallel_size 1 \
    --vllm_data_parallel_size 1 \
    --vllm_max_model_len 81920 \
    --max_new_tokens 2048 \
    --vllm_limit_mm_per_prompt '{"image": 1000, "video": 20}' \
    --temperature 1 \
    --served_model_name Qwen3-VL-30B-A3B-Instruct \
    --port 8101
