#!/usr/bin/env bash
set -euo pipefail

# One 64-frame inference server per GPU. Reserve GPU 7 for the extract model.
MODEL_PATH=${MODEL_PATH:-Kling-Keye-Official/VideoRover}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3-VL}
EVAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOG_DIR=${LOG_DIR:-"$EVAL_DIR/logs"}
IFS=, read -r -a GPUS <<< "${INFERENCE_GPUS:-0,1,2,3,4,5,6}"
PORTS=()
PIDS=()

mkdir -p "${LOG_DIR}"

cleanup() {
    if [ "${#PIDS[@]}" -gt 0 ]; then
        kill "${PIDS[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for idx in "${!GPUS[@]}"; do
    port=$((8000 + idx))
    PORTS+=("$port")
    gpu="${GPUS[$idx]}"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    DECORD_EOF_RETRY_MAX=20480 \
    VIDEO_MIN_PIXELS=3136 \
    VIDEO_MAX_PIXELS=50176 \
    FPS_MAX_FRAMES=64 \
    FPS=1.0 \
    swift deploy \
        --model "${MODEL_PATH}" \
        --use_hf true \
        --model_type qwen3_vl \
        --load_args false \
        --infer_backend vllm \
        --vllm_gpu_memory_utilization 0.9 \
        --vllm_tensor_parallel_size 1 \
        --vllm_data_parallel_size 1 \
        --vllm_max_model_len 81920 \
        --max_new_tokens 8192 \
        --vllm_limit_mm_per_prompt '{"image": 1000, "video": 20}' \
        --temperature 1 \
        --served_model_name "${SERVED_MODEL_NAME}" \
        --host "${VLLM_HOST:-127.0.0.1}" \
        --port "${port}" >"$LOG_DIR/server-$port.log" 2>&1 &

    PIDS+=("$!")
done

echo "[DEPLOY] launched ${#PIDS[@]} servers on ports: ${PORTS[*]}"
echo "[DEPLOY] logs: $LOG_DIR"
wait -n "${PIDS[@]}"
echo "An inference server stopped. Check $LOG_DIR for details." >&2
exit 1
