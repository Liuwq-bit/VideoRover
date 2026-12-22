PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
OMP_NUM_THREADS=32 \
NNODES=4 \
NODE_RANK=2 \
MASTER_ADDR=10.xx.xx.xx \
MASTER_PORT=29500 \
NPROC_PER_NODE=8 \
DECORD_EOF_RETRY_MAX=20480 \
VIDEO_MIN_PIXELS=3136 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=256 \
FPS=1.0 \
megatron sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --save_safetensors true \
    --dataset sft/data/sft_data.jsonl \
    --load_from_cache_file true \
    --tensor_model_parallel_size 2 \
    --micro_batch_size 1 \
    --global_batch_size 256 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --num_train_epochs 6 \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr 2e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 5e-7 \
    --output_dir sft/ckpt/sft_qwen3vl_8b_megatron \
    --eval_steps 50000000 \
    --save_strategy epoch \
    --logging_steps 1 \
    --max_length 81920 \
    --packing false \
    --dataloader_num_workers 64 \
    --dataset_num_proc 64 \
    --no_save_optim true \
    --no_save_rng true \
    --sequence_parallel true \
    --context_parallel_size 1 \
    --attention_backend flash \
    --report_to tensorboard
