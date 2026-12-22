#!/bin/bash

set -x

unset -v http_proxy https_proxy no_proxy

export PYTHONWARNINGS="ignore::FutureWarning"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export RAY_memory_usage_threshold=0.99
export VLLM_MM_INPUT_CACHE_GIB=64

NNODES=${NNODES:-4}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
RAY_ADDRESS=${RAY_ADDRESS:-auto}

PROJECT_NAME=${PROJECT_NAME:-VIDEOROVER}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3vl_8b_rl_${NNODES}node}

BASEDIR=$(pwd)
SAVE_CHECKPOINT_DIR=${SAVE_CHECKPOINT_DIR:-${BASEDIR}/ckpt}

DATASET_TRAIN=${DATASET_TRAIN:-${BASEDIR}/data/rl_train_data.parquet}
DATASET_VAL=${DATASET_VAL:-${DATASET_TRAIN}}

REF_MODEL_PATH=${REF_MODEL_PATH:-sft/ckpt/sft_qwen3vl_8b_megatron/checkpoint-xxx}

max_prompt_length=${MAX_PROMPT_LENGTH:-10240}
max_response_length=${MAX_RESPONSE_LENGTH:-71680}
max_total_length=$((max_prompt_length + max_response_length))
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-40960}

MEGATRON_TP=${MEGATRON_TP:-4}
MEGATRON_PP=${MEGATRON_PP:-1}
MEGATRON_CP=${MEGATRON_CP:-2}
MEGATRON_REF_TP=${MEGATRON_REF_TP:-${MEGATRON_TP}}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-4}
MEGATRON_PARAM_OFFLOAD=${MEGATRON_PARAM_OFFLOAD:-True}
MEGATRON_GRAD_OFFLOAD=${MEGATRON_GRAD_OFFLOAD:-True}
MEGATRON_OPTIMIZER_OFFLOAD=${MEGATRON_OPTIMIZER_OFFLOAD:-True}
MEGATRON_RECOMPUTE_GRANULARITY=${MEGATRON_RECOMPUTE_GRANULARITY:-full}
MEGATRON_RECOMPUTE_METHOD=${MEGATRON_RECOMPUTE_METHOD:-uniform}
MEGATRON_RECOMPUTE_NUM_LAYERS=${MEGATRON_RECOMPUTE_NUM_LAYERS:-1}
MEGATRON_DTYPE=${MEGATRON_DTYPE:-bfloat16}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-rloo}
POLICY_LOSS_MODE=${POLICY_LOSS_MODE:-gspo}
TOOL_EFFICIENCY_REWARD_ENABLE=${TOOL_EFFICIENCY_REWARD_ENABLE:-False}
TOOL_EFFICIENCY_REWARD_WEIGHT=${TOOL_EFFICIENCY_REWARD_WEIGHT:-0.1}
TOOL_EFFICIENCY_MIN_CORRECT=${TOOL_EFFICIENCY_MIN_CORRECT:-2}
KL_COEF=${KL_COEF:-0.001}
USE_KL_LOSS=${USE_KL_LOSS:-False}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-seq-mean-token-mean}
CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH:-0.28}

mkdir -p "${BASEDIR}/logs"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    --config-path=${BASEDIR}/recipe/videorover/configs \
    --config-name='videorover_multiturn_megatron_grpo' \
    +ray_kwargs.ray_init.address=${RAY_ADDRESS} \
    data.train_files=${DATASET_TRAIN} \
    data.val_files=[${DATASET_VAL}] \
    data.train_batch_size=16 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=True \
    data.return_multi_modal_inputs=False \
    data.custom_cls.path=${BASEDIR}/recipe/videorover/videorover.py \
    data.custom_cls.name=CustomRLHFDataset \
    custom_reward_function.path=${BASEDIR}/recipe/videorover/videorover.py \
    custom_reward_function.name=compute_score \
    reward_model.use_reward_loop=True \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    algorithm.tool_efficiency_reward.enabled=${TOOL_EFFICIENCY_REWARD_ENABLE} \
    algorithm.tool_efficiency_reward.weight=${TOOL_EFFICIENCY_REWARD_WEIGHT} \
    algorithm.tool_efficiency_reward.min_correct=${TOOL_EFFICIENCY_MIN_CORRECT} \
    algorithm.kl_ctrl.kl_coef=${KL_COEF} \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.model.path=${REF_MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.megatron.dtype=${MEGATRON_DTYPE} \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${MEGATRON_TP} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${MEGATRON_PP} \
    actor_rollout_ref.actor.megatron.context_parallel_size=${MEGATRON_CP} \
    actor_rollout_ref.actor.megatron.sequence_parallel=True \
    actor_rollout_ref.actor.megatron.param_offload=${MEGATRON_PARAM_OFFLOAD} \
    actor_rollout_ref.actor.megatron.grad_offload=${MEGATRON_GRAD_OFFLOAD} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${MEGATRON_OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=${MEGATRON_RECOMPUTE_GRANULARITY} \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=${MEGATRON_RECOMPUTE_METHOD} \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=${MEGATRON_RECOMPUTE_NUM_LAYERS} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${POLICY_LOSS_MODE} \
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra'] \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.dtype=${MEGATRON_DTYPE} \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=65536 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.ref.megatron.dtype=${MEGATRON_DTYPE} \
    actor_rollout_ref.ref.megatron.use_mbridge=True \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${MEGATRON_REF_TP} \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${MEGATRON_PP} \
    actor_rollout_ref.ref.megatron.context_parallel_size=${MEGATRON_CP} \
    actor_rollout_ref.ref.megatron.param_offload=${MEGATRON_PARAM_OFFLOAD} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=25 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=25 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=8192 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=recipe/videorover/configs/videorover_tool_config.yaml \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    trainer.rollout_data_dir=${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXPERIMENT_NAME}/rollout_data \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=10 \
    trainer.test_freq=8000000000000000000 \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR}/${PROJECT_NAME}/${EXPERIMENT_NAME} \
    +trainer.tensorboard_dir=${SAVE_CHECKPOINT_DIR}/logs/tensorboard \
    +trainer.rl_logging_board_dir=${SAVE_CHECKPOINT_DIR}/logs/rl_logging_board \
    trainer.total_epochs=1 2>&1 | tee ${BASEDIR}/logs/${EXPERIMENT_NAME}.log
