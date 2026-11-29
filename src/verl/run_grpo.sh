#!/usr/bin/env bash
# Full-parameter GRPO of Qwen3.5-9B with VERL on 2x L20X (FSDP2 + vLLM rollout).
# Adapted from verl/examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh for 9B / 2 GPUs.
set -xeuo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# NOTE: do NOT set expandable_segments (incompatible with vLLM colocated memory pool)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export RAY_DEDUP_LOGS=0
# Ray 2.52's OpenTelemetry metrics exporter segfaults in getenv() when agent_loop
# spawns rollout core-workers (environ thread-safety race). Disable it.
export RAY_enable_open_telemetry=${RAY_enable_open_telemetry:-0}
# WandB: no port conflict with Ray (Ray=6379/8265/10001; WandB uses outbound HTTPS
# + an auto-assigned high port >50000 for its service subprocess).
# Set WANDB_API_KEY in your env before running. If unset, falls back to offline mode.
if [ -z "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE=offline
  echo "[wandb] WANDB_API_KEY not set — running in offline mode (sync later with: wandb sync <run-dir>)"
fi
export WANDB_DIR=${WANDB_DIR:-$ROOT/tmp/wandb}; mkdir -p "$WANDB_DIR"
# L20X (Ada sm_89) + small /tmp: compile hybrid kernels for 8.9, temp on rootfs
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
export FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST:-8.9}
export TMPDIR=${TMPDIR:-$ROOT/tmp}; mkdir -p "$TMPDIR"
# /tmp (30G) is shared & often full (other projects). Keep ALL our temp under the repo.
export RAY_TMPDIR=${RAY_TMPDIR:-$ROOT/tmp/ray}; mkdir -p "$RAY_TMPDIR"
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$ROOT/tmp/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/tmp/triton}
export OUTLINES_CACHE_DIR=${OUTLINES_CACHE_DIR:-$ROOT/tmp/outlines}

PYBIN=path_to_python_env
export PYTHONPATH=$ROOT/verl:${PYTHONPATH:-}
MODEL_PATH=${MODEL_PATH:-$(cat workdir/verl_data/model_path.txt)}
TRAIN_FILE=${TRAIN_FILE:-$ROOT/workdir/verl_data/train.parquet}
VAL_FILE=${VAL_FILE:-$ROOT/workdir/verl_data/val.parquet}
REWARD=${REWARD:-$ROOT/src/verl/reward_code.py}
CKPT=${CKPT:-$ROOT/workdir/verl_ckpt}

NGPUS=${NGPUS:-8}
GEN_TP=${GEN_TP:-8}             # rollout tensor-parallel size (matches NGPUS)
ROLLOUT_N=${ROLLOUT_N:-8}       # GRPO group size
TRAIN_BS=${TRAIN_BS:-32}
MINI_BS=${MINI_BS:-8}
MAXLEN_PROMPT=${MAXLEN_PROMPT:-1024}
MAXLEN_RESP=${MAXLEN_RESP:-1024}
EPOCHS=${EPOCHS:-30}
STEPS=${STEPS:-}                # set e.g. STEPS=2 for a smoke test
EXTRA_STEPS=""; [ -n "$STEPS" ] && EXTRA_STEPS="trainer.total_training_steps=$STEPS"

# ---- algorithm variant: GRPO (default) or DAPO ------------------------------
# ALGO=dapo turns the four DAPO changes on (https://github.com/BytedTsinghua-SIA/DAPO):
#   1. clip-higher            actor.clip_ratio_low/high (decoupled clip range)
#   2. dynamic sampling       algorithm.filter_groups.* -> verl.trainer.main_dapo,
#                             which re-generates until TRAIN_BS prompts whose rollout
#                             group actually has reward spread have been collected
#   3. token-level PG loss    actor.loss_agg_mode=token-mean
#   4. overlong reward shaping  dapo reward manager + overlong_buffer soft punishment
#   plus no KL (loss or reward) and entropy_coeff=0.
# Everything else (data, model, rollout, GPUs, batch sizes) is unchanged, so the
# variant is orthogonal to the pool FILTER_MODE used by run_round_mix.sh.
ALGO=${ALGO:-grpo}
MAIN_MODULE=verl.trainer.main_ppo
DAPO_ARGS=()
if [ "$ALGO" = "dapo" ]; then
  MAIN_MODULE=verl.trainer.main_dapo
  USE_KL_LOSS=${USE_KL_LOSS:-False}; KL_LOSS_COEF=${KL_LOSS_COEF:-0.0}
  CLIP_LOW=${CLIP_LOW:-0.2}; CLIP_HIGH=${CLIP_HIGH:-0.28}; CLIP_C=${CLIP_C:-10.0}
  # group metric for dynamic sampling: "acc" is the raw correctness the reward manager
  # reports, i.e. unaffected by the overlong penalty (what the DAPO paper filters on).
  DAPO_METRIC=${DAPO_METRIC:-acc}
  # generation batches spent filling ONE training batch before giving up (<=0: unlimited).
  DAPO_MAX_GEN_BATCHES=${DAPO_MAX_GEN_BATCHES:-8}
  # prompts drawn per generation batch; upstream oversamples (e.g. 3x TRAIN_BS), we
  # default to 1x and let the accumulator do several passes when a batch is thin.
  DAPO_GEN_BS=${DAPO_GEN_BS:-$TRAIN_BS}
  # overlong reward shaping: linear penalty over the last OVERLONG_LEN tokens of the
  # response budget (DAPO uses ~20% of the budget). OVERLONG_BUFFER=0 disables it.
  OVERLONG_BUFFER=${OVERLONG_BUFFER:-1}
  OVERLONG_LEN=${OVERLONG_LEN:-$((MAXLEN_RESP / 5))}
  OVERLONG_PENALTY=${OVERLONG_PENALTY:-1.0}
  DAPO_ARGS=(
    actor_rollout_ref.actor.clip_ratio_low=$CLIP_LOW
    actor_rollout_ref.actor.clip_ratio_high=$CLIP_HIGH
    actor_rollout_ref.actor.clip_ratio_c=$CLIP_C
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    +algorithm.filter_groups.enable=True
    +algorithm.filter_groups.metric=$DAPO_METRIC
    +algorithm.filter_groups.max_num_gen_batches=$DAPO_MAX_GEN_BATCHES
    +data.gen_batch_size=$DAPO_GEN_BS
  )
  if [ "$OVERLONG_BUFFER" = "1" ]; then
    DAPO_ARGS+=(
      reward_model.reward_manager=dapo
      +reward_model.reward_kwargs.overlong_buffer_cfg.enable=True
      +reward_model.reward_kwargs.overlong_buffer_cfg.len=$OVERLONG_LEN
      +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=$OVERLONG_PENALTY
      +reward_model.reward_kwargs.overlong_buffer_cfg.log=False
      +reward_model.reward_kwargs.max_resp_len=$MAXLEN_RESP
    )
  fi
else
  USE_KL_LOSS=${USE_KL_LOSS:-True}; KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
fi

$PYBIN -m $MAIN_MODULE \
  ${EXTRA_STEPS} \
  +ray_kwargs.ray_init._temp_dir=$ROOT/tmp/ray \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size=$TRAIN_BS \
  data.max_prompt_length=$MAXLEN_PROMPT \
  data.max_response_length=$MAXLEN_RESP \
  data.filter_overlong_prompts=True \
  data.truncation='left' \
  data.shuffle=True \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BS \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=$USE_KL_LOSS \
  actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=$NGPUS \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GMU:-0.6} \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.strategy=fsdp2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  custom_reward_function.path="$REWARD" \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  "trainer.logger=[console,wandb]" \
  trainer.project_name=verl_${ALGO} \
  trainer.experiment_name=${WANDB_RUN_NAME:-qwen3_5_9b_grpo} \
  trainer.n_gpus_per_node=$NGPUS \
  trainer.nnodes=1 \
  trainer.val_before_train=True \
  trainer.save_freq=20 \
  trainer.test_freq=10 \
  trainer.default_local_dir="$CKPT" \
  trainer.total_epochs=$EPOCHS \
  ${DAPO_ARGS[@]+"${DAPO_ARGS[@]}"} \
  "$@"
