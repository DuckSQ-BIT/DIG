#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Edit the paths and experiment settings here.
DATAPATH="configs/data/robosuite_0726_video_paths.json"
MODEL_PATH="checkpoints/Base-Model"
REPORT_TO=${REPORT_TO:-none}
# Drop only the task instruction, and only when a reference is available.
TASK_TEXT_DROP_PROB=${TASK_TEXT_DROP_PROB:-0.5}
# The published checkpoint is step 600,000 of a 1,000,000-step schedule.
# Override MAX_STEP and SAVE_STEPS for short installation tests only.
MAX_STEP=${MAX_STEP:-1000000}
SAVE_STEPS=${SAVE_STEPS:-10000}
RESUME_CKPT=${RESUME_CKPT:-}
# Set to 0.02 to trace high-loss samples on rank 0.
HIGH_ACTION_LOSS_THRESHOLD=${HIGH_ACTION_LOSS_THRESHOLD:--1}
export WANDB_PROJECT=DIG
NNODES=${WORLD_SIZE:-${NNODES:-1}}
NODE_RANK=${RANK:-${NODE_RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

# Use all visible GPUs unless the caller selects a subset.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NGPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
else
    IFS=, read -r -a DEVICES <<< "$CUDA_VISIBLE_DEVICES"
    NGPUS=${#DEVICES[@]}
fi
if (( NGPUS < 1 || NNODES < 1 )); then
    echo "Training requires at least one node and one GPU per node." >&2
    exit 2
fi
if [[ ! "$MAX_STEP" =~ ^[1-9][0-9]*$ || ! "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_STEP and SAVE_STEPS must be positive integers." >&2
    exit 2
fi
# Preserve the original accumulation rule with one sample per device.
TOTAL_GPUS=$((NNODES * NGPUS))
GRAD_ACCUM=$((16 / TOTAL_GPUS))
if [ ${GRAD_ACCUM} -lt 1 ]; then
    GRAD_ACCUM=1
fi

echo "Node $NODE_RANK of $NNODES, $TOTAL_GPUS GPUs, $GRAD_ACCUM accumulation steps, global batch $((TOTAL_GPUS * GRAD_ACCUM))"
echo "Schedule: $MAX_STEP steps. Save every $SAVE_STEPS steps. Instruction drop probability with a reference: $TASK_TEXT_DROP_PROB"

ACTION_TOKENIZER_PATH="pretrain/fast"
ENABLE_TASK_FILTER=True
ENABLE_COARSE_TASK_RESAMPLE=False
COARSE_TASK_RESAMPLE_ALPHA=0.0
ENABLE_ATTN_LOGGING=True
NEXT_SPECIAL="current"

ACTION_EXPERT_TYPE="x_prediction"
ACTION_LOSS_WEIGHT=5
FREEZE_LLM=${FREEZE_LLM:-False}

RESUME_ARGS=()
if [[ -n "$RESUME_CKPT" ]]; then
    RESUME_ARGS=(--resume_from_checkpoint "$RESUME_CKPT")
fi
EXP_NAME="DIG_${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
if (( NNODES > 1 )) && [[ -z "${RUN_ID:-}" ]]; then
    echo "Set the same RUN_ID on all nodes." >&2
    exit 2
fi
mkdir -p "outputs/training/$EXP_NAME/wandb"
torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    --module training.train \
    --report_to "$REPORT_TO" \
    --run_name "${EXP_NAME}" \
    --model_name_or_path "$MODEL_PATH" \
    --model_config_path configs/moe_fast_video.json \
    --deepspeed configs/zero2.json \
    --output_dir "outputs/training/$EXP_NAME" \
    --learning_rate 8e-5 \
    --task_text_drop_prob "$TASK_TEXT_DROP_PROB" \
    --weight_decay 0.1 \
    --min_learning_rate 5e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path "$DATAPATH" \
    --max_steps ${MAX_STEP} \
    --dataloader_num_workers 4 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --warmup_steps 50 \
    --per_device_train_batch_size 1 \
    --frames 2 \
    --action_frames 10 \
    --ref_action_frames 15 \
    --max_position_embeddings 7500 \
    --eoa_token_id 151845 \
    --seed 42 \
    --logging_steps 2 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --eval_strategy "no" \
    --apply_loss_on_only_vision False \
    --apply_loss_on_only_action False \
    --actions True \
    --actions_format "fast" \
    --num_view_probs '{"2": 1.0}' \
    --video_format "interleave" \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --enable_task_filter ${ENABLE_TASK_FILTER} \
    --enable_coarse_task_resample ${ENABLE_COARSE_TASK_RESAMPLE} \
    --coarse_task_resample_alpha ${COARSE_TASK_RESAMPLE_ALPHA} \
    --enable_attn_logging ${ENABLE_ATTN_LOGGING} \
    --raw_image True \
    --datasets_weight False \
    --sequence_order "lagged" \
    --next_special ${NEXT_SPECIAL} \
    --task_video_drop_prob 0 \
    --action_expert_type ${ACTION_EXPERT_TYPE} \
    --action_loss_weight ${ACTION_LOSS_WEIGHT} \
    --freeze_llm ${FREEZE_LLM} \
    --action_dim 8 \
    --map_decoder_embed_dim 512 \
    --data_format "json" \
    --agent_image_pixels 12544 \
    --task_video_pixels 12544 \
    --cam_mapping_dir "configs/cam_mapping" \
    --joint_action_mapping_dir "configs/joint_action_mapping" \
    --delta_joint_pos_norm_dir "configs/normalized" \
    --dataloader_persistent_workers True \
    --high_action_loss_threshold "${HIGH_ACTION_LOSS_THRESHOLD}" \
    --action_weight 0.0 \
    --agent_img_weight 1.0 \
    --state_dropout_prob 0.0 \
    --action_dit_use_vlln True \
    --action_dit_add_pos_embed True \
    --action_expert_layers "[10,21,31]" \
    --skip_no_action True \
    --joints True \
    --state_dim 8 \
    --use_relative_action False \
    --remove_static_frames False \
    "${RESUME_ARGS[@]}"
