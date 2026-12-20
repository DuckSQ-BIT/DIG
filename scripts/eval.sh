#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Use the bundled simulator unless explicitly overridden.
LIBERO_ROOT="${LIBERO_ROOT:-$PROJECT_ROOT/third_party/HIT-Bench}"
export PYTHONPATH="$LIBERO_ROOT:$PROJECT_ROOT/third_party/robosuite:$PYTHONPATH"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_ROOT/config}"
# One process for each visible GPU by default. Set CUDA_VISIBLE_DEVICES to select GPUs.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export ARNOLD_WORKER_GPU=${ARNOLD_WORKER_GPU:-$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)}
export ARNOLD_WORKER_NUM=${ARNOLD_WORKER_NUM:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TORCH_ALLOW_UNSAFE_LOAD=1
CKPT_DIR=${1:-checkpoints/DIG}
TASK_SUITE_NAME=${2:-libero_dig_seen}
case "$TASK_SUITE_NAME" in
  libero_dig_seen|libero_dig_unseen) TASK_SPLIT=${TASK_SUITE_NAME#libero_dig_} ;;
  *) echo "Expected libero_dig_seen or libero_dig_unseen, got $TASK_SUITE_NAME" >&2; exit 2 ;;
esac
CHECKPOINT_NAME=$(basename -- "${CKPT_DIR}")
CHECKPOINT_STEP=${CHECKPOINT_NAME#checkpoint-}
if [[ "$CHECKPOINT_NAME" == DIG ]]; then
  CHECKPOINT_STEP=${DIG_RELEASE_STEP:-600000}
fi
SEED_LIST=${*:3}
SEED_LIST=${SEED_LIST:-${SEEDS:-${SEED:-"7 42 123 234 345"}}}
read -r -a SEED_VALUES <<< "${SEED_LIST//,/ }"
if (( ${#SEED_VALUES[@]} == 0 )); then
  echo "Supply at least one seed." >&2
  exit 2
fi

declare -A REQUESTED_SEEDS=()
EVAL_SEEDS=()
for seed_value in "${SEED_VALUES[@]}"; do
  if [[ ! "${seed_value}" =~ ^[0-9]{1,10}$ ]] || (( 10#${seed_value} > 4294967295 )); then
    echo "Invalid seed: ${seed_value}. Expected an integer from 0 to 4294967295." >&2
    exit 2
  fi
  seed=$((10#${seed_value}))
  if [[ -n "${REQUESTED_SEEDS[$seed]:-}" ]]; then
    echo "Duplicate seed: ${seed}. Each seed has its own output directory." >&2
    exit 2
  fi
  REQUESTED_SEEDS[$seed]=1
  EVAL_SEEDS+=("${seed}")
done

JOINT_MAPPING_PATH=${JOINT_MAPPING_PATH:-configs/joint_action_mapping/robosuite_0726_joint_action_mapping.json}
ACTION_NORM_JSON=${ACTION_NORM_JSON:-configs/normalized/robosuite_0726_normalized.json}
VQ_HUB=${VQ_HUB:-checkpoints/Emu3-Stage1}
VISION_HUB=${VISION_HUB:-checkpoints/Emu3_VisionTokenizer}
NUM_TRIALS=${NUM_TRIALS:-20}
if [[ ! "$NUM_TRIALS" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_TRIALS must be a positive integer." >&2
  exit 2
fi
# Optional diagnostics. Set any of these to 1 to enable it.
SAVE_VIDEOS=${SAVE_VIDEOS:-0}
SAVE_IMAGES=${SAVE_IMAGES:-0}
EVAL_VERBOSE=${EVAL_VERBOSE:-0}
OUTPUT_ARGS=()
if [[ "$SAVE_VIDEOS" == 1 ]]; then OUTPUT_ARGS+=(--save_videos); fi
if [[ "$SAVE_IMAGES" == 1 ]]; then OUTPUT_ARGS+=(--save_images); fi
if [[ "$EVAL_VERBOSE" == 1 ]]; then OUTPUT_ARGS+=(--verbose); fi
DIFFUSION_STEPS=${DIFFUSION_STEPS:-20}
REF_ACTION_FRAMES=${REF_ACTION_FRAMES:-15}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-39438}

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

echo "project_script_dir is ${SCRIPT_DIR}"
echo "project_root_path is ${PROJECT_ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "gpus per node: ${ARNOLD_WORKER_GPU}"
echo "evaluation seeds: ${EVAL_SEEDS[*]}"

REF_TASKS_JSON=${REF_TASKS_JSON:-"${SCRIPT_DIR}/../configs/ref_tasks_${TASK_SPLIT}.json"}

LOG_ROOT="${PROJECT_ROOT}/outputs/evaluation"
mkdir -p "${LOG_ROOT}"
TIMESTAMP=${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_PREFIX="${LOG_ROOT}/${TIMESTAMP}_${TASK_SPLIT}_${CHECKPOINT_STEP}"
if (( ${#EVAL_SEEDS[@]} > 1 )) && [[ -e "${RUN_PREFIX}_summary.txt" ]]; then
  echo "Summary already exists at ${RUN_PREFIX}_summary.txt. Use a fresh RUN_TIMESTAMP." >&2
  exit 2
fi
FAILED_SEEDS=()
for SEED in "${EVAL_SEEDS[@]}"; do
  CACHE_ROOT="${RUN_PREFIX}_${SEED}"
  if ! mkdir -- "${CACHE_ROOT}"; then
    echo "Seed ${SEED}: could not create ${CACHE_ROOT}" >&2
    FAILED_SEEDS+=("${SEED}")
    continue
  fi
  echo "Starting evaluation with seed ${SEED}. Logs in ${CACHE_ROOT}"
  REPORT_ARGS=()
  if ! torchrun \
    --nproc_per_node="${ARNOLD_WORKER_GPU}" \
    --nnodes="${ARNOLD_WORKER_NUM}" \
    --node_rank=0 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --module evaluation.evaluate \
    --emu_hub "${CKPT_DIR}" \
    --vq_hub "${VQ_HUB}" \
    --vision_hub "${VISION_HUB}" \
    --num_trials_per_task "${NUM_TRIALS}" \
    --task_suite_name "${TASK_SUITE_NAME}" \
    --seed "${SEED}" \
    --use_task_video \
    --ref_tasks_json "${REF_TASKS_JSON}" \
    --joint_action_mapping_path "${JOINT_MAPPING_PATH}" \
    --action_norm_json "${ACTION_NORM_JSON}" \
    --task_video_resize 112 112 \
    --action_dim 8 \
    --ref_action_frames "${REF_ACTION_FRAMES}" \
    --diffusion_steps "${DIFFUSION_STEPS}" \
    --cache_root "${CACHE_ROOT}" \
    --visualize_dir "${CACHE_ROOT}/vis_human" \
    "${OUTPUT_ARGS[@]}"; then
    REPORT_ARGS+=(--worker-failed)
  fi

  if ! python -m evaluation.report "${CACHE_ROOT}" "${SEED}" "${NUM_TRIALS}" "${REPORT_ARGS[@]}"; then
    echo "Seed ${SEED} failed. Check ${CACHE_ROOT} and the launcher output." >&2
    FAILED_SEEDS+=("${SEED}")
  fi
done

if (( ${#EVAL_SEEDS[@]} > 1 )); then
  python -m evaluation.report "$RUN_PREFIX" "$NUM_TRIALS" \
    --summary "${EVAL_SEEDS[@]}" --failed "${FAILED_SEEDS[@]}"
fi

if (( ${#FAILED_SEEDS[@]} > 0 )); then
  echo "Failed seeds: ${FAILED_SEEDS[*]}" >&2
  exit 1
fi
