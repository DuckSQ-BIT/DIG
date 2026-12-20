import argparse
import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Dict, Optional, Union, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from pytorch_lightning import seed_everything

from evaluation.human import EmuVLAModelWithTaskVideoHuman
from evaluation.libero_utils import (
    get_episode_length,
    get_robosplat_env_256,
    get_libero_robosuite_image_3,
    get_libero_robosuite_image_4,
    save_rollout_video,
)
from libero.libero import benchmark

logging.basicConfig(level=logging.INFO, format="[%(asctime)s - %(name)s - %(levelname)s - %(message)s]")
logger = logging.getLogger("evaluation.evaluate")
DEFAULT_VISUALIZE_DIR = "outputs/evaluation/visualizations"


def parse_init_position_file(file_path: str):
    if not os.path.exists(file_path):
        print(f"找不到文件: {file_path}")
        return None

    result = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in range(2):
            line = f.readline().strip()
            if not line:
                break
            parts = line.split()
            if len(parts) >= 10 and parts[1] == "pos:" and parts[5] == "quat_xyzw:":
                obj_name = parts[0]
                pos = [float(parts[2]), float(parts[3]), float(parts[4])]
                quat = [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])]
                result[obj_name] = {"pos": pos, "quat": quat}
            else:
                print(f"警告: 无法解析当前行格式 -> {line}")
    return result


def xyzw2wxyz(xyzw_quat: Union[List, Tuple, np.ndarray]) -> np.ndarray:
    xyzw_array = np.array(xyzw_quat)
    if xyzw_array.ndim == 2:
        return np.column_stack([xyzw_array[:, 3], xyzw_array[:, :3]])
    return np.array([xyzw_array[3], xyzw_array[0], xyzw_array[1], xyzw_array[2]])


def world_info_from_env():
    local_rank = 0
    for v in ("LOCAL_RANK", "MPI_LOCALRANKID", "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK"):
        if v in os.environ:
            local_rank = int(os.environ[v])
            break
    global_rank = 0
    for v in ("RANK", "PMI_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        if v in os.environ:
            global_rank = int(os.environ[v])
            break
    world_size = 1
    for v in ("WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        if v in os.environ:
            world_size = int(os.environ[v])
            break
    return local_rank, global_rank, world_size


def setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    # EGL uses physical device IDs, while torchrun assigns ranks within the visible list.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = visible.split(",")[local_rank].strip() if visible else str(local_rank)
    if device.isdecimal():
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", device)
    dist.init_process_group(backend="nccl")


def build_robot_state(obs, current_gripper):
    joint_pos = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
    return np.concatenate([joint_pos[:7], np.asarray([current_gripper], dtype=np.float32)], axis=0)


def prepare_observation(obs):
    full_image = get_libero_robosuite_image_3(obs)
    side_image = get_libero_robosuite_image_4(obs)
    return {"full_image": full_image, "side_image": side_image}, full_image


def load_ref_tasks_mapping(ref_tasks_json: str) -> Dict[str, str]:
    if not os.path.exists(ref_tasks_json):
        raise FileNotFoundError(f"ref_tasks.json not found: {ref_tasks_json}")
    with open(ref_tasks_json, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    if not isinstance(mapping, dict):
        raise ValueError(f"ref_tasks.json must be a dict, got {type(mapping)}")
    return mapping


def normalize_task_description(task_description: str) -> str:
    """get_robosplat_env_256 返回的 task_description 前面可能带一个空格。"""
    return task_description.lstrip(" ")


def lookup_task_paths_json(task_description: str, ref_tasks_mapping: Dict[str, str]) -> Optional[str]:
    key = normalize_task_description(task_description)
    return ref_tasks_mapping.get(key)


def _run_episode(
    model, env, task_description, initial_state, ep_len, num_steps_wait, image_dir, replay_images, context
):
    """Run one trial. A timeout is a failure. Exceptions are handled by the caller."""
    env.reset()
    obs = env.set_init_state(initial_state)
    fov_y = np.degrees(2 * np.arctan(256 / (2 * 300)))
    for camera in ("robosplatview_3", "robosplatview_4"):
        cam_id = env.sim.model.camera_name2id(camera)
        env.sim.model.cam_fovy[cam_id] = fov_y
    env.sim.forward()
    model.reset(keep_task_video=True)

    init_joint_pos = np.array([-0.0585, -0.8812, 0.0175, -2.6019, 0.0279, 1.8869, 0.7588, -1.0])
    gripper = -1.0
    current_joint_pos = build_robot_state(obs, gripper)
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(init_joint_pos)
        current_joint_pos[:7] = obs["robot0_joint_pos"]

    remaining = 0
    progress_warned = False
    for step in range(ep_len):
        observation, img = prepare_observation(obs)
        if replay_images is not None:
            replay_images.append(img)
        if remaining == 0:
            pred_chunk = np.asarray(
                model.step(
                    observation,
                    task_description,
                    step_count=step,
                    add_goal_to_prompt=True,
                    robot_state=build_robot_state(obs, gripper),
                    visualize=image_dir is not None,
                    visualize_dir=image_dir,
                ),
                dtype=np.float32,
            )
            if pred_chunk.ndim == 1:
                pred_chunk = pred_chunk[np.newaxis, :]
            if pred_chunk.ndim != 2 or not len(pred_chunk) or pred_chunk.shape[1] != 8:
                raise ValueError(f"Step {step} expected a nonempty [T,8] action, got {pred_chunk.shape}")
            if not np.isfinite(pred_chunk).all():
                raise ValueError(f"Step {step} action contains NaN or Inf")
            remaining = len(pred_chunk)
            if getattr(model, "progress_warning", None) and not progress_warned:
                logger.warning("%s step=%d %s", context, step, model.progress_warning)
                progress_warned = True
        action = pred_chunk[-remaining]
        current_joint_pos[:7] += action[:7]
        gripper = current_joint_pos[7] = action[7]
        if not np.isfinite(current_joint_pos).all():
            raise ValueError(f"Step {step} joint target contains NaN or Inf")
        obs, _, done, _ = env.step(current_joint_pos.tolist())
        remaining -= 1
        if done:
            return True
    return False


def evaluate(
    model,
    debug=False,
    num_trials_per_task=20,
    num_steps_wait=10,
    local_log_dir="/tmp/emu_task_video_human_eval",
    task_suite_name="libero_dig_seen",
    ref_tasks_json=None,
    rank=0,
    world_size=1,
    visualize_dir=DEFAULT_VISUALIZE_DIR,
    save_images=False,
):
    if not ref_tasks_json:
        raise ValueError("--ref_tasks_json is required")
    if num_trials_per_task < 1:
        raise ValueError("--num_trials_per_task must be positive")
    run_id = f"{task_suite_name}-human-ref-tasks-{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    log_dir = Path(local_log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_id}_rank{rank}.txt"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        # Include warnings from reference loading and inference in the same rank log.
        handler = logging.StreamHandler(log_file)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("EVAL_WARNING: %(message)s"))
        eval_logger = logging.getLogger("evaluation")
        simulator_logger = logging.getLogger("libero.libero.envs")
        eval_logger.addHandler(handler)
        simulator_logger.addHandler(handler)
        try:
            ref_tasks_mapping = load_ref_tasks_mapping(ref_tasks_json)
            suites = benchmark.get_benchmark_dict()
            tasks = []
            for suite_name in map(str.strip, task_suite_name.split(",")):
                if suite_name not in suites:
                    raise ValueError(f"Unknown task suite {suite_name!r}")
                suite = suites[suite_name]()
                for task_id in range(suite.n_tasks):
                    tasks.append((suite_name, suite, task_id, suite.get_task(task_id)))
            if rank == 0:
                plan = [[name, idx] for name, _, idx, task in tasks if "test" not in task.language]
                log_file.write(f"EVAL_PLAN: {json.dumps(plan)}\n")

            for global_id, (name, suite, task_id, task) in enumerate(tasks):
                if global_id % world_size != rank or "test" in task.language:
                    continue
                context = f"rank={rank} suite={name} task={task_id} ({task.language.strip()})"
                env = None
                try:
                    states = suite.get_task_init_states(task_id)
                    if len(states) < num_trials_per_task:
                        logger.warning(
                            "%s requested %d trials but only %d initial states are available",
                            context,
                            num_trials_per_task,
                            len(states),
                        )
                    env, description = get_robosplat_env_256(task)
                    description = normalize_task_description(description)
                    paths_json = lookup_task_paths_json(description, ref_tasks_mapping)
                    if not paths_json:
                        logger.warning("%s missing mapping in %s, skipping task", context, ref_tasks_json)
                        continue
                    model.reset()
                    if model.use_task_video:
                        codes = model.load_task_video_from_demo(
                            env, task_description=description, task_paths_json=paths_json, max_demo_steps=300
                        )
                        if codes is None:
                            logger.warning(
                                "%s cannot load reference from %s, skipping task", context, paths_json
                            )
                            continue
                    reference = getattr(model, "_reference_episode_dir", None)
                    logger.info("%s starting", context)
                    log_file.write(f"{context} reference={reference} task_paths_json={paths_json}\n")
                    successes = completed = 0
                    for idx in range(min(num_trials_per_task, len(states))):
                        episode = f"{context} episode={idx + 1}/{num_trials_per_task}"
                        images = [] if debug else None
                        image_dir = None
                        if save_images:
                            image_dir = os.path.join(
                                visualize_dir, f"rank_{rank}", f"task_{global_id}", f"episode_{idx + 1}"
                            )
                        try:
                            done = _run_episode(
                                model,
                                env,
                                description,
                                states[idx],
                                get_episode_length(name),
                                num_steps_wait,
                                image_dir,
                                images,
                                episode,
                            )
                        except Exception as exc:
                            logger.warning("%s aborted (%s), excluded from results", episode, exc)
                            traceback.print_exc(file=log_file)
                            continue
                        completed += 1
                        successes += int(done)
                        if images:
                            path = (
                                log_dir
                                / f"videos-{run_id}"
                                / f"{global_id}_Rank{rank}_Ep{idx + 1}_{done}.mp4"
                            )
                            try:
                                path.parent.mkdir(exist_ok=True)
                                save_rollout_video(images, str(path), fps=15)
                            except Exception as exc:
                                logger.warning("%s video save failed: %s", episode, exc)
                        status = (
                            f"{episode} success={done} task_successes={successes}/{completed} "
                            f"({successes / completed:.1%})"
                        )
                        logger.info(status)
                        log_file.write(status + "\n")
                    result = {
                        "rank": rank,
                        "suite": name,
                        "task_id": task_id,
                        "task_desc": description,
                        "task_paths_json": paths_json,
                        "reference_dir": reference,
                        "successes": successes,
                        "total": completed,
                        "success_rate": successes / completed if completed else None,
                    }
                    log_file.write(f"GLOBAL_RESULT_LOG: {json.dumps(result)}\n")
                except Exception as exc:
                    logger.warning("%s task aborted: %s", context, exc)
                    traceback.print_exc(file=log_file)
                finally:
                    if env is not None:
                        env.close()
        except Exception:
            logger.exception("rank=%d evaluation failed", rank)
            raise
        finally:
            eval_logger.removeHandler(handler)
            simulator_logger.removeHandler(handler)
            handler.close()


def build_parser():
    p = argparse.ArgumentParser(
        description="Evaluate Emu model on LIBERO with per-task human H256 reference video"
    )
    p.add_argument("--emu_hub", type=str, required=True)
    p.add_argument("--vq_hub", type=str, default="checkpoints/Emu3-Stage1")
    p.add_argument("--vision_hub", type=str, default="checkpoints/Emu3_VisionTokenizer")
    p.add_argument("--task_suite_name", type=str, default="libero_dig_seen")
    p.add_argument("--num_trials_per_task", type=int, default=20)
    p.add_argument("--num_steps_wait", type=int, default=10)
    p.add_argument("--log_dir", type=str, default=None)
    p.add_argument("--cache_root", type=str, default=None)
    p.add_argument("--visualize_dir", type=str, default=DEFAULT_VISUALIZE_DIR)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--save_videos",
        "--debug",
        dest="debug",
        action="store_true",
        help="Save one rollout MP4 per completed episode.",
    )
    p.add_argument("--save_images", action="store_true", help="Save observation and reference PNGs.")
    p.add_argument("--verbose", action="store_true", help="Print detailed inference diagnostics.")
    p.add_argument("--no_nccl", action="store_true")
    p.add_argument("--device_id", type=int, default=0)
    p.add_argument("--use_task_video", action="store_true")
    p.add_argument(
        "--joint_action_mapping_path",
        type=str,
        default="data/joint_action_mapping/robosuite_only_pick_0530_joint_action_mapping.json",
    )
    p.add_argument(
        "--action_norm_json",
        type=str,
        default="data/normalized/robosuite_only_pick_0530_normalized.json",
        help="Path to delta_joint_pos norm stats JSON (min/delta) for action denormalization.",
    )
    p.add_argument("--task_video_resize", type=int, nargs=2, default=[128, 128])
    p.add_argument("--action_dim", type=int, default=8)
    p.add_argument("--diffusion_steps", type=int, default=20)
    p.add_argument("--predict_type", type=str, default=None, choices=["aligned", "lagged"])
    p.add_argument("--views", type=str, nargs="+", default=["full_image", "side_image"])
    p.add_argument("--agent_obs_keys", type=str, nargs="+", default=["full_image", "side_image"])
    p.add_argument(
        "--ref_tasks_json",
        type=str,
        required=True,
        help="JSON mapping task_description -> task_paths_json path",
    )
    p.add_argument("--ref_action_frames", type=int, default=15)
    p.add_argument("--require_h256", action="store_true", default=True)
    p.add_argument("--no_require_h256", action="store_false", dest="require_h256")
    return p


def main(args=None):
    args = build_parser().parse_args(args=args)
    logging.getLogger("evaluation").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if args.verbose:
        logging.getLogger("libero.libero.envs").setLevel(logging.DEBUG)
    seed_everything(args.seed)
    if args.no_nccl:
        local_rank, rank, world_size = 0, 0, 1
        device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
    else:
        setup()
        local_rank, rank, world_size = world_info_from_env()
        device = torch.device(f"cuda:{local_rank}")
    local_log_dir = (
        args.log_dir or args.cache_root or os.path.join(os.getcwd(), "logs", "emu_task_video_human_eval")
    )
    model = EmuVLAModelWithTaskVideoHuman(
        emu_hub=args.emu_hub,
        vq_hub=args.vq_hub,
        vision_hub=args.vision_hub,
        device=str(device),
        dataset_name=None,
        views=args.views,
        agent_obs_keys=args.agent_obs_keys,
        task_video_resize_shape=tuple(args.task_video_resize),
        predict_type=args.predict_type,
        use_task_video=args.use_task_video,
        flip_gripper=False,
        action_dim=args.action_dim,
        use_action_expert=True,
        use_map_decoder=False,
        diffusion_steps=args.diffusion_steps,
        joint_action_mapping_path=args.joint_action_mapping_path,
        action_norm_json_path=args.action_norm_json,
        ref_action_frames=args.ref_action_frames,
        require_h256=args.require_h256,
    )
    evaluate(
        model,
        debug=args.debug,
        save_images=args.save_images,
        num_trials_per_task=args.num_trials_per_task,
        num_steps_wait=args.num_steps_wait,
        local_log_dir=local_log_dir,
        task_suite_name=args.task_suite_name,
        ref_tasks_json=args.ref_tasks_json,
        rank=rank,
        world_size=world_size,
        visualize_dir=args.visualize_dir,
    )


if __name__ == "__main__":
    main()
