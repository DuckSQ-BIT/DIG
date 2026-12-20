"""
Real-robot model wrapper for open-loop evaluation.

Subclasses EmuVLAModel from the LIBERO eval with the following overrides:
  1. __init__             — skips HDF5 open and norm_stats JSON read;
                           loads action/joint norms from tools.joint_action_mapping_norms
                           (same joint_action_mapping JSON as training)
  2. action_dim           — default 14 (dual-arm); pass 7 for single-arm (e.g. LIBERO)
  3. load_task_video_paths — per-episode task_paths.json ({"same": [...]})
                             instead of HDF5; mirrors datasets.py lines 1462-1500
  4. unormalize_action    — inverse norm using norm_low / norm_high from mapping
  5. step                 — parent `EmuVLAModel.step` validates/normalizes robot_state;
                            override restores continuous gripper when needed
  6. collect_real_model_build_args / dump_real_model_build_args — constructor kwargs
     single-source for both build_real_model and log_dir/model_build_<timestamp>.json
"""

import json
import logging
import os
import random
import numpy as np
import sys

from transformers import GenerationConfig

# ---------------------------------------------------------------------------
# Path setup — add repo root and reference libero eval dir to sys.path
# ---------------------------------------------------------------------------
from evaluation.base import EmuVLAModel  # noqa: E402
from tools.hit_data import local_hit_path
from models.constants import (                # noqa: E402
    ACTION_PADDING,
    TASK_MAX_FRAMES,
    SAMPLING_INTERVAL_MAX_MULT,
)
from scipy.spatial.transform import Rotation as _SciRot  # noqa: E402
from tools.joint_action_mapping_norms import (  # noqa: E402
    load_action_norm_bounds,
    load_joint_action_mapping_cache,
    get_default_mapping_entry,
    parse_field_norms,
    load_joint_norm_min_delta,
)


# _ROBOSUITE_ACTION_NORM_JSON = "data/normalized/robosuite_normalized.json"
_ROBOSUITE_ACTION_NORM_JSON = "data/normalized/robosuite_only_pick_0530_normalized.json"


logger = logging.getLogger(__name__)


def _load_action_norm_bounds_from_stats_json(dataset_name, json_path):
    if not os.path.exists(json_path):
        return None, None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        stats = (payload.get("norm_stats") or {}).get(dataset_name)
        if not stats:
            return None, None
        min_v = np.asarray(stats["min"], dtype=np.float32)
        delta_v = np.asarray(stats["delta"], dtype=np.float32)
        if min_v.shape != delta_v.shape:
            raise ValueError(
                f"stats shape mismatch for dataset={dataset_name!r}: "
                f"min {min_v.shape} vs delta {delta_v.shape}"
            )
        return min_v, (min_v + delta_v).astype(np.float32)
    except Exception as exc:
        logger.warning(
            "[EmuVLARealModel] Failed to load action norm stats from %s: %s",
            json_path,
            exc,
        )
        return None, None


class EmuVLARealModel(EmuVLAModel):
    """
    EmuVLAModel adapted for real-robot open-loop evaluation.

    Inherits all inference helpers (preprocess, step body, format_video_prompt,
    get_task_video_window, etc.) unchanged.  Only the setup and two I/O
    methods are overridden.
    """

    def __init__(
        self,
        emu_hub,
        vq_hub,
        vision_hub,
        device,
        dataset_name="Robochallenge_x2",
        views=None,
        agent_obs_keys=None,
        task_video_resize_shape=(128, 128),
        predict_type=None,   # None → auto-read from checkpoint config.sequence_order
        use_task_video=True,
        flip_gripper=False,
        action_dim=14,
        use_action_expert=True,
        use_map_decoder=True,
        diffusion_steps=20,
        joint_action_mapping_dir="data/joint_action_mapping",
        action_norm_json_path=None,
    ):
        # Default views for the X2 real-robot dataset
        assert views is not None
        
        if agent_obs_keys is None:
            agent_obs_keys = views

        # ----------------------------------------------------------------
        # Replicate parent __init__ without:
        #   - norm_stats JSON read (lines 88-96)
        #   - h5py.File open      (line 103)
        # ----------------------------------------------------------------
        self.emu_hub   = emu_hub
        self.vq_hub    = vq_hub
        self.vision_hub = vision_hub
        self.device    = device

        # Hard-coded hyper-parameters (same as parent)
        self.window_size          = 3
        self.predict_action_frames = 10
        self.context_frames       = 1
        self.predict_frames       = 1
        self.action_dim           = int(action_dim)
        self.use_fast             = True
        self.use_one_step         = False
        self.eoa_token_id         = 151845
        self.use_cot              = False
        self.action_padding       = ACTION_PADDING
        self.video_mode           = True
        self.use_action_expert    = bool(use_action_expert)
        self.use_map_decoder      = bool(use_map_decoder)
        self.diffusion_steps      = int(diffusion_steps)

        self._predict_type_arg = predict_type   # defer resolution to after model load
        self.use_task_video  = use_task_video
        self.flip_gripper    = flip_gripper

        self.views               = views
        self.task_video_resize_shape = task_video_resize_shape
        self.agent_obs_keys      = agent_obs_keys

        # ---- Load model / tokenizers (parent init_config) ----
        # Must happen before reading model.config for use_6d_rotation etc.
        self.init_config(device=device)
        self.image_processor.min_pixels = 112 * 112  # matches IMAGE_MIN_PIXELS

        # ---- Override image pixel sizes from checkpoint config if present ----
        # Mirrors EmuVLAModel base class logic (that class is not called via super().__init__).
        _cfg_task_px = getattr(self.model.config, "task_video_pixels", None)
        if _cfg_task_px is not None:
            _side = int(_cfg_task_px ** 0.5)
            self.task_video_resize_shape = (_side, _side)
        else:
            logger.warning(
                "[EmuVLARealModel] task_video_pixels not found in checkpoint config; "
                "keeping constructor arg task_video_resize_shape=%s. "
                "Ensure --task_video_pixels matches the training run.",
                self.task_video_resize_shape,
            )

        _cfg_agent_px = getattr(self.model.config, "agent_image_pixels", None)
        if _cfg_agent_px is not None:
            self.agent_image_pixels = int(_cfg_agent_px)
        else:
            logger.warning(
                "[EmuVLARealModel] agent_image_pixels not found in checkpoint config. "
                "Ensure --resize_size (or equivalent) matches the training run."
            )
            self.agent_image_pixels = None

        # ---- Read training flags from checkpoint config ----
        self.use_6d_rotation     = bool(getattr(self.model.config, 'use_6d_rotation',     False))
        self.use_relative_action = bool(getattr(self.model.config, 'use_relative_action', False))
        self.dataset_name        = dataset_name
        self.joint_action_mapping_dir = joint_action_mapping_dir

        _fps = getattr(self.model.config, "dataset_fps", None)
        if not isinstance(_fps, dict):
            _fps = {}
        if self.dataset_name in _fps:
            self.predict_action_frames = int(_fps[self.dataset_name])
        else:
            _af = getattr(self.model.config, "action_frames", None)
            if _af is not None:
                logger.warning(
                    "[EmuVLARealModel] dataset_name=%r not in checkpoint dataset_fps; "
                    "using config.action_frames=%s for predict_action_frames.",
                    self.dataset_name,
                    _af,
                )
                self.predict_action_frames = int(_af)
            else:
                logger.warning(
                    "[EmuVLARealModel] dataset_name=%r not in dataset_fps and no "
                    "config.action_frames; keeping predict_action_frames=%s.",
                    self.dataset_name,
                    self.predict_action_frames,
                )

        # ---- norm_low / norm_high ----
        # For robosuite delta_joint_pos training, prefer the explicit normalized
        # stats JSON (min=q0.1, delta=q99.9-q0.1) so action_dim stays 8.
        # Fall back to the original joint_action_mapping-based logic otherwise.
        _ds_factor = int(
            (getattr(self.model.config, "action_downsample_factor", {}) or {}).get(
                self.dataset_name, 1
            )
        )
        self.norm_low, self.norm_high = (None, None)
        _action_norm_json = action_norm_json_path or _ROBOSUITE_ACTION_NORM_JSON
        # if self.dataset_name == "robosuite":
        # if self.dataset_name in ("robosuite", "robosuite_only_pick_0530"):
        if "robosuite" in self.dataset_name or "robosplat" in self.dataset_name:
            self.norm_low, self.norm_high = _load_action_norm_bounds_from_stats_json(
                self.dataset_name,
                _action_norm_json,
            )
            if self.norm_low is not None:
                logger.debug(
                    "[EmuVLARealModel] Loaded robosuite action norm bounds from %s",
                    _action_norm_json,
                )

        if self.norm_low is None or self.norm_high is None:
            if action_norm_json_path:
                logger.warning("No usable action statistics for %s in %s, falling back to joint mapping",
                               self.dataset_name, action_norm_json_path)
            self.norm_low, self.norm_high = load_action_norm_bounds(
                self.dataset_name,
                self.joint_action_mapping_dir,
                use_6d_rotation=self.use_6d_rotation,
                use_relative_action=self.use_relative_action,
                ds_factor=_ds_factor,
            )
        if len(self.norm_low) != self.action_dim:
            raise ValueError(
                f"[EmuVLARealModel] norm dim={len(self.norm_low)} != action_dim={self.action_dim}. "
                f"Check dataset_name={self.dataset_name!r}, use_relative_action={self.use_relative_action}, "
                f"use_6d_rotation={self.use_6d_rotation}."
            )

        # ---- col_map for 6D rotation inverse conversion ----
        # Mirrors _load_episode_raw in training/dataset.py.
        # Used by _decode_6d_to_euler to locate *_rotation fields in the action vector.
        self._action_col_map = None  # {key: (start_col, dim)} — only built when use_6d_rotation=True
        if self.use_6d_rotation:
            _cache   = load_joint_action_mapping_cache(self.joint_action_mapping_dir)
            _mapping = _cache.get(self.dataset_name)
            if not _mapping:
                logger.warning(
                    "[EmuVLARealModel] use_6d_rotation=True but no mapping for dataset '%s'; "
                    "6D→Euler conversion will be skipped.",
                    self.dataset_name,
                )
            else:
                _entry       = get_default_mapping_entry(_mapping)
                _action_keys = _entry.get('action_keys', [])
                _nmd         = _entry['norm_min_delta']
                _col_map     = {}
                _col_offset  = 0
                for _key in _action_keys:
                    if _key.endswith("_rotation"):
                        _dim = 6   # use_6d_rotation=True expands rotation to 6D
                    else:
                        _mn, _ = parse_field_norms(_key, _nmd)
                        _dim   = len(_mn)
                    _col_map[_key] = (_col_offset, _dim)
                    _col_offset += _dim
                self._action_col_map = _col_map
                logger.debug("[EmuVLARealModel] action col_map: %s", self._action_col_map)

        # ---- Reconcile action-expert flags with loaded model config ----
        # The CLI may request use_map_decoder=True even though the checkpoint was
        # trained with use_map_decoder=False (flow-matching).  Silently proceeding
        # would cause AttributeError on model.map_action_decoder at inference time.
        # Detect the mismatch here and override with a loud warning (Rule 3).
        loaded_use_map_decoder = getattr(self.model.config, 'use_map_decoder', False)
        loaded_action_experts  = getattr(self.model.config, 'action_experts',  False)

        # ---- Read joints/state conditioning from checkpoint config ----
        # Mirrors what EmuVLAModel.__init__ does; ensures train/eval consistency.
        self.joints          = bool(getattr(self.model.config, 'use_state', False))
        self.joints_num_bins = 192   # <|extra_0|> .. <|extra_191|>
        self.state_dim       = int(getattr(self.model.config, 'state_dim', 0))
        # Read action_expert_type from checkpoint config for correct dispatch in step().
        # Defaults to 'flow_matching' for backward compatibility with older checkpoints.
        self.action_expert_type = getattr(self.model.config, 'action_expert_type', 'flow_matching')
        self.use_indicator_prompt = bool(
            getattr(self.model.config, "use_indicator_prompt", False)
        )

        # Resolve predict_type: CLI override wins; otherwise read from checkpoint config.
        _pt_arg = self._predict_type_arg
        if _pt_arg is None:
            _cfg_seq = getattr(self.model.config, 'sequence_order', None)
            if _cfg_seq is not None:
                _pt_arg = _cfg_seq
                logger.debug(
                    "[EmuVLARealModel] predict_type loaded from checkpoint config: %s", _pt_arg
                )
            else:
                _pt_arg = 'aligned'
                logger.warning(
                    "[EmuVLARealModel] sequence_order not found in checkpoint config; "
                    "defaulting to 'aligned'. Ensure this matches the training run."
                )
        assert _pt_arg in ('aligned', 'lagged'), \
            f"predict_type must be 'aligned' or 'lagged', got {_pt_arg!r}"
        self.predict_type = _pt_arg

        # next_special: read from checkpoint config; enables fast prefill at inference.
        # Backward compat: treat bool True as "special", bool False as None.
        _ns_raw = getattr(self.model.config, 'next_special', None)
        if _ns_raw is True:  _ns_raw = "special"
        if _ns_raw is False: _ns_raw = None
        self.next_special = _ns_raw   # str: None | "special" | "current"
        _next_obs_token_id = int(getattr(self.model.config, 'next_obs_token_id', 151848))
        _offset = _next_obs_token_id - 151646  # SPECIAL_START_ID = 151643
        self.next_obs_token_str = f"<|extra_{_offset}|>"   # → "<|extra_202|>"
        if self.next_special in ("special", "current"):
            assert self.predict_type == 'lagged', (
                f"next_special={self.next_special!r} requires predict_type='lagged', "
                f"got predict_type={self.predict_type!r}"
            )
            logger.debug(
                "[EmuVLARealModel] next_special=%r: next_obs positions will be prefilled at inference.",
                self.next_special,
            )

        # Joint norm min/delta for raw robot_state → [-1,1] (same as training _load_action_and_joint)
        self.joint_norm_min, self.joint_norm_delta = load_joint_norm_min_delta(
            self.dataset_name,
            self.joint_action_mapping_dir,
        )
        if self.state_dim > 0:
            if self.joint_norm_min is None or len(self.joint_norm_min) != self.state_dim:
                raise RuntimeError(
                    f"[EmuVLARealModel] state_dim={self.state_dim} but joint norm vectors "
                    f"are missing or have length {0 if self.joint_norm_min is None else len(self.joint_norm_min)}. "
                    f"Check joint_keys in joint_action_mapping for dataset '{self.dataset_name}'."
                )
        if self.joints:
            if self.joint_norm_min is None or self.joint_norm_delta is None:
                raise RuntimeError(
                    "[EmuVLARealModel] joint norm stats missing but use_state=True; "
                    "cannot normalize robot_state (parent EmuVLAModel.step)."
                )

        if self.use_map_decoder and not loaded_use_map_decoder:
            logger.warning(
                "[EmuVLARealModel] use_map_decoder=True was requested but the loaded "
                "checkpoint has use_map_decoder=False (model was trained with "
                "flow-matching, not MAP decoder). "
                "Overriding use_map_decoder=False to match the checkpoint."
            )
            self.use_map_decoder = False

        if self.use_action_expert and not loaded_action_experts and not loaded_use_map_decoder:
            logger.warning(
                "[EmuVLARealModel] use_action_expert=True was requested but the loaded "
                "checkpoint has action_experts=False and use_map_decoder=False. "
                "Overriding use_action_expert=False — will fall back to FAST token-decode."
            )
            self.use_action_expert = False

        # Mirror flow-matching flag: action_experts=True in config → use flow-matching path
        if loaded_action_experts and not loaded_use_map_decoder:
            # Checkpoint uses flow-matching; ensure the wrapper reflects this.
            if not self.use_action_expert:
                logger.warning(
                    "[EmuVLARealModel] Loaded checkpoint has action_experts=True "
                    "(flow-matching) but use_action_expert=False was requested. "
                    "Overriding use_action_expert=True to match the checkpoint."
                )
                self.use_action_expert = True

        # ---- Task-video state (no HDF5) ----
        self.visual_token_pattern = "<|visual token {token_id:0>6d}|>"

        # Resolve task_max_frames (mirrors parent logic)
        if isinstance(TASK_MAX_FRAMES, dict):
            n_views = len(self.views)
            entry = TASK_MAX_FRAMES.get(
                n_views,
                max(TASK_MAX_FRAMES.values(), key=lambda v: max(v))
            )
            self.task_max_frames = max(entry) if isinstance(entry, (list, tuple)) else int(entry)
        elif isinstance(TASK_MAX_FRAMES, (list, tuple)):
            self.task_max_frames = max(TASK_MAX_FRAMES)
        else:
            self.task_max_frames = int(TASK_MAX_FRAMES)

        self.current_task_views      = None
        self.current_goal            = None
        self.task_video_loaded       = False
        self.task_prompt             = ""
        self.predicted_task_frame_idx = None
        self.task_total_frames       = None
        self.current_sampled_indices = None
        self._current_reference_episode_dir = None
        self._loaded_episode_dir = None

        # ---- Cache for gripper flip undo ----
        self._cached_raw_action = None

        # ---- Generation config (same as parent) ----
        self.kwargs = dict(mode="VLA", padding="longest")
        if self.use_fast:
            self.GENERATION_CONFIG = GenerationConfig(
                pad_token_id=self.model.config.pad_token_id,
                bos_token_id=self.model.config.bos_token_id,
                eos_token_id=self.eoa_token_id,
                do_sample=False,
            )
        else:
            self.GENERATION_CONFIG = GenerationConfig(
                use_cache=True,
                eos_token_id=self.model.config.eos_token_id,
                pad_token_id=self.model.config.pad_token_id,
                max_new_tokens=800,
                do_sample=True,
                top_k=2048,
                temperature=0.8,
            )

    # ------------------------------------------------------------------
    # 6D rotation inverse conversion helper
    # ------------------------------------------------------------------
    def _decode_6d_to_euler(self, action: np.ndarray) -> np.ndarray:
        """
        将 6D rotation 字段（SO(3) 前两列 [c0, c1]）逆变换为 Euler ZYX [roll, pitch, yaw]。

        Input:  action [D_6d] 或 [T, D_6d]   (6D rotation 模式下经过反归一化的原始值)
        Output: action [D_euler] 或 [T, D_euler]  (每个 *_rotation 字段从 6D 收缩为 3D)

        Gram-Schmidt 正交化保证数值稳定，允许模型输出与严格正交矩阵之间存在轻微偏差。
        使用 self._action_col_map 定位每个 *_rotation 字段的起始列。
        """
        assert self._action_col_map is not None, (
            "_decode_6d_to_euler called but _action_col_map is None"
        )

        batched = action.ndim > 1
        if not batched:
            action = action[None]   # → [1, D]

        sorted_keys = sorted(self._action_col_map.items(), key=lambda kv: kv[1][0])
        n_rot6d = sum(1 for k, (_, d) in sorted_keys if k.endswith("_rotation") and d == 6)
        D_out   = action.shape[1] - 3 * n_rot6d
        out     = np.empty((action.shape[0], D_out), dtype=np.float32)
        out_ptr = 0

        for key, (start, dim) in sorted_keys:
            if key.endswith("_rotation") and dim == 6:
                # [col0 (3D), col1 (3D)] → Gram-Schmidt → SO(3) → Euler ZYX → [roll, pitch, yaw]
                block = action[:, start:start + 6].astype(np.float64)
                a_col = block[:, 0:3]
                b_col = block[:, 3:6]
                a_col = a_col / np.linalg.norm(a_col, axis=-1, keepdims=True).clip(min=1e-8)
                b_col = b_col - (b_col * a_col).sum(-1, keepdims=True) * a_col
                b_col = b_col / np.linalg.norm(b_col, axis=-1, keepdims=True).clip(min=1e-8)
                c_col = np.cross(a_col, b_col)
                R = np.stack([a_col, b_col, c_col], axis=-1)   # [T, 3, 3]
                euler_zyx = _SciRot.from_matrix(
                    R.reshape(-1, 3, 3)
                ).as_euler("ZYX")                              # [T, 3] = [yaw, pitch, roll]
                out[:, out_ptr:out_ptr + 3] = euler_zyx[:, ::-1].astype(np.float32)  # → [roll, pitch, yaw]
                out_ptr += 3
            else:
                out[:, out_ptr:out_ptr + dim] = action[:, start:start + dim]
                out_ptr += dim

        if not batched:
            out = out[0]
        return out

    # ------------------------------------------------------------------
    # Override: normalization — inverse of 2*(raw-min)/delta - 1
    # ------------------------------------------------------------------
    def unormalize_action(self, action: np.ndarray) -> np.ndarray:
        """
        raw = 0.5 * (normed + 1) * norm_delta + norm_min

        When use_6d_rotation=True, 6D rotation dims have norm_low=-1, norm_high=1,
        so the unnormalization is a passthrough (normed → raw as-is).
        _decode_6d_to_euler then converts the 6D columns back to Euler ZYX [roll, pitch, yaw],
        shrinking the action from D_6d to D_euler before caching.

        Caches the result before parent applies the binary gripper flip,
        so step() can restore the continuous gripper value if needed.
        The gripper is always the last column — valid both before and after 6D conversion.
        """
        raw = 0.5 * (action + 1) * (self.norm_high - self.norm_low) + self.norm_low

        # 6D rotation → Euler ZYX（实机驱动期望 Euler [roll, pitch, yaw] 格式）
        if self.use_6d_rotation and self._action_col_map is not None:
            raw = self._decode_6d_to_euler(raw)

        self._cached_raw_action = raw.copy()
        return raw

    # ------------------------------------------------------------------
    # Override: step — optionally undo the binary gripper flip
    # ------------------------------------------------------------------
    def step(self, image, goal, **kwargs):
        """
        Parent `EmuVLAModel.step` validates robot_state and maps raw joints to [-1,1]
        when joint_norm_min / joint_norm_delta are set. Then restores continuous gripper
        when flip_gripper=False.

        Parent applies:  action[..., -1] = where(action[..., -1] > 0, 1, -1)
        which forces the last channel to binary {-1, 1}.  For real-robot
        evaluation, the gripper is a continuous position and should not be
        clamped.
        """
        episode_dir = kwargs.get("episode_dir")
        step_count = kwargs.get("step_count")
        if episode_dir is not None and episode_dir != self._loaded_episode_dir:
            self.current_task_views = None
            self.current_goal = None
            self.task_video_loaded = False
            self.task_prompt = ""
            self.predicted_task_frame_idx = None
            self.task_total_frames = None
            self.current_sampled_indices = None
            self._current_reference_episode_dir = None
            self._loaded_episode_dir = episode_dir
            print(f"[TaskVideo] new episode: {os.path.basename(episode_dir.rstrip(os.sep))}")

        action_pred = super().step(image, goal, **kwargs)

        if self.use_task_video:
            logger.debug("Step %s reference indices=%s next frame=%s",
                         step_count, self.current_sampled_indices, self.predicted_task_frame_idx)

        # forward_action mode returns a dict {tau_key: np.ndarray}; gripper-flip
        # does not apply (unormalize_action was already called per-tau in parent).
        if isinstance(action_pred, dict):
            return action_pred

        if not self.flip_gripper and self._cached_raw_action is not None:
            # _cached_raw_action: [T, action_dim]  (pre-flip, full chunk)
            # action_pred:        [k, action_dim]  (k ≤ T, after use_one_step slice)
            action_pred = action_pred.copy()
            k = action_pred.shape[0]
            action_pred[:, -1] = self._cached_raw_action[:k, -1]

        return action_pred

    # ------------------------------------------------------------------
    # Override: task video path lookup via per-episode task_paths.json
    # ------------------------------------------------------------------
    def load_task_video_paths(self, episode_dir: str):
        """
        Load and VQ-tokenize task video frames for one episode.

        Replaces the parent's HDF5 lookup with a per-episode task_paths.json
        (format: {"same": ["/path/to/peer_ep1", ...]}), exactly mirroring
        datasets.py:load_task_video_frames lines 1462-1500.

        Args:
            episode_dir: Directory of the current evaluation episode.

        Returns:
            list[Tensor[N, H', W'] | None] per view, or None on failure.
        """
        import torch

        # ---- 1. Locate task_paths.json (episode_dir or one level up) ----
        episode_dir = local_hit_path(episode_dir)
        json_path = os.path.join(episode_dir, "task_paths.json")
        if not os.path.exists(json_path):
            json_path = os.path.join(os.path.dirname(episode_dir), "task_paths.json")
        if not os.path.exists(json_path):
            print(f"[EmuVLARealModel] task_paths.json not found for {episode_dir}")
            return None

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                task_data = json.load(f)
        except Exception as e:
            print(f"[EmuVLARealModel] Failed to read {json_path}: {e}")
            return None

        # ---- 2. Pick one peer episode from {"same": [...]} and keep it fixed ----
        candidates = [local_hit_path(path) for path in task_data.get("same", [])]
        if not candidates:
            print(f"[EmuVLARealModel] 'same' list empty in {json_path}")
            return None

        # Keep one reference episode fixed for the whole current rollout.
        # The per-step frame selection remains dynamic via parent step():
        # model predicts "next x" -> sampled idx -> absolute frame -> next window center.
        if getattr(self, "_current_reference_episode_dir", None) in candidates:
            base_path = self._current_reference_episode_dir
        else:
            base_path = random.choice(candidates)
            self._current_reference_episode_dir = base_path
            print(
                f"[TaskVideo] selected reference: "
                f"{os.path.basename(base_path.rstrip(os.sep))}"
            )

        if not os.path.exists(base_path):
            print(f"[EmuVLARealModel] Peer path not found: {base_path}")
            return None

        print(f"[EmuVLARealModel] Task video base path: {base_path}")

        # ---- 3. Tokenize frames — reuse parent helpers ----
        resize_pixels = self.task_video_resize_shape[0] * self.task_video_resize_shape[1]
        views_codes = []
        ref_len = None

        for view in self.views:
            files = self._get_files_for_view(base_path, view)
            if not files:
                print(f"[EmuVLARealModel] No files for view '{view}' in {base_path}")
                views_codes.append(None)
                continue

            if ref_len is None:
                ref_len = len(files)
            elif len(files) != ref_len:
                print(
                    f"[EmuVLARealModel] Frame count mismatch for view '{view}': "
                    f"expected {ref_len}, got {len(files)}. Skipping view."
                )
                views_codes.append(None)
                continue

            pil_frames = self._load_raw_frames_for_view(files, resize_pixels)
            if not pil_frames:
                print(f"[EmuVLARealModel] Failed to load frames for view '{view}'")
                views_codes.append(None)
                continue

            print(
                f"[EmuVLARealModel] View '{view}': {len(pil_frames)} frames, "
                f"size={pil_frames[0].size}"
            )

            batch_size = 16
            code_chunks = []
            with torch.no_grad():
                for start in range(0, len(pil_frames), batch_size):
                    batch_pil = pil_frames[start : start + batch_size]
                    pixel_values = self.image_processor(
                        batch_pil, return_tensors="pt"
                    )["pixel_values"].to(self.device, dtype=torch.float32)
                    codes = self.image_tokenizer.encode(pixel_values)
                    code_chunks.append(codes.cpu())

            view_codes = torch.cat(code_chunks, dim=0)  # [N, H', W']
            print(f"[EmuVLARealModel] View '{view}': codes {tuple(view_codes.shape)}")
            views_codes.append(view_codes)

        if all(v is None for v in views_codes):
            print(f"[EmuVLARealModel] All views failed for {episode_dir}")
            return None

        return views_codes


# ---------------------------------------------------------------------------
# Convenience factory + model-wrapper snapshot
# ---------------------------------------------------------------------------
def collect_real_model_build_args(args) -> dict:
    """
    Constructor kwargs for EmuVLARealModel, excluding runtime-only `device`.

    This is the single source of truth for both:
      1) build_real_model(...)
      2) the saved model_build*.json snapshot

    When EmuVLARealModel gains new constructor knobs wired from CLI, extend this
    function and build_real_model will automatically stay in sync.
    """
    return {
        "emu_hub": args.emu_hub,
        "vq_hub": args.vq_hub,
        "vision_hub": args.vision_hub,
        "dataset_name": args.dataset_name,
        "views": list(args.views) if args.views is not None else None,
        "agent_obs_keys": list(args.agent_obs_keys) if args.agent_obs_keys is not None else None,
        "task_video_resize_shape": tuple(args.task_video_resize),
        "predict_type": args.predict_type,
        "use_task_video": not args.no_task_video,
        "flip_gripper": bool(args.flip_gripper),
        "action_dim": int(args.action_dim),
        "use_action_expert": bool(args.use_action_expert),
        "use_map_decoder": bool(args.use_map_decoder),
        "diffusion_steps": int(args.diffusion_steps),
        "joint_action_mapping_dir": args.joint_action_mapping_dir,
    }


def dump_real_model_build_args(args, path: str) -> None:
    """Write EmuVLARealModel constructor kwargs to JSON (UTF-8, indented)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = collect_real_model_build_args(args)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def build_real_model(args, device):
    """Build EmuVLARealModel from parsed CLI args."""
    build_kwargs = collect_real_model_build_args(args)
    return EmuVLARealModel(device=device, **build_kwargs)
