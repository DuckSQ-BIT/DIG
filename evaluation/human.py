"""
Load human demonstrations for DIG evaluation on HIT-Bench.

Choose a single H256 demonstration per task from the mapping's same-task
list. Skip missing views and use ref_action_frames for the reference window.
"""

import json
import logging
import os
import random
from typing import Optional, Tuple

import torch

from evaluation.simulation import EmuVLAModelWithTaskVideo
from tools.hit_data import local_hit_path

logger = logging.getLogger(__name__)

H256_MARKER = "H256"


class EmuVLAModelWithTaskVideoHuman(EmuVLAModelWithTaskVideo):
    def __init__(
        self,
        emu_hub: str,
        vq_hub: str,
        vision_hub: str,
        device: str,
        dataset_name: Optional[str] = None,
        views=None,
        agent_obs_keys=None,
        task_video_resize_shape: Tuple[int, int] = (128, 128),
        predict_type: Optional[str] = None,
        use_task_video: bool = True,
        flip_gripper: bool = False,
        action_dim: int = 8,
        use_action_expert: bool = True,
        use_map_decoder: bool = False,
        diffusion_steps: int = 20,
        joint_action_mapping_path: str = (
            "data/joint_action_mapping/robosuite_only_pick_0530_joint_action_mapping.json"
        ),
        action_norm_json_path: Optional[str] = None,
        ref_action_frames: Optional[int] = None,
        require_h256: bool = True,
    ):
        super().__init__(
            emu_hub=emu_hub,
            vq_hub=vq_hub,
            vision_hub=vision_hub,
            device=device,
            dataset_name=dataset_name,
            views=views,
            agent_obs_keys=agent_obs_keys,
            task_video_resize_shape=task_video_resize_shape,
            predict_type=predict_type,
            use_task_video=use_task_video,
            flip_gripper=flip_gripper,
            action_dim=action_dim,
            use_action_expert=use_action_expert,
            use_map_decoder=use_map_decoder,
            diffusion_steps=diffusion_steps,
            joint_action_mapping_path=joint_action_mapping_path,
            action_norm_json_path=action_norm_json_path,
        )

        self.require_h256 = require_h256
        cfg_ref = getattr(self.model.config, "ref_action_frames", None)
        if ref_action_frames is not None:
            self.ref_action_frames = int(ref_action_frames)
            if cfg_ref is not None and self.ref_action_frames != int(cfg_ref):
                logger.warning("Reference stride %d overrides checkpoint stride %s",
                               self.ref_action_frames, cfg_ref)
        elif cfg_ref is not None:
            self.ref_action_frames = int(cfg_ref)
            logger.debug(
                "[EmuVLAModelWithTaskVideoHuman] ref_action_frames=%s from checkpoint config",
                self.ref_action_frames,
            )
        else:
            self.ref_action_frames = int(getattr(self.model.config, "action_frames", 10) or 10)
            logger.warning(
                "[EmuVLAModelWithTaskVideoHuman] ref_action_frames not in config; "
                "falling back to action_frames=%s",
                self.ref_action_frames,
            )

        if self.ref_action_frames <= 0:
            raise ValueError("ref_action_frames must be positive")

    def _filter_h256_candidates(self, candidates):
        if not self.require_h256:
            return list(candidates)
        return [p for p in candidates if H256_MARKER in p]

    def _load_reference_task_video(self, reference_dir: str, task_description: str):
        resize_pixels = self.task_video_resize_shape[0] * self.task_video_resize_shape[1]
        views_codes = []
        ref_len = None
        loaded_view_keys = []

        for obs_key in self.agent_obs_keys:
            files = self._get_reference_files_for_view(reference_dir, obs_key)
            if not files:
                # Human demonstrations commonly have no side camera.
                if obs_key != "side_image":
                    logger.warning("Missing reference view %s in %s", obs_key, reference_dir)
                views_codes.append(None)
                continue

            if ref_len is None:
                ref_len = len(files)
            elif len(files) != ref_len:
                logger.warning(
                    "[EmuVLAModelWithTaskVideoHuman] frame count mismatch for %r: "
                    "expected %s, got %s; skipping this view.",
                    obs_key,
                    ref_len,
                    len(files),
                )
                views_codes.append(None)
                continue

            from PIL import Image

            try:
                from transformers.models.emu3.image_processing_emu3visionvq import smart_resize
            except ImportError:
                from emu3.tokenizer.image_processing_emu3visionvq import smart_resize  # type: ignore

            pil_frames = []
            for file_path in files:
                frame = Image.open(file_path).convert("RGB")
                orig_w, orig_h = frame.size
                h_target, w_target = smart_resize(
                    orig_h,
                    orig_w,
                    factor=8,
                    min_pixels=resize_pixels,
                    max_pixels=resize_pixels,
                )
                pil_frames.append(frame.resize((w_target, h_target)))

            code_chunks = []
            batch_size = 16
            with torch.no_grad():
                for start in range(0, len(pil_frames), batch_size):
                    batch_pil = pil_frames[start : start + batch_size]
                    pixel_values = self.image_processor(
                        batch_pil, return_tensors="pt"
                    )["pixel_values"].to(self.device, dtype=torch.float32)
                    codes = self.image_tokenizer.encode(pixel_values)
                    code_chunks.append(codes.cpu())
            views_codes.append(torch.cat(code_chunks, dim=0))
            loaded_view_keys.append(obs_key)

        if all(v is None for v in views_codes):
            logger.warning(
                "[EmuVLAModelWithTaskVideoHuman] failed to load any view from reference %r",
                reference_dir,
            )
            return None

        logger.debug(
            "[EmuVLAModelWithTaskVideoHuman] Task video views loaded: %s (ref_action_frames=%s)",
            loaded_view_keys,
            self.ref_action_frames,
        )

        self._preloaded_task_views = views_codes
        self._preloaded_task_goal = task_description
        self._task_video_source = "task_paths_same_h256"
        self._reference_episode_dir = reference_dir
        self.current_task_views = views_codes
        self.current_goal = task_description
        self.task_video_loaded = True
        ref_codes = next((v for v in views_codes if v is not None), None)
        self.task_total_frames = len(ref_codes) if ref_codes is not None else None
        return views_codes

    def load_task_video_from_demo(
        self, env, task_description: str, task_paths_json: str, max_demo_steps: int = 300
    ):
        del env, max_demo_steps
        try:
            json_path = local_hit_path(task_paths_json)
            if not os.path.exists(json_path):
                logger.warning(
                    "[EmuVLAModelWithTaskVideoHuman] task_paths.json not found: %s",
                    json_path,
                )
                return None

            with open(json_path, "r", encoding="utf-8") as f:
                task_data = json.load(f)

            same = task_data.get("same")
            if not isinstance(same, list) or not all(isinstance(path, str) for path in same):
                raise ValueError(f"Expected a 'same' list of reference paths in {json_path}")
            candidates = self._filter_h256_candidates(same)
            if not candidates:
                logger.warning("No valid %sreference candidates in %s",
                               "H256 " if self.require_h256 else "", json_path)
                return None

            reference_dir = local_hit_path(random.choice(candidates))
            if not os.path.exists(reference_dir):
                logger.warning(
                    "[EmuVLAModelWithTaskVideoHuman] reference path not found: %s",
                    reference_dir,
                )
                return None

            logger.debug(
                "[EmuVLAModelWithTaskVideoHuman] selected H256 reference: %s",
                os.path.basename(reference_dir.rstrip(os.sep)),
            )
            return self._load_reference_task_video(reference_dir, task_description)
        except Exception as exc:
            logger.warning(
                "[EmuVLAModelWithTaskVideoHuman] Failed to load task video: %s",
                exc,
            )
            logger.debug("Reference load traceback", exc_info=True)
            return None

    def frame_to_window_center(self, absolute_frame, total_frames, max_frames):
        center_pos = max_frames // 2
        step = self.ref_action_frames
        start_frame = absolute_frame - center_pos * step
        start_frame = max(0, start_frame)

        end_frame = start_frame + (max_frames - 1) * step
        if end_frame >= total_frames:
            start_frame = max(0, total_frames - (max_frames - 1) * step - 1)

        return start_frame, step

    def get_task_video_window(self, views_codes, max_frames=None):
        if views_codes is None:
            raise RuntimeError("No reference video loaded for this task")

        if max_frames is None:
            max_frames = self.task_max_frames
        if isinstance(max_frames, list):
            raise ValueError("max_frames must be a fixed integer for inference, not a list!")

        ref_codes = next((c for c in views_codes if c is not None), None)
        if ref_codes is None:
            raise RuntimeError("No usable reference views in the current window")

        task_total_frames = ref_codes.shape[0]
        self.task_total_frames = task_total_frames
        step = self.ref_action_frames
        if self.predicted_task_frame_idx is not None:
            start_frame, step = self.frame_to_window_center(
                self.predicted_task_frame_idx,
                task_total_frames,
                max_frames,
            )
            logger.debug(
                "[EmuVLAModelWithTaskVideoHuman] frame-based sampling: "
                "absolute_frame=%s start=%s step=%s (ref_action_frames)",
                self.predicted_task_frame_idx,
                start_frame,
                step,
            )
            self.predicted_task_frame_idx = None
        else:
            start_frame = 0
            logger.debug(
                "[EmuVLAModelWithTaskVideoHuman] initial sampling: start=%s step=%s",
                start_frame,
                step,
            )

        sampled_indices = [
            min(start_frame + i * step, task_total_frames - 1) for i in range(max_frames)
        ]
        self.current_sampled_indices = sampled_indices
        logger.debug("[EmuVLAModelWithTaskVideoHuman] sampled indices: %s", sampled_indices)

        idx_tensor = torch.tensor(sampled_indices, dtype=torch.long)
        window = [codes[idx_tensor] if codes is not None else None for codes in views_codes]
        return window, step
