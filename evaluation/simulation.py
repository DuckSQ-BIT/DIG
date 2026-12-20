"""
Emu VLA LIBERO wrapper with task-video support.

This version reuses the real-openloop inference stack so that evaluation matches
training-time input construction and action-expert inference more closely:
- prompt = predict_prefix + task.language
- indicator prompt disabled unless checkpoint config enables it
- robot_state normalized with the same joint_action_mapping stats as training
- history / action-expert / x-prediction path inherited from the real-openloop wrapper

Task video is aligned with the real-openloop logic:
- task_paths.json provides candidate reference episodes under the "same" field
- one reference episode is selected and cached for the current task / rollout group
- frames are loaded from that reference path (for LIBERO: images/ and side_images/)
- dynamic frame-window selection still reuses EmuVLARealModel / parent logic
  via get_task_video_window(), current_sampled_indices, and predicted_task_frame_idx
"""

import json
import os
import random
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from evaluation.policy import EmuVLARealModel  # type: ignore
from tools.hit_data import local_hit_path
try:
    from transformers.models.emu3.image_processing_emu3visionvq import smart_resize
except ImportError:
    from emu3.tokenizer.image_processing_emu3visionvq import smart_resize  # type: ignore


class EmuVLAModelWithTaskVideo(EmuVLARealModel):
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
        joint_action_mapping_path: str = "data/joint_action_mapping/robosuite_joint_action_mapping.json",
        action_norm_json_path: Optional[str] = None,
    ):
        mapping_path = Path(joint_action_mapping_path)
        mapping_dir = str(mapping_path.parent if mapping_path.suffix == ".json" else mapping_path)
        if dataset_name is None:
            if mapping_path.suffix == ".json" and mapping_path.name.endswith("_joint_action_mapping.json"):
                dataset_name = mapping_path.name[: -len("_joint_action_mapping.json")]
            else:
                dataset_name = "robosuite"

        if views is None:
            views = ["full_image", "side_image"]
        if agent_obs_keys is None:
            agent_obs_keys = ["full_image", "side_image"]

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
            joint_action_mapping_dir=mapping_dir,
            action_norm_json_path=action_norm_json_path,
        )

        self.window_size = 2
        self._history_bootstrap_done = False
        self._pending_history_bootstrap = False
        self._preloaded_task_views = None
        self._preloaded_task_goal = None
        self._task_video_source = None
        self._reference_episode_dir = None

    def reset(self, keep_task_video: bool = False):
        super().reset()
        self._history_bootstrap_done = False
        self._pending_history_bootstrap = False
        if keep_task_video and self._preloaded_task_views is not None:
            self.current_task_views = self._preloaded_task_views
            self.current_goal = self._preloaded_task_goal
            self.task_video_loaded = True
            self.task_total_frames = (
                len(next((v for v in self.current_task_views if v is not None), []))
                if self.current_task_views is not None else None
            )
        else:
            self._preloaded_task_views = None
            self._preloaded_task_goal = None
            self._task_video_source = None
            self._reference_episode_dir = None

    def load_task_video_paths(self, episode_dir: str):
        # LIBERO task-video now follows the real-openloop pattern:
        # select one reference episode from task_paths.json["same"], cache its
        # tokenized views, then let the inherited dynamic window logic choose
        # which frames to use at each step.
        return self._preloaded_task_views

    def _list_image_files(self, directory: str):
        if not os.path.isdir(directory):
            return []
        files = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        return sorted(files, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))

    def _get_reference_files_for_view(self, reference_dir: str, obs_key: str):
        if obs_key == "full_image":
            return self._list_image_files(os.path.join(reference_dir, "images"))
        if obs_key == "side_image":
            return self._list_image_files(os.path.join(reference_dir, "side_images"))
        return []

    def _load_reference_task_video(self, reference_dir: str, task_description: str):
        resize_pixels = self.task_video_resize_shape[0] * self.task_video_resize_shape[1]
        views_codes = []
        ref_len = None

        for obs_key in self.agent_obs_keys:
            files = self._get_reference_files_for_view(reference_dir, obs_key)
            if not files:
                views_codes.append(None)
                continue
            if ref_len is None:
                ref_len = len(files)
            elif len(files) != ref_len:
                print(
                    f"[EmuVLAModelWithTaskVideo] frame count mismatch for {obs_key}: "
                    f"expected {ref_len}, got {len(files)}"
                )
                views_codes.append(None)
                continue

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

        if all(v is None for v in views_codes):
            print(
                f"[EmuVLAModelWithTaskVideo] failed to load any view from reference {reference_dir}"
            )
            return None

        self._preloaded_task_views = views_codes
        self._preloaded_task_goal = task_description
        self._task_video_source = "task_paths_same"
        self._reference_episode_dir = reference_dir
        self.current_task_views = views_codes
        self.current_goal = task_description
        self.task_video_loaded = True
        ref_codes = next((v for v in views_codes if v is not None), None)
        self.task_total_frames = len(ref_codes) if ref_codes is not None else None
        return views_codes

    def load_task_video_from_demo(self, env, task_description: str, task_paths_json: str, max_demo_steps: int = 300):
        del env, max_demo_steps
        try:
            json_path = local_hit_path(task_paths_json)
            if not os.path.exists(json_path):
                print(f"[EmuVLAModelWithTaskVideo] task_paths.json not found: {json_path}")
                return None

            with open(json_path, "r", encoding="utf-8") as f:
                task_data = json.load(f)

            candidates = task_data.get("same", [])
            if not candidates:
                print(f"[EmuVLAModelWithTaskVideo] 'same' list empty in {json_path}")
                return None

            reference_dir = local_hit_path(random.choice(candidates))
            if not os.path.exists(reference_dir):
                print(f"[EmuVLAModelWithTaskVideo] reference path not found: {reference_dir}")
                return None

            print(
                f"[EmuVLAModelWithTaskVideo] selected reference: "
                f"{os.path.basename(reference_dir.rstrip(os.sep))}"
            )
            return self._load_reference_task_video(reference_dir, task_description)
        except Exception as exc:
            print(f"[EmuVLAModelWithTaskVideo] Failed to load task video from task_paths: {exc}")
            import traceback
            traceback.print_exc()
            return None

    def add_image(self, img_feature):
        super().add_image(img_feature)
        if self.window_size == 2 and self._pending_history_bootstrap and not self._history_bootstrap_done:
            self._bootstrap_history_to_three_frames()
            self._history_bootstrap_done = True
            self._pending_history_bootstrap = False

    def _bootstrap_history_to_three_frames(self):
        history = self.get_history()
        if not history:
            return
        first = history[0]
        while len(self.get_history()) < self.window_size:
            cloned = {k: v.clone() if torch.is_tensor(v) else v for k, v in first.items()}
            super().add_image(cloned)
        self._history_bootstrap_done = True

    def step(self, image, goal, **kwargs):
        step_count = int(kwargs.get("step_count", 0))
        if self.window_size == 2 and step_count == 0 and not self._history_bootstrap_done:
            self._pending_history_bootstrap = True
        return super().step(image, goal, **kwargs)
