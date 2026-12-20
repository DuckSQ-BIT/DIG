import json
import logging
import re
import traceback
import torch
import numpy as np
import h5py
import random
import math
import glob
from queue import Queue
from PIL import Image
import cv2
import os
import time
from transformers import AutoImageProcessor, GenerationConfig, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
import sys
from models.constants import PROGRESS_BINS, PROGRESS_THRESHOLD, VIDEO_WINDOW_BINS, TASK_MAX_FRAMES, SAMPLING_INTERVAL_MAX_MULT, ACTION_PADDING
from emu3.mllm import Emu3Tokenizer, Emu3ForCausalLM, Emu3Processor
from emu3.mllm import Emu3MoE
from emu3.tokenizer import Emu3VisionVQModel

# Import smart_resize for aspect-ratio-preserving resize (matches training pipeline)
try:
    from transformers.models.emu3.image_processing_emu3visionvq import smart_resize
except ImportError:
    from emu3.tokenizer.image_processing_emu3visionvq import smart_resize

logger = logging.getLogger(__name__)


def decode_reference_index(tokenizer, tokens):
    """Keep the original first-digit rule and distinguish image headers in diagnostics."""
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    pattern = r'\bnext\s*[:=]?\s*(\d)'
    match = re.search(pattern, text, re.ASCII)
    if match is None:
        return None, f"Cannot match progress to reference window: {text[:80]!r}"
    index = int(match.group(1))
    following = text[match.end():match.end() + 1]
    if following.isdigit() or following == "*":
        # A stripped image header can turn "next 1" into "next 114*14".
        # If the index is missing, even the first digit can belong to the header.
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        prefix = raw.partition(tokenizer.boi_token)[0]
        original = re.search(pattern, prefix, re.ASCII)
        if original is None or original.group(1) != match.group(1):
            return index, f"Ambiguous progress, using first digit: {raw[:80]!r}"
        if prefix[original.end():original.end() + 1].isdigit():
            return index, f"Multi-digit progress, using first digit: {raw[:80]!r}"
    return index, None


class EmuVLAModel:
    # model option
    def __init__(
        self,
        emu_hub,
        vq_hub,
        vision_hub,
        device,
        views=None,
        agent_obs_keys=None,
        task_hdf5_path="data/dict_for_univla2/libero_128/libero_all_raw_image.hdf5",
        task_video_resize_shape=(128, 128),
        predict_type=None,   # None → auto-read from checkpoint config.sequence_order
        use_task_video=False,
        norm_stats_path="data/LIBERO_RLDS/processed_data/meta/libero_128_norm_stats.json",
        use_action_expert=False,
    ):

        self.emu_hub = emu_hub
        self.vq_hub = vq_hub
        self.vision_hub = vision_hub
        self.device = device

        ## hard code here
        self.window_size = 3
        self.predict_action_frames = 10
        self.context_frames = 1
        self.predict_frames = 1
        self.action_dim = 7
        self.use_fast = True
        self.use_one_step = False
        self.eoa_token_id = 151845
        self.boa_token_id = 151844
        self.use_cot = False  # always disable CoT
        self.action_padding = ACTION_PADDING
        self.use_action_expert = bool(use_action_expert)

        self.video_mode = True

        self._predict_type_arg = predict_type   # defer resolution to init_config() after model load
        self.use_task_video = use_task_video

        # Task video: view subdirectory / mp4-stem names
        self.views = views if views is not None else ['images', 'gripper_images']
        # (H, W) used to compute smart_resize target: min_pixels = max_pixels = H*W
        self.task_video_resize_shape = task_video_resize_shape

        # Agent observation: keys into the observation dict, in view order.
        # First key → primary view; additional keys → extra views.
        self.agent_obs_keys = agent_obs_keys if agent_obs_keys is not None \
                              else ['full_image', 'wrist_image']

        # load norm stats
        print("=" * 80)
        print(f"📊 Loading Normalization Stats")
        print(f"   Path: {norm_stats_path}")
        print("=" * 80)
        with open(norm_stats_path, "r") as f:
            self.norm_stats = json.load(f)["norm_stats"]["libero"]
        print(f"✅ Successfully loaded normalization stats")
        print("=" * 80)

        # load model and tokenizer
        self.init_config(device=device)
        self.image_processor.min_pixels = 128 * 128  # 与训练时 IMAGE_MIN_PIXELS=16384 保持一致

        # Override image pixel sizes from checkpoint config if present (written by train_moe.py).
        # task_video_pixels → task_video_resize_shape (H, W); agent_image_pixels stored on self.
        _cfg_task_px = getattr(self.model.config, "task_video_pixels", None)
        if _cfg_task_px is not None:
            _side = int(_cfg_task_px ** 0.5)
            self.task_video_resize_shape = (_side, _side)
        else:
            logger.warning(
                "[EmuVLAModel] task_video_pixels not found in checkpoint config; "
                "keeping constructor arg task_video_resize_shape=%s. "
                "Ensure --task_video_pixels matches the training run.",
                self.task_video_resize_shape,
            )

        _cfg_agent_px = getattr(self.model.config, "agent_image_pixels", None)
        if _cfg_agent_px is not None:
            self.agent_image_pixels = int(_cfg_agent_px)
        else:
            logger.warning(
                "[EmuVLAModel] agent_image_pixels not found in checkpoint config. "
                "Ensure --resize_size (or equivalent) matches the training run."
            )
            self.agent_image_pixels = None

        # Task video loading setup (single HDF5; paths are base episode directories)
        self.task_f = h5py.File(task_hdf5_path, 'r')
        self.visual_token_pattern = "<|visual token {token_id:0>6d}|>"
        # Fixed value for inference consistency.
        # TASK_MAX_FRAMES may be: int, list [min, max], or dict {n_views: [min, max]}.
        # For inference we always want a single integer (upper bound).
        if isinstance(TASK_MAX_FRAMES, dict):
            # Key = number of views; value = [min, max]. Fall back to global max.
            n_views = len(self.views)
            entry = TASK_MAX_FRAMES.get(n_views, max(TASK_MAX_FRAMES.values(), key=lambda v: max(v)))
            self.task_max_frames = max(entry) if isinstance(entry, (list, tuple)) else int(entry)
        elif isinstance(TASK_MAX_FRAMES, (list, tuple)):
            self.task_max_frames = max(TASK_MAX_FRAMES)
        else:
            self.task_max_frames = int(TASK_MAX_FRAMES)
        # list[Tensor[N_frames, H', W']] per view; populated by load_task_video_paths
        self.current_task_views = None
        self.current_goal = None
        self.task_video_loaded = False
        self.task_prompt = ""

        # Frame-based progress control
        self.predicted_task_frame_idx = None  # Predicted absolute frame index in task video
        self.task_total_frames = None  # Total frames in current task video
        self.current_sampled_indices = None  # Current window's sampled frame indices

        self.kwargs = dict(
            mode='VLA',
            padding="longest",
        )

        # eoa_token_id (randomly selected), max_new_tokens (800)
        if self.use_fast:
            self.GENERATION_CONFIG = GenerationConfig(
                    pad_token_id=self.model.config.pad_token_id,
                    bos_token_id=self.model.config.bos_token_id,
                    eos_token_id=self.boa_token_id,
                    do_sample=False,
                    use_cache=True,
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

    def init_config(self, device):
        
        self.model = Emu3MoE.from_pretrained(
            self.emu_hub,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        )
        self.model.to(device).eval()
        logger.debug("Model vocab size: %d", self.model.config.vocab_size)

        # Read joints/state conditioning from checkpoint config (ensures train/eval consistency)
        self.joints          = bool(getattr(self.model.config, 'use_state', False))
        self.joints_num_bins = 192   # <|extra_0|> .. <|extra_191|>
        self.state_dim       = int(getattr(self.model.config, 'state_dim', 0))
        self.action_expert_type = getattr(self.model.config, 'action_expert_type', 'flow_matching')
        self.use_indicator_prompt = bool(
            getattr(self.model.config, "use_indicator_prompt", False)
        )
        if hasattr(self.model.config, 'encode_action_horizon'):
            self.encode_action_horizon = bool(self.model.config.encode_action_horizon)
        else:
            self.encode_action_horizon = False

        # Resolve predict_type: CLI override wins; otherwise read from checkpoint config.
        _pt_arg = self._predict_type_arg
        if _pt_arg is None:
            _cfg_seq = getattr(self.model.config, 'sequence_order', None)
            if _cfg_seq is not None:
                _pt_arg = _cfg_seq
                logger.debug(
                    "[EmuVLAModel] predict_type loaded from checkpoint config: %s", _pt_arg
                )
            else:
                _pt_arg = 'aligned'
                logger.warning(
                    "[EmuVLAModel] sequence_order not found in checkpoint config; "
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
                "[EmuVLAModel] next_special=%r: next_obs positions will be prefilled at inference "
                "(K computed per-step from agent image token count).",
                self.next_special,
            )

        self.tokenizer = Emu3Tokenizer.from_pretrained(
            self.vq_hub,
            model_max_length=self.model.config.max_position_embeddings,
            padding_side="right",
            use_fast=False,
        )
        logger.debug(f"Tokenizer vocab size: {self.tokenizer.vocab_size}")
        logger.debug(f"Pad token ID: {self.tokenizer.pad_token_id}")
        
        self.image_processor = AutoImageProcessor.from_pretrained(self.vision_hub, trust_remote_code=True)
        # Load the vision tokenizer via the local Emu3 implementation to avoid dynamic module cache issues
        self.image_tokenizer = Emu3VisionVQModel.from_pretrained(
            self.vision_hub,
            torch_dtype=torch.float32,
        ).to(device).eval()
        self.processor = Emu3Processor(self.image_processor, self.image_tokenizer, self.tokenizer)

        # fast tokenization
        fast_path = os.path.abspath("pretrain/fast")
        self.action_tokenizer = AutoProcessor.from_pretrained(fast_path, trust_remote_code=True)

        self.rgb_list = []
        self.hand_rgb_list = []
        self.action_hist_list = []
        self.rollout_step_counter = 0

        self.vision_queue = Queue(maxsize=self.window_size)
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        
        # Fix: Queue(maxsize=0) implies infinite size. 
        # If window_size is 1, we want size 0 (no history).
        # We will handle the logic in add_action/add_progress, but here we ensure maxsize is at least 1 to avoid infinite queue behavior if we were to use it.
        queue_size = max(1, self.window_size - 1)
        self.action_queue = Queue(maxsize=queue_size)
        self.progress_queue = Queue(maxsize=queue_size)

    
    def add_image(self, image):
        if self.vision_queue.full():
            self.vision_queue.get()
        self.vision_queue.put(image)
    
    def get_history(self):
        return list(self.vision_queue.queue) 

    def add_action(self, action):
        if self.window_size <= 1:
            return
        if self.action_queue.full():
            self.action_queue.get()
        self.action_queue.put(action)
    
    def get_action_history(self):
        return list(self.action_queue.queue)

    def add_progress(self, progress):
        if self.window_size <= 1:
            return
        if self.progress_queue.full():
            self.progress_queue.get()
        self.progress_queue.put(progress)

    def get_progress_history(self):
        return list(self.progress_queue.queue)

    def _parse_action_horizon(self, new_token_ids: torch.Tensor):
        """
        Decode newly generated tokens and extract N from the pattern 'action step: N'.

        Returns the parsed integer N, or None if the pattern is not found.
        new_token_ids: [1, L] tensor of token ids generated after the input prompt.
        """
        generated_text = self.tokenizer.decode(
            new_token_ids[0].tolist(), skip_special_tokens=False
        )
        match = re.search(r'action\s+step\s*:\s*(\d+)', generated_text)
        if match:
            return int(match.group(1))
        return None

    def _get_prompt_hidden_states_for_action(self, final_inputs):
        input_ids = final_inputs.input_ids.to(self.device)
        attention_mask = final_inputs.attention_mask.to(self.device)
        with torch.no_grad():
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
        if getattr(self.model, "action_expert_layers", None) is not None:
            selected = [
                outputs.hidden_states[idx + 1]
                for idx in self.model.action_expert_layers
            ]
            hidden_states = self.model.hidden_states_fusion(torch.cat(selected, dim=-1))
        else:
            hidden_states = outputs.hidden_states[-1]
        return hidden_states, input_ids

    def sampled_idx_to_absolute_frame(self, sampled_idx, sampled_indices):
        """
        Convert a sampled task video index to absolute frame position.
        
        Args:
            sampled_idx: Index in the sampled video (0 to len(sampled_indices)-1)
            sampled_indices: List of absolute frame indices that were sampled
        
        Returns:
            absolute_frame: Absolute frame index in original task video
        """
        if sampled_idx < 0 or sampled_idx >= len(sampled_indices):
            # Clamp to valid range
            sampled_idx = max(0, min(len(sampled_indices) - 1, sampled_idx))
        
        return sampled_indices[sampled_idx]

    def frame_to_window_center(self, absolute_frame, total_frames, max_frames):
        """
        Position window to center on absolute_frame with interval sampling.
        
        Since agent frames have interval `action_frames` in training,
        we should maintain similar spacing in task video sampling.
        
        Args:
            absolute_frame: Target frame index in original task video
            total_frames: Total frames in task video
            max_frames: Number of frames to sample
        
        Returns:
            start_frame: Starting frame for uniform sampling
            step: Sampling interval
        """
        # Simple uniform sampling centered on absolute_frame
        # Calculate step to spread max_frames across a reasonable window
        # Maintain similar density as training (action_frames interval)
        
        center_pos = max_frames // 2  # Position in sampled array where we want absolute_frame
        
        # If we want absolute_frame at position center_pos, and we sample uniformly:
        # sampled_indices[center_pos] = start_frame + center_pos * step
        # We want: start_frame + center_pos * step = absolute_frame
        
        # Use action_frames as the sampling step
        step = self.predict_action_frames
        start_frame = absolute_frame - center_pos * step
        start_frame = max(0, start_frame)
        
        # Ensure we don't exceed bounds
        end_frame = start_frame + (max_frames - 1) * step
        if end_frame >= total_frames:
            start_frame = max(0, total_frames - (max_frames - 1) * step - 1)
        
        return start_frame, step

    def reset(self):

        self.rgb_list = []
        self.hand_rgb_list = []
        self.rollout_step_counter = 0
        self.action_hist_list = []

        self.current_task_views = None
        self.current_goal = None
        self.task_video_loaded = False
        self.task_prompt = ""
        
        # Frame-based progress control
        self.predicted_task_frame_idx = None
        self.task_total_frames = None
        self.current_sampled_indices = None
        

        while not self.vision_queue.empty():
            self.vision_queue.get()
        while not self.vision_gripper_queue.empty():
            self.vision_gripper_queue.get()
        while not self.action_queue.empty():
            self.action_queue.get()
        while not self.progress_queue.empty():
            self.progress_queue.get()

    # ------------------------------------------------------------------
    # Task video helpers (multi-view, raw image → online VQ tokenization)
    # ------------------------------------------------------------------

    def _get_files_for_view(self, base_path, view):
        """
        Discover frame file paths for one view inside a base episode directory.

        Priority:
            1. {base_path}/{view}.mp4  → video:// protocol strings
            2. {base_path}/{view}/     → sorted .jpg/.jpeg/.png paths

        Returns list[str] (possibly empty with a warning).
        """
        # Priority 1: mp4
        mp4_path = os.path.join(base_path, f"{view}.mp4")
        if os.path.exists(mp4_path):
            try:
                import decord
                decord.bridge.set_bridge('native')
                vr = decord.VideoReader(mp4_path, num_threads=1)
                total = len(vr)
                del vr
                if total == 0:
                    print(f"Warning: {mp4_path} has 0 frames")
                    return []
                return [f"video://{mp4_path}::{idx}" for idx in range(total)]
            except Exception as e:
                print(f"Warning: failed to read {mp4_path}: {e}")
                return []

        # Priority 2: image subdirectory
        img_dir = os.path.join(base_path, view)
        if os.path.isdir(img_dir):
            files = []
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                files.extend(glob.glob(os.path.join(img_dir, ext)))
            if not files:
                print(f"Warning: no images found in {img_dir}")
                return []
            # Natural sort (handles numeric sequences like 2.jpg < 10.jpg)
            def _nat_key(s):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]
            return sorted(files, key=_nat_key)

        print(f"Warning: no mp4 or image directory found for view '{view}' in {base_path}")
        return []

    def _load_raw_frames_for_view(self, files, resize_pixels):
        """
        Load all frames for one view as PIL images, resized via smart_resize.

        Args:
            files: list[str] — image file paths or video:// protocol strings
            resize_pixels: int — target pixel count (H_target * W_target).
                smart_resize is called with min_pixels=max_pixels=resize_pixels
                to lock total pixels while preserving aspect ratio (factor=8).

        Returns:
            list[PIL.Image] of length len(files), all at size (w_target, h_target)
        """
        if not files:
            return []

        is_video = files[0].startswith("video://")

        if is_video:
            # Parse mp4 path and all frame indices from video:// strings
            mp4_path = files[0][8:].split("::")[0]
            frame_indices = [int(f[8:].split("::")[1]) for f in files]

            # Determine target size from first frame
            try:
                import decord
                decord.bridge.set_bridge('native')
                vr_probe = decord.VideoReader(mp4_path, num_threads=1)
                first = vr_probe[0].asnumpy()
                orig_h, orig_w = first.shape[:2]
                del vr_probe
            except Exception as e:
                print(f"Warning: could not probe {mp4_path} for dimensions: {e}")
                orig_h = orig_w = int(resize_pixels ** 0.5)

            h_target, w_target = smart_resize(orig_h, orig_w,
                                              factor=8,
                                              min_pixels=resize_pixels,
                                              max_pixels=resize_pixels)

            # Batch read with decord (decord resizes during decode — zero extra copy)
            try:
                vr = decord.VideoReader(mp4_path, num_threads=1,
                                        width=w_target, height=h_target)
                frames_np = vr.get_batch(frame_indices).asnumpy()  # [N, H, W, C]
                del vr
                return [Image.fromarray(f.astype(np.uint8)).convert('RGB')
                        for f in frames_np]
            except Exception as e:
                print(f"Warning: failed to batch-read {mp4_path}: {e}")
                return []

        else:
            # Image directory: probe first image for dimensions
            try:
                probe = Image.open(files[0])
                orig_w, orig_h = probe.size
            except Exception as e:
                print(f"Warning: could not probe {files[0]} for dimensions: {e}")
                orig_h = orig_w = int(resize_pixels ** 0.5)

            h_target, w_target = smart_resize(orig_h, orig_w,
                                              factor=8,
                                              min_pixels=resize_pixels,
                                              max_pixels=resize_pixels)

            pil_frames = []
            for f in files:
                try:
                    img = Image.open(f).convert('RGB').resize(
                        (w_target, h_target))
                    pil_frames.append(img)
                except Exception as e:
                    print(f"Warning: failed to load {f}: {e}")
            return pil_frames

    def load_task_video_paths(self, task_name):
        """
        Load and VQ-tokenize all frames of a task video upfront (once per episode).

        Replaces the old dual-HDF5 approach. The single HDF5 (self.task_f) stores
        base episode directory paths. View subdirectories / mp4 files are discovered
        via self.views (e.g. ['images', 'gripper']).

        Returns:
            list[Tensor[N, H', W']] — one CPU tensor of VQ codes per view, or None on failure.
        """
        try:
            if task_name not in self.task_f['libero_all']:
                print(f"Warning: task '{task_name}' not found in HDF5")
                return None

            task_group = self.task_f['libero_all'][task_name]
            candidates = list(task_group.keys())
            if not candidates:
                print(f"Warning: no candidates for task '{task_name}'")
                return None

            selected_candidate_key = random.choice(candidates)
            path_data = task_group[selected_candidate_key][()]
            selected_idx = 0

            if isinstance(path_data, (list, np.ndarray)):
                if len(path_data) == 0:
                    print(f"Warning: empty path list for '{task_name}'")
                    return None
                selected_idx = random.randint(0, len(path_data) - 1)
                path_bytes = path_data[selected_idx]
            else:
                path_bytes = path_data

            if isinstance(path_bytes, bytes):
                base_path = path_bytes.decode('utf-8')
            elif isinstance(path_bytes, str):
                base_path = path_bytes
            else:
                base_path = str(path_bytes)

            if not os.path.exists(base_path):
                print(f"Warning: base path not found: {base_path}")
                return None

            print(f"Task video base path: {base_path}")

            resize_pixels = self.task_video_resize_shape[0] * self.task_video_resize_shape[1]

            views_codes = []
            ref_len = None
            for view in self.views:
                files = self._get_files_for_view(base_path, view)
                if not files:
                    print(f"Warning: no files for view '{view}', skipping view")
                    views_codes.append(None)
                    continue

                # Validate frame count consistency across views
                if ref_len is None:
                    ref_len = len(files)
                elif len(files) != ref_len:
                    raise ValueError(
                        f"Frame count mismatch for view '{view}': "
                        f"expected {ref_len}, got {len(files)}"
                    )

                # Load all frames as resized PIL images
                pil_frames = self._load_raw_frames_for_view(files, resize_pixels)
                if not pil_frames:
                    print(f"Warning: failed to load frames for view '{view}'")
                    views_codes.append(None)
                    continue

                print(f"View '{view}': loaded {len(pil_frames)} frames, "
                      f"size={pil_frames[0].size}")

                # Batch tokenize in mini-batches to avoid OOM
                batch_size = 16
                code_chunks = []
                with torch.no_grad():
                    for start in range(0, len(pil_frames), batch_size):
                        batch_pil = pil_frames[start:start + batch_size]
                        pixel_values = self.image_processor(
                            batch_pil, return_tensors="pt"
                        )["pixel_values"].to(self.device, dtype=torch.float32)
                        # encode: [B, H', W']
                        codes = self.image_tokenizer.encode(pixel_values)
                        code_chunks.append(codes.cpu())

                view_codes = torch.cat(code_chunks, dim=0)  # [N, H', W']
                print(f"View '{view}': tokenized codes shape {tuple(view_codes.shape)}")
                views_codes.append(view_codes)

            if all(v is None for v in views_codes):
                print(f"Warning: all views failed for task '{task_name}'")
                return None

            return views_codes

        except Exception as e:
            print(f"Error loading task video for '{task_name}': {e}")
            traceback.print_exc()
            return None

    def get_task_video_window(self, views_codes, max_frames=None):
        """
        Sample a fixed-size window of VQ codes from pre-tokenized task video.

        All heavy work (I/O + GPU tokenization) was done once in load_task_video_paths.
        This method does only CPU index slicing — zero GPU calls.

        Args:
            views_codes: list[Tensor[N, H', W'] | None] — per-view code tensors on CPU
            max_frames: int, window size (defaults to self.task_max_frames)

        Returns:
            (window: list[Tensor[T, H', W'] | None], step: int)
        """
        if views_codes is None:
            print("views_codes is None")
            return None, None

        if max_frames is None:
            max_frames = self.task_max_frames
        if isinstance(max_frames, list):
            raise ValueError("max_frames must be a fixed integer for inference, not a list!")

        # Use the first non-None view as the frame count reference
        ref_codes = next((c for c in views_codes if c is not None), None)
        if ref_codes is None:
            print("ref_codes is None")
            return None, None

        task_total_frames = ref_codes.shape[0]
        self.task_total_frames = task_total_frames

        step = self.predict_action_frames

        if self.predicted_task_frame_idx is not None:
            start_frame, step = self.frame_to_window_center(
                self.predicted_task_frame_idx,
                task_total_frames,
                max_frames
            )
            logger.debug(f"Frame-based sampling: absolute_frame={self.predicted_task_frame_idx}, "
                  f"start={start_frame}, step={step}")
            self.predicted_task_frame_idx = None
        else:
            start_frame = 0
            logger.debug(f"Initial sampling: start={start_frame}, step={step}")

        sampled_indices = [min(start_frame + i * step, task_total_frames - 1)
                           for i in range(max_frames)]
        self.current_sampled_indices = sampled_indices
        logger.debug(f"Sampled indices: {sampled_indices}")

        # Pure index slicing — no GPU, no I/O
        idx_tensor = torch.tensor(sampled_indices, dtype=torch.long)
        window = [
            codes[idx_tensor] if codes is not None else None
            for codes in views_codes
        ]
        return window, step

    def format_video_prompt(self, video_tokens, frames=None):
        # 假设video_tokens是一个形状为[frames, height, width]的张量
        t_frames, h, w = video_tokens.shape
        if frames is None:
            frames = t_frames
        videostr = self.to_videostr(video_tokens)

        video_prompt = (
            self.tokenizer.boi_token +
            f"{frames}*{h}*{w}" +  # 视频的帧数、高度和宽度
            self.tokenizer.img_token +  # 视频开始标记
            videostr +
            self.tokenizer.eof_token +
            self.tokenizer.eoi_token
        )

        return video_prompt

    def to_videostr(self, video_tokens):
        frame_str_list = []
        for frame in video_tokens:
            frame_token_str = [
                self.visual_token_pattern.format(token_id=token_id)
                for token_id in frame.flatten()
            ]
            frame_str = "".join(frame_token_str)
            frame_str_list.append(frame_str)
        videostr = self.tokenizer.eof_token.join(frame_str_list)
        return videostr

    def preprocess(self, image):
        """
        Tokenize agent observation frames for all configured views.

        Args:
            image: dict mapping obs key → np.ndarray (H, W, 3) uint8

        Returns:
            list[Tensor[1, H', W']] — VQ codes per view present in `image`,
            in self.agent_obs_keys order.
        """
        assert self.agent_image_pixels is not None, (
            "[EmuVLAModel] agent_image_pixels is None — checkpoint config missing "
            "'agent_image_pixels' and no fallback was set."
        )
        resize_pixels = self.agent_image_pixels
        codes = []
        for key in self.agent_obs_keys:
            if key not in image:
                print(f"Warning: agent_obs_keys contains '{key}' but it is missing "
                      f"from the observation dict (available: {list(image.keys())}). "
                      f"Skipping this view.")
                continue
            arr = image[key]
            orig_h, orig_w = arr.shape[:2]
            h_target, w_target = smart_resize(orig_h, orig_w,
                                              factor=8,
                                              min_pixels=resize_pixels,
                                              max_pixels=resize_pixels)
            # # sq
            # print(f"00000 image_size 00000: {h_target}*{h_target}")
            pil = Image.fromarray(arr).convert('RGB').resize(
                (w_target, h_target))
            x = self.image_processor(pil, return_tensors="pt")["pixel_values"] \
                    .cuda().to(dtype=torch.float32)
            codes.append(self.image_tokenizer.encode(x))   # Tensor[1, H', W']
        return codes   # list[Tensor[1, H', W']]

    def _validate_agent_image(self, image):
        """
        Enforce step(image) contract: a dict containing every key in agent_obs_keys,
        each value a numpy array (H, W, 3) uint8 RGB with pixel range [0, 255].

        Returns:
            The same `image` dict (unchanged reference) after checks pass.
        """
        if not isinstance(image, dict):
            raise RuntimeError(
                "[EmuVLAModel] image must be a dict mapping obs keys to arrays; "
                f"got {type(image).__name__}."
            )
        missing = [k for k in self.agent_obs_keys if k not in image]
        if missing:
            raise RuntimeError(
                "[EmuVLAModel] image is missing required keys "
                f"{missing!r} (agent_obs_keys={self.agent_obs_keys!r}, "
                f"provided={list(image.keys())!r})."
            )
        for key in self.agent_obs_keys:
            arr = image[key]
            if not isinstance(arr, np.ndarray):
                raise RuntimeError(
                    f"[EmuVLAModel] image['{key}'] must be np.ndarray; "
                    f"got {type(arr).__name__}."
                )
            if arr.ndim != 3:
                raise RuntimeError(
                    f"[EmuVLAModel] image['{key}'] must have shape (H, W, 3); "
                    f"got shape {tuple(arr.shape)}."
                )
            h, w, c = arr.shape
            if c != 3:
                raise RuntimeError(
                    f"[EmuVLAModel] image['{key}'] must have 3 RGB channels; "
                    f"got shape {tuple(arr.shape)}."
                )
            if h < 1 or w < 1:
                raise RuntimeError(
                    f"[EmuVLAModel] image['{key}'] must have H >= 1 and W >= 1; "
                    f"got shape {tuple(arr.shape)}."
                )
            if arr.dtype != np.uint8:
                raise RuntimeError(
                    f"[EmuVLAModel] image['{key}'] must be uint8 RGB in [0, 255]; "
                    f"got dtype {arr.dtype}."
                )
        return image

    def _validate_and_normalize_robot_state(self, robot_state):
        """
        Enforce use_state vs robot_state contract and map raw joints to [-1, 1]
        when joint_norm_min / joint_norm_delta are set (same formula as training).

        Returns:
            np.ndarray [D_joint] float32 in [-1, 1] when self.joints is True;
            None when self.joints is False.

        LIBERO (joints=True, no norm vectors on the wrapper): expects robot_state
        already in [-1, 1] and returns it as float32.
        """
        if self.joints:
            if robot_state is None:
                raise RuntimeError(
                    "[EmuVLAModel] robot_state is required when use_state=True."
                )
            j_nm = getattr(self, "joint_norm_min", None)
            j_nd = getattr(self, "joint_norm_delta", None)
            if j_nm is not None and j_nd is not None:
                rs = np.asarray(robot_state, dtype=np.float32)
                return np.clip(
                    2.0 * (rs - j_nm) / j_nd - 1.0,
                    -1.0,
                    1.0,
                )
            if j_nm is not None or j_nd is not None:
                raise RuntimeError(
                    "[EmuVLAModel] joint_norm_min and joint_norm_delta must both be "
                    "set or both absent; cannot normalize robot_state."
                )
            return np.asarray(robot_state, dtype=np.float32)
        if robot_state is not None:
            raise RuntimeError(
                "[EmuVLAModel] robot_state must not be passed when use_state=False."
            )
        return None

    @torch.no_grad()
    def _save_visualizations(self, image, views_window, task_step, step_count, directory):
        """Decode reference tokens only when PNG export is requested."""
        os.makedirs(directory, exist_ok=True)
        for i, key in enumerate(self.agent_obs_keys):
            current = image[key].copy()
            cv2.putText(current, f"step: {task_step}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            path = os.path.join(directory, f"{step_count}_current_obs_view{i}.png")
            if not cv2.imwrite(path, cv2.cvtColor(current, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not write {path}")

        views = [codes for codes in (views_window or []) if codes is not None]
        if not views:
            return
        grid = None
        for row, codes in enumerate(views):
            for col in range(len(codes)):
                decoded = self.image_tokenizer.decode(codes[col:col+1].to(self.device))
                rgb = decoded.squeeze(0).permute(1, 2, 0).cpu().numpy()
                rgb = (rgb * self.image_processor.image_std + self.image_processor.image_mean) * 255
                tile = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
                if grid is None:
                    grid = Image.new("RGB", (tile.width * len(codes), tile.height * len(views)))
                grid.paste(tile, (col * tile.width, row * tile.height))
        if grid is not None:
            os.makedirs(os.path.join(directory, "debug"), exist_ok=True)
            grid.save(os.path.join(directory, "debug", f"task_video_{step_count}.png"))

    @torch.no_grad()
    def step(self, image, goal, predict_next_frame=False, visualize=False, visualize_dir=None, step_count=0, add_goal_to_prompt=True, robot_state=None, tau_list=None, gt_action_normed=None, episode_dir=None):
        """Run one inference step.

        Args:
            robot_state: Optional np.ndarray [D_joint] float32.
                         If joint_norm_min / joint_norm_delta are set on the wrapper,
                         values are treated as raw joint space and mapped to [-1, 1];
                         otherwise (e.g. LIBERO) values must already be in [-1, 1].
                         When self.joints=True, discretized into 192 tokens for the text prefix.
            tau_list: Optional list of float τ values in [0,1]. When set, activates
                      forward_action eval mode: runs one DiT forward per τ (mirroring
                      training) instead of Euler integration. Requires gt_action_normed.
                      Returns dict {"tau_X.XXX": np.ndarray [T_a, action_dim]} (raw).
                      Only supported for action_expert_type in {flow_matching, x_prediction}.
            gt_action_normed: np.ndarray [T_a, action_dim] float32 in [-1,1], required
                              when tau_list is not None.
            image: dict[str, np.ndarray] — each agent_obs_keys entry maps to (H, W, 3)
                   uint8 RGB in [0, 255]; validated by _validate_agent_image.
        """
        visualize = visualize and visualize_dir is not None
        image = self._validate_agent_image(image)
        robot_state = self._validate_and_normalize_robot_state(robot_state)

        # list[Tensor[1, H', W']] — one VQ code tensor per agent obs view
        agent_codes = self.preprocess(image)

        prompt = goal
        if self.use_task_video:
            # Load task video if needed (tokenizes all frames once per episode)
            if not self.task_video_loaded:
                self.current_goal = goal
                # episode_dir: real-robot eval passes a filesystem path (goal is NL text);
                # LIBERO omits it, so fall back to goal (task name used as the HDF5 key).
                _load_arg = episode_dir if episode_dir is not None else goal
                self.current_task_views = self.load_task_video_paths(_load_arg)
                
                if self.current_task_views is None:
                    raise RuntimeError(f"Required task reference could not be loaded for {_load_arg!r}")
                self.task_video_loaded = True
            # Get window frames (pure CPU index slicing — no GPU calls)
            views_window, task_step = self.get_task_video_window(self.current_task_views)
        else:
            views_window, task_step = None, None

        self.task_prompt = "Expert Video Begin" if self.use_task_video else ""
        if views_window is not None:
            active_views = [codes for codes in views_window if codes is not None]
            if active_views:
                for i in range(len(active_views[0])):
                    for codes in active_views:
                        self.task_prompt += self.format_video_prompt(codes[i:i+1])
        if self.use_task_video:
            self.task_prompt += "Expert Video End"

        if visualize:
            try:
                self._save_visualizations(image, views_window, task_step, step_count, visualize_dir)
            except (OSError, cv2.error) as exc:
                logger.warning("Could not save images in %s at step %d: %s", visualize_dir, step_count, exc)

        # Match training text prefix (Emu3SFTDataset, datasets.py): action-supervised VLA uses
        # "predict future frames and action with N view(s) for " before the instruction.
        num_views = len(agent_codes)
        if num_views < 1:
            num_views = max(1, len(self.agent_obs_keys))
        view_info = f"with {num_views} view{'s' if num_views > 1 else ''} "
        indicator_fragment = "positive " if self.use_indicator_prompt else ""
        predict_prefix = (
            f"predict future frames and action {view_info}for {indicator_fragment}"
        )

        # Match training/dataset.py. Reference frames precede the text span.
        if add_goal_to_prompt:
            instruction_str = predict_prefix + prompt
        else:
            instruction_str = predict_prefix
            if step_count % 10 == 0:
                logger.debug(
                    "Goal excluded from prompt. Using task_prompt + predict_prefix only "
                    "(matches training instruction-drop semantics)."
                )

        # Build text prefix: task_prompt placed before boi_text_token (matching training).
        # boi_text_token wraps only the instruction text, NOT the task video tokens.
        if self.joints:
            bins = np.linspace(-1, 1, self.joints_num_bins + 1)[:-1]
            discretized = np.clip(
                np.digitize(robot_state, bins=bins) - 1, 0, self.joints_num_bins - 1
            ).astype(int)
            state_str = "".join(f"<|extra_{b}|>" for b in discretized)
            full_text_str = (self.tokenizer.bos_token
                + self.task_prompt                               # task video OUTSIDE boi_text
                + self.tokenizer.boi_text_token + instruction_str
                + self.tokenizer.eoi_text_token + state_str
                + self.tokenizer.boi_obs_token)
        else:
            full_text_str = (self.tokenizer.bos_token
                + self.task_prompt                               # task video OUTSIDE boi_text
                + self.tokenizer.boi_text_token + instruction_str
                + self.tokenizer.eoi_text_token
                + self.tokenizer.boi_obs_token)
        text_prompt = [full_text_str]
        text_tokens = self.processor.tokenizer(text_prompt, add_special_tokens=False)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        logger.debug("Text tokens: %d", text_tokens.input_ids.shape[1])

        # Build agent image prompt string by looping over all views — mirrors
        # training (datasets.py lines 2242-2244) and supports any number of views.
        # No BOA here: in training, BOA is the first token of action_sample (wrap_action_sequence),
        # i.e., it belongs to the *generated* part, not the input image prompt.
        agent_img_prompt = ""
        for codes in agent_codes:   # list[Tensor[1, H', W']]
            agent_img_prompt += self.format_video_prompt(codes)

        if self.next_special in ("special", "current") and self.predict_type == 'lagged':
            # next_special prefill: count pure image tokens K (current_obs block, no eoa_obs),
            # then append the next_obs block + eoa_obs_token.
            # In training, TOKEN_TYPE_NEXT_OBS spans K tokens (same dims as current_obs block).
            _tmp = self.processor.tokenizer([agent_img_prompt], add_special_tokens=False)
            K = len(_tmp['input_ids'][0])
            logger.debug("Prefill mode=%s tokens=%d", self.next_special, K)
            if self.next_special == "special":
                # Original: K copies of the special placeholder token
                agent_img_prompt += self.next_obs_token_str * K + self.tokenizer.eoa_obs_token
            else:  # "current": duplicate current_obs tokens as next_obs prefill
                # agent_img_prompt currently contains the current_obs image prompt string.
                # Appending it again fills next_obs positions with current_obs visual tokens,
                # matching the training-time replacement in modeling_emu3.py forward().
                agent_img_prompt += agent_img_prompt + self.tokenizer.eoa_obs_token
        else:
            agent_img_prompt += self.tokenizer.eoa_obs_token  # mark end of agent obs

        pos_inputs_data = self.processor.tokenizer(
            [agent_img_prompt], add_special_tokens=False, padding="longest")
        pos_inputs = BatchFeature(data={**pos_inputs_data}, tensor_type='pt')

        # Remove leading BOS token if present only for video_mode (Interleave)
        # Because we prepend text_tokens manually which already has BOS
        if self.video_mode and pos_inputs['input_ids'].shape[1] > 0 and pos_inputs['input_ids'][0, 0].item() == self.model.config.bos_token_id:
            if step_count % 10 == 0:
                logger.debug("Removing leading BOS token from pos_inputs")
            pos_inputs['input_ids'] = pos_inputs['input_ids'][:, 1:]
            pos_inputs['attention_mask'] = pos_inputs['attention_mask'][:, 1:]
            if 'token_type_ids' in pos_inputs:
                pos_inputs['token_type_ids'] = pos_inputs['token_type_ids'][:, 1:]

        if self.video_mode:
            self.add_image(pos_inputs)
            
            # 直接拼接 text_tokens 和 pos_inputs
            concatenated_input_ids = torch.cat([text_tokens['input_ids'], pos_inputs['input_ids']], dim=1)
            concatenated_attention_mask = torch.cat([text_tokens['attention_mask'], pos_inputs['attention_mask']], dim=1)
            
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
            
            # 安全处理 token_type_ids（防止某些模式下不存在该字段）
            if 'token_type_ids' in text_tokens and 'token_type_ids' in pos_inputs:
                concatenated_token_type_ids = torch.cat([text_tokens['token_type_ids'], pos_inputs['token_type_ids']], dim=1)
                final_inputs['token_type_ids'] = concatenated_token_type_ids

        # Check token bounds before dispatching to CUDA.
        max_token_id = final_inputs.input_ids.max().item()
        if max_token_id >= self.model.config.vocab_size:
            raise ValueError(f"Token ID {max_token_id} exceeds vocabulary of size {self.model.config.vocab_size}")

        assert self.use_fast, "use_fast must be True"

        # When use_action_expert is enabled, collect hidden_states from
        # generate() so the action expert can be conditioned on the full
        # sequence (including the generated action tokens) in one pass.
        use_ae = getattr(self, 'use_action_expert', False)
        generate_kwargs = {}
        use_prompt_only_xpred = (
            use_ae
            and self.predict_type == "lagged"
            and self.next_special in ("current", "special")
            and getattr(self, "action_expert_type", None) == "x_prediction"
        )
        # aligned: generates [progress_text][BOA][action][EOA]                    (~160 tokens)
        # lagged:  generates [progress_text+future_frames][BOA][action][EOA]  (~800 tokens)
        # next_special lagged + x_prediction uses prompt-only action conditioning below;
        # generation is kept short and used only to parse "next Y" for task-video windowing.
        # encode_action_horizon: aligned generates "action step: N" (~8 tokens) before BOA.
        # lagged already uses 800 tokens, which comfortably covers the extra ~8 horizon tokens.
        if use_prompt_only_xpred:
            max_new_tokens = 64
        elif self.next_special in ("current", "special") and self.predict_type == 'lagged':
            # next_obs visual tokens are prefilled; only action + frame_matching need generation
            max_new_tokens = 250
        elif self.encode_action_horizon and self.predict_type == 'aligned':
            # "action step: 16" ≤ ~8 tokens; 15 provides safety margin
            max_new_tokens = 15
        elif self.predict_type == 'aligned':
            max_new_tokens = 1
        else:
            # Lagged generation must emit all future observation visual tokens before it can
            # reach the text/progress marker and BOA. A 14x14 Emu image costs roughly:
            #   BOI + "1*14*14" tokens + IMG + 196 visual codes + EOF + EOI ≈ 207 tokens.
            # The previous fixed value 800 truncates 4-frame generations before BOA, so the
            # action expert never sees the intended boundary token and progress parsing sees
            # only image-size text such as "1*14*14".
            frames_to_generate = int(getattr(self, 'task_max_frames', 4) or 4)
            per_frame_budget = 220
            text_action_budget = 80
            max_new_tokens = frames_to_generate * per_frame_budget + text_action_budget
        if use_ae:
            if not use_prompt_only_xpred:
                generate_kwargs['output_hidden_states'] = True
                generate_kwargs['return_dict_in_generate'] = True

        st = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                final_inputs.input_ids.to(self.device),
                self.GENERATION_CONFIG,
                max_new_tokens=max_new_tokens,
                attention_mask=final_inputs.attention_mask.to(self.device),
                **generate_kwargs,
            )
        logger.debug("Generation time: %.3fs", time.time() - st)

        progress_tokens = None
        orig_outputs = None

        if use_ae:
            # --- Action Expert / MAP decoder path (one-pass) ---
            if use_prompt_only_xpred:
                # x_prediction + next_special is trained primarily through the
                # continuous action expert (action_weight may be 0).  Do not let
                # autoregressively generated BOA/image tokens perturb the action
                # conditioning; use the prompt/current+prefilled-next observation
                # hidden states directly.
                cond_hidden_states, full_sequence = self._get_prompt_hidden_states_for_action(final_inputs)
            else:
                # Reconstruct full-sequence hidden states from per-step generate() output.
                # Handles both single-layer (default) and multi-layer fusion cases.
                #   action_expert_layers=None  → last layer only ([-1]), old behavior
                #   action_expert_layers=[L1,L2,...]  → K-layer concat + projection
                # Shape: [B, total_seq_len, H]
                cond_hidden_states = self.model._assemble_generate_hidden_states(
                    outputs.hidden_states
                )

                full_sequence = outputs.sequences

            # Determine action horizon (number of frames for action expert).
            # When encode_action_horizon=True, parse "action step: N" from the
            # newly generated tokens; fall back to predict_action_frames with a
            # warning if the pattern is not found.
            if use_prompt_only_xpred:
                predicted_frames = self.predict_action_frames
            elif self.encode_action_horizon:
                new_tokens = outputs.sequences[:, final_inputs.input_ids.shape[-1]:]
                predicted_frames = self._parse_action_horizon(new_tokens)
                if predicted_frames is None:
                    generated_text = self.tokenizer.decode(
                        new_tokens[0].tolist(), skip_special_tokens=False
                    )
                    logger.warning(
                        "[step] encode_action_horizon=True but 'action step: N' not found "
                        f"in generated tokens. Falling back to predict_action_frames="
                        f"{self.predict_action_frames}. Generated text: {generated_text!r}"
                    )
                    predicted_frames = self.predict_action_frames
            else:
                predicted_frames = self.predict_action_frames

            # Build robot_state tensor for action expert (only when joints enabled)
            rs_tensor = None
            if self.joints and robot_state is not None:
                rs_tensor = torch.tensor(
                    robot_state, dtype=torch.float32, device=self.device
                ).unsqueeze(0)   # [1, D_joint]

            _aet = getattr(self, 'action_expert_type', 'flow_matching')

            # ── forward_action eval mode ──────────────────────────────────
            # When tau_list is provided, bypass Euler integration and run one
            # DiT forward per τ, exactly mirroring the training loss computation.
            # Returns dict {"tau_X.XXX": raw_action [T_a, D]} instead of array.
            if tau_list is not None:
                assert gt_action_normed is not None, (
                    "[step/tau_list] gt_action_normed must be provided when tau_list is set"
                )
                assert _aet in ('flow_matching', 'x_prediction'), (
                    f"[step/tau_list] only flow_matching/x_prediction supported, got {_aet!r}"
                )
                visual_hs, text_hs = self.model._extract_map_tokens(
                    cond_hidden_states, full_sequence
                )
                T_a       = predicted_frames
                D         = self.action_dim
                _dtype    = cond_hidden_states.dtype
                gt_tensor = torch.tensor(
                    gt_action_normed[:T_a], dtype=_dtype, device=self.device
                ).unsqueeze(0)                              # [1, T_a, D]
                noise     = torch.randn_like(gt_tensor)    # shared across all τ
                fa_results = {}
                for _tau in tau_list:
                    _tau_f = float(_tau)
                    z = (1.0 - _tau_f) * noise + _tau_f * gt_tensor
                    t = torch.full((1,), _tau_f, dtype=_dtype, device=self.device)
                    with torch.no_grad():
                        _out = self.model.forward_action(
                            z, t, visual_hs, text_hs, robot_state=rs_tensor
                        )
                    # Return raw DiT output in normed space — matches training loss:
                    #   flow_matching : _out = velo_pred, training loss = MSE(velo_pred, action-noise)
                    #   x_prediction  : _out = x0_pred,  training loss = MSE(x0_pred, action)
                    fa_results[f"tau_{_tau_f:.3f}"] = _out[0].detach().cpu().float().numpy()
                # Attach shared noise so evaluator can reconstruct the correct training target.
                # For flow_matching: target = gt_normed - noise
                # For x_prediction: target = gt_normed  (noise not needed)
                fa_results["__noise__"] = noise[0].detach().cpu().float().numpy()  # [T_a, D]
                logger.debug(
                    f"[ForwardAction] taus={[f'{t:.3f}' for t in tau_list]} "
                    f"action_dim={D} T_a={T_a} aet={_aet}"
                )
                return fa_results
            # ── end forward_action eval mode ──────────────────────────────

            if getattr(self, 'use_map_decoder', False):
                # MAP decoder: single forward, no Euler integration
                action_outputs = self.model.generate_action_map(
                    hidden_states=cond_hidden_states,
                    token_ids=full_sequence,
                )
            elif _aet == 'reg':
                # Direct regression: single DiT forward, no Euler integration
                action_outputs = self.model.generate_action_reg(
                    hidden_states=cond_hidden_states,
                    token_ids=full_sequence,
                    frames=predicted_frames,
                    robot_state=rs_tensor,
                )
            elif _aet == 'x_prediction':
                # X-prediction: model predicts x₀ from noisy input (single-step or multi-step)
                action_outputs = self.model.generate_action_xpred(
                    hidden_states=cond_hidden_states,
                    token_ids=full_sequence,
                    frames=predicted_frames,
                    action_dim=self.action_dim,
                    sample_steps=getattr(self, 'diffusion_steps', 20),
                    robot_state=rs_tensor,
                )
            else:
                # Flow-matching action expert: Euler integration
                action_outputs = self.model.generate_action(
                    hidden_states=cond_hidden_states,
                    token_ids=full_sequence,
                    frames=predicted_frames,
                    action_dim=self.action_dim,
                    sample_steps=getattr(self, 'diffusion_steps', 100),
                    robot_state=rs_tensor,
                )
            
            if logger.isEnabledFor(logging.DEBUG):
                sequence = outputs if use_prompt_only_xpred else outputs.sequences
                generated = sequence[0, final_inputs.input_ids.shape[-1]:]
                logger.debug("Generated tokens=%s text=%r", generated.tolist(),
                             self.tokenizer.decode(generated, skip_special_tokens=False))
            if self.video_mode:
                # In prompt-only xpred mode generation is only for "next Y";
                # there is no supervised BOA/action token history to add.
                orig_outputs = outputs[:, final_inputs.input_ids.shape[-1]:] if use_prompt_only_xpred else full_sequence[:, final_inputs.input_ids.shape[-1]:]
                boa_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.boa_token)
                if boa_id is None or boa_id == self.tokenizer.unk_token_id:
                    encoded_boa = self.tokenizer.encode(
                        self.tokenizer.boa_token, add_special_tokens=False)
                    if encoded_boa:
                        boa_id = encoded_boa[0]

                eoa_obs_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.eoa_obs_token)
                
                if use_prompt_only_xpred:
                    progress_tokens = orig_outputs
                else:
                    seq_ids = orig_outputs[0].tolist()
                    if boa_id in seq_ids:
                        boa_idx = seq_ids.index(boa_id)
                    else:
                        boa_idx = None

                    if boa_idx is None:
                        logger.warning(
                            "BOA token not found in generated sequence; "
                            "skip action/progress history update. "
                            f"generated_len={len(seq_ids)} max_new_tokens={max_new_tokens}"
                        )
                        progress_tokens = orig_outputs[:, :0]
                    else:
                        pre_action_ids = seq_ids[:boa_idx]

                        if eoa_obs_id in pre_action_ids:
                            last_eoa_obs_idx = len(pre_action_ids) - 1 - pre_action_ids[::-1].index(eoa_obs_id)
                            progress_ids = pre_action_ids[last_eoa_obs_idx + 1:]
                        else:
                            progress_ids = []

                        if len(progress_ids) > 0:
                            progress_tokens = torch.tensor(
                                progress_ids,
                                dtype=orig_outputs.dtype,
                                device=orig_outputs.device,
                            ).unsqueeze(0)
                        else:
                            progress_tokens = orig_outputs[:, :0]

                        self.add_action(orig_outputs[:, boa_idx:].detach().cpu())

            action = action_outputs[0].detach().cpu().float().numpy()
            if not np.isfinite(action).all():
                raise RuntimeError("[EmuVLAModel] action expert produced NaN/Inf before unnormalization")
            action = self.unormalize_action(action)
            if not np.isfinite(action).all():
                raise RuntimeError("[EmuVLAModel] action contains NaN/Inf after unnormalization")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Action %s shape=%s min=%.3f max=%.3f", _aet, action.shape,
                             action.min(), action.max())

        self.progress_warning = None
        if progress_tokens is not None and progress_tokens.shape[1] > 0:
            if self.video_mode:
                self.add_progress(progress_tokens.detach().cpu())
            try:
                predicted_sampled_idx, warning = decode_reference_index(self.tokenizer, progress_tokens[0])
                if predicted_sampled_idx is not None and self.current_sampled_indices is not None:
                    self.progress_warning = warning
                    if predicted_sampled_idx >= len(self.current_sampled_indices):
                        self.progress_warning = f"next {predicted_sampled_idx} outside window, clamped"
                    self.predicted_task_frame_idx = self.sampled_idx_to_absolute_frame(
                        predicted_sampled_idx, self.current_sampled_indices
                    )
                elif self.use_task_video:
                    self.progress_warning = warning or "No reference window for predicted progress"
            except Exception as exc:
                self.progress_warning = f"Error parsing progress: {exc}"
        elif self.use_task_video and use_prompt_only_xpred:
            self.progress_warning = "Missing progress tokens"

        return action
    
    def unormalize_action(self, action):
        action_high = np.array(self.norm_stats["q99"])
        action_low = np.array(self.norm_stats["q01"])
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action

    def predict_and_save_next_frame(self, input_ids):
        # Define EOS token for image generation (EOI)
        if hasattr(self.tokenizer, 'eoi_token_id'):
            eos_token_id = self.tokenizer.eoi_token_id
        else:
            eos_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.eoi_token)

        image_gen_config = GenerationConfig(
            pad_token_id=self.model.config.pad_token_id,
            bos_token_id=self.model.config.bos_token_id,
            eos_token_id=eos_token_id,
            do_sample=False,
            max_new_tokens=300, 
        )
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids.to(self.device),
                image_gen_config,
                attention_mask=torch.ones_like(input_ids, device=self.device),
            )
        
        # Extract new tokens
        new_tokens = outputs[:, input_ids.shape[-1]:]
        self.save_generated_image(new_tokens)

    def save_generated_image(self, generated_tokens):
        tokens = generated_tokens[0].cpu().numpy().tolist()
        
        boi_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.boi_token)
        img_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.img_token)
        eof_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.eof_token)
        
        try:
            if img_id in tokens:
                img_start_idx = tokens.index(img_id)
            else:
                print("IMG token not found in generated output.")
                print(f"Decoded tokens: {self.tokenizer.decode(tokens)}")
                return

            if eof_id in tokens:
                eof_idx = tokens.index(eof_id)
            else:
                eof_idx = len(tokens)
            
            visual_tokens = tokens[img_start_idx+1 : eof_idx]
        except ValueError:
            print("Failed to parse generated tokens")
            return

        if not visual_tokens:
            print("No visual tokens found")
            return

        # Calculate BOV
        bov_id = self.tokenizer.encode(self.visual_token_pattern.format(token_id=0))[0]
        
        # Check if bov_id matches bos_token_id (common issue with encode)
        if hasattr(self.tokenizer, 'bos_token_id') and bov_id == self.tokenizer.bos_token_id:
             encoded = self.tokenizer.encode(self.visual_token_pattern.format(token_id=0))
             if len(encoded) > 1:
                 bov_id = encoded[1]
        
        codes = [t - bov_id for t in visual_tokens]
        codes_tensor = torch.tensor(codes, device=self.device).long()
        
        # Clamp codes to be safe
        if hasattr(self.image_tokenizer, 'config') and hasattr(self.image_tokenizer.config, 'codebook_size'):
            codebook_size = self.image_tokenizer.config.codebook_size
        else:
            codebook_size = 32768
            
        if codes_tensor.max() >= codebook_size or codes_tensor.min() < 0:
            print(f"Warning: Generated image codes out of bounds (min={codes_tensor.min()}, max={codes_tensor.max()}). Clamping.")
            codes_tensor = torch.clamp(codes_tensor, 0, codebook_size - 1)

        # Parse resolution
        header_tokens = tokens[:img_start_idx]
        header_str = self.tokenizer.decode(header_tokens)
        match = re.search(r'(\d+)\*(\d+)\*(\d+)', header_str)
        if match:
            _, h, w = map(int, match.groups())
        else:
            # Fallback: assume square
            l = len(codes)
            s = int(l**0.5)
            h, w = s, s

        # Ensure dimensions match
        if codes_tensor.numel() != h * w:
             print(f"Mismatch in resolution {h}x{w}={h*w} and tokens count {codes_tensor.numel()}. Adjusting to square.")
             s = int(codes_tensor.numel()**0.5)
             h, w = s, s
             codes_tensor = codes_tensor[:s*s]
        
        try:
            codes_tensor = codes_tensor.view(1, h, w)
            
            with torch.no_grad():
                decoded_image = self.image_tokenizer.decode(codes_tensor)
            
            # Use processor to postprocess
            # Cast to float to avoid bfloat16 issues
            decoded_image = decoded_image.float()
            recon_images = self.image_processor.postprocess(decoded_image)["pixel_values"]
            img = recon_images[0]
            
            save_dir = "./debug_images"
            os.makedirs(save_dir, exist_ok=True)
            timestamp = int(time.time() * 1000)
            save_path = os.path.join(save_dir, f"step_{self.rollout_step_counter}_{timestamp}.png")
            img.save(save_path)
            print(f"Saved generated image to {save_path}")
        except Exception as e:
            print(f"Error decoding/saving image: {e}")

