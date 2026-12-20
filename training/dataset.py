# -*- coding: utf-8 -*-
"""DIG training data, reference alignment and optional task resampling.

The release uses uniform sampling. For reproducibility the initial JSON pass
keeps its historical cache key (the episode basename). Task IDs can overlap
across folders, so the per-sample instruction check is authoritative.
"""
import json
import os
import os.path as osp
import re
import random
import pickle
import glob
import torch
import torch.nn.functional as F
import numpy as np
import math
import logging
import traceback
import decord
from typing import TYPE_CHECKING, List, Union
from torch.utils.data import Dataset
from PIL import Image, ImageFilter
import torchvision.transforms.functional as TF
import sys
from models.constants import (
    TASK_MAX_FRAMES,
    PROGRESS_BINS,
    PROGRESS_THRESHOLD,
    VIDEO_WINDOW_BINS,
    ACTION_PADDING,
    SAMPLING_INTERVAL_MAX_MULT,
    TOKEN_TYPE_PAD,
    TOKEN_TYPE_VIDEO,
    TOKEN_TYPE_TEXT,
    TOKEN_TYPE_IMG,
    TOKEN_TYPE_ACTION,
    TOKEN_TYPE_PROG,
    TOKEN_TYPE_CURRENT_OBS,
    TOKEN_TYPE_NEXT_OBS,
)
from models.tokenizer.action_tokenizer import ActionTokenizer
from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor

if TYPE_CHECKING:
    from emu3.mllm import Emu3Tokenizer
    from training.train import DataArguments

# Set decord bridge to native for better performance
decord.bridge.set_bridge('native')

# Import view configuration for JSON mode
from training.view_config import DATASET_INSTRUCTION_FILENAME

# Import path transformation configuration for JSON mode
from training.path_transforms_config import get_path_transforms
from tools.hit_data import local_hit_path

# Import normalization constants for x2robot action data
from tools.constant import DATA_WARNING_FLAGS, X2_NORM
from tools.joint_action_mapping_norms import (
    build_joint_norm_vectors,
    build_norm_vectors,
    load_joint_action_mapping_cache,
    parse_field_norms,
)

# Lazy import for 6D rotation conversion (only needed when use_6d_rotation=True)
from scipy.spatial.transform import Rotation as _SciRotation

# Datasets that require segment path parsing (format: "path:segment_id:start-end")
# Only these datasets will have their paths parsed for segment information
# Other datasets with colons in paths (e.g., timestamps) will be treated as simple paths
SEGMENT_PARSING_DATASETS = {
    'AgiBotWorld',  # Uses segment format for frame ranges
    'AgiBotWorld-Beta-v2',
    'robocoin_v2',
    # Add more datasets here if they use segment format
}

def _build_action_component_slices(col_map: dict) -> dict:
    """Convert col_map {key: (start, dim)} → {short_name: (start, end)}.

    Naming: "left"/"right" → "L"/"R" prefix; "position" → "pos",
    "rotation" → "rot", "gripper" → "grip".
    Falls back to the full key name if pattern not recognized.
    """
    slices = {}
    for key, (start, dim) in col_map.items():
        k = key.lower()
        prefix = "L" if "left" in k else ("R" if "right" in k else "")
        if "position" in k:
            suffix = "pos"
        elif "rotation" in k:
            suffix = "rot"
        elif "gripper" in k:
            suffix = "grip"
        else:
            suffix = key  # fallback: keep full key
        short = f"{prefix}_{suffix}" if prefix else suffix
        slices[short] = (start, start + dim)
    return slices


class SilentFilterError(Exception):
    """Exception raised when a sample should be silently filtered out."""
    pass


class CamMappingError(RuntimeError):
    """Cam mapping missing, task not in index, or disk view mismatch; not swallowed by __getitem__ retry loop."""
    pass


def natural_sort_key(s):
    """
    Natural sort key for strings containing numbers.
    Example: 'frame_10.jpg' -> ['frame_', 10, '.jpg']
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

# Import smart_resize for raw_image mode
try:
    from transformers.models.emu3.image_processing_emu3visionvq import smart_resize
except ImportError:
    from emu3.tokenizer.image_processing_emu3visionvq import smart_resize

Interval_times = [1,2,3]
TASK_VIDEO_DROP_PROB = 0
TASK_MASKED_FRAMES = 2
IMG_MASK_ITERS = 1

# Minimum frames filter (for JSON mode data quality control)
# Samples with fewer frames than this threshold will be filtered out during loading
MIN_PHYSICAL_SECONDS_THRESHOLD = 4  # Must cover at least 6 seconds of physical time

# Image processing configuration (for raw_image mode)
# Default fallback pixel count (128*128); overridden per-type via DataArguments.
IMAGE_MIN_PIXELS = 16384  # 128*128

# Per-dataset temporal stride for action downsampling (factor N keeps every N-th frame).
# Exported as a module-level constant so train_moe.py can persist it in model config
# without instantiating a dataset object.
ACTION_DOWNSAMPLE_FACTOR: dict = {
    'AgiBotWorld-Beta-v2': 1,
    'Robochallenge_x2':    1,
    'robocoin_v2':         1,
    'robomindv2':          1,
    'robomind_v2.0_v2':    1,
    'robomind':            1,
    '10042':               1,
    '10053':               1,
    '10058':               1,
}

# Sampling interval multipliers
SAMPLING_INTERVAL_MIN_MULT = 0.5

# --- Coarse task-category resampling (Emu3SFTDatasetCoarseResample) ---
COARSE_TASK_PATTERN = re.compile(r"^\d+_train_([a-z]+)")

COARSE_DATASET_WEIGHTS = {
    "berkeley_autolab_ur5": 2.0,
    "bridgev2": 1.0,
    "calvin": 1.0,
    "cmu_play_fusion": 1.0,
    "droid": 0.2,
    "fmb": 1.0,
    "language_table": 0.1,
    "libero": 1.0,
    "maniskill": 1.0,
    "robocoin": 1.0,
    "rt1": 0.5,
    "SSv2": 0.5,
    "taco_play": 1.0,
    "toto": 1.0,
    "utaustin_mutex": 1.0,
    "viola": 1.0,
    "AgiBotWorld": 0.05,
    "AgiBotWorld-Beta-v2": 0.05,
    "bridge_data_v2_img1_v2": 1.0,
    "bridge_data_v2_img3_v2": 1.0,
    "bridge_data_v2_img4_v2": 1.0,
    "droid_success_only_v2": 1.0,
    "fractal20220817_data_v2": 1.0,
    "Robochallenge_x2": 1.0,
    "robocoin_v2": 1.0,
    "robomindv2": 0.1,
    "robomind_v2.0_v2": 0.1,
    "robomind": 0.5,
    "Egodex": 0.1,
    "10042": 0.3,
    "10053": 0.3,
    "10058": 0.3,
    "robosuite": 1.0,
    "robosuite_only_pick_0530": 1.0,
    "robosuite_0619": 1.0,
    "robosuite_other_0704": 1.0,
    "robosuite_0726": 1.0,
}


def parse_coarse_task(video_dir: str) -> str:
    """Extract coarse category from episode path, e.g. .../1013_train_pick_.../705 -> pick."""
    scene = osp.basename(video_dir.rstrip("/"))
    match = COARSE_TASK_PATTERN.match(scene)
    return match.group(1) if match else "unknown"

TASK_VIDEO_WEIGHT = 0.1
TEXT_WEIGHT = 1.0
AGENT_IMG_WEIGHT = 1.0
#########################################
ACTION_WEIGHT = 0.0
#########################################
PROG_WEIGHT = 3.0


TOKEN_WEIGHTS_MAP = {
    TOKEN_TYPE_PAD: 0.0,
    TOKEN_TYPE_VIDEO: TASK_VIDEO_WEIGHT,
    TOKEN_TYPE_TEXT: TEXT_WEIGHT,
    TOKEN_TYPE_IMG: AGENT_IMG_WEIGHT,
    TOKEN_TYPE_ACTION: ACTION_WEIGHT,
    TOKEN_TYPE_PROG: PROG_WEIGHT,
    TOKEN_TYPE_CURRENT_OBS: AGENT_IMG_WEIGHT,   # same weight as agent_img
    TOKEN_TYPE_NEXT_OBS:    AGENT_IMG_WEIGHT,   # same weight as agent_img
}
    
class Emu3SFTDataset(Dataset):
    debug_count = 0
    # 定义要过滤的任务列表（类变量）
    EXCLUDED_TASKS = {
        # # Spatial
        # "pick up the black bowl on the cookie box and place it on the plate",
        # "pick up the black bowl between the plate and the ramekin and place it on the plate",
        # # Object
        # "pick up the chocolate pudding and place it in the basket",
        # "pick up the milk and place it in the basket",
        # # Long
        # "put the white mug on the left plate and put the yellow and white mug on the right plate",
        # "put both the cream cheese box and the butter in the basket",
        # # Goal
        # "put the bowl on the plate",
        # "push the plate to the front of the stove",
        # "put the bowl on top of the cabinet",
        # "put the bowl on the stove",

        # sq
        # "flip the block",
        # "flip the cocowater",
        "push the plastic starfish with plastic rack",
        "scoop the bowl with ladle",
        "scoop the plate with ladle",
        "pick flash stick and place in basket",
        "pick flash stick and place in purple basket",
    }

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__()

        self.args = args
        # data args
        self.task_text_drop_prob = args.task_text_drop_prob
        self.task_video_drop_prob = getattr(args, 'task_video_drop_prob', TASK_VIDEO_DROP_PROB)
        self.action_weight = getattr(args, 'action_weight', ACTION_WEIGHT)
        self.token_weights_map = dict(TOKEN_WEIGHTS_MAP)
        self.token_weights_map[TOKEN_TYPE_ACTION] = self.action_weight
        agent_img_weight_override = getattr(args, 'agent_img_weight', -1.0)
        if agent_img_weight_override >= 0:
            self.token_weights_map[TOKEN_TYPE_IMG] = agent_img_weight_override
            self.token_weights_map[TOKEN_TYPE_CURRENT_OBS] = agent_img_weight_override
            self.token_weights_map[TOKEN_TYPE_NEXT_OBS] = agent_img_weight_override
        self.task_masked_frames = TASK_MASKED_FRAMES
        self.task_max_frames = TASK_MAX_FRAMES
        self.random_frame_sampling = args.random_frame_sampling
        self.raw_image = args.raw_image
        self.vision_processor_hub = "checkpoints/Emu3_VisionTokenizer"
        self._worker_image_processor = None

        # enable task filtering (default True if not provided)
        self.enable_task_filter = getattr(args, 'enable_task_filter', True)
        
        # Get data format
        self.data_format = getattr(args, 'data_format', 'pkl')
        
        # Conditional loading based on data_format
        if self.data_format == 'pkl':
            # Existing PKL loading (eager - full data in memory)
            with open(args.data_path,'rb') as f:
                self.data = pickle.load(f)
                bad_prefix = "data/H2R_organized/1013_train_flip_the_block_3/160"
                filtered = []
                for scene in self.data:
                    image_paths = scene.get("image", [])
                    first_image = image_paths[0] if image_paths else ""
                    if isinstance(first_image, str) and first_image.startswith(bad_prefix):
                        continue
                    filtered.append(scene)
                self.data = filtered
        elif self.data_format == 'json':
            # New JSON loading (lazy - only path list in memory)
            self.data = self._load_from_json(args.data_path)
            print(f"📄 JSON mode: Loaded {len(self.data)} video paths (lazy loading)")
            # Episode-level exclusion: filter by original_path against a provided JSON list.
            exclude_json = getattr(args, 'exclude_episode_json', None)
            if exclude_json:
                excluded_paths = self._load_excluded_episode_paths(exclude_json)
                original_len = len(self.data)
                self.data = [
                    item for item in self.data
                    if item.get('original_path') not in excluded_paths
                ]
                excluded_count = original_len - len(self.data)
                logging.warning(
                    "[Emu3SFTDataset] exclude_episode_json: excluded %d / %d episodes from %s",
                    excluded_count, original_len, exclude_json
                )
        else:
            raise ValueError(f"Invalid data_format: {self.data_format}. Must be 'pkl' or 'json'")

        if not self.random_frame_sampling and self.data_format == 'pkl':
            # Sliding window sampling only applies to PKL mode
            self.data = list(self.sliding_window_sampling(self.data, interval=args.action_frames*args.frames))

        # Apply task filtering if enabled (only for PKL mode)
        if self.enable_task_filter and self.data_format == 'pkl':
            original_len = len(self.data)
            # keep items whose text is not in EXCLUDED_TASKS
            self.data = [item for item in self.data if not self._should_exclude_task(item.get('text', ''))]
            excluded_count = original_len - len(self.data)
            print(f"🚫 Task filtering enabled. Excluded {excluded_count} items.")

        # weights
        dataset_weights = {
            # Sorted by dataset name (matching train_video_1node.sh order)
            'berkeley_autolab_ur5': 2.0,
            'bridgev2': 1.0,
            'calvin': 1.0,
            'cmu_play_fusion': 1.0,
            'droid': 0.2,
            'fmb': 1.0,
            'language_table': 0.1,
            'libero': 1.0,
            'maniskill': 1.0,
            'robocoin': 1.0,
            'rt1': 0.5,
            'SSv2': 0.5,
            'taco_play': 1.0,
            'toto': 1.0,
            'utaustin_mutex': 1.0,
            'viola': 1.0,
            # New datasets
            'AgiBotWorld': 0.05,
            'AgiBotWorld-Beta-v2': 0.05,
            'bridge_data_v2_img1_v2': 1.0,
            'bridge_data_v2_img3_v2': 1.0,
            'bridge_data_v2_img4_v2': 1.0,
            'droid_success_only_v2': 1.0,
            'fractal20220817_data_v2': 1.0,
            'Robochallenge_x2': 1.0,
            'robocoin_v2': 1.0,
            'robomindv2': 0.1,
            'robomind_v2.0_v2': 0.1,
            'robomind': 0.5,
            'Egodex': 0.1,
            '10042': 0.3,
            '10053': 0.3,
            '10058': 0.3,
            'robosuite': 1.0,
            'robosuite_only_pick_0530': 1.0,
            'robosuite_0619': 1.0,
            'robosuite_other_0704': 1.0,
            'robosuite_0726': 1.0
        }
        
        # Debug: Count dataset distribution
        from collections import Counter
        dataset_names = [d.get("dataset", "") for d in self.data]
        dataset_counts = Counter(dataset_names)
        print("\n" + "="*80)
        print("📊 Dataset Distribution in Loaded Data:")
        print("="*80)
        for dataset_name, count in sorted(dataset_counts.items(), key=lambda x: x[1], reverse=True):
            weight = dataset_weights.get(dataset_name, 1.0)
            has_weight = "✓" if dataset_name in dataset_weights else "✗"
            print(f"  [{has_weight}] {dataset_name:40s}: {count:8d} samples (weight: {weight:.2f})")
        print("="*80)
        
        # Check for datasets without defined weights
        undefined_datasets = [name for name in dataset_counts.keys() if name not in dataset_weights and name != ""]
        if undefined_datasets:
            print(f"⚠️  WARNING: {len(undefined_datasets)} dataset(s) without defined weights (will use default 1.0):")
            for name in undefined_datasets:
                print(f"     - '{name}'")
            print("="*80)
        print()
        
        self.datasets_weight = getattr(args, 'datasets_weight', True)
        if self.datasets_weight:
            self.sample_weights = [dataset_weights.get(d.get("dataset", ""), 1.0) for d in self.data]
            print(f"✓ Weighted sampling ENABLED with {len(self.sample_weights)} sample weights")
        else:
            # 即使不启用加权采样，也要设置 sample_weights（全部为 1.0）
            # 这确保了 WeightedSamplerTrainer 能够正常工作
            self.sample_weights = [1.0] * len(self.data)
            print(f"✓ Uniform sampling (all weights = 1.0) with {len(self.sample_weights)} samples")

        self.tokenizer = tokenizer
        self.bov = tokenizer.encode(args.visual_token_pattern.format(token_id=0))[0]
        self.eov = tokenizer.encode(args.visual_token_pattern.format(token_id=args.codebook_size - 1))[0]
        self.chat_template="You are a helpful assistant. USER: {image_prompt}{text_prompt}. ASSISTANT:"
        self.gen_template="You are a powerful painter. USER: {text} ASSISTANT:{image}"
        self.act_template="Action: {action_prompt}"
        self.VL = args.VL
        self.post_training = args.post_training

        self.dataset_fps = {
            # Default (10 FPS) - for baseline
            '1x': 10,
            
            # Low frequency datasets (5 FPS) - typically < 10Hz control
            'rt1': 5,
            'berkeley_autolab_ur5': 5,
            'bridgev2': 5,
            'SSv2': 5,
            
            # Medium frequency datasets (10 FPS) - default 10Hz control
            'calvin': 10,
            'cmu_play_fusion': 10,
            'fmb': 10,
            'language_table': 10,
            'libero': 10,
            'maniskill': 10,
            
            # High frequency datasets (15 FPS) - typically >= 15Hz control
            'droid': 15,
            'robocoin': 15,
            'taco_play': 15,
            'toto': 15,
            'utaustin_mutex': 15,
            'viola': 15,
            
            # New datasets (Defaulting to 10 or 30 as specified)
            'AgiBotWorld-Beta-v2': 24,
            'bridge_data_v2_img1_v2': 3,
            'bridge_data_v2_img3_v2': 3,
            'bridge_data_v2_img4_v2': 3,
            'droid_success_only_v2': 15,
            'fractal20220817_data_v2': 5,
            'Robochallenge_x2': 15,
            'robocoin_v2': 15,
            'robomindv2': 15,
            'robomind_v2.0_v2': 15,
            'robomind': 15,
            '10042': 24,
            '10053': 24,
            '10058': 24,
            'robosuite': 20,
            'robosuite_only_pick_0530': 20,
            'robosuite_0619': 10,
            'robosuite_other_0704': 10,
            'robosuite_0726': 10
        }

        # Per-dataset uniform action downsampling factor (see module-level ACTION_DOWNSAMPLE_FACTOR).
        self.action_downsample_factor = ACTION_DOWNSAMPLE_FACTOR
        
        # Cam mapping (eagerly loaded; see _init_cam_mapping)
        self.cam_mapping_dir = getattr(args, 'cam_mapping_dir', 'data/cam_mapping')
        self._init_cam_mapping()

        # Joint-action mapping (eagerly loaded; see _init_joint_action_mapping)
        self.joint_action_mapping_dir = getattr(args, 'joint_action_mapping_dir',
                                                'data/joint_action_mapping')
        self._init_joint_action_mapping()

        self.delta_joint_pos_norm_dir = getattr(args, 'delta_joint_pos_norm_dir','data/normalized')
        self._init_delta_joint_pos_norm()

        self.T = args.frames
        self.action_frames = args.action_frames
        # ref_action_frames controls the sampling interval for the reference task video.
        # When not specified, falls back to self.action_frames (same as agent).
        self.ref_action_frames = getattr(args, 'ref_action_frames', self.action_frames)
        
        self.actions = args.actions
        self.actions_format = args.actions_format
        self.joints          = args.joints
        self.joints_num_bins = 192   # <|extra_0|> .. <|extra_191|> (IDs 151646–151837)
        self.use_6d_rotation = args.use_6d_rotation

        # Online preprocessing flags (JSON mode only)
        self.use_relative_action   = args.use_relative_action
        self.remove_static_frames    = args.remove_static_frames
        self.static_rot_threshold    = args.static_rot_threshold    # radians
        self.static_trans_threshold  = args.static_trans_threshold  # metres
        self.static_gripper_threshold = getattr(args, "static_gripper_threshold", 0.0)
        self.use_indicator_prompt = getattr(args, "use_indicator_prompt", False)
        self.use_indicator_positive = bool(getattr(args, "use_indicator_positive", False))
        if self.use_indicator_positive and not self.use_indicator_prompt:
            logging.warning(
                "[Emu3SFTDataset] use_indicator_positive=True has no effect without "
                "use_indicator_prompt=True — ignoring use_indicator_positive.",
            )

        # Parse num_view_probs: JSON string → {int(n): float(prob)}
        # e.g. '{"1": 0.5, "2": 0.5}' → {1: 0.5, 2: 0.5}
        try:
            raw_probs = json.loads(args.num_view_probs)
            self.num_view_probs = {int(k): float(v) for k, v in raw_probs.items()}
            assert self.num_view_probs, "num_view_probs must not be empty"
        except Exception as e:
            logging.warning(f"Failed to parse num_view_probs='{args.num_view_probs}': {e}. Defaulting to {{1: 1.0}}")
            self.num_view_probs = {1: 1.0}
        self.action_padding = ACTION_PADDING
        self.skip_no_action = getattr(args, "skip_no_action", False)

        # Progress alignment args
        self.progress_bins = PROGRESS_BINS
        self.progress_threshold = PROGRESS_THRESHOLD
        self.video_window_bins = VIDEO_WINDOW_BINS
        
        # 使用全局导入的 smart_resize 函数（用于在 workers 中计算 resize 尺寸）
        self.smart_resize = smart_resize

        # 配置 resize 参数（agent image 和 task video 可独立配置，min == max）
        # agent_image_pixels / task_video_pixels 由 DataArguments 注入，始终存在
        self.agent_min_pixels = args.agent_image_pixels
        self.agent_max_pixels = args.agent_image_pixels
        self.task_min_pixels  = args.task_video_pixels
        self.task_max_pixels  = args.task_video_pixels
        self.use_augmentation = getattr(args, 'use_augmentation', False)

        print("="*80)
        print("🖼️  RAW IMAGE MODE ENABLED")
        print("="*80)
        print(f"   ✓ smart_resize imported")
        print(f"   ✓ agent_image_pixels = {self.agent_min_pixels}")
        print(f"   ✓ task_video_pixels  = {self.task_min_pixels}")
        print(f"   ✓ Image loading: PIL Image → smart_resize → numpy array")
        print(f"   ✓ Tokenization: In Model forward (GPU), not in Dataset (CPU)")
        print(f"   ✓ Placeholder strategy: Dataset generates placeholder tokens")
        print()
        if self.actions_format == "openvla":
            self.action_tokenizer = ActionTokenizer(tokenizer, bins=256, min_action=-1.0, max_action=1.0)
        elif self.actions_format == "fast":
            self.fast_path = args.action_tokenizer_path
            try:
                self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)
            except Exception:
                if self.fast_path not in sys.path:
                    sys.path.append(self.fast_path)
                from processing_action_tokenizer import UniversalActionProcessor
                self.action_tokenizer = UniversalActionProcessor.from_pretrained(self.fast_path)

    def __len__(self):
        return len(self.data)

    def _data_warn(self, key: str, msg: str) -> None:
        """Emit logging.warning when DATA_WARNING_FLAGS[key] is True (default True if key missing)."""
        if DATA_WARNING_FLAGS.get(key, True):
            logging.warning(msg)

    # ==================== JSON Mode Helper Methods ====================

    def _compute_smart_target_size_from_path(self, first_path, factor=8, min_pixels=None, max_pixels=None):
        """(width, height) from smart_resize using one reference path (image or video://)."""
        if min_pixels is None:
            logging.warning(
                "_compute_smart_target_size_from_path: min_pixels not provided; "
                "falling back to self.agent_min_pixels=%d. "
                "Pass explicit min_pixels to avoid unintended agent-pixel reuse for task video.",
                self.agent_min_pixels,
            )
            min_pixels = self.agent_min_pixels
        if max_pixels is None:
            logging.warning(
                "_compute_smart_target_size_from_path: max_pixels not provided; "
                "falling back to self.agent_max_pixels=%d. "
                "Pass explicit max_pixels to avoid unintended agent-pixel reuse for task video.",
                self.agent_max_pixels,
            )
            max_pixels = self.agent_max_pixels
        if isinstance(first_path, str) and first_path.startswith("video://"):
            video_path = first_path[8:].split("::")[0]
            vr = decord.VideoReader(video_path, num_threads=1)
            first_frame = vr[0].asnumpy()
            orig_height, orig_width = first_frame.shape[:2]
            del vr
        else:
            with Image.open(first_path) as img:
                orig_width, orig_height = img.size
        h_resized, w_resized = self.smart_resize(
            orig_height, orig_width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        return (w_resized, h_resized)

    def _sample_aug_params(self) -> dict:
        """Sample augmentation parameters once per sample.

        Returns a dict of scalar values (all resolution-independent fractions or
        absolute scalars).  Pass the same dict to _apply_aug() for every
        frame/view that should share identical augmentation within one sample.
        """
        apply_blur = random.random() < 0.5
        crop_scale = random.uniform(0.8, 1.0)
        return {
            'brightness': random.uniform(0.7, 1.3),
            'contrast':   random.uniform(0.7, 1.3),
            'saturation': random.uniform(0.7, 1.3),
            'hue':        random.uniform(-0.05, 0.05),
            # blur_sigma=None means no blur for this sample
            'blur_sigma': random.uniform(0.1, 2.0) if apply_blur else None,
            # Crop: uniform scale applied to both h and w; top/left as fractions of
            # the remaining slack so they are independent of absolute image size.
            'crop_scale': crop_scale,
            'top_frac':   random.uniform(0.0, 1.0),
            'left_frac':  random.uniform(0.0, 1.0),
        }

    def _get_worker_image_processor(self):
        """Lazily initialize the image processor inside each DataLoader worker."""
        if self._worker_image_processor is None:
            self._worker_image_processor = AutoImageProcessor.from_pretrained(
                self.vision_processor_hub,
                trust_remote_code=True,
            )
            logging.warning(
                "[Emu3SFTDataset] Worker-side image processor initialized from %s; "
                "raw-image normalization now runs in dataset workers.",
                self.vision_processor_hub,
            )
        return self._worker_image_processor

    def _normalize_resized_images_worker(self, resized_images):
        """Normalize resized HWC uint8 images to CHW float tensors in workers.

        Args:
            resized_images: list[np.ndarray], each [H, W, C], dtype=uint8

        Returns:
            list[torch.FloatTensor], each [C, H, W]
        """
        processor = self._get_worker_image_processor()
        pixel_values_list = []
        for img_array in resized_images:
            processed = processor(
                img_array,
                do_resize=False,
                return_tensors="pt",
            )
            pixel_values = processed["pixel_values"]
            assert pixel_values.ndim == 4 and pixel_values.shape[0] == 1, (
                f"Expected pixel_values shape [1, C, H, W], got {tuple(pixel_values.shape)}"
            )
            pixel_values_list.append(pixel_values[0].contiguous())
        return pixel_values_list

    def _apply_aug(self, pil_images: list, params: dict) -> list:
        """Apply fixed augmentation params to a list of PIL Images.

        All frames receive *identical* transforms (same brightness factor,
        same crop box as a fraction, etc.) so temporal and view consistency
        is guaranteed when the caller reuses the same `params` dict.

        Args:
            pil_images: List[PIL.Image] — all at the same (W, H).
            params:     Dict returned by _sample_aug_params().

        Returns:
            List[PIL.Image] at the same (W, H) as the inputs.

        Shape contract:
            Input:  [PIL(W,H)] × N
            Output: [PIL(W,H)] × N  (crop+resize preserves spatial dims)
        """
        assert pil_images, "_apply_aug received an empty image list"
        result = []
        for img in pil_images:
            w, h = img.size
            # --- Color jitter (SimCLR order: brightness → contrast → saturation → hue) ---
            img = TF.adjust_brightness(img, params['brightness'])
            img = TF.adjust_contrast(img, params['contrast'])
            img = TF.adjust_saturation(img, params['saturation'])
            img = TF.adjust_hue(img, params['hue'])
            # --- Gaussian blur (optional) ---
            if params['blur_sigma'] is not None:
                img = img.filter(ImageFilter.GaussianBlur(radius=params['blur_sigma']))
            # --- Random crop + resize back to original spatial size ---
            crop_h = max(1, int(h * params['crop_scale']))
            crop_w = max(1, int(w * params['crop_scale']))
            # top/left as fractions of the slack space; clamped implicitly by max(0,…)
            top  = int(params['top_frac']  * max(0, h - crop_h))
            left = int(params['left_frac'] * max(0, w - crop_w))
            img = TF.crop(img, top, left, crop_h, crop_w)
            img = img.resize((w, h), Image.BILINEAR)   # restore original spatial dims
            result.append(img)
        return result

    def _load_frame(self, paths, target_size: tuple = None, auto_resize: bool = False,
                    factor: int = 8, min_pixels: int = None, max_pixels: int = None):
        """
        Simplified batch loader for images and video frames.
        
        Assumes: All paths in a batch are either all videos (from same video) or all images.
        
        Args:
            paths: Single path string or list of paths (all same type)
            target_size: Optional (width, height) tuple for resizing
            auto_resize: If True, calculate target_size using smart_resize
            factor: Factor for smart_resize (default: 8)
            min_pixels: Min pixels for smart_resize
            max_pixels: Max pixels for smart_resize
            
        Returns:
            - If auto_resize=True: (image(s), target_size)
            - Otherwise: image(s)
        """
        # Set default values — callers must pass explicit values; None triggers a loud warning.
        if min_pixels is None:
            logging.warning(
                "_load_frame: min_pixels not provided; "
                "falling back to self.agent_min_pixels=%d. "
                "Pass explicit min_pixels to avoid unintended agent-pixel reuse for task video.",
                self.agent_min_pixels,
            )
            min_pixels = self.agent_min_pixels
        if max_pixels is None:
            logging.warning(
                "_load_frame: max_pixels not provided; "
                "falling back to self.agent_max_pixels=%d. "
                "Pass explicit max_pixels to avoid unintended agent-pixel reuse for task video.",
                self.agent_max_pixels,
            )
            max_pixels = self.agent_max_pixels
        
        # Handle single vs list
        is_single = isinstance(paths, str)
        path_list = [paths] if is_single else paths
        
        if not path_list:
            return [] if not is_single else None
        
        try:
            # Determine type from first path
            first_path = path_list[0]
            is_video = isinstance(first_path, str) and first_path.startswith("video://")
            
            results = []
            calculated_target_size = None
            
            if is_video:
                # All are video frames from the same video
                # Parse video path from first path
                path_info = first_path[8:]  # Remove "video://"
                video_path = path_info.split('::')[0]
                
                # Collect all frame indices
                frame_indices = []
                for p in path_list:
                    parts = p[8:].split('::')
                    frame_indices.append(int(parts[1]))
                
                # Auto-resize: get dimensions from frame 0
                if auto_resize:
                    vr = decord.VideoReader(video_path, num_threads=1)
                    first_frame = vr[0].asnumpy()
                    orig_height, orig_width = first_frame.shape[:2]
                    del vr
                    
                    # Calculate target_size
                    h_resized, w_resized = self.smart_resize(
                        orig_height, orig_width,
                        factor=factor,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels
                    )
                    calculated_target_size = (w_resized, h_resized)
                    target_size = calculated_target_size
                
                # Batch read all frames with optional direct resize
                if target_size is not None:
                    target_width, target_height = target_size
                    vr = decord.VideoReader(
                        video_path, 
                        num_threads=1,
                        width=target_width,
                        height=target_height
                    )
                else:
                    vr = decord.VideoReader(video_path, num_threads=1)
                
                frames_np = vr.get_batch(frame_indices).asnumpy()
                del vr
                
                # Convert to PIL Images (already at target size if specified)
                for frame in frames_np:
                    img = Image.fromarray(frame.astype(np.uint8)).convert('RGB')
                    results.append(img)
            
            else:
                # All are image files
                # Auto-resize: get dimensions from first image
                if auto_resize:
                    img = Image.open(first_path)
                    orig_width, orig_height = img.size
                    
                    h_resized, w_resized = self.smart_resize(
                        orig_height, orig_width,
                        factor=factor,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels
                    )
                    calculated_target_size = (w_resized, h_resized)
                    target_size = calculated_target_size
                
                # Load all images
                for img_path in path_list:
                    img = Image.open(img_path).convert('RGB')
                    if target_size is not None:
                        target_width, target_height = target_size
                        if img.size != (target_width, target_height):
                            img = img.resize((target_width, target_height))
                    results.append(img)
            
            # Return based on mode
            if auto_resize:
                return (results[0], calculated_target_size) if is_single else (results, calculated_target_size)
            else:
                return results[0] if is_single else results
                
        except Exception as e:
            logging.warning(f"Failed to load frames from {paths}: {e}")
            # Return black placeholder
            placeholder_size = target_size if target_size else (128, 128)
            placeholder = Image.new('RGB', placeholder_size, (0, 0, 0))
            
            if auto_resize:
                return (placeholder, placeholder_size) if is_single else ([placeholder] * len(path_list), placeholder_size)
            else:
                return placeholder if is_single else [placeholder] * len(path_list)
    
    def _apply_path_transform(self, path, dataset_name):
        """
        Apply path transformation rules based on dataset type.
        
        This enables path prefix remapping for different datasets, useful for
        data migration or reorganization scenarios.
        
        Example:
            path = 'data/task1/instruction.txt'
            dataset_name = 'AgiBotWorld'
            transform = {'data': 'data_local'}
            -> returns 'data/task1/instruction.txt'
        
        Args:
            path: Original file path
            dataset_name: Dataset name (e.g., 'AgiBotWorld', 'BridgeV2')
        
        Returns:
            Transformed path or original path if no transformation applies
        """
        # Only apply in JSON mode
        if self.data_format != 'json':
            return path
        
        # Skip if no dataset name provided
        if dataset_name is None:
            return path
        
        # Get transformation rules for this dataset
        transforms = get_path_transforms(dataset_name)
        
        if not transforms:
            return path
        
        # Apply first matching prefix transformation
        for old_prefix, new_prefix in transforms.items():
            if path.startswith(old_prefix):
                transformed = path.replace(old_prefix, new_prefix, 1)
                return transformed
        
        return path
    
    def _fs_parent_dir_from_media_path(self, path):
        """Directory containing the media file; matches _load_frame handling of video:// paths."""
        if isinstance(path, str) and path.startswith("video://"):
            fs_file = path[8:].split("::")[0]
            return osp.dirname(fs_file)
        return osp.dirname(path)
    
    def _parse_video_path(self, path_str, dataset_name=None):
        """
        Parse video path to extract segment information.
        
        Only parses segment format for datasets in SEGMENT_PARSING_DATASETS.
        Other datasets (like DROID with timestamps in paths) are treated as simple paths.
        
        Formats:
            - Simple: "/path/to/video"
            - With segment (only for whitelisted datasets): "/path/to/video:segment_id:start-end"
            - Example: "/data/AgiBotWorld/task1:0:100-200"
        
        Args:
            path_str: Path string to parse
            dataset_name: Dataset name (e.g., 'AgiBotWorld', 'DROID')
        
        Returns:
            dict: {
                'video_dir': str,
                'segment_id': int or None,
                'frame_start': int or None,
                'frame_end': int or None,
                'original_path': str
            }
        """
        # Check if this dataset requires segment parsing
        needs_segment_parsing = dataset_name in SEGMENT_PARSING_DATASETS if dataset_name else False
        
        # If no colons or dataset doesn't need segment parsing, treat as simple path
        if ':' not in path_str or not needs_segment_parsing:
            return {
                'video_dir': path_str,
                'segment_id': None,
                'frame_start': None,
                'frame_end': None,
                'original_path': path_str
            }
        
        # Parse segment format for whitelisted datasets
        parts = path_str.rsplit(':', 2)  # Split from right, max 3 parts
        
        if len(parts) != 3:
            # Format incorrect, treat as simple path
            logging.warning(f"Path format incorrect '{path_str}'. Treating as simple path.")
            return {
                'video_dir': path_str,
                'segment_id': None,
                'frame_start': None,
                'frame_end': None,
                'original_path': path_str
            }
        
        video_dir, segment_id_str, frame_range_str = parts
        
        try:
            # Parse segment_id
            segment_id = int(segment_id_str)
            
            # Parse frame_range "456-651"
            if '-' in frame_range_str:
                frame_start_str, frame_end_str = frame_range_str.split('-')
                frame_start = int(frame_start_str)
                frame_end = int(frame_end_str)
            else:
                # Format incorrect, treat as simple path
                logging.warning(f"Failed to parse frame range '{frame_range_str}' for dataset '{dataset_name}'. Treating as simple path.")
                return {
                    'video_dir': path_str,
                    'segment_id': None,
                    'frame_start': None,
                    'frame_end': None,
                    'original_path': path_str
                }
            
            return {
                'video_dir': video_dir,
                'segment_id': segment_id,
                'frame_start': frame_start,
                'frame_end': frame_end,
                'original_path': path_str
            }
        except (ValueError, AttributeError) as e:
            # Parse failed, treat as simple path
            logging.warning(f"Failed to parse video path '{path_str}' for dataset '{dataset_name}': {e}. Treating as simple path.")
            return {
                'video_dir': path_str,
                'segment_id': None,
                'frame_start': None,
                'frame_end': None,
                'original_path': path_str
            }
    
    def _get_available_views(self, video_info):
        """
        Get available views (camera angles) for a video.
        
        Priority:
            1. Check for .mp4 files (e.g., images.mp4, gripper_images.mp4)
            2. Check for subdirectories (e.g., images/, gripper_images/)
        
        Args:
            video_info: dict with 'video_dir' and optional 'segment_id' keys
        
        Returns:
            list[str]: View names (e.g., ['images', 'gripper_images', 'front', 'wrist1'])
        """
        video_dir = video_info['video_dir'] if isinstance(video_info, dict) else video_info
        segment_id = video_info.get('segment_id') if isinstance(video_info, dict) else None
        
        # If segment_id exists, look in segment subdirectory
        if segment_id is not None:
            search_dir = osp.join(video_dir, str(segment_id))
        else:
            search_dir = video_dir
        
        if not osp.exists(search_dir):
            logging.warning(f"Directory does not exist: {search_dir}")
            return []
        
        # Priority 1: Check for mp4 files
        mp4_files = glob.glob(osp.join(search_dir, '*.mp4'))
        if mp4_files:
            # Return mp4 filenames without extension as view names
            views = [osp.splitext(osp.basename(mp4))[0] for mp4 in mp4_files]
            return sorted(views)
        
        # Priority 2: Check for subdirectories
        try:
            subdirs = [d for d in os.listdir(search_dir) 
                      if osp.isdir(osp.join(search_dir, d))]
            if subdirs:
                return sorted(subdirs)
        except Exception as e:
            logging.warning(f"Failed to list subdirectories in {search_dir}: {e}")
        
        return []
    
    def _get_files(self, video_info, view):
        """
        Get list of frame paths/references for a view.
        
        Supports:
            - Image sequences: returns list of .jpg/.png file paths
            - MP4 videos: returns list of "video://<path>::<idx>::<w>x<h>" strings
            - Segmented videos: respects frame_start/frame_end from video_info
        
        Args:
            video_info: dict from _parse_video_path()
            view: str, view name (e.g., 'images', 'gripper_images', 'front', 'wrist1')
        
        Returns:
            list[str]: Frame paths or video:// protocol strings
        """
        video_dir = video_info['video_dir'] if isinstance(video_info, dict) else video_info
        segment_id = video_info.get('segment_id') if isinstance(video_info, dict) else None
        frame_start = video_info.get('frame_start') if isinstance(video_info, dict) else None
        frame_end = video_info.get('frame_end') if isinstance(video_info, dict) else None
        
        # Determine search directory
        if segment_id is not None:
            search_dir = osp.join(video_dir, str(segment_id))
        else:
            search_dir = video_dir
        
        if not osp.exists(search_dir):
            logging.warning(f"Directory does not exist: {search_dir}")
            return []
        
        # Check for mp4 file
        mp4_path = osp.join(search_dir, f"{view}.mp4")
        if osp.exists(mp4_path):
            # MP4 format: generate video:// protocol strings
            try:
                import decord
                decord.bridge.set_bridge('native')
                vr = decord.VideoReader(mp4_path, num_threads=1)
                total_frames = len(vr)
                
                if total_frames == 0:
                    logging.warning(f"MP4 file {mp4_path} has 0 frames")
                    del vr
                    return []
                
                # Determine frame range
                if frame_start is not None and frame_end is not None:
                    # Use specified frame range
                    start = max(0, frame_start)
                    end = min(total_frames - 1, frame_end)
                    frame_indices = range(start, end + 1)
                else:
                    # Use all frames
                    frame_indices = range(total_frames)
                
                # Generate video:// protocol paths (without target size)
                # Target size will be calculated and passed by the caller
                del vr  # Release VideoReader
                return [f"video://{mp4_path}::{idx}" for idx in frame_indices]
            except Exception as e:
                logging.warning(f"Failed to read mp4 file {mp4_path}: {e}")
                return []
        
        # Check for image sequence directory
        img_dir = osp.join(search_dir, view)
        if osp.exists(img_dir) and osp.isdir(img_dir):
            # Image sequence format
            try:
                # Look for .jpg or .png files
                all_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    all_files.extend(glob.glob(osp.join(img_dir, ext)))
                
                # Use natural sort to handle numeric sequences correctly (e.g., 2.jpg < 10.jpg)
                all_files = sorted(all_files, key=natural_sort_key)
                
                if not all_files:
                    logging.warning(f"No image files found in {img_dir}")
                    return []
                
                # Apply frame range if specified
                if frame_start is not None and frame_end is not None:
                    start = max(0, frame_start)
                    end = min(len(all_files) - 1, frame_end)
                    selected_files = all_files[start:end + 1]
                else:
                    selected_files = all_files
                
                return selected_files
            except Exception as e:
                logging.warning(f"Failed to list image files in {img_dir}: {e}")
                return []
        # sq
        # logging.warning(f"No valid data found for view '{view}' in {search_dir}")
        return []
    
    def _instruction_filenames_for_dataset(self, dataset_name):
        """Ordered basenames: dataset-specific first (if configured), then instruction.txt."""
        default = "instruction.txt"
        if dataset_name is None:
            return [default]
        alt = DATASET_INSTRUCTION_FILENAME.get(str(dataset_name))
        if not alt or alt == default:
            return [default]
        return [alt, default]

    def _get_task_description(self, video_info):
        """
        Task text from instruction file(s). Per directory (segment first, then episode root),
        tries DATASET_INSTRUCTION_FILENAME[dataset] if set, else instruction.txt.

        Args:
            video_info: dict with 'video_dir', optional 'segment_id', optional 'dataset'
        """
        video_dir = video_info['video_dir'] if isinstance(video_info, dict) else video_info
        segment_id = video_info.get('segment_id') if isinstance(video_info, dict) else None
        dataset_name = video_info.get('dataset') if isinstance(video_info, dict) else None

        search_bases = []
        if segment_id is not None:
            search_bases.append(osp.join(video_dir, str(segment_id)))
        search_bases.append(video_dir)

        for base in search_bases:
            for fn in self._instruction_filenames_for_dataset(dataset_name):
                instruction_path = self._apply_path_transform(osp.join(base, fn), dataset_name)
                if not osp.exists(instruction_path):
                    continue
                try:
                    with open(instruction_path, 'r', encoding='utf-8') as f:
                        return f.read().strip()
                except Exception as e:
                    logging.warning(f"Failed to read {instruction_path}: {e}")

        self._data_warn(
            "missing_instruction_file",
            f"No instruction file found for {video_dir}, skipping sample (resample in __getitem__)",
        )
        raise SilentFilterError(f"missing instruction file under {video_dir}")

    # ── Mapping init helpers (called once from __init__) ──────────────────────

    def _init_cam_mapping(self) -> None:
        """Eagerly load all *_cam_mapping.json files into self._cam_mapping_cache.

        Cache: {dataset_name: {normpath(task_path): cam_list}}
        task_path = dirname(episode_dir) using the pre-transform raw path.
        """
        self._cam_mapping_cache: dict = {}
        if not osp.isdir(self.cam_mapping_dir):
            logging.warning("[_init_cam_mapping] cam_mapping_dir not found: %s", self.cam_mapping_dir)
            return
        for fname in os.listdir(self.cam_mapping_dir):
            if not fname.endswith('_cam_mapping.json'):
                continue
            ds    = fname[:-len('_cam_mapping.json')]
            fpath = osp.join(self.cam_mapping_dir, fname)
            try:
                with open(fpath, 'r') as f:
                    raw = json.load(f)
                # Pre-build normpath index for O(1) task-level lookup
                self._cam_mapping_cache[ds] = {osp.normpath(k): v for k, v in raw.items()}
                logging.info("[_init_cam_mapping] Loaded cam_mapping for '%s' (%d tasks)", ds, len(raw))
            except Exception as e:
                logging.warning("[_init_cam_mapping] Failed to load %s: %s", fpath, e)

    def _init_joint_action_mapping(self) -> None:
        """Eagerly load all *_joint_action_mapping.json files into self._joint_action_mapping_cache.

        Cache: {dataset_name: mapping_dict}
        """
        self._joint_action_mapping_cache = load_joint_action_mapping_cache(
            self.joint_action_mapping_dir
        )

    def _init_delta_joint_pos_norm(self):
        """Load all delta_joint_pos normalization JSONs at init time.
        
        File structure:
            {delta_joint_pos_norm_dir}/{dataset_name}_normalized.json
        
        Each JSON contains:
            {
                "norm_stats": {
                "dataset_name": {
                    "mean": [8 values],
                    "std": [8 values],
                    "min": [8 values],
                    "delta": [8 values]
                }
                }
            }
        """
        self._delta_joint_pos_norm_cache = {}
        
        if not osp.exists(self.delta_joint_pos_norm_dir):
            logging.warning(
                f"[_init_delta_joint_pos_norm] Directory not found: "
                f"{self.delta_joint_pos_norm_dir}"
            )
            return
        
        for fname in os.listdir(self.delta_joint_pos_norm_dir):
            if not fname.endswith('_normalized.json'):
                continue
            
            # Extract dataset_name from filename
            # e.g., "robosuite_normalized.json" -> "robosuite"
            dataset_name = fname.replace('_normalized.json', '')
            
            json_path = osp.join(self.delta_joint_pos_norm_dir, fname)
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                
                # Extract norm_stats for this dataset
                if 'norm_stats' in data and dataset_name in data['norm_stats']:
                    stats = data['norm_stats'][dataset_name]
                    self._delta_joint_pos_norm_cache[dataset_name] = {
                        'mean': np.array(stats['mean'], dtype=np.float32),
                        'std': np.array(stats['std'], dtype=np.float32),
                        'min': np.array(stats['min'], dtype=np.float32),
                        'delta': np.array(stats['delta'], dtype=np.float32),
                    }
                    logging.info(
                        f"[_init_delta_joint_pos_norm] Loaded norm for '{dataset_name}' "
                        f"from {fname}"
                    )
                else:
                    logging.warning(
                        f"[_init_delta_joint_pos_norm] Invalid structure in {fname}"
                    )
            except Exception as e:
                logging.warning(
                    f"[_init_delta_joint_pos_norm] Failed to load {fname}: {e}"
                )

    def _get_cam_list_from_mapping(self, video_info, dataset_name: str):
        """Return the ordered cam list for this episode from the cam_mapping JSON, or None.

        Lookup key = normpath(dirname(video_dir)) using the pre-transform raw path.
        Returns None if no mapping file exists for this dataset or if the task path
        is not found in the index. Caller logs and raises CamMappingError.
        """
        cache = self._cam_mapping_cache.get(dataset_name)
        if cache is None:
            return None
        video_dir = video_info['video_dir'] if isinstance(video_info, dict) else video_info
        task_path = osp.normpath(osp.dirname(video_dir.rstrip('/')))
        cam_list = cache.get(task_path)
        return cam_list   # list[str] or None

    def _select_views_from_cam_list(self, cam_list: list) -> list:
        """Sample n_views camera names from cam_list using self.num_view_probs.

        Rules:
          - Eligible n_views = keys of num_view_probs that are ≤ len(cam_list).
          - If no eligible count exists, clamp to len(cam_list) with a warning.
          - n_views == len(cam_list) → return all cameras.
          - n_views <  len(cam_list) → random subset of indices, output in cam_list order.
        """
        max_views = len(cam_list)
        eligible  = [n for n in self.num_view_probs if n <= max_views]
        if not eligible:
            logging.warning(
                "[_select_views_from_cam_list] num_view_probs keys %s all exceed "
                "cam_list length %d — using all %d cameras.",
                list(self.num_view_probs.keys()), max_views, max_views,
            )
            return list(cam_list)
        weights = [self.num_view_probs[n] for n in eligible]
        n_views = random.choices(eligible, weights=weights, k=1)[0]
        if n_views >= max_views:
            return list(cam_list)
        idx = sorted(random.sample(range(max_views), n_views))
        return [cam_list[i] for i in idx]

    def _select_view_combination(self, dataset_name, available_views, video_info=None):
        """
        Select camera views from cam_mapping JSON and num_view_probs subsampling.

        Args:
            dataset_name: str, dataset identifier
            available_views: list[str], available view names on disk
            video_info: dict with 'video_dir'; required for mapping lookup

        Returns:
            list[str]: Ordered view names.
                views[0] is the primary view (frame-count reference, task/progress lookup).
                views[1:] are extra views (additional cameras beyond the primary).

        Raises:
            CamMappingError: no mapping file, task not in mapping, empty cam_list, or disk missing views.
        """
        if video_info is None:
            logging.warning(
                "[_select_view_combination] video_info is None; "
                "cam_mapping requires video_info (dataset=%s).",
                dataset_name,
            )
            raise CamMappingError(
                "video_info is required for cam_mapping-based view selection"
            )

        cam_list = self._get_cam_list_from_mapping(video_info, dataset_name)
        if cam_list is None:
            if dataset_name not in self._cam_mapping_cache:
                logging.warning(
                    "[_select_view_combination] No cam_mapping file for dataset %r "
                    "(expected %s_cam_mapping.json under cam_mapping_dir).",
                    dataset_name,
                    dataset_name,
                )
                raise CamMappingError(
                    f"No cam_mapping file for dataset {dataset_name!r}"
                )
            video_dir = video_info["video_dir"] if isinstance(video_info, dict) else video_info
            task_path = osp.normpath(osp.dirname(video_dir.rstrip("/")))
            logging.warning(
                "[_select_view_combination] task_path %r not in cam_mapping for dataset %r",
                task_path,
                dataset_name,
            )
            raise CamMappingError(
                f"task_path {task_path!r} not in cam_mapping for dataset {dataset_name!r}"
            )

        if not cam_list:
            video_dir = video_info["video_dir"] if isinstance(video_info, dict) else video_info
            task_path = osp.normpath(osp.dirname(video_dir.rstrip("/")))
            raise CamMappingError(f"Empty cam_list in mapping for task {task_path!r}")

        video_dir = video_info["video_dir"] if isinstance(video_info, dict) else video_info
        missing = [v for v in cam_list if v not in available_views]
        if missing:
            logging.warning(
                "[_select_view_combination] Disk missing views required by cam_mapping: %s "
                "(available_views=%s, video_dir=%s)",
                missing,
                available_views,
                video_dir,
            )
            raise CamMappingError(
                f"cam_mapping requires views {missing} not on disk (available={available_views!r})"
            )

        return self._select_views_from_cam_list(cam_list)
    
    @staticmethod
    def _load_excluded_episode_paths(exclude_json_path: str) -> set:
        """Load a set of episode original_paths to exclude from training.

        Args:
            exclude_json_path: Comma-separated path(s) to JSON file(s), each containing
                a list of episode path strings (same format as the training data JSON).
                Multiple files are unioned together.

        Returns:
            set of path strings; matched against item['original_path'] in self.data.

        Raises:
            ValueError: if any JSON file does not contain a list.
        """
        excluded: set = set()
        for single_path in [p.strip() for p in exclude_json_path.split(',') if p.strip()]:
            with open(single_path) as f:
                paths = json.load(f)
            if not isinstance(paths, list):
                raise ValueError(
                    f"exclude_episode_json must contain a JSON list, got {type(paths).__name__} "
                    f"in {single_path}"
                )
            excluded.update(local_hit_path(path) for path in paths)
        return excluded

    def _load_from_json(self, json_path_arg):
        """
        Lazy JSON loading: only load video path list and metadata.
        Item structure is constructed dynamically in _get_single_item().
        
        Supports multiple input formats:
            - Single JSON file path: "/path/to/dataset1.json"
            - Comma-separated paths: "/path/to/dataset1.json,/path/to/dataset2.json"
            - List of paths: ["/path/to/dataset1.json", "/path/to/dataset2.json"]
        
        Args:
            json_path_arg: str or list, JSON file path(s)
        
        Returns:
            list: List of parsed video path dicts with metadata
                [{
                    'video_dir': str,
                    'segment_id': int or None,
                    'frame_start': int or None,
                    'frame_end': int or None,
                    'dataset': str,  # extracted from path or filename
                    'original_path': str
                }, ...]
        """
        # Parse input to list of JSON file paths
        if isinstance(json_path_arg, str):
            json_paths = [p.strip() for p in json_path_arg.split(',')]
        elif isinstance(json_path_arg, list):
            json_paths = json_path_arg
        else:
            raise ValueError(f"Invalid json_path type: {type(json_path_arg)}. Expected str or list.")
        
        # Helper to extract dataset name from JSON filename
        def get_dataset_name_from_file(json_path):
            """
            Extract dataset name from JSON filename.
            Examples:
                - /path/to/berkeley_autolab_ur5_video_paths.json -> berkeley_autolab_ur5
                - /path/to/agibot_data.json -> agibot_data
            """
            base = osp.basename(json_path)
            name = base.replace('_video_paths.json', '').replace('.json', '')
            return name
        
        # Load and parse paths from each JSON file
        all_parsed_data = []
        dataset_stats = {}  # Track counts per dataset
        
        for json_path in json_paths:
            if not osp.exists(json_path):
                logging.warning(f"JSON file not found: {json_path}, skipping")
                continue
            if "data/H2R_organized/1013_train_flip_the_block_3/160" in json_path:
                logging.warning(f"Bad data: {json_path}, skipping")
                continue
            
            print(f"📂 Loading video paths from: {json_path}")
            
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    path_list = json.load(f)
                
                if not isinstance(path_list, list):
                    logging.warning(f"JSON file {json_path} content is not a list, skipping")
                    continue
                
                # Extract dataset name from filename (can be overridden by path parsing)
                file_dataset_name = get_dataset_name_from_file(json_path)
                
                # Parse each path and attach metadata
                parsed_batch = []
                for path_str in path_list:
                    # Pass dataset name to enable segment parsing for whitelisted datasets
                    parsed = self._parse_video_path(local_hit_path(path_str), dataset_name=file_dataset_name)
                    # Use dataset name extracted from JSON filename
                    parsed['dataset'] = file_dataset_name
                    parsed_batch.append(parsed)
                
                # Update statistics
                dataset_name = parsed_batch[0]['dataset'] if parsed_batch else file_dataset_name
                dataset_stats[dataset_name] = dataset_stats.get(dataset_name, 0) + len(parsed_batch)
                
                all_parsed_data.extend(parsed_batch)
                print(f"  ✓ Loaded {len(parsed_batch)} paths from {osp.basename(json_path)}")
                
            except Exception as e:
                logging.error(f"Failed to load JSON file {json_path}: {e}")
                continue
        
        if not all_parsed_data:
            raise ValueError("No valid video paths loaded from JSON files")
        
        # Print summary statistics
        print("\n" + "="*60)
        print("📊 JSON Data Loading Summary")
        print("="*60)
        print(f"Total JSON files loaded: {len([p for p in json_paths if osp.exists(p)])}")
        print(f"Total video paths: {len(all_parsed_data)}")
        print("\nDataset Distribution:")
        for dataset_name, count in sorted(dataset_stats.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(all_parsed_data)) * 100
            print(f"  • {dataset_name:30s}: {count:6d} paths ({percentage:5.1f}%)")
        print("="*60 + "\n")
        
        return all_parsed_data
    
    def _construct_json_item(self, index, forced_views=None):
        """
        Dynamically construct item structure from JSON path data.
        Uses cam_mapping + num_view_probs to select camera views.

        Args:
            index: int, index into self.data
            forced_views: list[str] or None.  When provided, steps 1-2 (view
                discovery and selection) are skipped and these views are used
                directly.  Useful for evaluation where the view set is fixed.

        Returns:
            dict: Compatible with PKL format
                {
                    'text': str,          # task description
                    'views_images': list[list[str]],  # [view][frame]
                    'action': np.ndarray or None,
                    'joint_all': np.ndarray or None,
                    'dataset': str,
                    '_selected_views': list[str],     # view names used
                    '_progress_list': list[float] or None,
                    '_indicator_list': list[str] or None,  # when use_indicator_prompt
                    '_task_video_available': bool,
                    '_ep_raw': dict or None,          # raw episode dict (for eval)
                }
        """
        video_info = self.data[index]
        dataset_name = video_info['dataset']

        if forced_views is not None:
            # Eval path: skip view discovery and selection.
            views = list(forced_views)
        else:
            # 1. Get available views
            available_views = self._get_available_views(video_info)

            if not available_views:
                logging.error(f"No views found for index {index}, path: {video_info['original_path']}")
                return {
                    'text': 'error',
                    'views_images': [[]],
                    'action': None,
                    'dataset': dataset_name,
                    '_selected_views': [],
                    '_ep_raw': None,
                }

            # 2. Select view combination using cam_mapping
            # views[0] = primary view (frame-count reference); views[1:] = extra views
            views = self._select_view_combination(dataset_name, available_views, video_info=video_info)  # list[str]

        # 3. Load frame paths for all selected views
        views_images = [self._get_files(video_info, view=v) for v in views]
        primary_paths = views_images[0]

        # Filter: Check if sample has enough frames based on physical time
        # Get dataset FPS, default to 10 if not found
        dataset_fps = self.dataset_fps.get(dataset_name, 10)
        required_frames = dataset_fps * MIN_PHYSICAL_SECONDS_THRESHOLD

        if len(primary_paths) < required_frames:
            raise SilentFilterError(f"Insufficient frames: {len(primary_paths)} < {required_frames}")

        # 4. Get task description from instruction.txt
        task_text = self._get_task_description(video_info)
        # Task filtering for JSON format: mirror PKL-mode filter using the same EXCLUDED_TASKS set.
        # SilentFilterError is caught by __getitem__ retry loop, which resamples a different index.
        if self.enable_task_filter and self._should_exclude_task(task_text):
            raise SilentFilterError(f"Task excluded by filter: {task_text!r}")

        # 5. Load action and joint data.
        # _load_action_and_joint returns normalised arrays + the raw episode dict.
        # The raw dict is used by steps 5c/5d when relative-action features are enabled;
        # it is otherwise ignored and will be GC'd.
        action_data = None
        joint_all   = None   # float32 [T, D_joint] — all frames; indexed after sampling
        _ep_raw     = None   # raw episode dict (raw_actions, col_map, action_keys, nmd, …)
        if self.actions:
            action_data, joint_all, _ep_raw = self._load_action_and_joint(video_info)

            # action, joint, and image frame counts must all agree — no silent truncation.
            if action_data is not None:
                if len(action_data) != len(primary_paths):
                    raise SilentFilterError(
                        f"action length {len(action_data)} != image frames {len(primary_paths)} "
                        f"for {video_info['video_dir']}"
                    )
                if joint_all is not None and len(joint_all) != len(action_data):
                    raise SilentFilterError(
                        f"joint length {len(joint_all)} != action length {len(action_data)} "
                        f"for {video_info['video_dir']}"
                    )

            if self.skip_no_action and action_data is None:
                raise SilentFilterError("missing action data")

        # 5b-pre. Load progress info and task-video flag against the full (pre-downsample) primary_paths.
        # load_progress_info only needs primary_paths[0] for directory lookup; the returned dict
        # covers all original frames, so we must build progress_list here and filter it in sync
        # with every subsequent index-selection step (5b downsampling, 5d static-frame removal).
        agent_progress_info  = self.load_progress_info(primary_paths, dataset_name)
        task_video_available = self.check_task_video_available(primary_paths, dataset_name)

        if agent_progress_info is not None:
            sorted_keys   = sorted([int(k) for k in agent_progress_info.keys()])
            progress_list = [agent_progress_info[str(k)] for k in sorted_keys]
            if len(progress_list) != len(primary_paths):
                raise SilentFilterError(
                    f"progress_list length {len(progress_list)} != "
                    f"primary_paths length {len(primary_paths)}"
                )
        else:
            progress_list = None

        indicator_list = None
        if self.use_indicator_prompt and not self.use_indicator_positive:
            agent_indicator_info = self.load_indicator_info(primary_paths, dataset_name)
            if agent_indicator_info is not None:
                sorted_ind_keys = sorted([int(k) for k in agent_indicator_info.keys()])
                indicator_list = [agent_indicator_info[str(k)] for k in sorted_ind_keys]
                if len(indicator_list) != len(primary_paths):
                    raise SilentFilterError(
                        f"indicator_list length {len(indicator_list)} != "
                        f"primary_paths length {len(primary_paths)}"
                    )

        # 5c. Compute relative actions for filtering / round-trip verification.
        # 5d. Static-frame removal.
        # Greedy forward scan: from the current anchor frame, advances to the first
        # subsequent frame whose displacement exceeds threshold, then repeats.
        # Filtering is applied to raw_actions (and to normalised action_data when abs
        # actions are used directly).  Both branches also filter views_images, joint_all,
        # and progress_list.
        _total_frames_before = len(primary_paths)   # snapshot before any filtering
        if self.remove_static_frames \
                and _ep_raw is not None and _ep_raw.get('raw_actions') is not None:
            active_indices = self._get_active_indices(
                _ep_raw['raw_actions'],
                _ep_raw['action_keys'],
                _ep_raw['col_map'],
                self.static_rot_threshold,
                self.static_trans_threshold,
                threshold_gripper=self.static_gripper_threshold,
            )
            if len(active_indices) < len(primary_paths):
                # When use_relative_action is True, action_data (normalised abs) is discarded
                # in step 5e; pass None to avoid wasting work on it.
                _action_arg = None if self.use_relative_action else action_data
                views_images, _action_arg, joint_all, progress_list, indicator_list = self._apply_indices(
                    active_indices, views_images, _action_arg, joint_all, progress_list, indicator_list
                )
                if not self.use_relative_action:
                    action_data = _action_arg
                primary_paths = views_images[0]
                # raw_actions must be filtered so step 5e sees the correct sequence.
                _ep_raw['raw_actions'] = _ep_raw['raw_actions'][active_indices]
            static_keep_ratio = len(active_indices) / _total_frames_before
        else:
            static_keep_ratio = 1.0

        # 5e. If relative actions are requested, recompute from the (filtered) raw_actions
        # so that rel deltas are between adjacent frames in the kept sequence.
        if self.use_relative_action \
                and _ep_raw is not None and _ep_raw.get('raw_actions') is not None:
            rel_actions_final, _ = self._compute_relative_actions(
                _ep_raw['raw_actions'], _ep_raw['action_keys'], _ep_raw['col_map']
            )
            action_data = self._normalize_relative_actions(
                rel_actions_final, _ep_raw['action_keys'], _ep_raw['nmd'],
                ds_factor=1,
            )

        # 7. Construct unified structure
        return {
            'text': task_text,
            'views_images': views_images,         # list[list[str]]: [v_idx][frame_idx]
            'action': action_data,                # np.float32 [T, D_action] or None
            'joint_all': joint_all,               # np.float32 [T, D_joint] or None
            'dataset': dataset_name,
            '_selected_views': views,             # list[str]: stored for task-video view alignment
            '_progress_list': progress_list,      # list[float] sorted by frame index, or None
            '_indicator_list': indicator_list,    # list[str] per frame, or None
            '_task_video_available': task_video_available, # bool
            '_ep_raw': _ep_raw,                   # raw episode dict; None if actions not loaded
            'static_keep_ratio': static_keep_ratio,  # float in (0, 1]: frames retained after static removal
        }
    
    def _infer_view_from_paths(self, paths):
        """
        Infer view name from frame paths (fallback when agent_selected_views not available).
        
        Examples:
            "/data/task1/images/frame_0.jpg" -> "images"
            "/data/task1/front/0001.jpg" -> "front"
            "video:///data/task1/images.mp4::0::256x256" -> "images"
            "video:///data/task1/wrist1.mp4::0::128x128" -> "wrist1"
        
        Args:
            paths: list[str], frame paths
        
        Returns:
            str: View name (default to 'images')
        """
        if not paths or len(paths) == 0:
            return 'images'
        
        first_path = paths[0]
        
        # Handle video:// protocol
        if isinstance(first_path, str) and first_path.startswith("video://"):
            # Parse: "video:///path/to/view.mp4::0::256x256"
            path_part = first_path[8:].split('::')[0]  # Get video file path
            # Extract view from filename (e.g., "images.mp4" -> "images")
            view_name = osp.splitext(osp.basename(path_part))[0]
            return view_name
        
        # Handle regular file path
        if isinstance(first_path, str):
            # Get parent directory name (e.g., "/data/task1/images/frame_0.jpg" -> "images")
            parent_dir = osp.basename(osp.dirname(first_path))
            return parent_dir
        
        return 'images'  # Default fallback
    
    # ── Joint-action mapping helpers ──────────────────────────────────────────

    def _load_joint_action_mapping(self, dataset_name: str):
        """Look up the pre-loaded joint_action_mapping for a dataset.

        All mapping JSONs are loaded at __init__ time; this method is a
        pure cache lookup. Returns None (with a one-time warning) if no
        mapping file was found for the given dataset.
        """
        if dataset_name in self._joint_action_mapping_cache:
            return self._joint_action_mapping_cache[dataset_name]
        # Dataset not present in any pre-loaded mapping file
        logging.warning(
            "[_load_joint_action_mapping] No mapping for dataset '%s' — "
            "action and joint_data will be None.", dataset_name,
        )
        self._joint_action_mapping_cache[dataset_name] = None  # cache the miss
        return None

    def _resolve_mapping_entry(self, mapping: dict, video_dir: str):
        """Select the matching entry from a joint_action_mapping dict.

        Single-key dicts: return the unique value unconditionally.
        Multi-key dicts: derive sub_data_path = dirname(dirname(video_dir)) and
                         find the first key that is a prefix of sub_data_path.
        """
        if len(mapping) == 1:
            return next(iter(mapping.values()))
        sub_data_path = osp.dirname(osp.dirname(video_dir.rstrip('/')))
        for key, value in mapping.items():
            if sub_data_path.startswith(key):
                return value
        logging.warning(
            "[_resolve_mapping_entry] No matching key for sub_data_path=%r in mapping keys=%s",
            sub_data_path, list(mapping.keys()),
        )
        return None

    def _parse_field_norms(self, field_key: str, nmd: dict):
        """Extract (min_vals, delta_vals) for a field from norm_min_delta.

        Raises RuntimeError if the field is absent or any value is 'nan'.
        """
        return parse_field_norms(field_key, nmd)

    def _build_norm_vectors(self, action_keys, nmd, ds_factor=1,
                            use_relative=False, use_6d_rotation=False):
        """Build flat (nm, nd) float32 norm arrays for a list of action keys.

        Handles three modes uniformly so that both training normalisation and
        eval unnormalisation use identical logic:

          use_relative=False, use_6d_rotation=False  →  absolute, Euler
          use_relative=False, use_6d_rotation=True   →  absolute, 6D rotation
          use_relative=True                          →  relative axis-angle
              (6D rotation is never used for relative actions)

        Args:
            action_keys    : list[str]  active absolute action field names
            nmd            : dict       norm_min_delta dict from mapping entry
            ds_factor      : int        action_downsample_factor (relative only)
            use_relative   : bool       look up key+"_relative" and scale pos/rot
            use_6d_rotation: bool       expand rotation fields to 6D identity norm

        Returns:
            (nm, nd): float32 [D] arrays; nm = norm_min, nd = norm_delta
        """
        return build_norm_vectors(
            action_keys,
            nmd,
            ds_factor=ds_factor,
            use_relative=use_relative,
            use_6d_rotation=use_6d_rotation,
        )

    def _load_delta_joint_pos_norm(self, dataset_name: str):
        """Look up the pre-loaded delta_joint_pos normalization for a dataset.
        
        Returns:
            dict with keys: 'mean', 'std', 'min', 'delta' (all np.float32 [8])
            or None if not found
        """
        if dataset_name in self._delta_joint_pos_norm_cache:
            return self._delta_joint_pos_norm_cache[dataset_name]
        
        logging.warning(
            f"[_load_delta_joint_pos_norm] No normalization for dataset '{dataset_name}'"
        )
        self._delta_joint_pos_norm_cache[dataset_name] = None
        return None

    def _load_delta_joint_pos_from_file(self, video_dir: str):
        """Load delta_joint_pos.json from episode directory.
        
        Args:
            video_dir: Path to episode directory (e.g., /path/to/episode_dir)
        
        Returns:
            np.ndarray [T, 8] or None if file not found
        """
        delta_json_path = osp.join(video_dir, "delta_joint_pos.json")
        
        if not osp.exists(delta_json_path):
            logging.warning(
                f"[_load_delta_joint_pos_from_file] File not found: {delta_json_path}"
            )
            return None
        
        try:
            with open(delta_json_path, 'r') as f:
                data = json.load(f)
            
            # data is a list of lists: [[d1,...,d8], [d1,...,d8], ...]
            delta_joint_pos = np.array(data, dtype=np.float32)  # [T, 8]
            
            if delta_joint_pos.ndim != 2 or delta_joint_pos.shape[1] != 8:
                logging.warning(
                    f"[_load_delta_joint_pos_from_file] Invalid shape {delta_joint_pos.shape} "
                    f"in {delta_json_path}, expected [T, 8]"
                )
                return None
            
            return delta_joint_pos
        
        except Exception as e:
            logging.warning(
                f"[_load_delta_joint_pos_from_file] Failed to load {delta_json_path}: {e}"
            )
            return None

    def _load_episode_raw(self, video_info):
        """Open the episode JSON once and return raw (un-normalised) arrays + norm parameters.

        All JSON-open, key-resolution, and array-assembly logic lives here.
        Normalization is a single one-liner that callers apply themselves:
            np.clip(2*(raw - nm) / nd - 1, -1, 1)

        Returns a dict on success, None on failure:
            raw_actions : float32 [T, D_action]  assembled (incl. 6D if use_6d_rotation)
            raw_joints  : float32 [T, D_joint]   assembled
            col_map     : dict[str, (int, int)]  key → (start_col, dim) in raw_actions
            a_nm, a_nd  : float32 [D_action]  action norm min / delta
            j_nm, j_nd  : float32 [D_joint]   joint  norm min / delta
            action_keys : list[str]  active action keys (for _relative suffix lookup)
            nmd         : dict  norm_min_delta from mapping entry
        """
        video_dir    = video_info['video_dir'] if isinstance(video_info, dict) else video_info
        dataset_name = video_info.get('dataset') if isinstance(video_info, dict) else None

        # A. Resolve mapping entry
        mapping = self._load_joint_action_mapping(dataset_name)
        if mapping is None:
            return None   # warning already emitted
        entry = self._resolve_mapping_entry(mapping, video_dir)
        if entry is None:
            return None

        action_keys = entry.get('action_keys', [])
        joint_keys  = entry.get('joint_keys',  [])
        nmd         = entry['norm_min_delta']

        # B. Locate episode JSON — raw video_dir, no path transform
        video_dir     = video_dir.rstrip('/')
        ep_name       = osp.basename(video_dir)
        json_path     = osp.join(video_dir, f"{ep_name}.json")
        bad_json_path = osp.join(video_dir, "bad_action.json")

        if not osp.exists(json_path):
            if osp.exists(bad_json_path):
                return None
            self._data_warn(
                "action_json_not_found",
                f"Action JSON not found at: {json_path}",
            )
            return None

        try:
            with open(json_path, 'r') as f:
                raw = json.load(f)
            entries     = raw['data']
            first_entry = entries[0]

            # C. Action: Load from delta_joint_pos.json instead of episode JSON
            active_action_keys = []
            raw_actions = None
            a_nm = a_nd = None
            col_map = {}  # For delta_joint_pos, col_map is simple: {0-7: delta_joints, 7: gripper}

            # Load delta_joint_pos from file
            raw_actions = self._load_delta_joint_pos_from_file(video_dir)

            if raw_actions is not None:
                # Load normalization parameters
                norm_stats = self._load_delta_joint_pos_norm(dataset_name)
                
                if norm_stats is not None:
                    # Use min and delta for normalization (consistent with original logic)
                    a_nm = norm_stats['min']    # [8]
                    a_nd = norm_stats['delta']  # [8]
                    
                    # Build col_map for delta_joint_pos
                    # All 8 dimensions are treated as a single "delta_joint_pos" field
                    col_map['delta_joint_pos'] = (0, 8)
                else:
                    # No normalization available, cannot proceed
                    logging.warning(
                        f"[_load_episode_raw] No normalization for dataset '{dataset_name}', "
                        f"skipping action data for {video_dir}"
                    )
                    raw_actions = None
            else:
                logging.warning(
                    f"[_load_episode_raw] Failed to load delta_joint_pos.json for {video_dir}"
                )

            # D. Joint: same pattern, assemble raw matrix
            raw_joints = None
            j_nm = j_nd = None
            if joint_keys:
                active_joint_keys = []
                for key in joint_keys:
                    if key not in first_entry:
                        self._data_warn("missing_joint_key",
                            f"Joint key '{key}' missing in {json_path}, skipping.")
                        continue
                    active_joint_keys.append(key)

                if active_joint_keys:
                    j_nm, j_nd = build_joint_norm_vectors(active_joint_keys, nmd)
                    rows = []
                    for e in entries:
                        vec = []
                        for key in active_joint_keys:
                            val = e[key]
                            vec.extend(val) if isinstance(val, (list, tuple)) else vec.append(val)
                        rows.append(vec)
                    raw_joints = np.array(rows, dtype=np.float32)   # [T, D_joint]

            return {
                'raw_actions':  raw_actions,
                'raw_joints':   raw_joints,
                'col_map':      col_map,
                'a_nm': a_nm,  'a_nd': a_nd,
                'j_nm': j_nm,  'j_nd': j_nd,
                'action_keys':  active_action_keys,
                'nmd':          nmd,
            }

        except Exception as e:
            logging.warning(f"[_load_episode_raw] Failed for {json_path}: {e}")
            return None

    def _load_action_and_joint(self, video_info):
        """Load, normalise, and return episode actions, joints, and the raw episode dict.

        Returns:
            action_data: float32 [T, D_action] normalised to [-1, 1], or None.
            joint_data:  float32 [T, D_joint]  normalised to [-1, 1], or None.
            ep_raw:      dict returned by _load_episode_raw (contains raw_actions, col_map,
                         action_keys, nmd, etc.); None if loading failed.
        """
        r = self._load_episode_raw(video_info)
        if r is None:
            return None, None, None
        action_data = np.clip(2.0 * (r['raw_actions'] - r['a_nm']) / r['a_nd'] - 1.0, -1.0, 1.0) \
                      if r['raw_actions'] is not None else None
        joint_data  = np.clip(2.0 * (r['raw_joints']  - r['j_nm']) / r['j_nd'] - 1.0, -1.0, 1.0) \
                      if r['raw_joints']  is not None else None
        return action_data, joint_data, r

    # ── Preprocessing helpers ──────────────────────────────────────────────────

    @staticmethod
    def _apply_indices(indices, views_images, action_data, joint_all, progress_list=None,
                       indicator_list=None):
        """Apply an index subset to all episode arrays simultaneously.

        Called in _construct_json_item for static-frame removal (and may be used for striding).

        Args:
            indices      : list[int] or np.ndarray — selected frame positions
            views_images : list[list[str]] — [v_idx][frame_idx]
            action_data  : np.ndarray [T, D] or None
            joint_all    : np.ndarray [T, D] or None
            progress_list: list[float] or None
            indicator_list: list[str] or None — per-frame positive/negative labels

        Returns:
            (views_images, action_data, joint_all, progress_list, indicator_list) after selection
        """
        views_images = [[vp[i] for i in indices] for vp in views_images]
        if action_data    is not None: action_data    = action_data[indices]
        if joint_all      is not None: joint_all      = joint_all[indices]
        if progress_list  is not None: progress_list  = [progress_list[i] for i in indices]
        if indicator_list is not None:
            indicator_list = [indicator_list[i] for i in indices]
        return views_images, action_data, joint_all, progress_list, indicator_list

    @staticmethod
    def _compute_relative_actions(raw_actions, action_keys, col_map):
        """Compute per-frame relative actions from raw absolute action data.

        Field type is detected from key name (no hardcoded field names):
          *_position → T_rel: local-frame translation delta  R_t^T @ (pos_{t+1} - pos_t)
          *_rotation → v_rel: axis-angle delta  rotvec(R_t^T @ R_{t+1})
          other      → copied as-is (e.g. gripper)

        Rotation input may be either:
          - 3D Euler ZYX [roll, pitch, yaw]  (col_map dim == 3)
          - 6D matrix columns [a|b]          (col_map dim == 6)
        Both are converted to SO(3) for the relative computation.

        For T_rel the paired rotation key is resolved by replacing '_position' with
        '_rotation' in the key name. If no such key exists in col_map, falls back to
        world-frame translation delta.

        Args:
            raw_actions: float32/64 [T, D_action] — unnormalized absolute actions
            action_keys: list[str]                — active field names (in column order)
            col_map:     dict[str, (int, int)]    — key → (start_col, dim) in raw_actions

        Returns:
            float64 [T, D_rel]:
              *_position / *_rotation keys → 3 cols each (T_rel / v_rel)
              other keys                   → original dim cols (copied)
            Last frame is zero-padded.
        """
        T   = len(raw_actions)
        raw = raw_actions.astype(np.float64)   # float64 for SO(3) precision

        # Helper: recover [T, 3, 3] rotation matrix from raw columns
        def _R_from_col(start, dim):
            if dim == 6:
                # 6D: first two columns of R; third = cross product
                a = raw[:, start:start+3]
                b = raw[:, start+3:start+6]
                c = np.cross(a, b)                             # [T, 3]
                return np.stack([a, b, c], axis=-1)            # [T, 3, 3]
            else:
                # 3D Euler ZYX [roll, pitch, yaw]
                ypr = raw[:, start:start+3][:, ::-1]          # → [yaw, pitch, roll]
                return _SciRotation.from_euler(
                    "ZYX", ypr.reshape(-1, 3)).as_matrix()    # [T, 3, 3]

        # Compute output dimension per key
        out_dim = {}
        for key in action_keys:
            out_dim[key] = 3 if ('_position' in key or '_rotation' in key) else col_map[key][1]

        # Build output column map
        out_result = np.zeros((T, sum(out_dim[k] for k in action_keys)), dtype=np.float64)
        out_off = 0
        out_start = {}
        for key in action_keys:
            out_start[key] = out_off
            out_off += out_dim[key]

        # Pre-build rotation matrices once per rotation key (reused by paired position keys)
        R_cache = {}
        for key in action_keys:
            if '_rotation' in key:
                s, d = col_map[key]
                R_cache[key] = _R_from_col(s, d)              # [T, 3, 3]

        for key in action_keys:
            src_s, src_d = col_map[key]
            dst_s        = out_start[key]

            if '_position' in key:
                pos     = raw[:, src_s:src_s+3]               # [T, 3]
                rot_key = key.replace('_position', '_rotation')
                if rot_key in R_cache:
                    R     = R_cache[rot_key]                   # [T, 3, 3]
                    if T > 1:
                        R_t_T = R[:-1].transpose(0, 2, 1)     # [T-1, 3, 3]
                        delta = (pos[1:] - pos[:-1])[:, :, np.newaxis]
                        out_result[:-1, dst_s:dst_s+3] = (R_t_T @ delta)[:, :, 0]
                else:
                    # No paired rotation → world-frame delta
                    logging.warning(
                        f"[_compute_relative_actions] no rotation key for '{key}'; "
                        "using world-frame position delta."
                    )
                    if T > 1:
                        out_result[:-1, dst_s:dst_s+3] = pos[1:] - pos[:-1]

            elif '_rotation' in key:
                R = R_cache[key]                               # [T, 3, 3]
                if T > 1:
                    R_t_T = R[:-1].transpose(0, 2, 1)
                    R_rel = R_t_T @ R[1:]                      # [T-1, 3, 3]
                    v_rel = _SciRotation.from_matrix(
                        R_rel.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 3)
                    out_result[:-1, dst_s:dst_s+3] = v_rel

            else:
                # gripper / other: copy as-is
                out_result[:, dst_s:dst_s+src_d] = raw[:, src_s:src_s+src_d]

        return out_result, out_start   # ([T, D_rel] last frame zero-padded, key→col_start dict)

    def _normalize_relative_actions(self, rel_raw, action_keys, nmd, ds_factor: int = 1):
        """Normalise relative actions using per-key norms with a '_relative' suffix.

        Delegates norm-vector construction to _build_norm_vectors(use_relative=True)
        so that training normalisation and eval unnormalisation share identical logic.

        Args:
            rel_raw    : float64 [T, D_rel]  raw relative actions
            action_keys: list[str]           active abs action keys (same order / dim)
            nmd        : dict                norm_min_delta from mapping entry
            ds_factor  : int                 action_downsample_factor for this dataset

        Returns:
            float32 [T, D_rel] normalised to [-1, 1]
        """
        nm, nd = self._build_norm_vectors(
            action_keys, nmd, ds_factor=ds_factor, use_relative=True
        )
        return np.clip(2.0 * (rel_raw.astype(np.float32) - nm) / nd - 1.0, -1.0, 1.0)

    @staticmethod
    def _get_active_indices(
        raw_actions, action_keys, col_map,
        threshold_rot, threshold_trans, threshold_gripper=0.0,
    ):
        """Return indices of frames with sufficient motion in any arm/field.

        Uses a greedy forward scan: starting from frame 0 (anchor), advances to the
        first subsequent frame whose displacement from the anchor exceeds any threshold,
        makes that frame the new anchor, and repeats.  This guarantees roughly uniform
        motion spacing between kept frames and avoids bulk-removing continuous segments.

        Displacement metrics (anchor → candidate frame t):
          *_position : L2 distance  ||pos[t] - pos[anchor]||₂  > threshold_trans
          *_rotation : geodesic angle  arccos(clip((tr(R_anchor^T @ R[t]) - 1) / 2, -1, 1))
                       > threshold_rot  (rotation matrices precomputed in batch)
          *gripper*  : max absolute change  max|raw[t, cols] - raw[anchor, cols]|
                       > threshold_gripper  (only when threshold_gripper > 0)

        Frame 0 is always kept so the episode always has at least one frame.

        Args:
            raw_actions      : [T, D_abs]          raw absolute actions
            action_keys      : list[str]            active field names
            col_map          : dict[str, (int,int)] key → (start_col, dim)
            threshold_rot    : float                radians — geodesic rotation distance threshold
            threshold_trans  : float                metres  — L2 position distance threshold
            threshold_gripper: float                absolute change threshold for *gripper* fields.
                               0.0 (default) disables gripper check.

        Returns:
            list[int] sorted indices of kept frames
        """
        T = len(raw_actions)
        if T == 0:
            return []

        # --- Precompute rotation matrices [T, 3, 3] for each *_rotation key (batch) ---
        raw = raw_actions.astype(np.float64)
        R_all = {}
        for key in action_keys:
            if '_rotation' in key:
                s, d = col_map[key]
                if d == 6:
                    a = raw[:, s:s+3]; b = raw[:, s+3:s+6]
                    R_all[key] = np.stack([a, b, np.cross(a, b)], axis=-1)  # [T, 3, 3]
                else:  # dim == 3: Euler ZYX stored as [roll, pitch, yaw]
                    ypr = raw[:, s:s+3][:, ::-1]                            # flip → [yaw, pitch, roll]
                    R_all[key] = _SciRotation.from_euler("ZYX", ypr).as_matrix()  # [T, 3, 3]

        # --- Greedy forward scan ---
        kept   = [0]
        anchor = 0

        while anchor < T - 1:
            N    = T - anchor - 1                      # number of remaining candidate frames
            mask = np.zeros(N, dtype=bool)             # [N]: True → exceeds threshold from anchor

            for key in action_keys:
                s, d = col_map[key]

                if '_position' in key:
                    delta = raw[anchor+1:, s:s+3] - raw[anchor, s:s+3]      # [N, 3]
                    mask |= np.linalg.norm(delta, axis=1) > threshold_trans

                elif '_rotation' in key:
                    R_anchor_T  = R_all[key][anchor].T                       # [3, 3]
                    R_remaining = R_all[key][anchor+1:]                      # [N, 3, 3]
                    R_rel       = R_anchor_T @ R_remaining                   # [N, 3, 3] broadcast
                    traces      = np.einsum('nii->n', R_rel)                 # [N]
                    mask |= np.arccos(np.clip((traces - 1) / 2, -1., 1.)) > threshold_rot

                elif 'gripper' in key:
                    if threshold_gripper > 0.0:
                        delta = np.abs(raw[anchor+1:, s:s+d] - raw[anchor, s:s+d])  # [N, d]
                        mask |= np.any(delta > threshold_gripper, axis=1)

                else:
                    logging.warning(
                        f"[_get_active_indices] unrecognized action key '{key}' "
                        "(not *_position, *_rotation, or *gripper*) — skipped."
                    )

            hits = np.nonzero(mask)[0]
            if len(hits) == 0:
                break
            anchor = anchor + 1 + int(hits[0])
            kept.append(anchor)

        return kept

    # ==================== End of JSON Mode Helper Methods ====================

    def sliding_window_sampling(self, data, interval=5):
        """
        Implement sliding window sampling using a generator.
        """
        for item in data:
            T = len(item['image'])
            if T <= interval:
                raise ValueError("Length of 'image', 'action', and 'gripper' must be greater than 'interval'.")
            for start_idx in range(0, T - interval + 1, 1):
                new_item = item.copy()
                new_item.update({
                    'image': item['image'][start_idx:start_idx+interval],
                    'delta_joint_pos': item['delta_joint_pos'][start_idx:start_idx+interval],
                    'side_image': item['side_image'][start_idx:start_idx+interval],
                })
                yield new_item

    def random_frames_to_tensor(self, views_paths, T, action_prompt=None, action_frames_list=None):
        """
        Sample frames from all camera views simultaneously using shared frame indices.

        Args:
            views_paths: list[list[str]] — ordered view paths; views_paths[0] is the primary view
                (used for frame-count validation and start_idx sampling).
            T: int — number of agent steps to sample.
            action_prompt: Optional action array (np.ndarray or similar).
            action_frames_list: Optional list of per-step frame intervals.

        Returns:
            If action_prompt is not None:
                (placeholder_tokens_per_view, selected_actions, start_idx, frame_indices, resized_views, agent_unified_size)
            Else:
                (placeholder_tokens_per_view, start_idx, frame_indices, resized_views, agent_unified_size)

            agent_unified_size: (width, height) computed from agent pixels — discarded by _get_single_item
                (task video independently computes its own task_unified_size via load_task_video_frames).

            placeholder_tokens_per_view: list[Tensor] — one per view, each shape [T, token_h, token_w];
                token grid is shared (from primary view's smart_resize).
                CRITICAL: the caller must call format_video_prompt for EACH view's placeholder so
                that the number of placeholder positions in input_ids matches the number of images
                added to all_resized_images (one per view per step).
            resized_views: list[list[np.ndarray]] — [v_idx][frame_idx], primary view is [0].
        """
        # Frame count check on primary view (views_paths[0])
        primary_paths = views_paths[0]
        if len(primary_paths) < T:
            logging.error(f"❌ Sample has insufficient frames!")
            logging.error(f"   Required frames (T): {T}")
            logging.error(f"   Available frames: {len(primary_paths)}")
            first_path = str(primary_paths[0]) if primary_paths else 'EMPTY LIST'
            logging.error(f"   First image path: {first_path}")
            if primary_paths:
                if 'video://' in first_path:
                    logging.error(f"   Video source: {first_path.split('::')[0].replace('video://', '')}")
                else:
                    logging.error(f"   Parent directory: {osp.dirname(first_path)}")
            raise ValueError(f"Insufficient frames: need {T}, got {len(primary_paths)}")

        start_idx = random.randint(0, len(primary_paths) - T)

        # Build frame indices from action_frames_list or continuous fallback
        if action_frames_list is not None:
            frame_indices = []
            cumulative = start_idx
            for af in action_frames_list:
                frame_indices.append(cumulative)
                cumulative += af
        else:
            print('warning: continuous sampling')
            frame_indices = list(range(start_idx, start_idx + T))

        agent_unified_size = self._compute_smart_target_size_from_path(
            primary_paths[frame_indices[0]], factor=8,
            min_pixels=self.agent_min_pixels, max_pixels=self.agent_max_pixels
        )
        w_r, h_r = agent_unified_size
        token_h, token_w = h_r // 8, w_r // 8

        resized_views = []
        placeholder_tokens_per_view = []
        # Sample augmentation params once — reused across all views so that all
        # camera angles receive identical transforms within this agent observation.
        agent_aug_params = self._sample_aug_params() if self.use_augmentation else None
        for vp in views_paths:
            v_frame_paths = [vp[idx] for idx in frame_indices]
            v_images = self._load_frame(
                v_frame_paths,
                target_size=agent_unified_size,
                auto_resize=False,
                factor=8,
                min_pixels=self.agent_min_pixels,
                max_pixels=self.agent_max_pixels,
            )
            if agent_aug_params is not None:
                v_images = self._apply_aug(v_images, agent_aug_params)
            resized_views.append([np.array(img, dtype=np.uint8) for img in v_images])
            placeholder_tokens_per_view.append(
                torch.zeros(len(v_images), token_h, token_w, dtype=torch.long)
            )

        # Return with or without actions
        if action_prompt is not None:
            selected_actions = action_prompt[start_idx:start_idx + T]
            return (
                placeholder_tokens_per_view,
                selected_actions,
                start_idx,
                frame_indices,
                resized_views,
                agent_unified_size,
            )
        else:
            return (
                placeholder_tokens_per_view,
                start_idx,
                frame_indices,
                resized_views,
                agent_unified_size,
            )
    
    def pad_tensor(self, tensor, max_length, pad_value):
        """Pads a tensor to a specified maximum length."""
        current_length = tensor.shape[-1]
        if current_length < max_length:
            pad_length = max_length - current_length
            padding = torch.full((pad_length,), fill_value=pad_value, dtype=tensor.dtype)
            tensor = torch.cat([tensor, padding], dim=-1)
        return tensor

    def load_progress_info(self, image_paths_list, dataset_name=None):
        """
        从 info_dtw.json 加载进度信息
        
        Args:
            image_paths_list: 图像路径列表，如 scene["image"]
            dataset_name: JSON 模式下路径前缀变换（与 _apply_path_transform 一致）
        
        Returns:
            dict: {"frame_idx": progress_value} 或 None（如果文件不存在）
        """
        if not image_paths_list or len(image_paths_list) == 0:
            logging.warning("Empty image paths list, cannot load progress info")
            return None
        
        parent_dir = self._fs_parent_dir_from_media_path(image_paths_list[0])
        
        # Try candidate dirs: current parent, then one level up.
        # The two-level search is needed for JSON mode where paths include a
        # view subfolder (e.g., /video_dir/images/frame.png → parent is /video_dir/images).
        candidate_dirs = [parent_dir, osp.dirname(parent_dir)]
        
        for search_dir in candidate_dirs:
            search_dir = self._apply_path_transform(search_dir, dataset_name)
            # If bad_info_dtw.json exists, this is an expected "bad" episode, return None silently
            bad_info_path = osp.join(search_dir, "bad_info_dtw.json")
            if osp.exists(bad_info_path):
                return None
            
            info_path = osp.join(search_dir, "info_dtw.json")
            if not osp.exists(info_path):
                continue
            
            try:
                with open(info_path, 'r') as f:
                    data = json.load(f)
                if "aligned_progress" not in data:
                    logging.warning(f"'aligned_progress' key not found in {info_path}")
                    continue
                return data["aligned_progress"]
            except Exception as e:
                continue
        
        logging.debug("No valid aligned_progress in info_dtw.json in %s", candidate_dirs)
        return None

    def load_indicator_info(self, image_paths_list, dataset_name=None):
        """
        Load indicator.json: per-frame strings (e.g. 'positive' / 'negative') under key 'indicator'.

        Same directory search as load_progress_info; bad_info_dtw.json suppresses load (returns None).
        Missing file returns None (no console spam).
        """
        if not image_paths_list or len(image_paths_list) == 0:
            return None

        parent_dir = self._fs_parent_dir_from_media_path(image_paths_list[0])
        candidate_dirs = [parent_dir, osp.dirname(parent_dir)]

        for search_dir in candidate_dirs:
            search_dir = self._apply_path_transform(search_dir, dataset_name)
            bad_info_path = osp.join(search_dir, "bad_info_dtw.json")
            if osp.exists(bad_info_path):
                return None

            indicator_path = osp.join(search_dir, "indicator.json")
            if not osp.exists(indicator_path):
                continue
            try:
                with open(indicator_path, "r") as f:
                    data = json.load(f)
                if "indicator" not in data or not isinstance(data["indicator"], dict):
                    logging.warning(f"'indicator' dict key missing or invalid in {indicator_path}")
                    continue
                return data["indicator"]
            except Exception:
                continue
        return None

    def check_task_video_available(self, image_tokens_path, dataset_name=None):
        """
        Check if task video is available without actually loading it.
        Returns False if task_paths_merged.json is missing/empty or other issues.
        
        Args:
            image_tokens_path: List of image paths
            dataset_name: Optional dataset name for path transformation
            
        Returns:
            bool: True if task video can potentially be loaded, False otherwise
        """
        if not image_tokens_path or len(image_tokens_path) == 0:
            return False
        
        # Derive task_paths_merged.json path from first image path
        parent_dir = self._fs_parent_dir_from_media_path(image_tokens_path[0])
        
        # In JSON mode, image paths include view folder (e.g., /video_dir/images/frame.png)
        # Try to find task_paths_merged.json: first in parent_dir, then in parent's parent
        json_path = osp.join(parent_dir, "task_paths_merged.json")
        
        # Apply path transformation before checking existence
        json_path = self._apply_path_transform(json_path, dataset_name)
        
        if not osp.exists(json_path):
            # Try one level up (in case parent_dir is a view folder)
            parent_dir = osp.dirname(parent_dir)
            json_path = osp.join(parent_dir, "task_paths_merged.json")
            json_path = self._apply_path_transform(json_path, dataset_name)
        
        # Check if file exists
        if not osp.exists(json_path):
            logging.warning(f"task_paths_merged.json not found at {json_path}")
            return False
        
        # Check if it has valid candidates
        try:
            with open(json_path, 'r') as f:
                task_data = json.load(f)
            candidates = task_data.get("same", [])
            if not candidates:
                return False
            return True
        except Exception:
            return False

    def _preselect_task_video_peer(self, sample_paths_list, dataset_name):
        """
        Pick a random valid peer episode from task_paths_merged.json.

        Candidates are shuffled and checked in order; peers without info_dtw.json
        (or with bad_info_dtw.json) are skipped. Returns the first valid candidate.

        Returns:
            (selected_idx, True)  — a valid peer exists; use this index with load_task_video_frames
            (None, False)         — no valid candidates found; caller sets will_drop_task_video=True
        """
        if not sample_paths_list:
            return None, False

        # Locate task_paths_merged.json (mirrors load_task_video_frames path logic)
        parent_dir = self._fs_parent_dir_from_media_path(sample_paths_list[0])
        json_path  = self._apply_path_transform(osp.join(parent_dir, "task_paths_merged.json"), dataset_name)
        if not osp.exists(json_path):
            parent_dir = osp.dirname(parent_dir)
            json_path  = self._apply_path_transform(osp.join(parent_dir, "task_paths_merged.json"), dataset_name)
        if not osp.exists(json_path):
            return None, False

        try:
            with open(json_path, 'r') as f:
                candidates = json.load(f).get("same", [])
        except Exception:
            return None, False

        if not candidates:
            return None, False

        # Filter: only consider candidates whose path contains "H2R_organized_H256".
        h256_indices = [i for i, p in enumerate(candidates) if "H2R_organized_H256" in p]
        if not h256_indices:
            return None, False
        candidates_indices = h256_indices

        # Shuffle indices for random selection, then scan for first valid peer.
        shuffled_indices = list(candidates_indices)
        random.shuffle(shuffled_indices)

        for idx in shuffled_indices:
            selected_path = local_hit_path(candidates[idx])
            # selected_path is an episode directory; append dummy filename so
            # _fs_parent_dir_from_media_path correctly extracts episode dir via dirname.
            peer_progress_info = self.load_progress_info([osp.join(selected_path, "_")], dataset_name)
            if peer_progress_info is not None:
                return idx, True

        # All H2R_organized_H256 candidates are bad or missing progress info
        return None, False

    def load_task_video_frames(
        self,
        sample_paths_list,
        agent_progresses_list=None,
        selected_idx=None,
        max_frames=None,
        specific_indices=None,
        anchor_frame=None,
        view_name=None,
        dataset_name=None,
        image_target_size=None,
        aug_params=None,
    ):
        """
        Load task video frames for a single camera view with anchor-based sampling and progress alignment.

        Args:
            sample_paths_list: List of primary-view image paths (used to locate task_paths_merged.json).
            agent_progresses_list: List of progress values for each agent frame.
            selected_idx: Optional pre-selected task video index (reuse across views for alignment).
            max_frames: Number of frames to sample from task video.
            specific_indices: Optional pre-computed frame indices (reuse across views for alignment).
            anchor_frame: Optional anchor frame index.
            view_name: str or None — camera view to load from the task episode directory.
                If None, inferred from sample_paths_list.
            dataset_name: Optional dataset name for path transformation.
            image_target_size: Optional (width, height) matching agent random_frames_to_tensor; when set,
                task frames are resized to this instead of independent smart_resize.
            aug_params: Optional dict from _sample_aug_params(). When provided, the same
                deterministic augmentation is applied to every frame in this view so that
                all task-video views in one sample share identical transforms.

        Returns:
            (tensor, selected_idx, selected_path, sampled_indices,
             task_center_progress, task_sampled_progresses, resized_images_list)
        """
        _ltv = "[load_task_video_frames]"  # log prefix for grep-friendly diagnosis
        _wk = "load_task_video_frames_detail"  # DATA_WARNING_FLAGS key (tools.constant)

        if max_frames is None:
            max_frames = self.task_max_frames
        
        if isinstance(max_frames, list):
            max_frames = random.randint(max_frames[0], max_frames[1])

        if not sample_paths_list:
            self._data_warn(_wk, f"{_ltv} fail_reason=empty_sample_paths_list")
            return None, None, None, None, None, None, None, None
            
        parent_dir = self._fs_parent_dir_from_media_path(sample_paths_list[0])
        
        # In JSON mode, image paths include view folder (e.g., /video_dir/images/frame.png)
        # Try to find task_paths_merged.json: first in parent_dir, then in parent's parent
        json_path = osp.join(parent_dir, "task_paths_merged.json")
        
        # Apply path transformation before checking existence
        json_path = self._apply_path_transform(json_path, dataset_name)
        
        if not osp.exists(json_path):
            # Try one level up (in case parent_dir is a view folder)
            parent_dir = osp.dirname(parent_dir)
            json_path = osp.join(parent_dir, "task_paths_merged.json")
            json_path = self._apply_path_transform(json_path, dataset_name)
        
        if not osp.exists(json_path):
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=task_paths_json_not_found media_path={sample_paths_list[0]!r} "
                f"tried_json_path={json_path!r} parent_dir={parent_dir!r}",
            )
            return None, None, None, None, None, None, None, None
            
        try:
            with open(json_path, 'r') as f:
                task_data = json.load(f)
        except Exception as e:
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=task_paths_json_read_error path={json_path!r} err={e!r}",
            )
            return None, None, None, None, None, None, None, None
            
        candidates = task_data.get("same", [])
        if not candidates:
            keys = list(task_data.keys()) if isinstance(task_data, dict) else type(task_data)
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=empty_same_list json_path={json_path!r} keys={keys}",
            )
            return None, None, None, None, None, None, None, None
            
        if selected_idx is None:
            # 1. 找出所有包含 "H2R_organized_H256" 的路径，并保留它们在原 candidates 中的索引
            target_indices = [
                i for i, path in enumerate(candidates) 
                if "H2R_organized_H256" in path
            ]
            
            # 2. 安全检查：如果没找到符合条件的路径，直接报错并返回
            if not target_indices:
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=no_H2R_organized_H256_found json_path={json_path!r}",
                )
                return None, None, None, None, None, None, None, None
                
            # 3. 从符合条件的索引中随机挑选一个
            selected_idx = random.choice(target_indices)
             
        selected_path = local_hit_path(candidates[selected_idx])
        
        video_info = self._parse_video_path(selected_path, dataset_name=dataset_name)
        
        # Determine which view to load
        if view_name is not None:
            main_view = view_name
        else:
            # Fallback: infer from sample_paths_list
            main_view = self._infer_view_from_paths(sample_paths_list)
        
        # Get frame paths using helper
        task_files = self._get_files(video_info, view=main_view)
        
        if not task_files:
            # self._data_warn(
            #     _wk,
            #     f"{_ltv} fail_reason=no_task_files_for_view selected_idx={selected_idx} "
            #     f"selected_path={selected_path!r} view={main_view!r} video_info={video_info!r}",
            # )
            return None, selected_idx, None, None, None, None, None, None
        
        files = task_files
        task_total_frames = len(files)
        
        if specific_indices is not None:
            # 当提供 specific_indices 时（用于 gripper），直接使用这些索引
            # 不需要计算progress，因为gripper调用时这些返回值会被忽略
            sampled_indices = specific_indices
            task_center_progress = None
            task_sampled_progresses = None
        else:
            # New anchor-based sampling with progress alignment
            if agent_progresses_list is None:
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=missing_agent_progresses specific_indices_is_none "
                    f"selected_path={selected_path!r}",
                )
                return None, selected_idx, None, None, None, None, None, None
            
            # _get_files already includes the episode directory, even for relative paths.
            ref0 = files[0]
            task_progress_info = self.load_progress_info([ref0], dataset_name)
            if task_progress_info is None:
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=task_progress_info_none ref0={ref0!r} "
                    f"selected_path={selected_path!r} view={main_view!r}",
                )
                return None, selected_idx, None, None, None, None, None, None
            
            # Build progress array
            # Convert progress dict to sorted list (handles index offset like 1-indexed files)
            sorted_keys = sorted([int(k) for k in task_progress_info.keys()])
            task_progresses_array = np.array([task_progress_info[str(k)] for k in sorted_keys])
            
            # Verify we have expected number of frames
            if len(task_progresses_array) != task_total_frames:
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=progress_len_mismatch n_progress={len(task_progresses_array)} "
                    f"n_task_frames={task_total_frames} selected_path={selected_path!r} ref0={ref0!r}",
                )
                return None, selected_idx, None, None, None, None, None, None
            
            # Step 1: Select anchor frame x in range [0, max_frames - self.T]
            if anchor_frame is None:
                if max_frames < self.T:
                    self._data_warn(
                        _wk,
                        f"{_ltv} fail_reason=max_frames_lt_T max_frames={max_frames} T={self.T} "
                        f"selected_path={selected_path!r}",
                    )
                    return None, selected_idx, None, None, None, None, None, None
                anchor_frame = random.randint(0, max_frames - self.T)
            
            # Step 2: Core alignment - find task frames for anchor positions (x, x+1, x+2, ...)
            # that best match the first self.T agent progresses
            aligned_task_indices = []
            for i in range(min(self.T, len(agent_progresses_list))):
                agent_prog = agent_progresses_list[i]
                # Find task frame with closest progress
                distances = np.abs(task_progresses_array - agent_prog)
                closest_idx = int(np.argmin(distances))
                aligned_task_indices.append(closest_idx)
            
            # Verify we have enough aligned indices
            if len(aligned_task_indices) < min(self.T, len(agent_progresses_list)):
                need = min(self.T, len(agent_progresses_list))
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=align_indices_short aligned={len(aligned_task_indices)} "
                    f"need={need} agent_prog_len={len(agent_progresses_list)} "
                    f"selected_path={selected_path!r}",
                )
                return None, selected_idx, None, None, None, None, None, None
            
            # Step 3: Initialize sampled_indices with anchor_frame at the anchor position
            sampled_indices = [None] * max_frames
            # Place the aligned frames at positions starting from anchor_frame
            for i, task_idx in enumerate(aligned_task_indices):
                if anchor_frame + i < max_frames:
                    sampled_indices[anchor_frame + i] = task_idx
            
            # Step 4: Backward sampling - fill frames before anchor with random intervals
            # Uses ref_action_frames (not action_frames) so the reference video interval
            # can be tuned independently of the agent video interval (different FPS sources).
            current_idx = aligned_task_indices[0]  # Start from first aligned frame
            for pos in range(anchor_frame - 1, -1, -1):
                interval = random.randint(int(self.ref_action_frames * SAMPLING_INTERVAL_MIN_MULT),
                                          int(self.ref_action_frames * SAMPLING_INTERVAL_MAX_MULT))
                current_idx = max(0, current_idx - interval)
                sampled_indices[pos] = current_idx
            
            # Step 5: Forward sampling - fill frames after the aligned region with random intervals
            last_aligned_pos = anchor_frame + len(aligned_task_indices) - 1
            if last_aligned_pos < max_frames - 1:
                current_idx = aligned_task_indices[-1]  # Start from last aligned frame
                for pos in range(last_aligned_pos + 1, max_frames):
                    interval = random.randint(int(self.ref_action_frames * SAMPLING_INTERVAL_MIN_MULT),
                                              int(self.ref_action_frames * SAMPLING_INTERVAL_MAX_MULT))
                    current_idx = min(task_total_frames - 1, current_idx + interval)
                    sampled_indices[pos] = current_idx
            
            # Step 6: Validation - ensure all indices are valid
            if any(idx is None or idx < 0 or idx >= task_total_frames for idx in sampled_indices):
                bad = [
                    (i, idx) for i, idx in enumerate(sampled_indices)
                    if idx is None or idx < 0 or idx >= task_total_frames
                ]
                self._data_warn(
                    _wk,
                    f"{_ltv} fail_reason=invalid_sampled_indices task_total_frames={task_total_frames} "
                    f"max_frames={max_frames} anchor_frame={anchor_frame} "
                    f"bad_entries(first_8)={bad[:8]!r} selected_path={selected_path!r}",
                )
                return None, selected_idx, None, None, None, None, None, None
            
            # Get progress for sampled frames
            sampled_indices_array = np.array(sampled_indices)
            task_sampled_progresses = task_progresses_array[sampled_indices_array]
            
            # Calculate center progress
            num_sampled = len(sampled_indices)
            if num_sampled % 2 == 1:
                task_center_progress = float(task_sampled_progresses[num_sampled // 2])
            else:
                task_center_progress = float((task_sampled_progresses[num_sampled // 2 - 1] + 
                                              task_sampled_progresses[num_sampled // 2]) / 2)
            
            # Step 7: Anchor frame randomization
            # Calculate safe margin based on adjacent sampled frames
            anchor_prog = float(task_sampled_progresses[anchor_frame])
            
            # Get left and right neighbor progresses
            left_distance = float('inf')
            right_distance = float('inf')
            
            if anchor_frame > 0:
                left_prog = float(task_sampled_progresses[anchor_frame - 1])
                left_distance = anchor_prog - left_prog
            
            if anchor_frame < len(task_sampled_progresses) - 1:
                right_prog = float(task_sampled_progresses[anchor_frame + 1])
                right_distance = right_prog - anchor_prog
            
            # Calculate asymmetric safe margins (half of the distance to neighbors)
            left_safe_margin = left_distance / 2.5 if left_distance != float('inf') else 0.0
            right_safe_margin = right_distance / 2.5 if right_distance != float('inf') else 0.0
            
            # Calculate safe progress range
            lower_bound = anchor_prog - left_safe_margin
            upper_bound = anchor_prog + right_safe_margin
            
            # Find all frames in task video that fall within the safe range
            valid_mask = (task_progresses_array >= lower_bound) & (task_progresses_array <= upper_bound)
            valid_indices = np.where(valid_mask)[0]
            
            if len(valid_indices) > 0:
                # Randomly select one valid frame
                new_anchor_idx = int(np.random.choice(valid_indices))
                sampled_indices[anchor_frame] = new_anchor_idx
                
                # Update the corresponding progress
                task_sampled_progresses[anchor_frame] = task_progresses_array[new_anchor_idx]
                
                # Recalculate center progress
                num_sampled = len(sampled_indices)
                if num_sampled % 2 == 1:
                    task_center_progress = float(task_sampled_progresses[num_sampled // 2])
                else:
                    task_center_progress = float((task_sampled_progresses[num_sampled // 2 - 1] + 
                                                  task_sampled_progresses[num_sampled // 2]) / 2)
            else:
                # No frames in safe range, keep original anchor
                pass
        
        # 加载帧数据
        selected_files = [files[i] for i in sampled_indices]
        
        resized_images_list = None  # 只在 raw_image 模式下使用
        
        # 批量加载所有帧
        frames = []
        resized_images_list = []
        token_shapes = []
        
        # 准备所有帧路径
        frame_paths = []
        for f in selected_files:
            if self.data_format == 'json':
                frame_paths.append(f)  # Already full path
            else:
                frame_paths.append(osp.join(selected_path, f))  # PKL mode

        if not frame_paths:
            nf = len(files) if files is not None else None
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=empty_frame_paths sampled_indices={sampled_indices!r} "
                f"selected_path={selected_path!r} n_files={nf}",
            )
            return None, selected_idx, None, None, None, None, None, None

        # Step 1: determine task_unified_size — mirrors random_frames_to_tensor's agent pattern.
        # Multi-view secondary calls pass image_target_size (already computed by primary view call)
        # to ensure all views are resized identically; primary call computes from first frame.
        if image_target_size is not None:
            task_unified_size = image_target_size
        else:
            task_unified_size = self._compute_smart_target_size_from_path(
                frame_paths[0], factor=8,
                min_pixels=self.task_min_pixels, max_pixels=self.task_max_pixels
            )

        # Step 2: load all frames at the determined size
        images = self._load_frame(
            frame_paths,
            target_size=task_unified_size,
            auto_resize=False,
            factor=8,
            min_pixels=self.task_min_pixels,
            max_pixels=self.task_max_pixels,
        )

        # Step 2b: apply consistent augmentation (same params across all views)
        if aug_params is not None and images:
            images = self._apply_aug(images, aug_params)

        if images is None or (isinstance(images, list) and len(images) == 0):
            fp0 = frame_paths[0] if frame_paths else None
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=_load_frame_empty n_paths={len(frame_paths)} first_path={fp0!r} "
                f"selected_path={selected_path!r} task_unified_size={task_unified_size!r}",
            )
            return None, selected_idx, None, None, None, None, None, None

        # 计算 token shape（8x8 压缩）
        w_resized, h_resized = task_unified_size
        token_h, token_w = h_resized // 8, w_resized // 8
        
        # 处理所有图像
        for img in images:
            # 转为 numpy array
            img_array = np.array(img, dtype=np.uint8)
            resized_images_list.append(img_array)
            token_shapes.append((token_h, token_w))
            
            # 生成占位符 tokens（全 0）
            placeholder_frame = np.zeros((1, token_h, token_w), dtype=np.int64)
            frames.append(placeholder_frame)
        
        if not frames:
            ni = len(images) if images is not None else -1
            ns = len(sampled_indices) if sampled_indices is not None else -1
            fp0 = frame_paths[0] if frame_paths else None
            self._data_warn(
                _wk,
                f"{_ltv} fail_reason=no_placeholder_frames_after_decode n_images={ni} n_paths={len(frame_paths)} "
                f"sampled_indices_len={ns} first_path={fp0!r} selected_path={selected_path!r}",
            )
            return None, selected_idx, None, None, None, None, None, None
        
        tensor_frames = [torch.from_numpy(frame) for frame in frames]
        tensor = torch.stack(tensor_frames, dim=1)
        
        return tensor.squeeze(0), selected_idx, selected_path, sampled_indices, task_center_progress, task_sampled_progresses, resized_images_list, task_unified_size

    def _should_exclude_task(self, lang_instruction: Union[str, bytes]) -> bool:
        """检查任务是否应该被过滤"""
        if isinstance(lang_instruction, bytes):
            lang_str = lang_instruction.decode('utf-8').lower().strip()
        else:
            lang_str = str(lang_instruction).lower().strip()
        results = lang_str in self.EXCLUDED_TASKS
        # print(f"Checking task exclusion for instruction: '{lang_str}' -> Exclude: {results}")
        return results

    def __getitem__(self, index: int):
        """
        Get a single training sample. Automatically retries with a different index if the sample is invalid.
        
        Args:
            index: Initial index to try
            
        Returns:
            Valid sample dict (guaranteed not None)
        """
        max_retries = 100  # Prevent infinite loops
        for attempt in range(max_retries):
            try:
                sample = self._get_single_item(index)
                if sample is not None:
                    return sample
                # Sample was None, try a different random index
                new_index = random.randint(0, len(self.data) - 1)
                logging.warning(f"Sample at index {index} returned None (attempt {attempt+1}/{max_retries}), retrying with index {new_index}")
                index = new_index
            except SilentFilterError:
                # Silent retry for expected filtering (e.g., insufficient frames)
                index = random.randint(0, len(self.data) - 1)
            except CamMappingError:
                raise
            except ValueError as e:
                new_index = random.randint(0, len(self.data) - 1)
                logging.warning(
                    f"ValueError in _get_single_item at index {index} (attempt {attempt+1}/{max_retries}): {e}, "
                    f"retrying with index {new_index}"
                )
                index = new_index
            except Exception as e:
                # Unexpected exception: log with full traceback and try a different index
                tb_str = traceback.format_exc()
                new_index = random.randint(0, len(self.data) - 1)
                logging.warning(
                    f"Exception in _get_single_item at index {index}: {type(e).__name__}: {e}\n"
                    f"Attempt {attempt+1}/{max_retries}, retrying with index {new_index}\n"
                    f"Full Traceback:\n{tb_str}"
                )
                index = new_index
        
        # If we exhausted all retries, raise an error
        raise RuntimeError(f"Failed to get valid sample after {max_retries} attempts")

    def _get_single_item(self, index: int):
        """
        Internal method to retrieve a single item. May return None if data is invalid.
        
        Args:
            index: Index of the sample to retrieve
            
        Returns:
            Sample dict or None if the sample should be skipped
        """
        # Load all per-sample agent data upfront so downstream code only reads pre-loaded values.
        # This enables uniform pre-filtering before any sampling/processing begins.
        if self.data_format == 'json':
            # Note: _construct_json_item may raise ValueError for invalid samples
            # which triggers DataLoader retry mechanism in __getitem__
            scene = self._construct_json_item(index)
            # Lazily derive action component slices from col_map (same for all episodes,
            # cached on self so it is only computed once per DataLoader worker).
            if not hasattr(self, '_action_component_slices') or self._action_component_slices is None:
                _col_map = (scene.get('_ep_raw') or {}).get('col_map')
                if _col_map:
                    self._action_component_slices = _build_action_component_slices(_col_map)
                    logging.info("[action_component_slices] built: %s", list(self._action_component_slices.keys()))
                else:
                    self._action_component_slices = {}
            # Extract selected views for task video alignment
            agent_views = scene.pop('_selected_views', None) or []  # list[str]
            if not agent_views:
                logging.warning(f"_selected_views missing or empty for index {index}, no multi-view alignment will be applied")
            # Extract joint data arrays loaded by _construct_json_item
            joint_all        = scene.pop('joint_all', None)  # np.float32 [T, D_joint] or None
            joint_data_frame = None                          # np.float32 [D_joint], set after sampling
            # Extract progress list and task-video availability pre-loaded by _construct_json_item
            progress_list        = scene.pop('_progress_list', None)     # list[float] or None
            indicator_list       = scene.pop('_indicator_list', None)   # list[str] or None
            task_video_available = scene.pop('_task_video_available', False)
            static_keep_ratio    = scene.pop('static_keep_ratio', 1.0)  # float in (0, 1]
            # Resolve views and dataset info
            views_images      = scene["views_images"]    # list[list[str]]
            image_tokens_path = views_images[0]          # primary view paths
            dataset_name      = scene.get("dataset", None)
            if dataset_name and dataset_name in self.dataset_fps:
                self.action_frames = self.dataset_fps[dataset_name]
            else:
                print(f"Warning: No dataset fps found for {dataset_name}")
        else:
            # PKL mode: item already exists
            scene = self.data[index]
            joint_all        = None
            joint_data_frame = None
            if self.actions and self.skip_no_action and scene.get("action") is None:
                logging.error(
                    "skip_no_action: no action in PKL sample at index=%s (dataset=%s)",
                    index,
                    scene.get("dataset"),
                )
                raise SilentFilterError("missing action data (pkl)")
            # Resolve views: primary always present; optionally append gripper view
            image_tokens_path = scene["image"]
            views_images      = [image_tokens_path]
            counts  = list(self.num_view_probs.keys())
            weights = list(self.num_view_probs.values())
            n_views_pkl = random.choices(counts, weights=weights, k=1)[0]
            if n_views_pkl > 1 and scene.get("side_image"):
                views_images.append(scene["side_image"])
            agent_views  = [self._infer_view_from_paths(vp) for vp in views_images]
            dataset_name = scene.get("dataset", None)
            # print("999999999999999")
            # print(f"00000000000{dataset_name}")
            # sq
            dataset_name = "robosuite_0726"
            # dataset_name = "robosuite_other_0704"
            if dataset_name and dataset_name in self.dataset_fps:
                self.action_frames = self.dataset_fps[dataset_name]
            else:
                print(f"Warning: No dataset fps found for {dataset_name}")
            # Pre-load progress info, convert to sorted list, and validate length consistency
            agent_progress_info  = self.load_progress_info(image_tokens_path, dataset_name)
            task_video_available = self.check_task_video_available(image_tokens_path, dataset_name)
            if agent_progress_info is not None:
                sorted_keys   = sorted([int(k) for k in agent_progress_info.keys()])
                progress_list = [agent_progress_info[str(k)] for k in sorted_keys]
                if len(progress_list) == len(image_tokens_path) + 1:
                    progress_list = progress_list[:-1]
                # print(f"666666666666{len(progress_list)}---{len(image_tokens_path)}")
                if len(progress_list) != len(image_tokens_path):
                    raise SilentFilterError(
                        f"progress_list length {len(progress_list)} != "
                        f"image_tokens_path length {len(image_tokens_path)}"
                    )
            else:
                progress_list = None

            indicator_list = None
            if self.use_indicator_prompt and not self.use_indicator_positive:
                agent_indicator_info = self.load_indicator_info(image_tokens_path, dataset_name)
                if agent_indicator_info is not None:
                    sorted_ind_keys = sorted([int(k) for k in agent_indicator_info.keys()])
                    indicator_list = [agent_indicator_info[str(k)] for k in sorted_ind_keys]
                    if len(indicator_list) != len(image_tokens_path):
                        logging.warning(
                            "[pkl] indicator_list length %d != image path length %d — ignoring indicator",
                            len(indicator_list),
                            len(image_tokens_path),
                        )
                        indicator_list = None

        prompt = scene["text"]

        # 0. Early decision on task video drop - check all conditions before sampling
        # This allows us to choose the right sampling strategy upfront
        # (agent_progress_info and task_video_available are pre-loaded above for both modes)

        # Check 1: Random probability drop
        probabilistic_drop        = random.random() < self.task_video_drop_prob
        # Check 2: info_dtw.json exists (progress_list is None when info_dtw.json was missing or mismatched)
        forced_drop_no_progress   = (progress_list is None)
        # Check 3: task_paths_merged.json valid
        forced_drop_no_task_video = not task_video_available
        # Check 4: Pre-select a peer episode and verify it has progress info.
        # Only runs when checks 1-3 all pass (lazy: avoids I/O when already dropping).
        pre_selected_task_idx        = None
        forced_drop_no_peer_progress = False
        if not (probabilistic_drop or forced_drop_no_progress or forced_drop_no_task_video):
            pre_selected_task_idx, peer_has_progress = self._preselect_task_video_peer(
                image_tokens_path, dataset_name
            )
            if not peer_has_progress:
                forced_drop_no_peer_progress = True
        will_drop_task_video = (probabilistic_drop or forced_drop_no_progress or
                                forced_drop_no_task_video or forced_drop_no_peer_progress)

        # Commented out to reduce log noise during training
        # if forced_drop_no_progress or forced_drop_no_task_video:
        #     logging.warning(f"Forced drop_task_video=True: no_progress={forced_drop_no_progress}, no_task_video={forced_drop_no_task_video}")

        # 1. Generate variable action_frames per agent frame based on drop decision
        if will_drop_task_video:
            # No task video alignment needed, use fixed interval
            action_frames_per_step = [self.action_frames] * self.T
        else:
            # Task video alignment needed, use variable intervals
            action_frames_per_step = [random.randint(int(self.action_frames * SAMPLING_INTERVAL_MIN_MULT),
                                                     int(self.action_frames * SAMPLING_INTERVAL_MAX_MULT))
                                      for _ in range(self.T)]

        frames_num = sum(action_frames_per_step)

        # Ensure frames_num doesn't exceed available data
        if frames_num > len(image_tokens_path):
            # Scale down proportionally
            scale_factor = len(image_tokens_path) / frames_num
            action_frames_per_step = [max(1, int(af * scale_factor)) for af in action_frames_per_step]
            frames_num = sum(action_frames_per_step)

        # 2. Sample Robot Frames & Get Progress
        start_idx = 0
        agent_frame_indices = None
        resized_views = []      # list[list[np.ndarray]]: [v_idx][frame_idx]

        _last_continuous_action = None
        _first_continuous_action = None

        if self.actions and scene.get("action") is not None:
            action = scene["action"]
            result = self.random_frames_to_tensor(
                views_images, frames_num,
                action_prompt=action,
                action_frames_list=action_frames_per_step,
            )
            # placeholder_tokens_per_view: list[Tensor], one per view, each [T, token_h, token_w]
            (
                placeholder_tokens_per_view,
                action_tokens,
                start_idx,
                agent_frame_indices,
                resized_views,
                _,   # agent_unified_size — task video computes its own task_unified_size independently
            ) = result
            
            # Action Token Processing
            if self.actions_format == "fast":
                if isinstance(action_tokens, list):
                    tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
                    action_tokens = torch.cat(tensor_list, dim=0)
                
                # Ensure action_tokens is a torch tensor
                if not isinstance(action_tokens, torch.Tensor):
                    action_tokens = torch.from_numpy(action_tokens) if isinstance(action_tokens, np.ndarray) else torch.tensor(action_tokens)
                
                # Variable-length action tokenization
                # Split action_tokens into chunks based on action_frames_per_step
                action_ids = []
                action_start_idx = 0
                
                for af in action_frames_per_step:
                    # Extract actions for this step
                    frame_actions = action_tokens[action_start_idx:action_start_idx + af]

                    # Save first step's continuous action for action expert / decoder
                    # (aligned with visual which uses the first frame).
                    if _first_continuous_action is None:
                        _first_continuous_action = frame_actions.float()
                    _last_continuous_action = frame_actions.float()

                    
                    if self.action_padding:
                        # Pad frame_actions to max_af with zeros
                        # frame_actions shape: [af, action_dim]
                        action_dim = frame_actions.shape[-1]
                        max_af = int(self.action_frames * SAMPLING_INTERVAL_MAX_MULT)
                        padded_actions = torch.zeros((max_af, action_dim), dtype=frame_actions.dtype, device=frame_actions.device)
                        padded_actions[:af] = frame_actions
                        
                        # Reshape for tokenizer: [1, max_af, action_dim]
                        frame_actions_reshaped = padded_actions.unsqueeze(0)
                    else:
                        # No padding: [1, af, action_dim]
                        frame_actions_reshaped = frame_actions.unsqueeze(0)
                    
                    # Tokenize this chunk
                    action_id = self.action_tokenizer(frame_actions_reshaped)[0]
                    
                    # # Verification Step: Decode and compare
                    # # Decode the tokenized action_id
                    # # Note: action_tokenizer.decode usually expects a batch or list of IDs
                    # action_decode = self.action_tokenizer.decode([action_id])[0] # [max_af, action_dim]
                    
                    # # Calculate error (MSE) between decoded actions and padded_actions
                    # # Both should have shape [max_af, action_dim]
                    # mse_error = torch.mean((padded_actions - torch.from_numpy(action_decode).to(padded_actions.device))**2)
                    # if Emu3SFTDataset.debug_count < 10:
                    #     print(f"Action Tokenization Verification - Step {len(action_ids)}, AF: {af}, MSE Error: {mse_error.item():.6f}")
                    #     Emu3SFTDataset.debug_count += 1

                    # Convert to tensor and apply vocabulary offset
                    action_id_tensor = torch.tensor(action_id) if not isinstance(action_id, torch.Tensor) else action_id
                    action_ids.append(action_id_tensor)
                    
                    action_start_idx += af
                
                # Apply vocabulary mapping
                self.last_vocab_idx = self.tokenizer.pad_token_id - 1
                action_ids = [self.last_vocab_idx - aid for aid in action_ids]
            else:
                raise ValueError(f"Invalid actions_format: {self.actions_format}")
        else:
            result = self.random_frames_to_tensor(
                views_images, frames_num,
                action_frames_list=action_frames_per_step,
            )
            # placeholder_tokens_per_view: list[Tensor], one per view, each [T, token_h, token_w]
            (
                placeholder_tokens_per_view,
                start_idx,
                agent_frame_indices,
                resized_views,
                _,   # agent_unified_size — task video computes its own task_unified_size independently
            ) = result

        # 3. Calculate Progress based on frame-level info_dtw.json
        # agent_progress_info was already loaded earlier in step 0
        
        # Validation: Check consistency of sampled data
        assert len(agent_frame_indices) == len(action_frames_per_step), \
            f"Agent frame indices length ({len(agent_frame_indices)}) must equal action_frames_per_step length ({len(action_frames_per_step)})"

        # Source provenance for high-loss sample tracing.
        # image_tokens_path is views_images[0] — already filtered by static-frame removal
        # (compressed list).  For MP4 each path still encodes the ORIGINAL frame index:
        #   "video:///path/ep.mp4::ORIG_IDX"
        # For image sequences the filename typically carries the frame number.
        _episode_path_str = scene.get("original_path") or (
            str(image_tokens_path[0]) if image_tokens_path else "unknown"
        )
        # Collect ALL horizon frame paths (one per action step) so GT is fully traceable.
        _horizon_frame_paths = [
            str(image_tokens_path[i])
            for i in agent_frame_indices
            if i < len(image_tokens_path)
        ]
        
        if self.actions and scene.get("action") is not None:
            # For list type action_tokens
            if isinstance(action_tokens, list):
                total_action_frames = sum(len(a) if hasattr(a, '__len__') else 1 for a in action_tokens)
            else:
                total_action_frames = len(action_tokens)
            expected_frames = sum(action_frames_per_step)
            assert total_action_frames == expected_frames, \
                f"Total action frames ({total_action_frames}) must equal sum of action_frames_per_step ({expected_frames})"
        
        # Get agent images' progress using the actual sampled frame indices.
        # progress_list is None when info_dtw.json was missing — will_drop_task_video is True in that case.
        # Length consistency (len(progress_list) == len(image_tokens_path)) is guaranteed at construction
        # time, so agent_frame_indices (bounded by image_tokens_path length) are always in range.
        if progress_list is None:
            agent_progresses = [0.5] * len(agent_frame_indices)
        else:
            agent_progresses = [progress_list[idx] for idx in agent_frame_indices]
        
        agent_progress_min = min(agent_progresses)
        agent_progress_max = max(agent_progresses)

        # Extract joint state for the first sampled agent step (aligned with visual first frame)
        if joint_all is not None and agent_frame_indices is not None and len(agent_frame_indices) > 0:
            idx = agent_frame_indices[0]
            if idx < len(joint_all):
                joint_data_frame = joint_all[idx]   # np.float32 [D_joint]
            else:
                logging.warning(
                    "[_getitem_json] agent_frame_indices[0]=%d out of range for "
                    "joint_all len=%d, skipping joint_data.", idx, len(joint_all),
                )

        # 4. Load Task Video (Aligned) — unified multi-view loop
        # drop_task_video was already decided in step 0
        drop_task_video = will_drop_task_video

        task_image_tokens = None     # primary-view tokens (shape: [T_task, H, W])
        task_idx = None
        task_image_path = None
        sampled_indices = None
        task_center_progress = None
        task_sampled_progresses = None
        anchor_frame = None
        # task_views_tokens[v_idx] = tokens for view v_idx, shape [T_task, H, W]
        task_views_tokens = []
        # resized_task_views[v_idx] = list of np.ndarray frames for view v_idx
        resized_task_views = []

        if not drop_task_video:
            n_views = len(views_images)
            max_frames_range = self.task_max_frames[n_views]
            current_max_frames = random.randint(max_frames_range[0], max_frames_range[1])

            # anchor_frame is shared across all views for temporal alignment
            if current_max_frames >= self.T:
                anchor_frame = random.randint(0, current_max_frames - self.T)
            else:
                anchor_frame = 0

            # Sample task-video augmentation params once — shared across all views so every
            # camera angle in the task video receives identical transforms.  These params are
            # independent of the agent augmentation sampled in random_frames_to_tensor().
            task_aug_params = self._sample_aug_params() if self.use_augmentation else None

            # Primary view (agent_views[0]): establishes selected_idx, sampled_indices, task_unified_size
            primary_view_name = agent_views[0] if agent_views else None
            result0 = self.load_task_video_frames(
                image_tokens_path,
                agent_progresses_list=agent_progresses,
                max_frames=current_max_frames,
                anchor_frame=anchor_frame,
                selected_idx=pre_selected_task_idx,   # reuse pre-selected peer (None = random)
                view_name=primary_view_name,
                dataset_name=dataset_name,
                # No image_target_size: task video computes its own unified size from task_video_pixels
                aug_params=task_aug_params,
            )
            task_image_tokens, task_idx, task_image_path, sampled_indices, \
                task_center_progress, task_sampled_progresses, resized_primary, task_unified_size = result0

            if task_image_tokens is None:
                if not will_drop_task_video:
                    self._data_warn(
                        "load_task_video_frames_detail",
                        "Task image tokens loading failed but was needed for alignment, skipping sample "
                        "(see preceding [load_task_video_frames] line with fail_reason= when detail is enabled)",
                    )
                    return None

            if task_image_tokens is not None:
                task_views_tokens.append(task_image_tokens)
                if resized_primary is None:
                    self._data_warn(
                        "load_task_video_frames_detail",
                        f"resized_primary is None for task video at path '{task_image_path}', using empty frame list",
                    )
                resized_task_views.append(resized_primary or [])

                # Extra views (agent_views[1:]): reuse selected_idx + sampled_indices + task_unified_size.
                # If the reference video does not contain a particular extra view, that view is
                # silently skipped so we use only the views available in the reference episode.
                # The primary view (already loaded) is always kept.
                task_views_loaded = [primary_view_name]  # track which views were actually loaded
                if task_idx is not None:
                    for v_idx, v_name in enumerate(agent_views[1:], start=1):
                        if v_idx < len(views_images):
                            v_paths = views_images[v_idx]
                        else:
                            logging.warning(f"views_images has no entry for view index {v_idx} (view '{v_name}'), falling back to primary view paths")
                            v_paths = image_tokens_path
                        v_result = self.load_task_video_frames(
                            v_paths,
                            agent_progresses_list=agent_progresses,
                            selected_idx=task_idx,
                            max_frames=current_max_frames,
                            specific_indices=sampled_indices,
                            anchor_frame=anchor_frame,
                            view_name=v_name,
                            dataset_name=dataset_name,
                            image_target_size=task_unified_size,
                            aug_params=task_aug_params,
                        )
                        v_tokens, _, v_path, _, _, _, v_resized, _ = v_result
                        if v_tokens is None:
                            # # Reference video missing this view: skip it, keep what we have so far.
                            # # sq
                            # logging.warning(
                            #     f"Task view '{v_name}' not found in reference episode "
                            #     f"'{task_image_path}'; skipping this view (using only: {task_views_loaded})."
                            # )
                            continue
                        # Path consistency check
                        if task_image_path is not None and v_path is not None:
                            if os.path.basename(task_image_path) != os.path.basename(v_path):
                                logging.warning(
                                    f"Task path mismatch for view '{v_name}' "
                                    f"(expected basename of '{task_image_path}', got '{v_path}'); "
                                    f"skipping this view."
                                )
                                continue
                        task_views_tokens.append(v_tokens)
                        if v_resized is None:
                            logging.warning(f"resized frames are None for task view '{v_name}', using empty frame list")
                        resized_task_views.append(v_resized or [])
                        task_views_loaded.append(v_name)
                    logging.info(f"Task video views loaded: {task_views_loaded}")
                elif len(agent_views) > 1:
                    # task_idx is None but we already have the primary view — keep it.
                    logging.warning(
                        f"task_idx is None; extra views {agent_views[1:]} could not be loaded. "
                        f"Using only primary view: {task_views_loaded}."
                    )

            # Final cleanup if dropped during loading
            if drop_task_video:
                task_image_tokens = None
                task_idx = None
                task_image_path = None
                sampled_indices = None
                task_center_progress = None
                task_sampled_progresses = None
                task_views_tokens = []
                resized_task_views = []

        # video VLA
        # 初始化 resized_images list
        all_resized_images = []
        
        # 1. Task Video Prompt
        task_prompt = ""
        masked_task_prompt = ""
        
        if not drop_task_video:
            task_prompt = "Expert Video Begin"
            masked_task_prompt = "Expert Video Begin"

            if task_views_tokens:
                T_task = task_views_tokens[0].shape[0]
                frames_to_mask = min(self.task_masked_frames, T_task)

                for i in range(T_task):
                    # Unified: iterate over all task views in order
                    for v_idx, tv_tokens in enumerate(task_views_tokens):
                        frame_prompt = self.format_video_prompt(tv_tokens[i:i+1])
                        task_prompt += frame_prompt
                        if i < frames_to_mask:
                            masked_task_prompt += frame_prompt
                        # Sync corresponding resized image
                        if v_idx < len(resized_task_views) and i < len(resized_task_views[v_idx]):
                            all_resized_images.append(resized_task_views[v_idx][i])

            task_prompt += "Expert Video End"

        # 2. Text Prompt (with drop)
        num_views = len(resized_views)
        view_info = f"with {num_views} view{'s' if num_views > 1 else ''} "
        indicator_fragment = ""
        if self.use_indicator_prompt:
            if self.use_indicator_positive:
                indicator_fragment = "positive "
            elif indicator_list is None:
                logging.warning(
                    "[predict_prefix] use_indicator_prompt=True but indicator_list is None "
                    "(missing or invalid indicator.json for this episode) — omitting from prompt",
                )
            elif agent_frame_indices is None or len(agent_frame_indices) == 0:
                logging.warning(
                    "[predict_prefix] use_indicator_prompt=True but agent_frame_indices is "
                    "missing or empty — omitting indicator from prompt",
                )
            else:
                _fi = agent_frame_indices[0]
                if _fi < 0 or _fi >= len(indicator_list):
                    logging.warning(
                        "[predict_prefix] agent_frame_indices[0]=%d out of range for "
                        "indicator_list len=%d — omitting from prompt",
                        _fi,
                        len(indicator_list),
                    )
                else:
                    raw = str(indicator_list[_fi]).strip()
                    if raw in ("positive", "negative"):
                        indicator_fragment = f"{raw} "
                    else:
                        logging.warning(
                            "[predict_prefix] indicator frame %d value %r not in "
                            "{'positive','negative'} — omitting from prompt",
                            _fi,
                            raw,
                        )
        if self.actions and scene.get("action") is not None:
            predict_prefix = f"predict future frames and action {view_info}for {indicator_fragment}"
        else:
            predict_prefix = f"predict future frames {view_info}for {indicator_fragment}"
        
        text_part = predict_prefix
        # Keep the instruction if the video is missing. Short-circuit to preserve the RNG sequence.
        if drop_task_video or random.random() >= self.task_text_drop_prob:
            text_part += prompt

        # 3. Construct Prefix: BOS + Task Video + Text
        bos_tokens = self.tokenizer(self.tokenizer.bos_token, padding=False, add_special_tokens=False, return_tensors="pt")
        bos_ids = bos_tokens["input_ids"][0]
        bos_mask = bos_tokens["attention_mask"][0]

        task_ids = torch.tensor([], dtype=torch.long)
        task_mask = torch.tensor([], dtype=torch.long)
        if task_prompt:
            task_tokens = self.tokenizer(task_prompt, padding=False, add_special_tokens=False, return_tensors="pt")
            task_ids = task_tokens["input_ids"][0]
            task_mask = task_tokens["attention_mask"][0]

        if self.joints and joint_data_frame is not None:
            bins = np.linspace(-1, 1, self.joints_num_bins + 1)[:-1]   # 192 bin edges
            discretized = np.clip(
                np.digitize(joint_data_frame, bins=bins) - 1,
                0, self.joints_num_bins - 1,
            ).astype(int)
            state_str = "".join(f"<|extra_{b}|>" for b in discretized)
            full_text_str = (
                self.tokenizer.boi_text_token
                + text_part
                + self.tokenizer.eoi_text_token
                + state_str
                + self.tokenizer.boi_obs_token
            )
        else:
            full_text_str = (
                self.tokenizer.boi_text_token
                + text_part
                + self.tokenizer.eoi_text_token
                + self.tokenizer.boi_obs_token
            )

        text_tokens = self.tokenizer(full_text_str, padding=False, add_special_tokens=False, return_tensors="pt")
        text_ids = text_tokens["input_ids"][0]
        text_mask = text_tokens["attention_mask"][0]

        sample_input_ids = torch.cat([bos_ids, task_ids, text_ids])
        sample_attention_mask = torch.cat([bos_mask, task_mask, text_mask])
        # Position right after "Agent Image Begin" — first agent observation token follows here.
        # Used by the MAP action decoder to ignore task-video visual tokens.
        agent_obs_start = len(sample_input_ids)

        bos_types = torch.full_like(bos_ids, TOKEN_TYPE_TEXT)
        task_types = torch.full_like(task_ids, TOKEN_TYPE_VIDEO)
        text_types = torch.full_like(text_ids, TOKEN_TYPE_TEXT)
        sample_token_types = torch.cat([bos_types, task_types, text_types])
        
        # 4. Initialize Labels
        labels = torch.full((self.tokenizer.model_max_length,), fill_value=-100, dtype=torch.long)
        
        masked_task_ids = torch.tensor([], dtype=torch.long)
        if masked_task_prompt:
            masked_task_ids = self.tokenizer(masked_task_prompt, padding=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        
        # Calculate predict_prefix length to mask it
        predict_ids_len = len(self.tokenizer(predict_prefix, padding=False, add_special_tokens=False)["input_ids"])
        
        # When there is no task video, also mask the instruction text so only agent frames/actions are supervised.
        mask_len = len(bos_ids) + len(masked_task_ids) + predict_ids_len + (len(text_ids) - predict_ids_len if drop_task_video else 0)

        # Set labels: Mask BOS + task-video prefix (+ instruction when no task video); supervise the rest.
        if len(sample_input_ids) > mask_len:
            labels[mask_len:len(sample_input_ids)] = sample_input_ids[mask_len:]

        # Explicitly mask state tokens — state must never be auto-regressively predicted,
        # regardless of task video drop (with task video, text_ids are partially supervised).
        if self.joints and joint_data_frame is not None:
            _eoi_text_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.eoi_text_token)
            _boi_obs_id  = self.tokenizer.convert_tokens_to_ids(self.tokenizer.boi_obs_token)
            _eoi_text_locs = (sample_input_ids == _eoi_text_id).nonzero(as_tuple=True)[0]
            _boi_obs_locs  = (sample_input_ids == _boi_obs_id).nonzero(as_tuple=True)[0]
            if _eoi_text_locs.numel() > 0 and _boi_obs_locs.numel() > 0:
                _state_start = _eoi_text_locs[-1].item() + 1   # first state token
                _state_end   = _boi_obs_locs[-1].item()         # exclusive
                labels[_state_start:_state_end] = -100

        
        # Validation: Verify tensor dimensions
        # Use primary-view placeholder length as the canonical frame count
        n_agent_steps = len(placeholder_tokens_per_view[0])
        assert n_agent_steps == len(action_frames_per_step), \
            f"Number of agent steps ({n_agent_steps}) must equal number of action steps ({len(action_frames_per_step)})"

        if self.actions and scene.get("action") is not None:
            assert len(action_ids) == len(action_frames_per_step), \
                f"Number of action_ids ({len(action_ids)}) must equal number of action steps ({len(action_frames_per_step)})"

        assert len(agent_progresses) == len(action_frames_per_step), \
            f"Number of agent progresses ({len(agent_progresses)}) must equal number of action steps ({len(action_frames_per_step)})"

        # Collect current/next_obs raw images for pixel-space reconstruction loss (img_recon).
        # Only in lagged + next_special mode: step i==0 = current_obs, step i>=1 = next_obs.
        _collect_next_obs_imgs = (
            getattr(self.args, 'enable_img_reconstruction', False)
            and getattr(self.args, 'sequence_order', None) == "lagged"
        )
        current_obs_raw_views = []  # list of np.ndarray [H, W, 3], one per view at step i==0
        next_obs_raw_views = []     # list of np.ndarray [H, W, 3], one per view at step i>=1

        # Frame matching indices based on anchor-based alignment
        # Since anchor-based sampling already aligns task frames with agent frames,
        # we can directly use the anchor_frame offset for indexing
        for i in range(n_agent_steps):
            # Generate frame matching description at the LAST step only (before action).
            # Placing fm at i==n_agent_steps-1 means it appears after eoa_obs so the model
            # generates it at inference — eval can parse "next Y" from progress_tokens.
            frame_matching_str = ""
            if not drop_task_video and anchor_frame is not None and i == n_agent_steps - 1:
                # "next Y" tells the eval which task-video frame to center on next.
                # Y = anchor_frame + (n_agent_steps - 1) = last sampled task frame index.
                next_task_frame_idx = anchor_frame + (n_agent_steps - 1)
                frame_matching_str = f"next {next_task_frame_idx}"

            # Tokenize frame matching description
            if frame_matching_str:
                frame_matching_tokens = self.tokenizer(frame_matching_str, padding=False, add_special_tokens=False, return_tensors="pt")
                frame_matching_input_ids = frame_matching_tokens["input_ids"][0]
                frame_matching_attention_mask = frame_matching_tokens["attention_mask"][0]
                frame_matching_types = torch.full_like(frame_matching_input_ids, TOKEN_TYPE_PROG)
            else:
                frame_matching_input_ids = torch.tensor([], dtype=torch.long)
                frame_matching_attention_mask = torch.tensor([], dtype=torch.long)
                frame_matching_types = torch.tensor([], dtype=torch.long)

            # Unified agent view loop: each view contributes one format_video_prompt call
            # (one placeholder group) AND one real image to all_resized_images.
            # This guarantees placeholder count == real image count in the forward pass.
            image_prompt = ""
            for v_idx in range(len(resized_views)):
                image_prompt += self.format_video_prompt(placeholder_tokens_per_view[v_idx][i:i+1])
                if i < len(resized_views[v_idx]):
                    all_resized_images.append(resized_views[v_idx][i])
                    # Collect current/next_obs images for img_recon loss
                    if _collect_next_obs_imgs:
                        if i == 0:
                            current_obs_raw_views.append(resized_views[v_idx][i])
                        else:
                            next_obs_raw_views.append(resized_views[v_idx][i])

            # eoa_obs placement: in lagged+next_special mode, eoa_obs marks the end of
            # the next_obs block (step i=1) rather than current_obs (step i=0).
            # next_special can be None (disabled), "special" (original), or "current" (new).
            # Backward compat: treat bool True as "special", bool False as None.
            _ns_raw = getattr(self.args, 'next_special', None)
            if _ns_raw is True:  _ns_raw = "special"
            if _ns_raw is False: _ns_raw = None
            is_next_special_mode = (
                _ns_raw in ("special", "current")
                and self.args.sequence_order == "lagged"
            )
            eoa_step = 1 if is_next_special_mode else 0
            if i == eoa_step:
                image_prompt += self.tokenizer.eoa_obs_token

            sample_img = self.tokenizer(image_prompt, padding=False, add_special_tokens=False, return_tensors="pt")
            image_input_ids = sample_img["input_ids"][0]
            image_attention_mask = sample_img["attention_mask"][0]
            image_types = torch.full_like(image_input_ids, TOKEN_TYPE_IMG)

            # next_special token type override: distinguish current_obs (type 6) and
            # next_obs image block (type 7) so model.forward() can mask next_obs input_ids.
            if is_next_special_mode:
                if i == 0:
                    # Current-obs step: all tokens → TOKEN_TYPE_CURRENT_OBS = 6.
                    # (eoa_obs is NOT present at i=0 since eoa_step=1.)
                    image_types[:] = TOKEN_TYPE_CURRENT_OBS
                else:
                    # Next-obs step (i >= 1): pure image block → TOKEN_TYPE_NEXT_OBS = 7;
                    # eoa_obs (last token, present because i == eoa_step == 1) → TOKEN_TYPE_IMG = 3.
                    # Keeping eoa_obs as type 3 (not 7) prevents it from being replaced
                    # in model.forward(), so _extract_map_tokens can still find the boundary.
                    assert i == eoa_step, (
                        f"next_special lagged mode: expected eoa_step == i == {i}, got eoa_step={eoa_step}"
                    )
                    n_eoa = 1  # eoa_obs_token is the last token appended to image_prompt
                    image_types[:-n_eoa] = TOKEN_TYPE_NEXT_OBS   # K image tokens → type 7
                    image_types[-n_eoa:] = TOKEN_TYPE_IMG         # eoa_obs → type 3 (preserved)

            if self.actions and scene.get("action") is not None:
                assert self.actions_format == "fast", f"Only 'fast' actions_format is supported, got: '{self.actions_format}'"
                if self.args.sequence_order == "aligned":
                    # --- aligned: image_i → fm_i → [horizon_text] → action_i ---
                    # _build_action_block prepends "action step: N" before [BOA] when
                    # encode_action_horizon=True; otherwise returns bare [BOA/tok/EOA].
                    combined, combined_types = self._build_action_block(
                        action_ids[i].tolist(), af=action_frames_per_step[i]
                    )
                    # Insert frame matching description between image and action block
                    sample_input_ids = torch.cat([sample_input_ids, image_input_ids, frame_matching_input_ids, combined], dim=-1)
                    sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask, frame_matching_attention_mask, torch.ones_like(combined, dtype=torch.long)], dim=-1)
                    sample_token_types = torch.cat([sample_token_types, image_types, frame_matching_types, combined_types], dim=-1)

                    action_start = len(sample_input_ids) - len(combined)
                    action_end   = len(sample_input_ids)

                    frame_matching_start = action_start - len(frame_matching_input_ids)
                    frame_matching_end   = action_start

                    if self.args.apply_loss_on_only_action:
                        # Include horizon text in labels: the model must learn to predict it.
                        labels[action_start:action_end] = combined
                    else:  # fill vision, frame matching and action block in labels
                        if i >= IMG_MASK_ITERS:
                            labels[frame_matching_start - len(image_input_ids):frame_matching_start] = image_input_ids
                        if not drop_task_video and len(frame_matching_input_ids) > 0:
                            labels[frame_matching_start:frame_matching_end] = frame_matching_input_ids
                        labels[action_start:action_end] = combined
                elif self.args.sequence_order == "lagged":
                    # --- lagged: step0: image_0; step i>0: image_i → fm → action_{i-1} ---
                    # fm moved to the last step (before action) so the model generates it
                    # at inference after eoa_obs, enabling eval task-video window advancement.
                    if i == 0:
                        # First step: image only, no fm (fm is now at the last step)
                        sample_input_ids = torch.cat([sample_input_ids, image_input_ids], dim=-1)
                        sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask], dim=-1)
                        sample_token_types = torch.cat([sample_token_types, image_types], dim=-1)

                        image_start = len(sample_input_ids) - len(image_input_ids)

                        if not self.args.apply_loss_on_only_action:
                            if i >= IMG_MASK_ITERS:
                                labels[image_start:len(sample_input_ids)] = image_input_ids
                    else:
                        # Subsequent steps: image → fm → action_{i-1}
                        # fm is non-empty only at the last step (i == n_agent_steps - 1).
                        combined, combined_types = self._build_action_block(
                            action_ids[i-1].tolist(), af=action_frames_per_step[i-1]
                        )

                        sample_input_ids = torch.cat([sample_input_ids, image_input_ids, frame_matching_input_ids, combined], dim=-1)
                        sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask, frame_matching_attention_mask, torch.ones_like(combined, dtype=torch.long)], dim=-1)
                        sample_token_types = torch.cat([sample_token_types, image_types, frame_matching_types, combined_types], dim=-1)

                        action_end   = len(sample_input_ids)
                        action_start = action_end - len(combined)
                        fm_start     = action_start - len(frame_matching_input_ids)
                        image_start  = fm_start - len(image_input_ids)

                        if self.args.apply_loss_on_only_action:
                            # Include horizon text in labels.
                            labels[action_start:action_end] = combined
                        else:  # Fill vision, fm and action block in labels
                            if i >= IMG_MASK_ITERS:
                                labels[image_start:fm_start] = image_input_ids
                            if not drop_task_video and len(frame_matching_input_ids) > 0:
                                labels[fm_start:action_start] = frame_matching_input_ids
                            labels[action_start:action_end] = combined
                else:
                    raise ValueError(f"Unknown sequence_order: '{self.args.sequence_order}'. Must be 'aligned' or 'lagged'.")
            else:
                # Append image and frame matching info even when actions is False
                sample_input_ids = torch.cat([sample_input_ids, image_input_ids, frame_matching_input_ids], dim=-1)
                sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask, frame_matching_attention_mask], dim=-1)
                sample_token_types = torch.cat([sample_token_types, image_types, frame_matching_types], dim=-1)
                
                frame_matching_start = len(sample_input_ids) - len(frame_matching_input_ids)
                image_start = frame_matching_start - len(image_input_ids)

                if i >= IMG_MASK_ITERS:
                    labels[image_start:frame_matching_start] = image_input_ids
                if not drop_task_video and len(frame_matching_input_ids) > 0:
                    labels[frame_matching_start:len(sample_input_ids)] = frame_matching_input_ids
        
        # Append EOS
        eos_id = self.tokenizer.eos_token_id
        eos_tensor = torch.tensor([eos_id], dtype=torch.long)
        sample_input_ids = torch.cat([sample_input_ids, eos_tensor], dim=-1)
        sample_attention_mask = torch.cat([sample_attention_mask, torch.ones_like(eos_tensor)], dim=-1)
        sample_token_types = torch.cat([sample_token_types, torch.tensor([TOKEN_TYPE_TEXT], dtype=torch.long)], dim=-1)
        
        assert len(sample_input_ids) == len(sample_attention_mask) == len(sample_token_types), f"Length mismatch: input_ids={len(sample_input_ids)}, attention_mask={len(sample_attention_mask)}, token_types={len(sample_token_types)}"

        seq_len = len(sample_input_ids)

        # Guard: skip sample if sequence exceeds max_position_embeddings
        if seq_len > self.tokenizer.model_max_length:
            raise Exception(
                f"Sequence length {seq_len} exceeds model_max_length "
                f"{self.tokenizer.model_max_length} — skipping sample."
            )

        # EOS label (guaranteed within limit)
        labels[seq_len - 1] = eos_id

        # Truncate labels to actual seq_len.
        # labels was pre-allocated to model_max_length; [seq_len:] is all -100 (ignore).
        labels = labels[:seq_len]

        # No padding: all tensors are at actual seq_len.
        # sample_token_types is already seq_len (built via torch.cat).
        # ImageLoadingCollator._pad_and_stack handles variable lengths per-batch.
        sample = {
            "input_ids":      sample_input_ids,       # [seq_len]
            "attention_mask": sample_attention_mask,  # [seq_len]
            "labels":         labels,                 # [seq_len]
            "token_type_ids": sample_token_types,     # [seq_len]
        }

        # Create loss weights
        loss_weights = torch.ones_like(sample["labels"], dtype=torch.float)
        for type_id, weight in self.token_weights_map.items():
            loss_weights[sample["token_type_ids"] == type_id] = weight
        sample["loss_weights"] = loss_weights
        
        # Debug print
        # if Emu3SFTDataset.debug_count < 5:
        #     print("Input IDs decoded:", self.tokenizer.decode(sample["input_ids"], skip_special_tokens=False))
        #     labels_to_decode = sample["labels"].clone()
        #     labels_to_decode[labels_to_decode == -100] = self.tokenizer.pad_token_id
        #     print("Labels decoded:", self.tokenizer.decode(labels_to_decode, skip_special_tokens=True))
        #     Emu3SFTDataset.debug_count += 1

        # Add resized_images to the sample. In raw_image mode we normalize in workers
        # so the main-process collator no longer performs per-frame CPU work.
        if all_resized_images:
            sample['resized_images'] = (
                self._normalize_resized_images_worker(all_resized_images)
                if self.raw_image else all_resized_images
            )

        # MAP action decoder targets
        sample["agent_obs_start"] = torch.tensor(agent_obs_start, dtype=torch.long)
        if _first_continuous_action is not None:
            sample["continuous_action"] = _first_continuous_action

        # Joint state for the first agent step (aligned with visual first frame)
        if joint_data_frame is not None:
            sample["joint_data"] = torch.from_numpy(joint_data_frame)   # [D_joint]

        # Source provenance for high-loss sample tracing (episode file + full horizon frames)
        sample["episode_path"]        = _episode_path_str    # str: episode dir / original path
        sample["horizon_frame_paths"] = _horizon_frame_paths # List[str]: one path per horizon step

        # Action component slices for per-component loss logging — same for all samples.
        if hasattr(self, '_action_component_slices') and self._action_component_slices:
            sample["action_component_slices"] = self._action_component_slices

        # Fraction of frames retained after static-frame removal (1.0 if removal is off)
        sample["static_keep_ratio"] = torch.tensor(static_keep_ratio, dtype=torch.float32)

        # 1.0 if task video was dropped for this sample, 0.0 if it was used.
        # Batch-mean logged to wandb as train/task_video_drop_ratio.
        sample["task_video_drop_ratio"] = torch.tensor(float(drop_task_video), dtype=torch.float32)

        # Current/next_obs raw images for pixel-space img_recon_loss (normalized same as VQ input).
        if current_obs_raw_views:
            sample["current_obs_raw_images"] = (
                self._normalize_resized_images_worker(current_obs_raw_views)
                if self.raw_image else current_obs_raw_views
            )
        if next_obs_raw_views:
            sample["next_obs_raw_images"] = (
                self._normalize_resized_images_worker(next_obs_raw_views)
                if self.raw_image else next_obs_raw_views
            )

        return sample

    def append_action_to_sample(self, sample, action_ids):
        """
        将 action_ids 处理后，追加到 sample 中，包括 input_ids, attention_mask 和 labels。
        """
        action_sample = self.wrap_action_sequence(action_ids)
        action_mask = torch.ones_like(action_sample, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [action_sample, action_mask, action_sample.clone()]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        if "token_type_ids" in sample:
            action_types = torch.full_like(action_sample, TOKEN_TYPE_ACTION)
            sample["token_type_ids"] = torch.cat([sample["token_type_ids"], action_types], dim=-1)

        return sample
    
    def append_boa_to_sample(self, sample, action_ids):

        action_sample = torch.tensor(action_ids, dtype=torch.long)
        action_mask = torch.ones_like(action_sample, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [action_sample, action_mask, action_sample.clone()]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        if "token_type_ids" in sample:
            action_types = torch.full_like(action_sample, TOKEN_TYPE_ACTION)
            sample["token_type_ids"] = torch.cat([sample["token_type_ids"], action_types], dim=-1)

        return sample

    def wrap_action_sequence(self, action_ids: List[int]) -> torch.Tensor:
        """
        Wraps a sequence of action token IDs with special tokens (beginning and end).

        Args:
            action_ids (List[int]): The sequence of action token IDs.

        Returns:
            torch.Tensor: A tensor containing the wrapped sequence.
        """
        # Encode the beginning and end action tokens
        action_begin = self.tokenizer.encode(self.tokenizer.boa_token)[0]
        action_end = self.tokenizer.encode(self.tokenizer.eoa_token)[0]
        eos = self.tokenizer.encode(self.tokenizer.eos_token)[0]

        # Wrap the action sequence
        # wrapped_action = [action_begin] + action_ids + [action_end] + [eos]
        wrapped_action = [action_begin] + action_ids + [action_end]
        
        # Convert to a PyTorch tensor
        return torch.tensor(wrapped_action, dtype=torch.long)

    def _build_action_block(
        self,
        action_tok_ids: List[int],
        af: int,
    ):
        """
        Build the token-id and token-type tensors for one action block.

        When self.args.encode_action_horizon is True, prepends the plain-text
        prefix "action step: {af}" before the BOA/EOA envelope so the LLM
        learns to generate the action horizon at inference time.

        ids   (encode_action_horizon=True):  [horizon_text_ids | BOA | action_tok | EOA]
        types (encode_action_horizon=True):  [TOKEN_TYPE_TEXT * L_h | TOKEN_TYPE_ACTION * len(action_sample)]
        ids   (encode_action_horizon=False): [BOA | action_tok | EOA]
        types (encode_action_horizon=False): [TOKEN_TYPE_ACTION * len(action_sample)]

        Returns:
            combined       (torch.Tensor [L]):  token ids
            combined_types (torch.Tensor [L]):  token type labels
        """
        action_sample = self.wrap_action_sequence(action_tok_ids)       # [BOA, tok, EOA]
        action_types  = torch.full_like(action_sample, TOKEN_TYPE_ACTION)

        if self.args.encode_action_horizon:
            horizon_text  = f"action step: {af}"
            horizon_ids   = torch.tensor(
                self.tokenizer.encode(horizon_text, add_special_tokens=False),
                dtype=torch.long,
            )                                                            # [L_h]
            horizon_types = torch.full_like(horizon_ids, TOKEN_TYPE_TEXT)
            combined       = torch.cat([horizon_ids, action_sample], dim=-1)
            combined_types = torch.cat([horizon_types, action_types], dim=-1)
        else:
            combined       = action_sample
            combined_types = action_types

        return combined, combined_types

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
                self.args.visual_token_pattern.format(token_id=token_id)
                for token_id in frame.flatten()
            ]
            frame_str = "".join(frame_token_str)
            frame_str_list.append(frame_str)
        videostr = self.tokenizer.eof_token.join(frame_str_list)
        return videostr


    def format_image_prompt(self, image_tokens):
        h, w = image_tokens.shape
        imgstr = self.to_imgstr(image_tokens)

        image_prompt = (
            self.tokenizer.boi_token +
            f"{h}*{w}" +
            self.tokenizer.img_token +
            imgstr +
            self.tokenizer.eol_token +
            self.tokenizer.eof_token +
            self.tokenizer.eoi_token
        )

        return image_prompt

    def to_imgstr(self, image_tokens):
        image_token_str = [
            [
                self.args.visual_token_pattern.format(token_id=token_id)
                for token_id in token_row
            ]
            for token_row in image_tokens
        ]
        image_row_str = ["".join(token_row) for token_row in image_token_str]
        imgstr = self.tokenizer.eol_token.join(image_row_str)
        return imgstr


def custom_collate_fn(batch):
    """
    Custom collate function to filter out None samples from the batch.
    
    This is used when samples are skipped due to missing info_dtw.json or other errors.
    
    Usage:
        dataloader = DataLoader(
            dataset,
            batch_size=32,
            collate_fn=custom_collate_fn,
            ...
        )
    
    Args:
        batch: List of samples, some of which may be None
    
    Returns:
        Filtered batch with None samples removed, or None if all samples are None
    """
    # Filter out None samples
    batch = [sample for sample in batch if sample is not None]
    
    # If all samples are None, return None (DataLoader will skip this batch)
    if len(batch) == 0:
        return None
    
    # Use default collate for the remaining valid samples
    from torch.utils.data._utils.collate import default_collate
    return default_collate(batch)


class Emu3SFTDatasetCoarseResample(Emu3SFTDataset):
    """Emu3SFTDataset with EXCLUDED_TASKS pre-filter + coarse-category resampling."""

    def __init__(self, args, tokenizer):
        super().__init__(args, tokenizer=tokenizer)

        self.enable_coarse_task_resample = bool(
            getattr(args, "enable_coarse_task_resample", True)
        )
        self.coarse_task_resample_alpha = float(
            getattr(args, "coarse_task_resample_alpha", 0.5)
        )

        if self.data_format == "json" and self.enable_task_filter:
            self._prefilter_json_excluded_tasks()

        if self.enable_coarse_task_resample:
            self.sample_weights = self._build_coarse_sample_weights()
            self.datasets_weight = True
            print(
                f"✓ Coarse task resample ENABLED "
                f"(alpha={self.coarse_task_resample_alpha}, "
                f"WeightedRandomSampler via datasets_weight=True)"
            )
        else:
            print("✓ Coarse task resample disabled; using base sample_weights")

    def _prefilter_json_excluded_tasks(self):
        """Run the original basename-based prefilter before the per-sample check."""
        original_len = len(self.data)
        scene_instruction: dict[str, str | None] = {}
        filtered = []

        for item in self.data:
            scene = osp.basename(item["video_dir"].rstrip("/"))
            if scene not in scene_instruction:
                try:
                    scene_instruction[scene] = self._get_task_description(item)
                except Exception:
                    scene_instruction[scene] = None

            instruction = scene_instruction[scene]
            if instruction is not None and self._should_exclude_task(instruction):
                continue
            filtered.append(item)

        excluded = original_len - len(filtered)
        self.data = filtered
        print(
            f"🚫 JSON EXCLUDED_TASKS pre-filter: removed {excluded} / {original_len} episodes "
            f"({len(scene_instruction)} unique scenes checked)"
        )

    def _build_coarse_sample_weights(self):
        from collections import Counter

        if not self.data:
            raise ValueError("Cannot build coarse sample weights on empty dataset")

        alpha = self.coarse_task_resample_alpha
        coarse_counts: Counter[str] = Counter()
        coarse_keys = []

        for item in self.data:
            if self.data_format == "json":
                coarse = parse_coarse_task(item["video_dir"])
            else:
                imgs = item.get("image", [])
                coarse = parse_coarse_task(imgs[0]) if imgs else "unknown"
            coarse_keys.append(coarse)
            coarse_counts[coarse] += 1

        raw_weights = []
        for item, coarse in zip(self.data, coarse_keys):
            w_dataset = COARSE_DATASET_WEIGHTS.get(item.get("dataset", ""), 1.0)
            w_coarse = (1.0 / coarse_counts[coarse]) ** alpha
            raw_weights.append(w_dataset * w_coarse)

        mean_w = sum(raw_weights) / len(raw_weights)
        sample_weights = [w / mean_w for w in raw_weights]

        print("\n" + "=" * 80)
        print("📊 Coarse Task Resampling Summary")
        print("=" * 80)
        print(f"  alpha={alpha}, episodes={len(self.data)}, coarse categories={len(coarse_counts)}")
        print(f"  {'coarse':12s} {'episodes':>10s} {'raw_share':>10s} {'eff_share':>10s}")
        total = len(self.data)
        eff_by_coarse: Counter[str] = Counter()
        for coarse, w in zip(coarse_keys, sample_weights):
            eff_by_coarse[coarse] += w
        eff_sum = sum(eff_by_coarse.values())
        for coarse, count in sorted(coarse_counts.items(), key=lambda x: (-x[1], x[0])):
            raw_share = 100.0 * count / total
            eff_share = 100.0 * eff_by_coarse[coarse] / eff_sum
            print(f"  {coarse:12s} {count:10d} {raw_share:9.1f}% {eff_share:9.1f}%")
        print("=" * 80 + "\n")

        return sample_weights
